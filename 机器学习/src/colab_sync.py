"""Stream-upload prioritized checkpoints to Google Drive for Colab A100 & auto-download finished .npy probs."""
import os
import sys
import time
import shutil
import threading
import subprocess
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "outputs")
SUB_DIR = os.path.join(OUT_DIR, "submission")
FAM_DIR = os.path.join(SUB_DIR, "fam_probs")
COLAB_PROBS_DIR = os.path.join(SUB_DIR, "colab_probs")
TMP_UP_DIR = os.path.join(SUB_DIR, "tmp_upload")
os.makedirs(FAM_DIR, exist_ok=True)
os.makedirs(COLAB_PROBS_DIR, exist_ok=True)
os.makedirs(TMP_UP_DIR, exist_ok=True)

LIVE_ID = "17u195MhcsnStxzjbd1eDl5QZ_mAHgkZF"
QUEUE_ID = "1z0sExLWWaJE2OphkBo8skbUsnG0vLH92"
PROBS_ID = "1bzR6TvvMgANrDjHeOEk8ySEfpdToex7b"

# T4-optimized ultra-lightweight high-ROI upload plan (zero overlap with local RTX 5070 Ti: T1, Full_phikon, D1, T6, C3, C1)
# Format: (upload_name, local_rel_path_under_outputs, convert_fp16)
UPLOAD_PLAN = [
    ("C5_f4__none.pt", "runs/C5_eva02_l_224/fold4/best.pt", False),
    ("C5_f3__none.pt", "runs/C5_eva02_l_224/fold3/best.pt", False),
]

FAMILY_MAP = {
    "Full_kaiko_vitb8_112": ["Full_kaiko_vitb8_112"],
    "Full_cnxv2l_192": ["Full_cnxv2l_192"],
    "C5_eva02_l_224": [f"C5_f{i}" for i in range(5)],
    "C4_kaiko_vitb8_160_he": [f"C4_f{i}" for i in range(5)],
    "D2_kaiko_distill": [f"D2_f{i}" for i in range(5)],
    "T7_lunit_vits8_112": [f"T7_f{i}" for i in range(5)],
    "T8_caformer_s36_160": [f"T8_f{i}" for i in range(5)],
    "T9_cnxv2b_cool_128": [f"T9_f{i}" for i in range(5)],
}


def run_gdrive(args, retries=8):
    for attempt in range(retries):
        p = subprocess.run(["gdrive"] + args, capture_output=True, text=True)
        if p.returncode == 0:
            return p.stdout
        err = (p.stderr or "") + (p.stdout or "")
        if "RATE_LIMIT_EXCEEDED" in err or "rateLimitExceeded" in err or "429" in err or "403" in err:
            wait = min(15 * (attempt + 1), 65)
            print(f"[gdrive retry {attempt+1}] rate limit, sleeping {wait}s...", flush=True)
            time.sleep(wait)
        else:
            print(f"[gdrive err attempt {attempt+1}] {' '.join(args[:4])}: {err[:300]}", flush=True)
            time.sleep(5)
    raise RuntimeError(f"gdrive failed after {retries} attempts: {args}")


def list_drive_names(folder_id):
    out = run_gdrive(["readonly", "ls", folder_id, "--json"])
    import json
    items = json.loads(out) if out.strip() else []
    if isinstance(items, dict) and "files" in items:
        items = items["files"]
    return {it["name"]: it["id"] for it in items if isinstance(it, dict) and "name" in it and "id" in it}


def assemble_completed_families():
    for fam, tags in FAMILY_MAP.items():
        fam_npy = os.path.join(FAM_DIR, f"{fam}.npy")
        if os.path.exists(fam_npy):
            continue
        paths = [os.path.join(COLAB_PROBS_DIR, f"{t}.npy") for t in tags]
        if all(os.path.exists(p) for p in paths):
            arrs = [np.load(p).astype(np.float64) for p in paths]
            mean_p = np.mean(arrs, axis=0).astype(np.float32)
            assert mean_p.shape == (38943, 4) and np.isfinite(mean_p).all()
            tmp = fam_npy + ".tmp.npy"
            np.save(tmp, mean_p)
            os.replace(tmp, fam_npy)
            dist = [round(float((mean_p.argmax(1) == c).mean()), 4) for c in range(4)]
            print(f"★★★ [COLAB MERGED] {fam} ({len(tags)} models) -> {fam_npy} | dist={dist}", flush=True)


def poll_probs_loop(stop_evt):
    while not stop_evt.is_set():
        try:
            remote = list_drive_names(PROBS_ID)
            for name, fid in remote.items():
                if not name.endswith(".npy"):
                    continue
                dst = os.path.join(COLAB_PROBS_DIR, name)
                if os.path.exists(dst):
                    continue
                tmp = dst + ".part"
                run_gdrive(["readonly", "download", fid, "--out", tmp])
                os.replace(tmp, dst)
                print(f"  [DL] {name} downloaded from Colab L4!", flush=True)
                if name.startswith("C5_f") and name.endswith(".npy"):
                    c5_dir = os.path.join(SUB_DIR, "c5_folds")
                    os.makedirs(c5_dir, exist_ok=True)
                    shutil.copy2(dst, os.path.join(c5_dir, name))
                    print(f"  [C5 SYNC] Copied {name} -> c5_folds/", flush=True)
                assemble_completed_families()
        except Exception as e:
            print(f"[POLL WARN] {e}", flush=True)
        stop_evt.wait(45)


def prepare_upload_file(up_name, rel_path, to_fp16):
    src = os.path.join(OUT_DIR, rel_path)
    dst = os.path.join(TMP_UP_DIR, up_name)
    if os.path.exists(dst):
        return dst
    if not to_fp16:
        shutil.copy2(src, dst)
    else:
        ck = torch.load(src, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        ck["state_dict"] = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
        torch.save(ck, dst)
    return dst


def main():
    # 1. Ensure test zip is uploaded to LIVE_ID first!
    live_existing = list_drive_names(LIVE_ID)
    test_zip = os.path.join(ROOT, "nucleus_patches_test_multiclass_clean.zip")
    if "nucleus_patches_test_multiclass_clean.zip" not in live_existing:
        t0 = time.time()
        print(f"[UP] Uploading nucleus_patches_test_multiclass_clean.zip (103 MB)...", flush=True)
        run_gdrive(["mutate", "upload", test_zip, "--parent", LIVE_ID])
        dt = time.time() - t0
        print(f"[UP] DONE test zip in {dt:.1f}s ({103.3/max(dt,0.1):.1f} MB/s)", flush=True)
    else:
        print("[UP] test zip already on Drive.", flush=True)

    # 2. Start background downloader thread for finished probs
    stop_evt = threading.Event()
    t = threading.Thread(target=poll_probs_loop, args=(stop_evt,), daemon=True)
    t.start()

    # 3. Stream-upload prioritized checkpoints to QUEUE_ID
    q_existing = list_drive_names(QUEUE_ID)
    for up_name, rel_path, to_fp16 in UPLOAD_PLAN:
        # Skip if family already completed locally!
        tag = up_name.rsplit("__", 1)[0]
        if tag.startswith("C5_f"):
            if os.path.exists(os.path.join(SUB_DIR, "c5_folds", f"{tag}.npy")):
                print(f"[SKIP] {up_name} (already in c5_folds/)", flush=True)
                continue
        else:
            skip_local = False
            for fam, tags in FAMILY_MAP.items():
                if tag in tags and os.path.exists(os.path.join(FAM_DIR, f"{fam}.npy")):
                    skip_local = True
                    break
            if skip_local:
                print(f"[SKIP] {up_name} (family already in fam_probs/)", flush=True)
                continue
        if up_name in q_existing:
            print(f"[SKIP] {up_name} (already in Drive queue)", flush=True)
            continue
        local_f = prepare_upload_file(up_name, rel_path, to_fp16)
        mb = os.path.getsize(local_f) / 1e6
        t0 = time.time()
        print(f"[UP] Uploading {up_name} ({mb:.1f} MB)...", flush=True)
        run_gdrive(["mutate", "upload", local_f, "--parent", QUEUE_ID])
        dt = time.time() - t0
        print(f"[UP] DONE {up_name} in {dt:.1f}s ({mb/max(dt,0.1):.1f} MB/s)", flush=True)
        try:
            os.remove(local_f)
        except OSError:
            pass

    print("[UP] All planned checkpoints uploaded! Continuing to poll Colab probs...", flush=True)
    while True:
        time.sleep(20)


if __name__ == "__main__":
    main()
