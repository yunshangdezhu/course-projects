"""Generate self-contained Colab A100 streaming inference notebook & src zip."""
import os, json, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "outputs", "submission")
os.makedirs(SUB, exist_ok=True)

# 1. Pack src/common.py into colab_src.zip
src_zip = os.path.join(SUB, "colab_src.zip")
with zipfile.ZipFile(src_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for fn in ["common.py", "ensemble.py", "stacking.py"]:
        p = os.path.join(ROOT, "src", fn)
        if os.path.exists(p):
            z.write(p, f"src/{fn}")
print(f"Wrote {src_zip} ({os.path.getsize(src_zip)} bytes)")

# 2. Build colab_live_infer.ipynb
cell1 = r"""# Step 1: Mount Google Drive & Verify A100 GPU
import os, subprocess
from google.colab import drive
drive.mount('/content/drive', force_remount=False)
print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv']).decode())
"""

cell2 = r"""# Step 2: Install timm/transformers (only if missing) & unpack src + decode test zip once
import os, sys, io, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

try:
    import timm, transformers
    print("timm:", timm.__version__, "transformers:", transformers.__version__)
except ImportError:
    !pip install -q timm transformers

DRIVE_DIR = "/content/drive/MyDrive/nucleus_colab/live_infer"
QUEUE_DIR = os.path.join(DRIVE_DIR, "queue")
PROBS_DIR = os.path.join(DRIVE_DIR, "probs")
os.makedirs(QUEUE_DIR, exist_ok=True)
os.makedirs(PROBS_DIR, exist_ok=True)

# Unpack src
src_zip = os.path.join(DRIVE_DIR, "colab_src.zip")
assert os.path.exists(src_zip), f"Waiting for {src_zip}"
with zipfile.ZipFile(src_zip) as z:
    z.extractall("/content/work")
if "/content/work/src" not in sys.path:
    sys.path.insert(0, "/content/work/src")

# Decode 38,943 test images once to local SSD (/tmp/test_cache.npz)
CACHE_P = "/tmp/test_cache.npz"
ZIP_P = os.path.join(DRIVE_DIR, "nucleus_patches_test_multiclass_clean.zip")
if not os.path.exists(CACHE_P):
    t0 = time.time()
    print("Decoding test zip from Drive...", flush=True)
    with zipfile.ZipFile(ZIP_P) as z:
        entries = [n for n in z.namelist() if not n.endswith("/") and n.lower().endswith(".png")
                   and "__MACOSX" not in n and not n.split("/")[-1].startswith(".")]
        entries.sort(key=lambda s: s.split("/")[-1])
        raw = [z.read(n) for n in entries]
    def dec(b):
        im = Image.open(io.BytesIO(b)).convert("RGB")
        if im.size != (32, 32):
            im = im.resize((32, 32), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(dec, raw)))
    names = [n.split("/")[-1] for n in entries]
    np.savez(CACHE_P, X=X, names=np.array(names))
    print(f"Decoded {len(X)} images in {time.time()-t0:.1f}s!", flush=True)
else:
    d = np.load(CACHE_P, allow_pickle=False)
    X = d["X"]
    print(f"Loaded cached {len(X)} images from {CACHE_P}", flush=True)
"""

cell3 = r"""# Step 3: Streaming A100 BF16 Multi-Scale TTA Watcher Loop
import os, sys, time, glob, shutil, traceback
import numpy as np
import torch
import torch.nn.functional as F

if "/content/work/src" not in sys.path:
    sys.path.insert(0, "/content/work/src")
from common import load_checkpoint, to_input, normalize

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

DRIVE_DIR = "/content/drive/MyDrive/nucleus_colab/live_infer"
QUEUE_DIR = os.path.join(DRIVE_DIR, "queue")
PROBS_DIR = os.path.join(DRIVE_DIR, "probs")
STOP_FILE = os.path.join(DRIVE_DIR, "STOP")

d = np.load("/tmp/test_cache.npz", allow_pickle=False)
X_gpu = torch.as_tensor(d["X"]).to("cuda")
print(f"X_gpu ready on {torch.cuda.get_device_name(0)}: shape={tuple(X_gpu.shape)}", flush=True)

SPECS = {
    "none": [(False, False, 0)],
    "ms2":  [(False, False, 0), (True, True, 1)],
    "ms4":  [(False, False, 0), (False, True, 1), (True, False, 2), (True, True, 3)],
}

@torch.inference_mode()
def infer_ckpt(ck_local, mode="ms2"):
    model, cfg = load_checkpoint(ck_local, device="cuda")
    model.eval()
    sz = cfg.get("img_size", 224)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if vram_gb >= 35:
        bs = 512 if sz >= 200 else 1024
    else:
        bs = 128 if sz >= 200 else 256
    specs = SPECS.get(mode, SPECS["ms2"])
    need_crop = any(u for u, _, _ in specs)
    outs = []
    for s in range(0, len(X_gpu), bs):
        xb = X_gpu[s:s + bs]
        x32 = normalize(to_input(xb))
        if need_crop:
            x30 = normalize(F.interpolate(to_input(xb[:, 1:31, 1:31, :]), size=(32, 32), mode="bilinear", align_corners=False))
        p = 0
        for u, fl, kr in specs:
            v = x30 if u else x32
            if fl: v = v.flip(3)
            if kr: v = torch.rot90(v, kr, (2, 3))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(v)
            p = p + F.softmax(o.float(), 1)
        outs.append((p / len(specs)).cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(outs).numpy().astype(np.float32)

print("Watcher started! Monitoring:", QUEUE_DIR, flush=True)
idle_ticks = 0
while True:
    if os.path.exists(STOP_FILE):
        print("STOP signal detected. Exiting cleanly.", flush=True)
        break
    pts = sorted(glob.glob(os.path.join(QUEUE_DIR, "*.pt")))
    did_work = False
    for pt_path in pts:
        fname = os.path.basename(pt_path)
        stem = fname[:-3]
        if "__" in stem:
            tag, mode = stem.rsplit("__", 1)
        else:
            tag, mode = stem, "ms2"
        out_npy = os.path.join(PROBS_DIR, f"{tag}.npy")
        if os.path.exists(out_npy):
            continue
        did_work = True
        idle_ticks = 0
        local_pt = f"/tmp/{fname}"
        try:
            t0 = time.time()
            shutil.copy2(pt_path, local_pt)
            tc = time.time() - t0
            t1 = time.time()
            probs = infer_ckpt(local_pt, mode=mode)
            assert probs.shape == (len(X_gpu), 4) and np.isfinite(probs).all()
            tmp_out = f"/tmp/{tag}.npy"
            np.save(tmp_out, probs)
            shutil.copy2(tmp_out, out_npy)
            os.remove(local_pt)
            os.remove(tmp_out)
            dist = [round(float((probs.argmax(1) == c).mean()), 4) for c in range(4)]
            print(f"[DONE] {tag} ({mode}) | copy={tc:.1f}s | infer={time.time()-t1:.1f}s | dist={dist}", flush=True)
        except Exception as e:
            print(f"[RETRY/ERR] {fname}: {e}", flush=True)
            traceback.print_exc()
            if os.path.exists(local_pt):
                os.remove(local_pt)
            time.sleep(5)
    if not did_work:
        idle_ticks += 1
        if idle_ticks % 6 == 1:
            done_cnt = len(glob.glob(os.path.join(PROBS_DIR, "*.npy")))
            print(f"[IDLE] Waiting for next .pt in queue... (completed={done_cnt})", flush=True)
        time.sleep(5)
"""

def mk_code(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.strip().split("\n")],
    }

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "A100"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "accelerator": "GPU",
    },
    "cells": [mk_code(cell1), mk_code(cell2), mk_code(cell3)],
}

nb_path = os.path.join(SUB, "colab_live_infer.ipynb")
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
print(f"Wrote {nb_path} ({os.path.getsize(nb_path)} bytes)")
