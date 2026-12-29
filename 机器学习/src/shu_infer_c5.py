#!/usr/bin/env python3
"""在自强 5000 双卡 RTX 4090 D 上并行推理云端已存的 C5_eva02_l_224 + D2_kaiko_distill + Full_cnxv2l + Full_kaiko。"""
import os, io, sys, time, zipfile, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

WORK = "/home/jovyan/nucleus_4090"
sys.path.insert(0, os.path.join(WORK, "src"))
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["NUCLEUS_OUT_DIR"] = os.path.join(WORK, "outputs")
from common import load_checkpoint, to_input, normalize

SPECS = {
    "ms2": [(False, False, 0), (True, True, 1)],
    "ms4": [(False, False, 0), (False, True, 1), (True, False, 2), (True, True, 3)],
    "none": [(False, False, 0)],
}

def load_test_zip(zpath, cache_p):
    if os.path.exists(cache_p):
        d = np.load(cache_p, allow_pickle=False)
        return d["X"], d["names"].tolist()
    with zipfile.ZipFile(zpath) as z:
        entries = [n for n in z.namelist() if not n.endswith("/") and n.lower().endswith(".png")
                   and "__MACOSX" not in n and not n.split("/")[-1].startswith(".")]
        entries.sort(key=lambda s: s.split("/")[-1])
        raw = [z.read(n) for n in entries]
    def dec(b):
        im = Image.open(io.BytesIO(b)).convert("RGB")
        if im.size != (32, 32): im = im.resize((32, 32), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(dec, raw)))
    names = [n.split("/")[-1] for n in entries]
    tmp = f"{cache_p}.{os.getpid()}.tmp.npz"
    np.savez(tmp, X=X, names=np.array(names))
    os.replace(tmp, cache_p)
    return X, names

@torch.inference_mode()
def infer_one(ck_path, X, mode="ms2"):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    m, cfg = load_checkpoint(ck_path, device="cuda")
    sz = cfg.get("img_size", 224)
    bs = 256 if sz >= 200 else 512
    specs = SPECS[mode]
    need_crop = any(u for u, _, _ in specs)
    Xg = torch.as_tensor(X).to("cuda")
    outs = []
    for s in range(0, len(Xg), bs):
        xb = Xg[s:s + bs]
        x32 = normalize(to_input(xb))
        if need_crop:
            x30 = normalize(F.interpolate(to_input(xb[:, 1:31, 1:31, :]), size=(32, 32), mode="bilinear", align_corners=False))
        p = 0
        for u, fl, kr in specs:
            v = x30 if u else x32
            if fl: v = v.flip(3)
            if kr: v = torch.rot90(v, kr, (2, 3))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(v)
            p = p + F.softmax(o.float(), 1)
        outs.append((p / len(specs)).cpu())
    del m; torch.cuda.empty_cache()
    return torch.cat(outs).numpy().astype(np.float32)

def pack_results(out_dir, dst_npz):
    res = {}
    c5 = [np.load(os.path.join(out_dir, f"C5_f{i}.npy")) for i in range(5) if os.path.exists(os.path.join(out_dir, f"C5_f{i}.npy"))]
    if c5:
        res["C5_eva02_l_224"] = np.mean(c5, axis=0).astype(np.float32)
        print(f"Packed C5_eva02_l_224 from {len(c5)}/5 folds, shape={res['C5_eva02_l_224'].shape}", flush=True)
    d2 = [np.load(os.path.join(out_dir, f"D2_f{i}.npy")) for i in range(5) if os.path.exists(os.path.join(out_dir, f"D2_f{i}.npy"))]
    if d2:
        res["D2_kaiko_distill"] = np.mean(d2, axis=0).astype(np.float32)
        print(f"Packed D2_kaiko_distill from {len(d2)}/5 folds, shape={res['D2_kaiko_distill'].shape}", flush=True)
    for k in ["Full_cnxv2l_192", "Full_kaiko_vitb8_112"]:
        fp = os.path.join(out_dir, f"{k}.npy")
        if os.path.exists(fp):
            res[k] = np.load(fp).astype(np.float32)
            print(f"Packed {k}, shape={res[k].shape}", flush=True)
    for k, v in res.items():
        assert np.isfinite(v).all(), f"NaN/Inf in {k}"
    np.savez_compressed(dst_npz, **res)
    print(f"SAVED {dst_npz} ({os.path.getsize(dst_npz)/1e6:.2f} MB) with keys={list(res.keys())}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="/home/jovyan/nucleus_patches_test_multiclass_clean.zip")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=[], help="name=rel_ckpt:mode")
    ap.add_argument("--decode_only", action="store_true")
    ap.add_argument("--pack", default="")
    a = ap.parse_args()
    out_dir = os.path.join(WORK, "test_probs")
    os.makedirs(out_dir, exist_ok=True)
    if a.pack:
        pack_results(out_dir, a.pack)
        return
    os.makedirs("/tmp/shu_test", exist_ok=True)
    X, names = load_test_zip(a.zip, "/tmp/shu_test/test_cache.npz")
    print(f"[GPU{a.gpu}] Loaded {len(X)} test images", flush=True)
    if a.decode_only:
        return
    for item in a.tasks:
        tag, rest = item.split("=", 1)
        rel, mode = rest.split(":", 1)
        dst = os.path.join(out_dir, f"{tag}.npy")
        if os.path.exists(dst):
            print(f"[GPU{a.gpu}] SKIP cached {tag}", flush=True)
            continue
        t0 = time.time()
        p = infer_one(os.path.join(WORK, "outputs", rel), X, mode=mode)
        np.save(dst, p)
        print(f"[GPU{a.gpu}] DONE {tag} ({mode}) in {time.time() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
