"""Run C5_eva02_l_224 fold-by-fold on local RTX 5070 Ti, updating fam_probs/C5_eva02_l_224.npy after every fold."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "hf_home")
import sys
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_DIR, load_checkpoint
from run_live_test import load_or_cache_test, fast_predict_probs, FAM_DIR, SUB_DIR

FOLD_DIR = os.path.join(SUB_DIR, "c5_folds")
os.makedirs(FOLD_DIR, exist_ok=True)


def update_c5_mean():
    arrs = []
    for k in range(5):
        p = os.path.join(FOLD_DIR, f"C5_f{k}.npy")
        if os.path.exists(p):
            arrs.append(np.load(p).astype(np.float64))
    if not arrs:
        return
    mean_p = np.mean(arrs, axis=0).astype(np.float32)
    dst = os.path.join(FAM_DIR, "C5_eva02_l_224.npy")
    tmp = dst + ".tmp.npy"
    np.save(tmp, mean_p)
    os.replace(tmp, dst)
    dist = [round(float((mean_p.argmax(1) == c).mean()), 4) for c in range(4)]
    print(f"  ✓ 更新 C5_eva02_l_224 ({len(arrs)}/5 折均值) -> {dst} | dist={dist}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--mode", default="none")
    ap.add_argument("--zip", default=os.path.join(os.path.dirname(OUT_DIR), "nucleus_patches_test_multiclass_clean.zip"))
    a = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    X, _ = load_or_cache_test(a.zip)
    for k in a.folds:
        fp = os.path.join(FOLD_DIR, f"C5_f{k}.npy")
        if os.path.exists(fp):
            print(f"  [SKIP] C5 fold{k} 已缓存", flush=True)
            continue
        t0 = time.time()
        ck = os.path.join(OUT_DIR, f"runs/C5_eva02_l_224/fold{k}/best.pt")
        model, _ = load_checkpoint(ck, device="cuda")
        p = fast_predict_probs(model, X, mode=a.mode)
        del model
        torch.cuda.empty_cache()
        tmp = fp + ".tmp.npy"
        np.save(tmp, p.astype(np.float32))
        os.replace(tmp, fp)
        print(f"    C5_eva02_l_224 [fold{k}] ({a.mode}) {time.time() - t0:.1f}s", flush=True)
        update_c5_mean()


if __name__ == "__main__":
    main()
