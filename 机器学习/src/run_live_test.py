"""课上 38,943 张测试集极限加速推理 + 按家族实时缓存 + 动态最优元融合导出 5 列概率 CSV。"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "hf_home")
import io
import sys
import json
import time
import zipfile
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ROOT, OUT_DIR, CLASSES, load_dataset, get_folds, load_checkpoint,
                    to_input, normalize, extract_morph_features, _TTA_SPECS)
from ensemble import load_oof, softmax
from stacking import safe_ll, fit_weights_logloss, make_meta_features, fit_bagged_hgb, predict_bagged_hgb

SUB_DIR = os.path.join(OUT_DIR, "submission")
FAM_DIR = os.path.join(SUB_DIR, "fam_probs")
TEST_CACHE = os.path.join(SUB_DIR, "test_cache.npz")
TEST_MORPH = os.path.join(SUB_DIR, "test_morph.npy")


def load_or_cache_test(zip_path):
    if os.path.exists(TEST_CACHE):
        d = np.load(TEST_CACHE, allow_pickle=False)
        return d["X"], d["names"].tolist()
    t0 = time.time()
    print(f"首次解码测试集压缩包 {zip_path} ...", flush=True)
    with zipfile.ZipFile(zip_path) as z:
        entries = [
            n for n in z.namelist()
            if not n.endswith("/") and n.lower().endswith(".png")
            and "__MACOSX" not in n and not n.split("/")[-1].startswith(".")
        ]
        entries.sort(key=lambda s: s.split("/")[-1])
        raw = [z.read(n) for n in entries]

    def dec(b):
        im = Image.open(io.BytesIO(b)).convert("RGB")
        if im.size != (32, 32):
            im = im.resize((32, 32), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)

    with ThreadPoolExecutor(16) as ex:
        X = np.stack(list(ex.map(dec, raw)))
    names = [n.split("/")[-1] for n in entries]
    os.makedirs(SUB_DIR, exist_ok=True)
    np.savez(TEST_CACHE, X=X, names=np.array(names))
    print(f"已解码并缓存 {len(X)} 张测试图 ({time.time() - t0:.1f}s)", flush=True)
    return X, names


@torch.inference_mode()
def fast_predict_probs(model, X_uint8, mode="none", bs=None):
    """极限推理：纯 BF16/TF32 + 更大推理 batch size，吞吐最大化。"""
    dev = "cuda"
    model.eval()
    sz = getattr(model, "img_size", 32)
    if bs is None:
        bs = 128 if sz >= 200 else (256 if sz >= 144 else 512)
    specs = _TTA_SPECS[mode]
    need_crop = any(u for u, _, _ in specs)
    X = torch.as_tensor(X_uint8).to(dev)
    outs = []
    for s in range(0, len(X), bs):
        xb = X[s:s + bs]
        x32 = normalize(to_input(xb))
        if need_crop:
            x30 = normalize(F.interpolate(to_input(xb[:, 1:31, 1:31, :]), size=(32, 32), mode="bilinear", align_corners=False))
        p = 0
        for use30, fl, kr in specs:
            v = x30 if use30 else x32
            if fl:
                v = v.flip(3)
            if kr:
                v = torch.rot90(v, kr, (2, 3))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(v.contiguous(memory_format=torch.channels_last))
            p = p + F.softmax(o.float(), 1)
        outs.append((p / len(specs)).cpu())
    return torch.cat(outs).numpy().astype(np.float64)


def run_family_ckpts(name, ckpt_rels, X, tta_mode="none", force=False):
    os.makedirs(FAM_DIR, exist_ok=True)
    out_p = os.path.join(FAM_DIR, f"{name}.npy")
    if os.path.exists(out_p) and not force:
        print(f"  [SKIP] {name} 已缓存 ({out_p})", flush=True)
        return np.load(out_p)
    t0 = time.time()
    acc_p = np.zeros((len(X), 4), dtype=np.float64)
    for idx, rel in enumerate(ckpt_rels, 1):
        ck = os.path.join(OUT_DIR, rel)
        t1 = time.time()
        model, _ = load_checkpoint(ck, device="cuda")
        p = fast_predict_probs(model, X, mode=tta_mode)
        acc_p += p
        del model
        torch.cuda.empty_cache()
        print(f"    {name} [{idx}/{len(ckpt_rels)}] {rel} ({tta_mode}) {time.time() - t1:.1f}s", flush=True)
    acc_p /= len(ckpt_rels)
    tmp = out_p + ".tmp.npy"
    np.save(tmp, acc_p.astype(np.float32))
    os.replace(tmp, out_p)
    print(f"  ✓ 完成家族 {name} | 耗时 {time.time() - t0:.1f}s | 分布={[round(float((acc_p.argmax(1)==c).mean()), 4) for c in range(4)]}", flush=True)
    return acc_p


BASE_FAMS = [
    "T1_phikon_160", "T6_kaiko_vitb8_112", "T7_lunit_vits8_112",
    "T8_caformer_s36_160", "T9_cnxv2b_cool_128",
    "C1_kaiko_vitl14_224", "C2_phikon_v2_224", "C3_cnxv2l_192",
    "C4_kaiko_vitb8_160_he", "C5_eva02_l_224",
]
FULL_MAP = {
    "T1_phikon_160": "Full_phikon_160",
    "T6_kaiko_vitb8_112": "Full_kaiko_vitb8_112",
    "C3_cnxv2l_192": "Full_cnxv2l_192",
}
DISTILL_FAMS = ["D1_phikon_distill", "D2_kaiko_distill"]


def assemble_submission(X_test, test_names, student_id="25124332"):
    """按当前已落盘的所有家族自动拟合最优两层元融合（严格对齐可用家族），导出 5 列概率 CSV。"""
    avail_base = [r for r in BASE_FAMS if os.path.exists(os.path.join(FAM_DIR, f"{r}.npy"))]
    avail_dist = [r for r in DISTILL_FAMS if os.path.exists(os.path.join(FAM_DIR, f"{r}.npy"))]
    if not avail_base:
        print("暂无基础家族输出，跳过汇总。", flush=True)
        return

    t0 = time.time()
    X_tr, y_tr, _ = load_dataset()
    folds = get_folds(y_tr)
    morph_tr = extract_morph_features(X_tr)
    if os.path.exists(TEST_MORPH):
        morph_te = np.load(TEST_MORPH)
    else:
        morph_te = extract_morph_features(X_test)
        np.save(TEST_MORPH, morph_te)

    # 加载可用基础家族的 OOF 与 Test 概率（若对应 Full Refit 已落盘，按 0.20 融合）
    oofs = [load_oof(r, y_tr, folds) for r in avail_base]
    te_probs = []
    used_full = []
    for r in avail_base:
        p = np.load(os.path.join(FAM_DIR, f"{r}.npy")).astype(np.float64)
        fr = FULL_MAP.get(r)
        if fr and os.path.exists(os.path.join(FAM_DIR, f"{fr}.npy")):
            pf = np.load(os.path.join(FAM_DIR, f"{fr}.npy")).astype(np.float64)
            p = 0.80 * p + 0.20 * pf
            used_full.append(fr)
        te_probs.append(p)

    # 若恰好匹配 ensemble.json 或 ensemble_fast.json 的家族列表，直接复用已验证的元学习器；否则现场严格拟合
    ens_path = os.path.join(OUT_DIR, "final", "ensemble.json")
    ens_fast_path = os.path.join(OUT_DIR, "final", "ensemble_fast.json")
    matched = None
    for ep in (ens_path, ens_fast_path):
        if os.path.exists(ep):
            ej = json.load(open(ep, encoding="utf-8"))
            efams = [fm["name"] for fm in ej["families"]]
            if set(efams) == set(avail_base):
                matched = (ej, efams)
                break

    if matched is not None:
        ej, efams = matched
        order = [avail_base.index(nm) for nm in efams]
        te_ord = [te_probs[i] for i in order]
        w = np.array([fm["weight"] for fm in ej["families"]], dtype=np.float64)
        w /= w.sum()
        p_prob = sum(wi * o for wi, o in zip(w, te_ord))
        Z = make_meta_features(te_ord, "morph", morph_te)
        st = ej["stacker"]
        Z_lr = (Z - np.array(st["scaler_mean"])) / np.array(st["scaler_scale"])
        p_lr = softmax(Z_lr @ np.array(st["coef"]).T + np.array(st["intercept"]))
        import joblib
        hgb = joblib.load(os.path.join(OUT_DIR, ej["hgb_path"]))
        p_hgb = predict_bagged_hgb(hgb, Z) if isinstance(hgb, list) else hgb.predict_proba(Z)
        mw = np.array(ej["meta_weights"], dtype=np.float64)
        mw /= mw.sum()
        p_meta = mw[0] * p_prob + mw[1] * p_lr + mw[2] * p_hgb
        tag = f"预设元融合({len(efams)}家族, OOF Acc={ej['oof_acc']:.4f}, F1={ej['oof_macro_f1']:.4f}, LL={ej['oof_logloss']:.4f})"
    else:
        # 现场在 36,801 OOF 上严格拟合 L2-LR + 5× Bagged GBDT（约 18s CPU）
        Z_tr = make_meta_features(oofs, "morph", morph_tr)
        Z_te = make_meta_features(te_probs, "morph", morph_te)
        sc = StandardScaler().fit(Z_tr)
        clf = LogisticRegression(C=0.01, max_iter=1000).fit(sc.transform(Z_tr), y_tr)
        p_lr = clf.predict_proba(sc.transform(Z_te))
        hgb = fit_bagged_hgb(Z_tr, y_tr)
        p_hgb = predict_bagged_hgb(hgb, Z_te)
        p_meta = 0.34 * p_lr + 0.66 * p_hgb
        tag = f"实时拟合元融合({len(avail_base)}家族: {','.join(avail_base)})"

    if avail_dist:
        p_dist = sum(np.load(os.path.join(FAM_DIR, f"{r}.npy")).astype(np.float64) for r in avail_dist) / len(avail_dist)
        dw = 0.15 if len(avail_base) >= 4 else 0.25
        p_final = (1.0 - dw) * p_meta + dw * p_dist
    else:
        p_final = p_meta

    # 严格归一化与数值安全检查
    p_final = np.clip(p_final, 1e-7, 1.0)
    p_final = p_final / p_final.sum(1, keepdims=True)
    assert np.isfinite(p_final).all(), "存在非有限概率值！"

    # 严格按 predictions_example.csv 的 5 列格式输出
    df = pd.DataFrame({
        "img_name": test_names,
        "class_1_pred": p_final[:, 0],
        "class_2_pred": p_final[:, 1],
        "class_3_pred": p_final[:, 2],
        "class_4_pred": p_final[:, 3],
    })
    out_main = os.path.join(SUB_DIR, f"{student_id}.csv")
    out_root = os.path.join(ROOT, f"predictions_{student_id}.csv")
    df.to_csv(out_main, index=False, encoding="utf-8")
    df.to_csv(out_root, index=False, encoding="utf-8")
    np.save(os.path.join(SUB_DIR, f"{student_id}_final_probs.npy"), p_final.astype(np.float32))

    pred = p_final.argmax(1)
    dist = {CLASSES[i]: f"{int((pred == i).sum())} ({(pred == i).mean():.2%})" for i in range(4)}
    print(f"\n★ 已实时更新提交文件 ({time.time() - t0:.1f}s) | {tag} | full={used_full} | distill={avail_dist}", flush=True)
    print(f"  -> {out_main}  &  {out_root}  (行数={len(df)}, 预测分布={dist})\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=os.path.join(ROOT, "nucleus_patches_test_multiclass_clean.zip"))
    ap.add_argument("--student_id", default="25124332")
    ap.add_argument("--assemble_only", action="store_true")
    ap.add_argument("--skip_shu", action="store_true", help="跳过由自强 5000 双卡 4090 D 并行跑的家族（C5/D2/Full_cnxv2l/Full_kaiko）")
    a = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    X, names = load_or_cache_test(a.zip)
    if a.assemble_only:
        assemble_submission(X, names, a.student_id)
        return

    # 精心排序的本地 5070 Ti 冲刺队列：最快+最高权重优先，每完一家族立即刷新可用 CSV！
    plan = [
        ("T1_phikon_160",         [f"runs/T1_phikon_160/fold{k}/best.pt" for k in range(5)],         "ms2"),
        ("Full_phikon_160",       ["runs/Full_phikon_160/full/best.pt"],                              "ms2"),
        ("D1_phikon_distill",     [f"runs/D1_phikon_distill/fold{k}/best.pt" for k in range(5)],      "ms2"),
        ("T6_kaiko_vitb8_112",    [f"runs/T6_kaiko_vitb8_112/fold{k}/best.pt" for k in range(5)],     "ms2"),
        ("C3_cnxv2l_192",         [f"runs/C3_cnxv2l_192/fold{k}/best.pt" for k in range(5)],          "none"),
        ("C1_kaiko_vitl14_224",   [f"runs/C1_kaiko_vitl14_224/fold{k}/best.pt" for k in range(5)],    "none"),
        ("T7_lunit_vits8_112",    [f"runs/T7_lunit_vits8_112/fold{k}/best.pt" for k in range(5)],     "ms2"),
        ("T9_cnxv2b_cool_128",    [f"runs/T9_cnxv2b_cool_128/fold{k}/best.pt" for k in range(5)],     "none"),
        ("T8_caformer_s36_160",   [f"runs/T8_caformer_s36_160/fold{k}/best.pt" for k in range(5)],    "none"),
        ("C4_kaiko_vitb8_160_he", [f"runs/C4_kaiko_vitb8_160_he/fold{k}/best.pt" for k in range(5)],  "none"),
        ("C2_phikon_v2_224",      [f"runs/C2_phikon_v2_224/fold{k}/best.pt" for k in range(5)],       "none"),
    ]
    if not a.skip_shu:
        plan.extend([
            ("Full_kaiko_vitb8_112", ["runs/Full_kaiko_vitb8_112/full/best.pt"], "ms2"),
            ("D2_kaiko_distill",     [f"runs/D2_kaiko_distill/fold{k}/best.pt" for k in range(5)], "none"),
            ("Full_cnxv2l_192",      ["runs/Full_cnxv2l_192/full/best.pt"], "none"),
            ("C5_eva02_l_224",       [f"runs/C5_eva02_l_224/fold{k}/best.pt" for k in range(5)], "none"),
        ])

    for fam, ckpts, mode in plan:
        run_family_ckpts(fam, ckpts, X, tta_mode=mode)
        if fam in ("T1_phikon_160", "D1_phikon_distill", "T6_kaiko_vitb8_112", "C3_cnxv2l_192", "C1_kaiko_vitl14_224", "T7_lunit_vits8_112", "C4_kaiko_vitb8_160_he", "C5_eva02_l_224"):
            assemble_submission(X, names, a.student_id)
    assemble_submission(X, names, a.student_id)


if __name__ == "__main__":
    main()
