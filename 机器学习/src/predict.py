"""★ 课上用的预测脚本 ★

用法（在项目根目录 机器学习/ 下）：
  直接把老师发的测试集文件夹或 .zip 拖到 run_predict.bat 上！
或命令行：
  run_predict.bat "测试集文件夹或.zip路径" [25124332]

输出：outputs/submission/25124332.csv，两列 image_name, predicted_label
可选参数：
  --label_format name   -> class_1 ~ class_4（默认，与训练集文件夹名一致）
  --label_format int    -> 1 ~ 4
  --label_format int0   -> 0 ~ 3
  --no_ext              -> image_name 去掉 .png 后缀
  --bias_mode default   -> default | mix | f1 | acc | none（按老师公布排名指标瞬切）
  --from_probs          -> 直接复用上次算好的概率缓存，0.2 秒改格式重出 CSV（不重跑 GPU）
"""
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
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (OUT_DIR, CLASSES, IMG_EXTS, read_image, load_checkpoint,
                    predict_logits, extract_morph_features)  # noqa: E402


def fmt_label(i, mode):
    return {"name": CLASSES[i], "int": str(i + 1), "int0": str(i)}[mode]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def is_valid_img_name(rel_path):
    parts = rel_path.replace("\\", "/").split("/")
    if any(p.startswith(".") or p == "__MACOSX" for p in parts):
        return False
    return parts[-1].lower().endswith(IMG_EXTS)


def load_test_images(test_path):
    """支持直接传文件夹，也支持直接传 .zip 压缩包。"""
    if os.path.isfile(test_path) and test_path.lower().endswith(".zip"):
        with zipfile.ZipFile(test_path) as z:
            entries = sorted(n for n in z.namelist() if not n.endswith("/") and is_valid_img_name(n))
            if not entries:
                sys.exit(f"压缩包 {test_path} 里没找到图片！")
            raw = [z.read(n) for n in entries]
        def dec(b):
            im = Image.open(io.BytesIO(b)).convert("RGB")
            if im.size != (32, 32):
                im = im.resize((32, 32), Image.BILINEAR)
            return np.asarray(im, dtype=np.uint8)
        with ThreadPoolExecutor(16) as ex:
            X = np.stack(list(ex.map(dec, raw)))
        base = [os.path.basename(n) for n in entries]
        if len(set(base)) != len(base):
            base = entries
        parents = [os.path.basename(os.path.dirname(n)) for n in entries]
        return X, base, parents

    paths = []
    for dp, _, fs in os.walk(test_path):
        for f in fs:
            rel = os.path.relpath(os.path.join(dp, f), test_path)
            if is_valid_img_name(rel):
                paths.append(os.path.join(dp, f))
    paths.sort()
    if not paths:
        sys.exit(f"在 {test_path} 里没找到图片！")
    base = [os.path.basename(x) for x in paths]
    if len(set(base)) != len(base):
        base = [os.path.relpath(x, test_path).replace("\\", "/") for x in paths]
    parents = [os.path.basename(os.path.dirname(x)) for x in paths]
    with ThreadPoolExecutor(16) as ex:
        X = np.stack(list(ex.map(read_image, paths)))
    return X, base, parents


def build_meta_Z(fam_probs, mode, morph=None, ver=2):
    logs = [np.log(np.clip(o, 1e-6, 1.0)) for o in fam_probs]
    if mode == "log":
        return np.hstack(logs).astype(np.float64)
    arr = np.stack(fam_probs, axis=0)
    pmean = arr.mean(0)
    ent = -(pmean * np.log(np.clip(pmean, 1e-7, 1.0))).sum(1, keepdims=True)
    parts = logs + list(fam_probs) + [arr.std(0), arr.max(0) - arr.min(0), ent]
    if ver >= 2:
        sp = np.sort(pmean, axis=1)
        margin = (sp[:, -1] - sp[:, -2])[:, None]
        agree = (arr.argmax(2) == pmean.argmax(1)[None, :]).mean(0)[:, None]
        parts.extend([margin, agree])
    if mode == "morph":
        parts.append(morph)
    return np.hstack(parts).astype(np.float64)


def run_ensemble(ens, X, tta=True, t0=0.0, tta_mode="auto"):
    """支持两层多家族融合（prob / geom / stack / hgb / meta_blend）、全量 Refit 与自蒸馏专家混合。"""
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    fams = ens["families"]
    db = ens.get("distill_boost")
    db_fams = db["families"] if db else []
    total = (sum(len(fm["ckpts"]) + (1 if "full_ckpt" in fm else 0) for fm in fams)
             + sum(len(fm["ckpts"]) for fm in db_fams))
    done = 0
    fam_probs = []
    weights = []
    for fm in fams:
        fp = 0.0
        for ck_rel in fm["ckpts"]:
            done += 1
            ck = ck_rel if os.path.isabs(ck_rel) else os.path.join(OUT_DIR, ck_rel)
            model, _ = load_checkpoint(ck)
            lg = predict_logits(model, X, tta=tta, tta_mode=tta_mode)
            fp = fp + np.exp(lg)
            elapsed = time.time() - t0
            eta = elapsed / done * (total - done)
            print(f"  [{done:2d}/{total}] ✓ {ck_rel}  ({elapsed:.0f}s, 预计剩余 {eta:.0f}s)", flush=True)
            del model
            torch.cuda.empty_cache()
        fp = fp / len(fm["ckpts"])
        if "full_ckpt" in fm:
            done += 1
            ck_rel = fm["full_ckpt"]
            ck = ck_rel if os.path.isabs(ck_rel) else os.path.join(OUT_DIR, ck_rel)
            model, _ = load_checkpoint(ck)
            lg = predict_logits(model, X, tta=tta, tta_mode=tta_mode)
            fw = fm.get("full_weight", 0.2)
            fp = (1.0 - fw) * fp + fw * np.exp(lg)
            print(f"  [{done:2d}/{total}] ✓ {ck_rel} [full-refit] ({time.time() - t0:.0f}s)", flush=True)
            del model
            torch.cuda.empty_cache()
        fam_probs.append(fp)
        weights.append(fm.get("weight", 1.0))

    weights = np.array(weights, dtype=np.float64)
    weights /= weights.sum()
    ft = ens.get("fusion_type", "prob")
    p_prob = sum(wi * o for wi, o in zip(weights, fam_probs))
    if ft == "prob":
        return np.log(np.clip(p_prob, 1e-8, 1.0))
    if ft == "geom":
        return sum(wi * np.log(np.clip(o, 1e-8, 1.0)) for wi, o in zip(weights, fam_probs))

    morph = extract_morph_features(X)
    fver = ens.get("meta_feat_ver", 1)
    st = ens["stacker"]
    Z_lr = build_meta_Z(fam_probs, st.get("meta_mode", "rich"), morph, ver=fver)
    if st.get("scaler_mean") is not None:
        Z_lr = (Z_lr - np.array(st["scaler_mean"])) / np.array(st["scaler_scale"])
    W = np.array(st["coef"], dtype=np.float64)
    b = np.array(st["intercept"], dtype=np.float64)
    p_lr = softmax(Z_lr @ W.T + b)
    if ft == "stack":
        return np.log(np.clip(p_lr, 1e-8, 1.0))

    import joblib
    hgb = joblib.load(os.path.join(OUT_DIR, ens["hgb_path"]))
    Z_hgb = build_meta_Z(fam_probs, "morph", morph, ver=fver)
    if isinstance(hgb, list):
        p_hgb = sum(m.predict_proba(Z_hgb) for m in hgb) / len(hgb)
    else:
        p_hgb = hgb.predict_proba(Z_hgb)
    if ft == "hgb":
        return np.log(np.clip(p_hgb, 1e-8, 1.0))

    # meta_blend: prob + lr + hgb
    mw = np.array(ens.get("meta_weights", [0.33, 0.34, 0.33]), dtype=np.float64)
    mw /= mw.sum()
    p_final = mw[0] * p_prob + mw[1] * p_lr + mw[2] * p_hgb

    # 可选：第二轮超级教师自蒸馏专家保守混合（避免 OOF 传递过拟合，测试集零泄漏提分）
    if db and db.get("weight", 0) > 0 and db_fams:
        p_dist = 0.0
        for fm in db_fams:
            fp = 0.0
            for ck_rel in fm["ckpts"]:
                done += 1
                ck = ck_rel if os.path.isabs(ck_rel) else os.path.join(OUT_DIR, ck_rel)
                model, _ = load_checkpoint(ck)
                lg = predict_logits(model, X, tta=tta, tta_mode=tta_mode)
                fp = fp + np.exp(lg)
                elapsed = time.time() - t0
                eta = elapsed / done * max(0, total - done)
                print(f"  [{done:2d}/{total}] ✓ {ck_rel} [distill] ({elapsed:.0f}s, 预计剩余 {eta:.0f}s)", flush=True)
                del model
                torch.cuda.empty_cache()
            p_dist = p_dist + fp / len(fm["ckpts"])
        p_dist = p_dist / len(db_fams)
        dw = float(db["weight"])
        p_final = (1.0 - dw) * p_final + dw * p_dist

    return np.log(np.clip(p_final, 1e-8, 1.0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test_dir", required=True, help="测试集文件夹或 .zip 路径")
    p.add_argument("--student_id", default="25124332")
    p.add_argument("--ensemble", default=os.path.join(OUT_DIR, "final", "ensemble.json"))
    p.add_argument("--label_format", default="name", choices=["name", "int", "int0"])
    p.add_argument("--no_ext", action="store_true")
    p.add_argument("--no_tta", action="store_true")
    p.add_argument("--tta_mode", default="auto", choices=["auto", "full", "d4", "ms8", "ms4", "ms2"],
                   help="TTA 策略：auto(推荐: 轻骨干4视角多尺度+巨兽2视角多尺度，快3倍且精度更高)、full(8+4多尺度)、d4(经典8视角单尺度)")
    p.add_argument("--bias_mode", default="default", choices=["default", "mix", "f1", "acc", "none"])
    p.add_argument("--from_probs", action="store_true", help="复用已缓存的概率，秒出新格式 CSV")
    p.add_argument("--out_dir", default=os.path.join(OUT_DIR, "submission"))
    a = p.parse_args()
    t0 = time.time()

    with open(a.ensemble, encoding="utf-8") as f:
        ens = json.load(f)

    os.makedirs(a.out_dir, exist_ok=True)
    cache_path = os.path.join(a.out_dir, f"{a.student_id}_probs.npz")

    if a.from_probs and os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=False)
        logp, base, parents = d["logp"], d["base"].tolist(), d["parents"].tolist()
        print(f"已从缓存读取 {len(base)} 张图的预测概率（跳过 GPU 推理）")
    else:
        print(f"读取测试图片: {a.test_dir} ...")
        X, base, parents = load_test_images(a.test_dir)
        db_n = sum(len(fm["ckpts"]) for fm in ens.get("distill_boost", {}).get("families", []))
        n_models = sum(len(fm["ckpts"]) + (1 if "full_ckpt" in fm else 0) for fm in ens["families"]) + db_n
        print(f"找到 {len(X)} 张图片，开始两层集成推理（共 {n_models} 个模型，策略={ens.get('fusion_name', ens.get('fusion_type'))}，TTA={'关' if a.no_tta else a.tta_mode}）...")
        logp = run_ensemble(ens, X, tta=not a.no_tta, t0=t0, tta_mode=a.tta_mode)
        np.savez(cache_path, logp=logp, base=np.array(base), parents=np.array(parents))

    if a.bias_mode == "default":
        bias = np.array(ens.get("bias", [0, 0, 0, 0]))
    else:
        bias = np.array(ens.get("biases", {}).get(a.bias_mode, [0, 0, 0, 0]))
    pred = (logp + bias).argmax(1)

    names = [os.path.splitext(b)[0] if a.no_ext else b for b in base]
    out = os.path.join(a.out_dir, f"{a.student_id}.csv")
    df = pd.DataFrame({"image_name": names, "predicted_label": [fmt_label(i, a.label_format) for i in pred]})
    try:
        df.to_csv(out, index=False, encoding="utf-8")
    except PermissionError:
        alt = os.path.join(a.out_dir, f"{a.student_id}_{int(time.time())}.csv")
        df.to_csv(alt, index=False, encoding="utf-8")
        print(f"[提示] {out} 可能正被 Excel 占用，已自动改存至: {alt}")
        out = alt

    print(f"\n========== 完成 ==========")
    print(f"输出文件: {out}")
    print(f"总行数: {len(df)}（无空值: {not df.isna().any().any()}），用时 {time.time() - t0:.1f}s")
    print(f"偏置模式: {a.bias_mode} ({np.round(bias, 3).tolist()}) | 标签格式: {a.label_format}")
    dist = {CLASSES[i]: f"{int((pred == i).sum())} ({(pred == i).mean():.1%})" for i in range(4)}
    print("预测分布:", dist)
    print("\n前 5 行预览:")
    print(df.head().to_string(index=False))

    if parents and all(pp in CLASSES for pp in parents):
        from sklearn.metrics import accuracy_score, f1_score
        yt = np.array([CLASSES.index(pp) for pp in parents])
        print(f"\n[检测到真实标签] Accuracy: {accuracy_score(yt, pred):.4f} | Macro F1: {f1_score(yt, pred, average='macro'):.4f} | per-class F1: {np.round(f1_score(yt, pred, average=None), 4)}")


if __name__ == "__main__":
    main()
