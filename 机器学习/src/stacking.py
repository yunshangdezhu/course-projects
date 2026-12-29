"""两层模型融合与校准脚本（在全量 36,801 张 5 折 OOF 上严格通过嵌套交叉验证选优）。

对比六种融合方案（全部严格在 5 折嵌套 CV 内拟合参数，杜绝信息泄漏）：
  1. prob           : 交叉熵优化权重的概率加权平均
  2. geom           : 交叉熵优化权重的几何平均
  3. stack_lr(log)  : 家族对数概率 + L2 多分类逻辑回归
  4. stack_lr(rich) : 家族对数概率 + 原始概率 + 跨模型分歧度(std/range) + L2 逻辑回归
  5. stack_lr(morph): rich 特征 + 24 维细胞核形态与 H&E 光密度物理特征 + L2 逻辑回归
  6. stack_hgb      : rich+morph 特征 + 强正则 HistGradientBoostingClassifier (GBDT)
  7. meta_blend     : 嵌套 CV 优化融合 (最优 LR + HGB + prob)

随后在最优融合结果上通过 5 折嵌套 CV 检验并保存 mix / f1 / acc / none 四组偏置。
用法：python stacking.py --runs run1 run2 ... [--objective mix] [--full_refits run1=full_ckpt1 ...]
"""
import os
import argparse
import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss

from common import load_dataset, get_folds, OUT_DIR, save_json, extract_morph_features
from ensemble import softmax, load_oof, tune_bias


def safe_ll(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    p = p / p.sum(1, keepdims=True)
    return log_loss(y, p, labels=[0, 1, 2, 3])


def fit_weights_logloss(oofs_list, y):
    n = len(oofs_list)
    if n == 1:
        return np.array([1.0])

    def loss_fn(raw_w):
        w = np.exp(raw_w - raw_w.max())
        w = w / w.sum()
        p = sum(wi * o for wi, o in zip(w, oofs_list))
        return safe_ll(y, p)

    res = minimize(loss_fn, np.zeros(n), method="L-BFGS-B")
    w = np.exp(res.x - res.x.max())
    return w / w.sum()


def make_meta_features(oofs_list, mode="rich", morph=None):
    logs = [np.log(np.clip(o, 1e-6, 1.0)) for o in oofs_list]
    if mode == "log":
        return np.hstack(logs)
    arr = np.stack(oofs_list, axis=0)  # (M, N, 4)
    # 跨模型平均预测熵、Top1-Top2 置信间隔与家族一致率
    pmean = arr.mean(0)
    ent = -(pmean * np.log(np.clip(pmean, 1e-7, 1.0))).sum(1, keepdims=True)
    sp = np.sort(pmean, axis=1)
    margin = (sp[:, -1] - sp[:, -2])[:, None]
    agree = (arr.argmax(2) == pmean.argmax(1)[None, :]).mean(0)[:, None]
    parts = logs + list(oofs_list) + [arr.std(0), arr.max(0) - arr.min(0), ent, margin, agree]
    if mode == "morph":
        assert morph is not None
        parts.append(morph)
    return np.hstack(parts).astype(np.float64)


HGB_SPECS = [
    (3, 80, 5.0, 0.80, 42),
    (4, 120, 10.0, 0.70, 43),
    (2, 50, 3.0, 0.65, 44),
    (3, 100, 8.0, 0.75, 45),
    (4, 150, 12.0, 0.60, 46),
]


def fit_bagged_hgb(Z_tr, y_tr):
    models = []
    for md, ml, l2, mf, sd in HGB_SPECS:
        m = HistGradientBoostingClassifier(
            max_iter=250, max_depth=md, learning_rate=0.04, min_samples_leaf=ml,
            l2_regularization=l2, max_features=mf, early_stopping=True,
            validation_fraction=0.1, random_state=sd
        ).fit(Z_tr, y_tr)
        models.append(m)
    return models


def predict_bagged_hgb(models, Z):
    return sum(m.predict_proba(Z) for m in models) / len(models)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--objective", default="mix", choices=["mix", "f1", "acc"])
    ap.add_argument("--full_refits", nargs="*", default=[], help="可选 100%% 全量重训模型，格式 run_name=runs/xxx/full/best.pt")
    ap.add_argument("--full_weight", type=float, default=0.20, help="家族内全量模型相对 5 折均值的混合权重")
    ap.add_argument("--tag", default="", help="输出后缀（默认空 -> ensemble.json；传 fast -> ensemble_fast.json）")
    a = ap.parse_args()

    X, y, _ = load_dataset()
    folds = get_folds(y)
    morph = extract_morph_features(X)
    oofs = [load_oof(r, y, folds) for r in a.runs]
    n = len(y)

    print("=== 单家族 5 折 OOF 成绩（n=36,801）===")
    for r, o in zip(a.runs, oofs):
        p = o.argmax(1)
        auc = roc_auc_score(y, o, multi_class="ovr", average="macro")
        ll = safe_ll(y, o)
        print(f"  {r:30s} | acc={accuracy_score(y, p):.4f}  macroF1={f1_score(y, p, average='macro'):.4f}  auc={auc:.4f}  ll={ll:.4f}  per={np.round(f1_score(y, p, average=None), 4)}")

    # ---- 严格 5 折嵌套 CV 评估所有融合方案 ----
    cand_probs = {}

    # 1. prob & geom
    for mode in ("prob", "geom"):
        oof_p = np.zeros((n, 4))
        for tr, va in folds:
            w = fit_weights_logloss([o[tr] for o in oofs], y[tr])
            if mode == "prob":
                oof_p[va] = sum(wi * o[va] for wi, o in zip(w, oofs))
            else:
                lp = sum(wi * np.log(np.clip(o[va], 1e-8, 1.0)) for wi, o in zip(w, oofs))
                oof_p[va] = softmax(lp)
        cand_probs[mode] = oof_p

    # 2. L2 Logistic Regression across meta_modes (log / rich / morph)
    best_lr_cfg, best_lr_ll, best_lr_p = None, 1e9, None
    for mm in ("log", "rich", "morph"):
        Z = make_meta_features(oofs, mm, morph)
        mm_best_c, mm_best_ll, mm_best_p = None, 1e9, None
        for C in (0.005, 0.01, 0.03, 0.1, 0.3):
            oof_p = np.zeros((n, 4))
            for tr, va in folds:
                if mm == "morph":
                    sc = StandardScaler().fit(Z[tr])
                    ztr, zva = sc.transform(Z[tr]), sc.transform(Z[va])
                else:
                    ztr, zva = Z[tr], Z[va]
                clf = LogisticRegression(C=C, max_iter=1000).fit(ztr, y[tr])
                oof_p[va] = clf.predict_proba(zva)
            ll = safe_ll(y, oof_p)
            if ll < mm_best_ll:
                mm_best_ll, mm_best_c, mm_best_p = ll, C, oof_p
        cand_probs[f"lr({mm},C={mm_best_c})"] = mm_best_p
        if mm_best_ll < best_lr_ll:
            best_lr_ll, best_lr_cfg, best_lr_p = mm_best_ll, (mm, mm_best_c), mm_best_p

    # 3. Bagged Multi-Depth HistGradientBoostingClassifier (5x GBDT) on morph+rich features
    Z_hgb = make_meta_features(oofs, "morph", morph)
    oof_hgb = np.zeros((n, 4))
    for tr, va in folds:
        hgb_ms = fit_bagged_hgb(Z_hgb[tr], y[tr])
        oof_hgb[va] = predict_bagged_hgb(hgb_ms, Z_hgb[va])
    cand_probs["bagged_hgb(5x,morph)"] = oof_hgb

    # 4. Meta-Blend (strict nested CV optimal convex combination of prob + best_lr + hgb)
    oof_mb = np.zeros((n, 4))
    mb_ws = []
    meta_sources = [cand_probs["prob"], best_lr_p, oof_hgb]
    for tr, va in folds:
        mw = fit_weights_logloss([o[tr] for o in meta_sources], y[tr])
        mb_ws.append(mw)
        oof_mb[va] = sum(wi * o[va] for wi, o in zip(mw, meta_sources))
    cand_probs["meta_blend(prob+lr+hgb)"] = oof_mb
    mean_mw = np.mean(mb_ws, axis=0)

    print("\n=== 严格 5 折嵌套 CV 融合方法对比 ===")
    best_name, best_key, best_p = None, -1, None
    for name, pr in cand_probs.items():
        pred = pr.argmax(1)
        acc = accuracy_score(y, pred)
        f1 = f1_score(y, pred, average="macro")
        auc = roc_auc_score(y, pr, multi_class="ovr", average="macro")
        ll = safe_ll(y, pr)
        print(f"  {name:26s} | acc={acc:.4f}  macroF1={f1:.4f}  auc={auc:.4f}  ll={ll:.4f}  per={np.round(f1_score(y, pred, average=None), 4)}")
        key = 0.4 * f1 + 0.3 * acc + 0.3 * auc - 0.1 * ll
        if key > best_key:
            best_key, best_name, best_p = key, name, pr

    best_lp = np.log(np.clip(best_p, 1e-8, 1.0))
    print(f"\n>>> 最优融合策略: {best_name}  (meta_blend 权重 prob/lr/hgb = {np.round(mean_mw, 3)})")

    # ---- 全量 OOF 拟合最终推理参数 ----
    w = fit_weights_logloss(oofs, y)
    print("概率加权最优权重:", {r: round(float(wi), 4) for r, wi in zip(a.runs, w)})

    lr_mm, lr_c = best_lr_cfg
    Z_lr_full = make_meta_features(oofs, lr_mm, morph)
    scaler_mean, scaler_scale = None, None
    if lr_mm == "morph":
        sc_full = StandardScaler().fit(Z_lr_full)
        Z_lr_fit = sc_full.transform(Z_lr_full)
        scaler_mean, scaler_scale = sc_full.mean_.tolist(), sc_full.scale_.tolist()
    else:
        Z_lr_fit = Z_lr_full
    clf_full = LogisticRegression(C=lr_c, max_iter=1000).fit(Z_lr_fit, y)

    os.makedirs(os.path.join(OUT_DIR, "final"), exist_ok=True)
    suf = f"_{a.tag}" if a.tag else ""
    hgb_full = fit_bagged_hgb(Z_hgb, y)
    hgb_rel = f"final/hgb_meta{suf}.joblib"
    joblib.dump(hgb_full, os.path.join(OUT_DIR, hgb_rel))

    # ---- 偏置校准（严格嵌套 CV 检验）----
    biases = {"none": [0.0, 0.0, 0.0, 0.0]}
    nested_gains = {}
    print("\n=== 偏置校准（嵌套 CV 检验）===")
    for obj in ("f1", "acc", "mix"):
        b, _ = tune_bias(y, best_lp, obj)
        pred = (best_lp + b).argmax(1)
        gf, ga = [], []
        for tr, va in folds:
            bk, _ = tune_bias(y[tr], best_lp[tr], obj, rounds=2)
            p0, p1 = best_lp[va].argmax(1), (best_lp[va] + bk).argmax(1)
            gf.append(f1_score(y[va], p1, average="macro") - f1_score(y[va], p0, average="macro"))
            ga.append(accuracy_score(y[va], p1) - accuracy_score(y[va], p0))
        biases[obj] = [round(float(v), 4) for v in b]
        nested_gains[obj] = (float(np.mean(gf)), float(np.mean(ga)))
        print(f"  mode={obj:3s} bias={np.round(b, 2)} | OOF acc={accuracy_score(y, pred):.4f} macroF1={f1_score(y, pred, average='macro'):.4f} "
              f"per={np.round(f1_score(y, pred, average=None), 4)} | nested gain: F1 {np.mean(gf):+.4f}, Acc {np.mean(ga):+.4f}")

    gf, ga = nested_gains[a.objective]
    gain_check = {"f1": gf, "acc": ga, "mix": 0.5 * gf + 0.5 * ga}[a.objective]
    chosen_bias = np.array(biases[a.objective]) if gain_check > 0 else np.zeros(4)
    final_pred = (best_lp + chosen_bias).argmax(1)

    if best_name == "prob":
        fusion_type = "prob"
    elif best_name == "geom":
        fusion_type = "geom"
    elif best_name.startswith("lr("):
        fusion_type = "stack"
    elif best_name.startswith("hgb") or best_name.startswith("bagged_hgb"):
        fusion_type = "hgb"
    else:
        fusion_type = "meta_blend"

    # 解析可选的全量 refit 映射
    full_map = {}
    for item in a.full_refits:
        if "=" in item:
            k, v = item.split("=", 1)
            full_map[k] = v

    families = []
    for r, wi in zip(a.runs, w):
        fm = {
            "name": r,
            "weight": float(wi),
            "ckpts": [f"runs/{r}/fold{k}/best.pt" for k in range(len(folds))],
        }
        if r in full_map:
            fm["full_ckpt"] = full_map[r]
            fm["full_weight"] = float(a.full_weight)
        families.append(fm)

    if not a.tag:
        np.save(os.path.join(OUT_DIR, "final", "oof_logits.npy"), best_lp + chosen_bias)
        np.save(os.path.join(OUT_DIR, "final", "oof_probs.npy"), softmax(best_lp))
        np.save(os.path.join(OUT_DIR, "final", "oof_fold0_logits.npy"), (best_lp + chosen_bias)[folds[0][1]])
    out_json = os.path.join(OUT_DIR, "final", f"ensemble{suf}.json")
    save_json({
        "fusion_type": fusion_type,
        "fusion_name": best_name,
        "meta_feat_ver": 2,
        "families": families,
        "meta_weights": [round(float(x), 4) for x in mean_mw],
        "stacker": {
            "meta_mode": lr_mm,
            "C": lr_c,
            "coef": clf_full.coef_.tolist(),
            "intercept": clf_full.intercept_.tolist(),
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
        },
        "hgb_path": hgb_rel,
        "bias": chosen_bias.tolist(),
        "biases": biases,
        "objective": a.objective,
        "oof_acc": float(accuracy_score(y, final_pred)),
        "oof_macro_f1": float(f1_score(y, final_pred, average="macro")),
        "oof_macro_auc": float(roc_auc_score(y, best_p, multi_class="ovr", average="macro")),
        "oof_logloss": float(safe_ll(y, best_p)),
        "oof_f1_per_class": [round(float(x), 4) for x in f1_score(y, final_pred, average=None)],
    }, out_json)
    total_models = sum(len(fm["ckpts"]) + (1 if "full_ckpt" in fm else 0) for fm in families)
    print(f"\n已写入 {out_json}（{len(families)} 家族，共 {total_models} 个模型，最优策略={best_name}）")


if __name__ == "__main__":
    main()
