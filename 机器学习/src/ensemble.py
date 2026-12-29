"""把多个 5 折 run 组合成最终集成模型，并在 OOF（交叉验证外预测）上优化模型权重和类别偏置。

用法：python ensemble.py --runs runA runB ... [--objective mix|f1|acc] [--search_weights]
输出：outputs/final/ensemble.json（predict.py 读取）
"""
import os
import argparse
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, log_loss

from common import load_dataset, get_folds, OUT_DIR, CLASSES, save_json


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def load_oof(run, y, folds):
    oof = np.zeros((len(y), 4), dtype=np.float64)
    for k, (_, va) in enumerate(folds):
        f = os.path.join(OUT_DIR, "runs", run, f"fold{k}", "val_logits_tta.npy")
        oof[va] = softmax(np.load(f))
    return oof


def score_metric(y, pred, obj):
    f1, acc = f1_score(y, pred, average="macro"), accuracy_score(y, pred)
    return {"f1": f1, "acc": acc, "mix": 0.5 * f1 + 0.5 * acc}[obj]


def tune_bias(y, logp, obj, rounds=3):
    b = np.zeros(4)
    if obj == "none":
        return b, score_metric(y, logp.argmax(1), "f1")
    grid = np.arange(-1.2, 1.21, 0.04)
    best = score_metric(y, logp.argmax(1), obj)
    for _ in range(rounds):
        for c in (1, 2, 3):
            for v in grid:
                bb = b.copy()
                bb[c] = v
                s = score_metric(y, (logp + bb).argmax(1), obj)
                if s > best + 1e-6:
                    best, b = s, bb
    return b, best


def fit_weights_logloss(oofs_list, y):
    """用交叉熵（log_loss）在 OOF 上拟合非负集成权重，平滑且不易过拟合。"""
    n = len(oofs_list)
    if n == 1:
        return np.array([1.0])

    def loss_fn(raw_w):
        w = np.exp(raw_w - raw_w.max())
        w = w / w.sum()
        p = sum(wi * o for wi, o in zip(w, oofs_list))
        return log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1, 2, 3])

    res = minimize(loss_fn, np.zeros(n), method="Nelder-Mead", options={"maxiter": 500})
    w = np.exp(res.x - res.x.max())
    w = w / w.sum()
    return w


def blend(oofs_list, w, mode="prob"):
    if mode == "prob":
        p = sum(wi * o for wi, o in zip(w, oofs_list)) / w.sum()
        return np.log(np.clip(p, 1e-8, 1.0))
    # 几何平均（log-prob 平均）
    lp = sum(wi * np.log(np.clip(o, 1e-8, 1.0)) for wi, o in zip(w, oofs_list)) / w.sum()
    return lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--objective", default="mix", choices=["f1", "acc", "mix"])
    ap.add_argument("--search_weights", action="store_true")
    ap.add_argument("--blend_mode", default="auto", choices=["auto", "prob", "geom"])
    a = ap.parse_args()
    X, y, _ = load_dataset()
    folds = get_folds(y)
    oofs = [load_oof(r, y, folds) for r in a.runs]
    print("=== 单模型 5 折 OOF 成绩 ===")
    for r, o in zip(a.runs, oofs):
        p = o.argmax(1)
        auc = roc_auc_score(y, o, multi_class="ovr", average="macro")
        print(f"  {r:36s} acc={accuracy_score(y, p):.4f}  macroF1={f1_score(y, p, average='macro'):.4f}  auc={auc:.4f}  per={np.round(f1_score(y, p, average=None), 4)}")

    w = fit_weights_logloss(oofs, y) if (a.search_weights and len(a.runs) > 1) else np.ones(len(a.runs)) / len(a.runs)
    print("\n集成权重:", {r: round(float(wi), 4) for r, wi in zip(a.runs, w)})

    modes = ["prob", "geom"] if a.blend_mode == "auto" else [a.blend_mode]
    best_mode, best_logp, best_auc = None, None, -1
    for md in modes:
        lp = blend(oofs, w, md)
        pr = softmax(lp)
        auc = roc_auc_score(y, pr, multi_class="ovr", average="macro")
        p0 = lp.argmax(1)
        print(f"  blend={md:4s} (no bias)  acc={accuracy_score(y, p0):.4f}  macroF1={f1_score(y, p0, average='macro'):.4f}  auc={auc:.4f}  per={np.round(f1_score(y, p0, average=None), 4)}")
        if auc > best_auc:
            best_auc, best_mode, best_logp = auc, md, lp
    print(f"选用融合方式: {best_mode}")

    biases = {"none": [0.0, 0.0, 0.0, 0.0]}
    print("\n=== 偏置调优 + 5 折嵌套交叉验证检查 ===")
    for obj in ("f1", "acc", "mix"):
        b, _ = tune_bias(y, best_logp, obj)
        pred = (best_logp + b).argmax(1)
        gains_f1, gains_acc = [], []
        for k, (tr, va) in enumerate(folds):
            bk, _ = tune_bias(y[tr], best_logp[tr], obj, rounds=2)
            p_raw = best_logp[va].argmax(1)
            p_adj = (best_logp[va] + bk).argmax(1)
            gains_f1.append(f1_score(y[va], p_adj, average="macro") - f1_score(y[va], p_raw, average="macro"))
            gains_acc.append(accuracy_score(y[va], p_adj) - accuracy_score(y[va], p_raw))
        biases[obj] = [round(float(v), 4) for v in b]
        print(f"  mode={obj:3s} bias={np.round(b, 2)} | OOF acc={accuracy_score(y, pred):.4f} macroF1={f1_score(y, pred, average='macro'):.4f} "
              f"per={np.round(f1_score(y, pred, average=None), 4)} | nested-CV gain: F1 {np.mean(gains_f1):+.4f}, Acc {np.mean(gains_acc):+.4f}")

    chosen_bias = np.array(biases[a.objective])
    final_pred = (best_logp + chosen_bias).argmax(1)

    os.makedirs(os.path.join(OUT_DIR, "final"), exist_ok=True)
    np.save(os.path.join(OUT_DIR, "final", "oof_logits.npy"), best_logp + chosen_bias)
    np.save(os.path.join(OUT_DIR, "final", "oof_fold0_logits.npy"), (best_logp + chosen_bias)[folds[0][1]])
    members = [{"ckpt": f"runs/{r}/fold{k}/best.pt", "weight": float(wi) / len(folds)}
               for r, wi in zip(a.runs, w) if wi > 1e-3 for k in range(len(folds))]
    save_json({
        "members": members,
        "blend_mode": best_mode,
        "bias": chosen_bias.tolist(),
        "biases": biases,
        "objective": a.objective,
        "oof_acc": float(accuracy_score(y, final_pred)),
        "oof_macro_f1": float(f1_score(y, final_pred, average="macro")),
        "oof_macro_auc": float(best_auc),
        "oof_f1_per_class": [round(float(x), 4) for x in f1_score(y, final_pred, average=None)],
    }, os.path.join(OUT_DIR, "final", "ensemble.json"))
    print(f"\n已写入 outputs/final/ensemble.json，成员数: {len(members)}")


if __name__ == "__main__":
    main()
