"""生成报告所需的所有图表和表格，输出到 outputs/report/。

用法：
  python evaluate.py --main_run <主模型 run 名> --fold 0 --compare A_simplecnn_noaug_ce B_r18_noaug_ce ...
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, roc_auc_score,
                             confusion_matrix, f1_score)
from sklearn.manifold import TSNE
import torch

from common import (load_dataset, get_folds, OUT_DIR, CLASSES, load_checkpoint, predict_logits,
                    to_input, augment)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
REP = os.path.join(OUT_DIR, "report")


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def metric_table(y, logits):
    """每类 Acc(一对多)/Precision/Recall/F1/AUC + Macro Average"""
    prob = softmax(logits)
    pred = prob.argmax(1)
    P, R, F, _ = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    rows = []
    for c in range(4):
        acc_c = accuracy_score(y == c, pred == c)
        auc_c = roc_auc_score(y == c, prob[:, c])
        rows.append([f"Class {c + 1}", acc_c, P[c], R[c], F[c], auc_c])
    rows.append(["Macro Average", np.mean([r[1] for r in rows]), P.mean(), R.mean(), F.mean(),
                 np.mean([r[5] for r in rows])])
    rows.append(["Overall Accuracy", accuracy_score(y, pred), None, None, None, None])
    return pd.DataFrame(rows, columns=["类别", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"])


def summary_row(name, y, logits):
    prob = softmax(logits)
    pred = prob.argmax(1)
    P, R, F, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    auc = roc_auc_score(y, prob, multi_class="ovr", average="macro")
    return [name, accuracy_score(y, pred), P, R, F, auc]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main_run", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--compare", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(REP, exist_ok=True)
    X, y, names = load_dataset()
    tr, va = get_folds(y)[a.fold]

    # 1.1 类别分布
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.38
    ct, cv = np.bincount(y[tr], minlength=4), np.bincount(y[va], minlength=4)
    b1 = ax.bar(np.arange(4) - w / 2, ct, w, label=f"Train ({len(tr)})")
    b2 = ax.bar(np.arange(4) + w / 2, cv, w, label=f"Validation ({len(va)})")
    ax.bar_label(b1, fontsize=8)
    ax.bar_label(b2, fontsize=8)
    ax.set_xticks(range(4), CLASSES)
    ax.set_ylabel("数量")
    ax.set_title("Train / Validation 各类别数量")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "1_class_distribution.png"), dpi=200)
    plt.close(fig)
    pd.DataFrame({"class": CLASSES, "train": ct, "val": cv, "total": ct + cv,
                  "ratio": (ct + cv) / len(y)}).to_csv(os.path.join(REP, "1_class_distribution.csv"), index=False)

    # 1.2 增强示例（同时展示经典增强 aug=2 与 Beer-Lambert H&E 光密度染色增强 aug=4）
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], 2, replace=False) for c in range(4)])
    xs = to_input(torch.from_numpy(X[idx]).cuda())
    torch.manual_seed(0)
    aug = [augment(xs, 2), augment(xs, 2), augment(xs, 4), augment(xs, 4)]
    fig, axes = plt.subplots(len(idx), 5, figsize=(7.8, 1.6 * len(idx)))
    for i in range(len(idx)):
        axes[i, 0].imshow(X[idx[i]])
        axes[i, 0].set_ylabel(CLASSES[y[idx[i]]], fontsize=8)
        for j in range(4):
            axes[i, j + 1].imshow(aug[j][i].permute(1, 2, 0).cpu().numpy())
        for ax_ in axes[i]:
            ax_.set_xticks([])
            ax_.set_yticks([])
    axes[0, 0].set_title("原图", fontsize=9)
    axes[0, 1].set_title("D4+仿射+RGB 1", fontsize=8.5)
    axes[0, 2].set_title("D4+仿射+RGB 2", fontsize=8.5)
    axes[0, 3].set_title("H&E光密度增强 1", fontsize=8.5)
    axes[0, 4].set_title("H&E光密度增强 2", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "1_augmentation_examples.png"), dpi=200)
    plt.close(fig)

    # 3.1 训练曲线
    run_dir = os.path.join(OUT_DIR, "runs", a.main_run, f"fold{a.fold}")
    h = pd.read_json(os.path.join(run_dir, "history.json"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ep = np.arange(1, len(h) + 1)
    axes[0].plot(ep, h.train_loss, label="Train")
    axes[0].plot(ep, h.val_loss, label="Val")
    axes[0].set_title("Loss")
    axes[1].plot(ep, h.train_acc, label="Train")
    axes[1].plot(ep, h.val_acc, label="Val")
    axes[1].set_title("Accuracy")
    axes[2].plot(ep, h.val_f1, label="Val Macro F1", color="C2")
    axes[2].set_title("Val Macro F1")
    for ax_ in axes:
        ax_.set_xlabel("Epoch")
        ax_.legend()
        ax_.grid(alpha=0.3)
    fig.suptitle("注：Train 指标在数据增强+label smoothing 下计算，Val 为 EMA 模型", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "3_1_training_curves.png"), dpi=200)
    plt.close(fig)

    # 推理（主模型：提取 Train 指标与 Val t-SNE 特征；若存在最终融合 OOF，则混淆矩阵/Val指标/错例使用最终融合）
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    model, cfg = load_checkpoint(os.path.join(run_dir, "best.pt"))
    lv_main, fv = predict_logits(model, X[va], tta=True, return_features=True)
    lt = predict_logits(model, X[tr], tta=False)
    ens_f = os.path.join(OUT_DIR, "final", "oof_fold%d_logits.npy" % a.fold)
    lv = np.load(ens_f) if os.path.exists(ens_f) else lv_main
    eval_tag = a.main_run
    ens_json = os.path.join(OUT_DIR, "final", "ensemble.json")
    if os.path.exists(ens_f) and os.path.exists(ens_json):
        import json
        ej = json.load(open(ens_json, encoding="utf-8"))
        eval_tag = f"Final {len(ej['families'])}-Family Meta-Ensemble"
    elif os.path.exists(ens_f):
        eval_tag = "Final Multi-Family Ensemble"
    pv = softmax(lv)
    predv = pv.argmax(1)

    # 3.2 混淆矩阵
    cm = confusion_matrix(y[va], predv)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.1%})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8.5)
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(f"Validation 混淆矩阵 ({eval_tag})")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "3_2_confusion_matrix.png"), dpi=220)
    plt.close(fig)

    # 3.2 t-SNE
    emb = TSNE(2, init="pca", perplexity=30, random_state=0).fit_transform(fv)
    fig, ax = plt.subplots(figsize=(6.2, 5.5))
    for c in range(4):
        m = y[va] == c
        ax.scatter(emb[m, 0], emb[m, 1], s=3, alpha=0.65, label=CLASSES[c])
    ax.legend(markerscale=4)
    ax.set_title(f"Validation 最后一层特征 t-SNE ({a.main_run})")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "3_2_tsne.png"), dpi=220)
    plt.close(fig)

    # 3.3 指标表（同时保存全量 5 折 OOF 每类指标）
    metric_table(y[va], lv).to_csv(os.path.join(REP, "3_3_val_metrics_per_class.csv"), index=False, float_format="%.4f")
    metric_table(y[tr], lt).to_csv(os.path.join(REP, "3_3_train_metrics_per_class.csv"), index=False, float_format="%.4f")
    oof_all_f = os.path.join(OUT_DIR, "final", "oof_logits.npy")
    if os.path.exists(oof_all_f):
        metric_table(y, np.load(oof_all_f)).to_csv(os.path.join(REP, "3_3_oof_all_metrics_per_class.csv"), index=False, float_format="%.4f")

    rows = []
    for r in a.compare + [a.main_run]:
        f = os.path.join(OUT_DIR, "runs", r, f"fold{a.fold}", "val_logits_tta.npy")
        if os.path.exists(f):
            rows.append(summary_row(r, y[va], np.load(f)))
    if os.path.exists(ens_f):
        rows.append(summary_row("Final Ensemble (Fold0)", y[va], np.load(ens_f)))
    if os.path.exists(oof_all_f):
        rows.append(summary_row("Final Ensemble (5-Fold OOF)", y, np.load(oof_all_f)))
    pd.DataFrame(rows, columns=["Method", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Macro ROC-AUC"]) \
        .to_csv(os.path.join(REP, "3_3_method_comparison.csv"), index=False, float_format="%.4f")

    # 3.4 高置信度错例（展示 5 张代表性高置信度错例）
    wrong = np.where(predv != y[va])[0]
    wrong = wrong[np.argsort(-pv[wrong].max(1))][:5]
    fig, axes = plt.subplots(1, len(wrong), figsize=(2.4 * len(wrong), 2.9))
    for ax_, i in zip(np.atleast_1d(axes), wrong):
        ax_.imshow(X[va][i], interpolation="nearest")
        ax_.set_title(f"真: {CLASSES[y[va][i]]}\n预测: {CLASSES[predv[i]]}\n置信度: {pv[i].max():.2%}", fontsize=8.5)
        ax_.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "3_4_error_cases.png"), dpi=220)
    plt.close(fig)

    print(open(os.path.join(REP, "3_3_method_comparison.csv"), encoding="utf-8").read())
    print(open(os.path.join(REP, "3_3_val_metrics_per_class.csv"), encoding="utf-8").read())
    print("报告图表已输出到", REP)


if __name__ == "__main__":
    main()
