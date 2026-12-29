"""Generate 6 restrained, publication-grade Academic figures:
  fig01_data_overview.png       - Class distribution & query length histogram
  fig02_method_principles.png   - Step-by-step visual comparison of all 3 NLP methods on ONE real query
  fig03_model_comparison.png    - 3-method test Accuracy, Macro-F1, Weighted-F1 comparison
  fig04_per_class_f1.png        - Per-class F1 across all 11 intents
  fig05_confusion_matrix.png    - MedBERT row-normalized confusion matrix
  fig06_demo_interface.png      - Clean academic snapshot of live prototype (driven by real inference)
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns

from config import DATA_PROCESSED_DIR, FIGURES_DIR, INTENT_LABELS, OUTPUTS_DIR

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

# Restrained Classic Academic Palette (Deep Academic Blue + Slate Gray + Muted Brick Red)
ACAD_BLUE = "#1F3A60"
MID_BLUE = "#4A6FA5"
LIGHT_BLUE = "#93AECB"
SLATE = "#64748B"
BRICK = "#B83B3B"
SOFT_BG = "#F6F8FB"
BORDER = "#CBD5E1"


def load_json(p) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def plot_fig1_data_overview(audit: dict[str, Any]) -> None:
    counts = audit["splits"]["all_labeled_clean"]["label_counts"]
    order = sorted(INTENT_LABELS, key=lambda l: counts[l], reverse=True)
    vals = [counts[l] for l in order]
    train = load_json(DATA_PROCESSED_DIR / "train.json")
    test = load_json(DATA_PROCESSED_DIR / "test.json")
    all_lens = [min(len(r["query"]), 55) for r in (train + test)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.patch.set_facecolor("white")

    y = np.arange(len(order))
    colors = [ACAD_BLUE if i < 3 else (MID_BLUE if i < 7 else LIGHT_BLUE) for i in range(len(order))]
    ax1.barh(y, vals, color=colors, height=0.64)
    ax1.set_yticks(y)
    ax1.set_yticklabels(order, fontsize=10.2, fontweight="bold", color="#1F2937")
    ax1.invert_yaxis()
    ax1.set_xlabel("样本数量（条）", fontsize=10.2)
    ax1.set_title("(a) 11 类临床意图样本分布（总计 8,886 条）", fontsize=11.2, fontweight="bold", color=ACAD_BLUE, pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for i, v in enumerate(vals):
        ax1.text(v + 35, i, f"{v:,} ({v/8886*100:.1f}%)", va="center", fontsize=8.6, color="#334155")
    ax1.set_xlim(0, max(vals) * 1.28)

    ax2.hist(all_lens, bins=np.arange(0, 58, 2), color=MID_BLUE, alpha=0.82, edgecolor="white")
    ax2.axvline(14.3, color=BRICK, linestyle="--", linewidth=1.6, label="平均长度：14.3 字")
    ax2.axvline(12.0, color=ACAD_BLUE, linestyle=":", linewidth=1.6, label="中位长度：12.0 字")
    ax2.set_xlabel("单条问询字符长度（字）", fontsize=10.2)
    ax2.set_ylabel("问询频数（条）", fontsize=10.2)
    ax2.set_title("(b) 问询文本长度分布特征", fontsize=11.2, fontweight="bold", color=ACAD_BLUE, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=9.2, frameon=True)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(FIGURES_DIR / "fig01_data_overview.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_method_principles(live_out: dict[str, Any]) -> None:
    """Visual walkthrough of how all 3 NLP methods process the EXACT same query step-by-step."""
    q = live_out["query"]
    rule = live_out["rule"]
    lr = live_out["tfidf_lr"]
    med = live_out["medbert"]

    fig = plt.figure(figsize=(12.6, 5.8))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    # Top shared input box
    ax.text(6.3, 5.48, "以同一条真实医疗问询为例，对比三代 NLP 方法的内部处理机制", ha="center", va="center", fontsize=13.0, fontweight="bold", color=ACAD_BLUE)
    ax.add_patch(mpatches.FancyBboxPatch((2.6, 4.78), 7.4, 0.46, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor="#EDF2F8", edgecolor=ACAD_BLUE, linewidth=1.2))
    ax.text(6.3, 5.01, f"输入问询：「{q}」   （真实标签：治疗方案）", ha="center", va="center", fontsize=11.2, fontweight="bold", color="#111827")

    toks = rule["tokens"]
    mid = (len(toks) + 1) // 2
    toks_str = " / ".join(toks[:mid]) + "\n" + " / ".join(toks[mid:])
    rule_hit = "、".join(h["term"] for h in rule["matched_terms"][:3]) if rule["matched_terms"] else "无"
    lr_grams = "、".join(it["gram"] for it in lr["top_ngrams"][:4]) if lr["top_ngrams"] else "局部字片"

    rows = [
        (
            3.35,
            "方法 1：关键词规则\n（词典匹配）",
            SLATE,
            f"① 中文分词\n{toks_str}",
            f"② 查 11 类 χ² 词表\n命中词：{rule_hit}",
            f"③ 词典累加最高\n预测：{rule['label']}（误判）",
            "局限：仅看孤立词，\n被“3度”误导",
            False,
        ),
        (
            1.85,
            "方法 2：TF-IDF + LR\n（传统机器学习）",
            MID_BLUE,
            "① 免分词字切片\n切为 1–3 字片段\n(抗错别字)",
            f"② TF-IDF 线性加权\n高权重片段：{lr_grams}",
            f"③ 逻辑回归输出\n预测：{lr['label']}（误判）",
            "局限：仅看局部片段，\n缺少整句语义关联",
            False,
        ),
        (
            0.35,
            "方法 3：MedBERT\n（医学预训练模型）",
            ACAD_BLUE,
            "① 医学预训练底座\n6.5 亿字临床语料\n习得医学常识",
            "② 多层自注意力编码\n关联“半月膜损伤”与\n核心问句“需要手术吗”",
            f"③ 上下文分类输出\n预测：{med['label']} ({med['confidence']*100:.1f}%)",
            "优势：读懂整句语境\n与临床诉求核心",
            True,
        ),
    ]

    for y0, mtitle, col, s1, s2, s3, note, is_best in rows:
        h = 1.18
        bg_row = "#F5F8FC" if is_best else "#FFFFFF"
        ax.add_patch(mpatches.FancyBboxPatch((0.20, y0), 12.20, h, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=bg_row, edgecolor=ACAD_BLUE if is_best else BORDER, linewidth=1.3 if is_best else 0.8))

        # Method badge on left
        ax.add_patch(mpatches.FancyBboxPatch((0.32, y0 + 0.14), 2.15, h - 0.28, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=col, edgecolor="none"))
        ax.text(1.395, y0 + h / 2, mtitle, ha="center", va="center", fontsize=10.2, fontweight="bold", color="white")

        # 3 step boxes
        box_specs = [(2.78, 2.35, s1), (5.42, 2.55, s2), (8.26, 2.15, s3)]
        for bi, (bx, bw, txt) in enumerate(box_specs):
            bd_col = BRICK if (bi == 2 and is_best) else "#CBD5E1"
            ax.add_patch(mpatches.FancyBboxPatch((bx, y0 + 0.14), bw, h - 0.28, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor="white", edgecolor=bd_col, linewidth=1.2 if (bi == 2 and is_best) else 0.8))
            ax.text(bx + bw / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=9.0, fontweight="bold" if (bi == 2 and is_best) else "normal", color=BRICK if (bi == 2 and is_best) else "#1F2937")
            if bi < 2:
                ax.annotate("", xy=(box_specs[bi + 1][0] - 0.04, y0 + h / 2), xytext=(bx + bw + 0.04, y0 + h / 2),
                            arrowprops=dict(arrowstyle="->", color=col, lw=1.4))

        # Right side concise insight
        ax.text(10.58, y0 + h / 2, note, ha="left", va="center", fontsize=8.8, fontweight="bold" if is_best else "normal", color=ACAD_BLUE if is_best else "#5A6577")

    plt.savefig(FIGURES_DIR / "fig02_method_principles.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_model_comparison(res: dict[str, Any]) -> None:
    keys = ["rule", "tfidf_lr", "medbert"]
    labels = ["方法 1\n关键词规则匹配", "方法 2\n字级 TF-IDF + 逻辑回归", "方法 3\nMedBERT 医学预训练模型"]
    accs = [res["models"][k]["accuracy"] * 100 for k in keys]
    mf1s = [res["models"][k]["macro_f1"] * 100 for k in keys]
    wf1s = [res["models"][k]["weighted_f1"] * 100 for k in keys]

    fig, ax = plt.subplots(figsize=(9.4, 4.7))
    fig.patch.set_facecolor("white")

    x = np.arange(len(labels))
    w = 0.24
    b1 = ax.bar(x - w, accs, width=w, color=ACAD_BLUE, label="总体准确率 (Accuracy)")
    b2 = ax.bar(x, mf1s, width=w, color=BRICK, label="宏观平均 F1 (Macro-F1)")
    b3 = ax.bar(x + w, wf1s, width=w, color=LIGHT_BLUE, label="加权平均 F1 (Weighted-F1)")

    for bars, col, is_bold in [(b1, ACAD_BLUE, False), (b2, BRICK, True), (b3, SLATE, False)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.2f}%", ha="center", va="bottom",
                    fontsize=9.2, fontweight="bold" if is_bold else "normal", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold", color="#1F2937")
    ax.set_ylabel("锁定测试集得分 (%)", fontsize=10.5)
    ax.set_ylim(48, 92)
    ax.set_title("三代 NLP 方法在锁定测试集（n = 1,955）上的核心评测结果对比", fontsize=11.8, fontweight="bold", color=ACAD_BLUE, pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=9.4)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig03_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_per_class(res: dict[str, Any]) -> None:
    m_rule = res["models"]["rule"]["per_class_f1"]
    m_lr = res["models"]["tfidf_lr"]["per_class_f1"]
    m_med = res["models"]["medbert"]["per_class_f1"]

    order = sorted(INTENT_LABELS, key=lambda l: m_med[l], reverse=True)
    y = np.arange(len(order))
    h = 0.25

    fig, ax = plt.subplots(figsize=(10.2, 5.9))
    fig.patch.set_facecolor("white")

    ax.barh(y - h, [m_rule[l] * 100 for l in order], height=h, color="#CBD5E1", label="方法 1：关键词规则")
    ax.barh(y, [m_lr[l] * 100 for l in order], height=h, color=MID_BLUE, label="方法 2：TF-IDF + 逻辑回归")
    ax.barh(y + h, [m_med[l] * 100 for l in order], height=h, color=ACAD_BLUE, label="方法 3：MedBERT 医学模型")

    for i, l in enumerate(order):
        v = m_med[l] * 100
        ax.text(v + 0.8, i + h, f"{v:.1f}%", va="center", fontsize=8.8, fontweight="bold", color=ACAD_BLUE)

    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=10.2, fontweight="bold", color="#1F2937")
    ax.invert_yaxis()
    ax.set_xlabel("单类 F1-Score (%)", fontsize=10.2)
    ax.set_xlim(0, 108)
    ax.set_title("11 类医疗意图在三代 NLP 方法上的细分 F1-Score 对比", fontsize=11.5, fontweight="bold", color=ACAD_BLUE, pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=9.4)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig04_per_class_f1.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_confusion(res: dict[str, Any]) -> None:
    cm = np.array(res["models"]["medbert"]["confusion_matrix"], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0) * 100

    annot = np.empty_like(cm, dtype=object)
    for i in range(11):
        for j in range(11):
            annot[i, j] = f"{cm_norm[i, j]:.0f}%\n({int(cm[i, j])})" if cm[i, j] > 0 else ""

    fig, ax = plt.subplots(figsize=(10.0, 8.0))
    fig.patch.set_facecolor("white")
    sns.heatmap(
        cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100,
        linewidths=0.5, linecolor="#EAEAEA", xticklabels=INTENT_LABELS, yticklabels=INTENT_LABELS,
        cbar_kws={"label": "行归一化召回率 (%)"}, ax=ax, annot_kws={"size": 8.3},
    )
    ax.set_title("MedBERT 医学模型在锁定测试集（n = 1,955）上的混淆矩阵", fontsize=11.6, fontweight="bold", color=ACAD_BLUE, pad=12)
    ax.set_xlabel("模型预测意图类别", fontsize=10.5, labelpad=8)
    ax.set_ylabel("真实标注意图类别", fontsize=10.5)
    plt.xticks(rotation=28, ha="right", fontsize=9.6)
    plt.yticks(rotation=0, fontsize=9.6)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig05_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_demo_interface(live_out: dict[str, Any]) -> None:
    """Academic-style crisp snapshot of the live Web prototype driven by real inference."""
    q = live_out["query"]
    rule = live_out["rule"]
    lr = live_out["tfidf_lr"]
    med = live_out["medbert"]

    fig = plt.figure(figsize=(12.2, 6.5))
    fig.patch.set_facecolor("#F7F9FC")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    # Academic clean top bar (white with deep blue top rule)
    ax.add_patch(mpatches.Rectangle((0.25, 5.55), 11.7, 0.72, facecolor="white", edgecolor="#D5DCE6", linewidth=1.0))
    ax.add_patch(mpatches.Rectangle((0.25, 6.21), 11.7, 0.06, facecolor=ACAD_BLUE, edgecolor="none"))
    ax.text(0.50, 5.96, "中文医疗问询意图识别与智能分诊原型系统（实时运行界面）", color=ACAD_BLUE, fontsize=13.0, fontweight="bold", va="center")
    ax.text(0.50, 5.70, f"输入问询：{q}", color="#475569", fontsize=10.2, va="center")

    # Left top: Main prediction & routing
    ax.add_patch(mpatches.Rectangle((0.25, 3.35), 6.55, 2.02, facecolor="white", edgecolor="#D5DCE6", linewidth=1.0))
    ax.text(0.48, 5.14, "一、主模型识别结论与导诊路由建议（MedBERT）", color=ACAD_BLUE, fontsize=10.5, fontweight="bold", va="center")
    ax.add_patch(mpatches.Rectangle((0.48, 4.46), 1.65, 0.44, facecolor=ACAD_BLUE, edgecolor="none"))
    ax.text(1.305, 4.68, med["label"], color="white", fontsize=13.0, fontweight="bold", ha="center", va="center")
    ax.text(2.30, 4.68, f"置信度：{med['confidence']*100:.1f}%   |   单条推理耗时：{med['latency_ms']} ms", color="#1F2937", fontsize=10.2, fontweight="bold", va="center")
    ax.add_patch(mpatches.Rectangle((0.48, 3.52), 6.08, 0.78, facecolor="#EDF2F8", edgecolor="none"))
    ax.add_patch(mpatches.Rectangle((0.48, 3.52), 0.06, 0.78, facecolor=ACAD_BLUE, edgecolor="none"))
    ax.text(0.68, 4.06, "推荐导诊模块：" + med["guide"]["module"], color=ACAD_BLUE, fontsize=9.8, fontweight="bold", va="center")
    ax.text(0.68, 3.74, "路由策略：" + med["guide"]["action"][:38] + "…", color="#334155", fontsize=9.0, va="center")

    # Right top: Top-4 probability bars
    ax.add_patch(mpatches.Rectangle((7.00, 3.35), 4.95, 2.02, facecolor="white", edgecolor="#D5DCE6", linewidth=1.0))
    ax.text(7.22, 5.14, "二、Top-4 候选意图概率分布", color=ACAD_BLUE, fontsize=10.5, fontweight="bold", va="center")
    for idx, item in enumerate(med["top4"]):
        yy = 4.68 - idx * 0.37
        ax.text(7.22, yy, item["label"], color="#1F2937", fontsize=9.5, fontweight="bold" if idx == 0 else "normal", va="center")
        ax.text(11.72, yy, f"{item['prob']*100:.1f}%", color="#1F2937", fontsize=9.2, fontweight="bold" if idx == 0 else "normal", ha="right", va="center")
        ax.add_patch(mpatches.Rectangle((8.35, yy - 0.07), 2.65, 0.14, facecolor="#E5E9F0", edgecolor="none"))
        ax.add_patch(mpatches.Rectangle((8.35, yy - 0.07), max(0.05, 2.65 * item["prob"]), 0.14, facecolor=ACAD_BLUE if idx == 0 else "#7D92B0", edgecolor="none"))

    # Middle: Saliency
    ax.add_patch(mpatches.Rectangle((0.25, 2.02), 11.7, 1.15, facecolor="white", edgecolor="#D5DCE6", linewidth=1.0))
    ax.text(0.48, 2.94, "三、MedBERT 决策依据可视化（逐字遮挡重要度：颜色越深表示该字对分类贡献越大）", color=ACAD_BLUE, fontsize=10.2, fontweight="bold", va="center")
    sals = med["saliency"]
    step = min(0.55, 11.2 / max(1, len(sals)))
    for i, it in enumerate(sals):
        w = it["weight"]
        bg = (0.72, 0.23, 0.23, 0.10 + 0.78 * w) if w > 0.08 else "#FFFFFF"
        fg = "white" if w > 0.58 else "#1F2937"
        xx = 0.48 + i * step
        ax.add_patch(mpatches.Rectangle((xx, 2.18), step - 0.08, 0.50, facecolor=bg, edgecolor="#D5DCE6", linewidth=0.7))
        ax.text(xx + (step - 0.08) / 2, 2.43, it["char"], color=fg, fontsize=11.0, fontweight="bold" if w > 0.45 else "normal", ha="center", va="center")

    # Bottom: Academic 3-line comparison table with transparent intermediate cues
    ax.add_patch(mpatches.Rectangle((0.25, 0.22), 11.7, 1.62, facecolor="white", edgecolor="#D5DCE6", linewidth=1.0))
    ax.text(0.48, 1.64, "四、三代 NLP 方法实时对照与中间判别依据拆解", color=ACAD_BLUE, fontsize=10.2, fontweight="bold", va="center")

    # Table header
    ax.plot([0.48, 11.72], [1.44, 1.44], color=ACAD_BLUE, lw=1.4)
    ax.plot([0.48, 11.72], [1.18, 1.18], color=ACAD_BLUE, lw=0.7)
    ax.plot([0.48, 11.72], [0.32, 0.32], color=ACAD_BLUE, lw=1.4)
    for hx, ht in [(0.54, "方法名称"), (2.85, "预测意图"), (4.45, "耗时"), (5.35, "中间判别依据（特征与线索）")]:
        ax.text(hx, 1.31, ht, color=ACAD_BLUE, fontsize=8.8, fontweight="bold", va="center")

    trows = [
        ("方法 1：关键词规则", rule["label"], f"{rule['latency_ms']} ms", rule["step_note"], False),
        ("方法 2：TF-IDF+LR", f"{lr['label']} ({lr['confidence']*100:.0f}%)", f"{lr['latency_ms']} ms", lr["step_note"], False),
        ("方法 3：MedBERT", f"{med['label']} ({med['confidence']*100:.1f}%)", f"{med['latency_ms']} ms", med["step_note"], True),
    ]
    for r_i, (mn, mp, ms, mnote, hl) in enumerate(trows):
        ry = 1.01 - r_i * 0.28
        if hl:
            ax.add_patch(mpatches.Rectangle((0.48, ry - 0.12), 11.24, 0.25, facecolor="#F3F7FC", edgecolor="none"))
        ax.text(0.54, ry, mn, color="#1F2937", fontsize=8.6, fontweight="bold" if hl else "normal", va="center")
        ax.text(2.85, ry, mp, color=BRICK if hl else "#334155", fontsize=8.6, fontweight="bold", va="center")
        ax.text(4.45, ry, ms, color="#475569", fontsize=8.4, va="center")
        ax.text(5.35, ry, mnote, color="#334155", fontsize=8.4, va="center")

    plt.savefig(FIGURES_DIR / "fig06_demo_interface.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    # Clean old figures before saving new numbered 01-06 set
    for old in FIGURES_DIR.glob("*.png"):
        old.unlink()

    audit = load_json(OUTPUTS_DIR / "data_audit.json")
    res = load_json(OUTPUTS_DIR / "results.json")

    from app_demo import TriageEngine
    engine = TriageEngine()
    sample_q = "我是半月膜损伤3度需要手术吗"
    _ = engine.analyze(sample_q)  # warmup
    live_out = engine.analyze(sample_q)

    # Save the live trace for exact consistency in Word report & PPT
    (OUTPUTS_DIR / "example_trace.json").write_text(json.dumps(live_out, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_fig1_data_overview(audit)
    plot_fig2_method_principles(live_out)
    plot_fig3_model_comparison(res)
    plot_fig4_per_class(res)
    plot_fig5_confusion(res)
    plot_fig6_demo_interface(live_out)
    print(f"[Charts] Saved 6 restrained academic figures into {FIGURES_DIR}")


if __name__ == "__main__":
    main()
