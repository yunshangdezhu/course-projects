"""绘制课程报告 2.1 节所需的高清多范式云地协同模型融合架构图（12 家族 + 3 全量 Refit = 63 模型）。"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "report")


def box(ax, x, y, w, h, title, sub="", fc="#EEF4FF", ec="#2B59C3", title_fs=9.0, sub_fs=7.3, bold=True):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.018",
                       facecolor=fc, edgecolor=ec, linewidth=1.35)
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if bold else "normal", color="#111827")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=sub_fs, color="#374151", linespacing=1.22)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if bold else "normal", color="#111827")


def arrow(ax, x1, y1, x2, y2, color="#4A5568", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.25, linestyle=ls, shrinkA=2, shrinkB=2))


def elbow_arrow(ax, pts, color="#4A5568", ls="--"):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, lw=1.35, linestyle=ls)
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.35, linestyle=ls, shrinkA=0, shrinkB=2))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14.2, 7.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "细胞核四分类 · 多范式云地协同异构集成架构（12 家族 + 3 全量 Refit = 63 模型）",
            ha="center", va="center", fontsize=13.2, fontweight="bold", color="#0F172A")

    # 左侧：输入、多尺度 TTA 与 35 维形态物理特征
    box(ax, 0.015, 0.67, 0.165, 0.21, "输入细胞核 Patch",
        "32×32×3 H&E RGB\n训练: D4+仿射+颜色/H&E\nBeer-Lambert光密度染色增强\n+ Mixup (末 3 轮退火)",
        fc="#F3F4F6", ec="#4B5563", sub_fs=7.1)
    box(ax, 0.015, 0.40, 0.165, 0.21, "自适应多尺度 D4-TTA",
        "原图 32×32 + 中心放大 30×30\n切去边缘干扰伴随核\n轻骨干 4 视角 / 巨兽 2 视角\n提速 3× 且 Log-Loss 暴降",
        fc="#FEF3C7", ec="#D97706", sub_fs=7.1)
    box(ax, 0.015, 0.12, 0.165, 0.22, "35 维物理形态特征",
        "D4 旋转翻转严格不变:\nRuifrok H/E 光密度统计\n径向 H/E 梯度 + 核面积\n惯量偏心率 + 核半径/偏心距",
        fc="#E0F2FE", ec="#0284C7", sub_fs=7.1)

    # 中间：6 大异构范式模块（10 独立监督家族 + 2 第二轮超级教师自蒸馏专家）
    models = [
        ("① 病理 DINOv2 ViT-Large 巨兽（304M~307M @ 224²）",
         "Kaiko ViT-L/14+Reg4（5折）+ Phikon-v2（5折, H&E aug=4）| [CLS]+Patch均值拼接",
         "#DBEAFE", "#1D4ED8"),
        ("② 病理 iBOT & 细粒度 Patch-8 家族（22M~86M）",
         "Phikon@160（5折+全量）+ Kaiko ViT-B/8@112²/160²（10折+全量）+ Lunit ViT-S/8（5折）",
         "#E0E7FF", "#4338CA"),
        ("③ 纯现代 CNN 巨兽家族（89M~198M, FCMAE+IN22K）",
         "ConvNeXt-V2-Large@192²（5折+全量, 24.4% 核心权重）+ ConvNeXt-V2-Base@128²（5折）",
         "#FCE7F3", "#BE185D"),
        ("④ MIM + CLIP 视觉巨兽（304M @ 224²）",
         "EVA-02-Large（5折, 16.1% 权重, 单模型 5 折均值 Acc 0.8344）| RoPE + SwiGLU",
         "#FFEDD5", "#C2410C"),
        ("⑤ Conv+Attention 混合 MetaFormer（39M @ 160²）",
         "CAFormer-S36（5折, IN22K）| 前 2 阶纯卷积局部边缘 + 后 2 阶全局自注意力",
         "#DCFCE7", "#15803D"),
        ("⑥ 第二轮 45 模型超级教师自蒸馏专家（10 模型）",
         "D1 Phikon-Distill@160²（5折）+ D2 Kaiko-B8-Distill@112²（5折, H&E aug=4）",
         "#F3E8FF", "#7E22CE"),
    ]
    ys = [0.79, 0.655, 0.52, 0.385, 0.25, 0.115]
    for idx, ((title, sub, fc, ec), y) in enumerate(zip(models, ys)):
        box(ax, 0.22, y, 0.385, 0.112, title, sub, fc=fc, ec=ec, title_fs=8.4, sub_fs=6.9)
        arrow(ax, 0.18, 0.77, 0.22, y + 0.056)
        arrow(ax, 0.18, 0.505, 0.22, y + 0.056, color="#D97706")
        if idx < 5:
            arrow(ax, 0.605, y + 0.056, 0.645, 0.58)
        else:
            # 绕行第二层元学习器下方直达测试时终极输出（不遮挡任何文字）
            elbow_arrow(ax, [(0.605, 0.145), (0.625, 0.145), (0.625, 0.115), (0.905, 0.115), (0.905, 0.16)], color="#7E22CE")

    # 35 维形态特征绕行底部干净直连第二层元学习器
    elbow_arrow(ax, [(0.097, 0.12), (0.097, 0.085), (0.722, 0.085), (0.722, 0.16)], color="#0284C7")
    ax.text(0.39, 0.062, "35 维物理形态特征与跨家族熵/间隔/一致率直连第二层元学习器（蓝色虚线）；第二轮自蒸馏专家保守 15% 混合于测试输出（紫色虚线）",
            ha="center", va="center", fontsize=7.4, color="#334155")

    # 右侧：两层无泄漏融合 + 防泄漏自蒸馏混合 + 离线部署输出
    box(ax, 0.645, 0.45, 0.155, 0.26, "第一层：10 家族 OOF",
        "10 独立监督家族 × 5 折\n+ 3 个 100% 全量 Refit\n（WCE + LLRD + EMA）\n严格零泄漏概率矩阵",
        fc="#ECFDF5", ec="#059669", title_fs=8.5, sub_fs=7.0)
    box(ax, 0.645, 0.16, 0.155, 0.22, "第二层：异构元学习",
        "L-BFGS-B + L2-LR\n+ 5× 多深度 Bagged GBDT\n融合 35 维形态特征\nOOF Log-Loss 降至 0.3929",
        fc="#EDE9FE", ec="#7C3AED", title_fs=8.5, sub_fs=7.0)
    arrow(ax, 0.722, 0.45, 0.722, 0.38, color="#059669")

    box(ax, 0.825, 0.46, 0.16, 0.25, "嵌套 CV 防过拟合校验",
        "严格 5 折嵌套 CV 检验:\nAcc=0.8444 | F1=0.8276\nROC-AUC=0.9648\n自动拦截过拟合阈值偏置",
        fc="#FEF2F2", ec="#DC2626", title_fs=8.4, sub_fs=7.0)
    box(ax, 0.825, 0.16, 0.16, 0.24, "测试时终极输出",
        "85% 10家族元融合\n+ 15% 自蒸馏专家混合\n100% 本地离线 fp16 推理\n输出 25124332.csv",
        fc="#ECFDF5", ec="#047857", title_fs=8.5, sub_fs=7.0)
    arrow(ax, 0.80, 0.29, 0.825, 0.56, color="#7C3AED")
    arrow(ax, 0.905, 0.46, 0.905, 0.40, color="#DC2626")

    ax.text(0.5, 0.025,
            "云地协同训练：本地 RTX 5070 Ti（25 轻量模型）+ 自强 5000 双卡 RTX 4090 D & Colab（38 巨兽/蒸馏/全量模型）→ 全部 fp16 离线集成部署",
            ha="center", va="center", fontsize=8.4, color="#334155", style="italic")

    out_path = os.path.join(OUT_DIR, "2_1_architecture_diagram.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
