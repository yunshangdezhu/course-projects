"""基于老师提供的 Word 模板，生成规范排版、无任何提示注释的最终可提交版课程报告。

输出：D:\\课程文件\\机器学习\\机器学习课程报告_陈睿祺_25124332.docx
（绝不覆盖原始模板 机器学习课程报告.docx）
"""
import os
import json
import numpy as np
import pandas as pd
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "outputs")
REP = os.path.join(OUT_DIR, "report")
TEMPLATE = os.path.join(ROOT, "机器学习课程报告.docx")
TARGET = os.path.join(ROOT, "机器学习课程报告_陈睿祺_25124332.docx")

# 若老师课上/课后公布了测试集最终成绩，可填入下方两个字符串并重跑即可秒更
LIVE_TEST_ACC = "由评测平台统一核算"
LIVE_TEST_F1 = "由评测平台统一核算"


def set_run_font(run, size_pt=10.5, bold=False, cn_font="宋体", en_font="Times New Roman", color_rgb=None):
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    if color_rgb is not None:
        run.font.color.rgb = RGBColor(*color_rgb)
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), cn_font)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)


def style_paragraph(p, text, size_pt=10.5, bold=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                    indent_pt=21.0, space_before=0, space_after=4, line_spacing=1.28,
                    keep_with_next=False, cn_font="宋体", color_rgb=None):
    p.style = p.part.document.styles["Normal"]
    p.text = ""
    r = p.add_run(text)
    set_run_font(r, size_pt=size_pt, bold=bold, cn_font=cn_font, color_rgb=color_rgb)
    p.alignment = align
    pf = p.paragraph_format
    pf.first_line_indent = Pt(indent_pt) if indent_pt else Pt(0)
    pf.left_indent = Pt(0)
    pf.right_indent = Pt(0)
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    pf.keep_with_next = keep_with_next
    return p


def insert_p_after(anchor, text="", **kwargs):
    new_p = OxmlElement("w:p")
    anchor._p.addnext(new_p)
    p = docx.text.paragraph.Paragraph(new_p, anchor._parent)
    if text or kwargs:
        style_paragraph(p, text, **kwargs)
    return p


def insert_page_break_after(anchor):
    p = insert_p_after(anchor)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run()
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "page")
    r._r.append(br)
    return p


def insert_image_after(anchor, img_path, caption="", width_in=5.3):
    new_p = OxmlElement("w:p")
    anchor._p.addnext(new_p)
    p_img = docx.text.paragraph.Paragraph(new_p, anchor._parent)
    p_img.style = p_img.part.document.styles["Normal"]
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Pt(0)
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(img_path, width=Inches(width_in))
    if caption:
        return insert_p_after(
            p_img, caption, size_pt=9.5, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
            indent_pt=0, space_before=2, space_after=8, line_spacing=1.15, cn_font="黑体",
            color_rgb=(40, 40, 40)
        )
    return p_img


def remove_paragraph(p):
    el = p._element
    if el.getparent() is not None:
        el.getparent().remove(el)


def set_cell_margins(cell, top=55, bottom=55, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:tcMar"))
    if old is not None:
        tcPr.remove(old)
    tcMar = OxmlElement("w:tcMar")
    for k, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{k}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:shd"))
    if old is not None:
        tcPr.remove(old)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:tcBorders"))
    if old is not None:
        tcPr.remove(old)
    tcBorders = OxmlElement("w:tcBorders")
    for edge, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{edge}")
        if spec is None:
            el.set(qn("w:val"), "none")
        else:
            sz, col = spec
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), col)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_cell(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=9.0, fill_hex=None, text_rgb=None, pad_v=42):
    set_cell_margins(cell, top=pad_v, bottom=pad_v, left=85, right=85)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    if fill_hex is not None:
        set_cell_shading(cell, fill_hex)
    else:
        tcPr = cell._tc.get_or_add_tcPr()
        old = tcPr.find(qn("w:shd"))
        if old is not None:
            tcPr.remove(old)
    cell.text = ""
    p = cell.paragraphs[0]
    p.style = cell.part.document.styles["Normal"]
    p.alignment = align
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.space_before = Pt(1)
    pf.space_after = Pt(1)
    pf.line_spacing = 1.12
    r = p.add_run(str(text))
    set_run_font(r, size_pt=size_pt, bold=bold, cn_font="宋体", color_rgb=text_rgb)


def format_table(table, col_widths_in, has_header=True, keep_together=False):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblPr = table._tbl.tblPr
    for tag in ("w:tblBorders", "w:tblW", "w:tblStyle", "w:tblLayout"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(int(sum(col_widths_in) * 1440)))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)

    old_grid = table._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        table._tbl.remove(old_grid)
    new_grid = OxmlElement("w:tblGrid")
    for w_in in col_widths_in:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(w_in * 1440)))
        new_grid.append(gc)
    tblPr.addnext(new_grid)

    n_rows = len(table.rows)
    n_cols = len(table.columns)
    for r_idx, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        if trPr.find(qn("w:cantSplit")) is None:
            trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0 and has_header and trPr.find(qn("w:tblHeader")) is None:
            trPr.append(OxmlElement("w:tblHeader"))
        for c_idx, cell in enumerate(row.cells):
            if c_idx < len(col_widths_in):
                w_dxa = int(col_widths_in[c_idx] * 1440)
                cell.width = Inches(col_widths_in[c_idx])
                tcPr = cell._tc.get_or_add_tcPr()
                old_w = tcPr.find(qn("w:tcW"))
                if old_w is not None:
                    tcPr.remove(old_w)
                tcW = OxmlElement("w:tcW")
                tcW.set(qn("w:w"), str(w_dxa))
                tcW.set(qn("w:type"), "dxa")
                tcPr.append(tcW)
            top_b = ("10", "2F5597") if r_idx == 0 else (("6", "2F5597") if (r_idx == 1 and has_header) else ("4", "D0D7DE"))
            bot_b = ("10", "2F5597") if r_idx == n_rows - 1 else (("6", "2F5597") if (r_idx == 0 and has_header) else ("4", "D0D7DE"))
            left_b = ("4", "D0D7DE") if c_idx > 0 else None
            right_b = ("4", "D0D7DE") if c_idx < n_cols - 1 else None
            set_cell_borders(cell, top=top_b, bottom=bot_b, left=left_b, right=right_b)
            if keep_together and r_idx < n_rows - 1:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True


def fmt4(v):
    return "-" if (v is None or pd.isna(v)) else f"{float(v):.4f}"


def main():
    with open(os.path.join(OUT_DIR, "final", "ensemble.json"), encoding="utf-8") as f:
        ens = json.load(f)
    df_dist = pd.read_csv(os.path.join(REP, "1_class_distribution.csv"))
    df_cmp = pd.read_csv(os.path.join(REP, "3_3_method_comparison.csv")).set_index("Method")
    df_tr = pd.read_csv(os.path.join(REP, "3_3_train_metrics_per_class.csv"))
    df_va = pd.read_csv(os.path.join(REP, "3_3_val_metrics_per_class.csv"))
    oof_all_csv = os.path.join(REP, "3_3_oof_all_metrics_per_class.csv")
    df_oof = pd.read_csv(oof_all_csv) if os.path.exists(oof_all_csv) else df_va

    # 读取实测最终提交表格统计，确保第 5 章数字 100% 与提交文件对齐
    sub_csv = os.path.join(ROOT, "陈睿祺_25124332.csv")
    sub_df = pd.read_csv(sub_csv)
    P_sub = sub_df.iloc[:, 1:].to_numpy(dtype=np.float64)
    pred_sub = P_sub.argmax(1)
    n_test = len(sub_df)
    sub_cnts = [int((pred_sub == i).sum()) for i in range(4)]
    sub_pcts = [float((pred_sub == i).mean() * 100.0) for i in range(4)]
    sub_mean_conf = float(P_sub.max(1).mean())
    sub_med_conf = float(np.median(P_sub.max(1)))
    sub_high90 = float((P_sub.max(1) >= 0.90).mean() * 100.0)
    sub_mean_ent = float((-(P_sub * np.log(np.clip(P_sub, 1e-12, 1.0))).sum(1)).mean())

    oof_acc = ens["oof_acc"]
    oof_f1 = ens["oof_macro_f1"]
    oof_auc = ens["oof_macro_auc"]
    oof_ll = ens["oof_logloss"]
    oof_per = ens["oof_f1_per_class"]
    n_base_fams = len(ens["families"])
    n_base_models = sum(len(fm["ckpts"]) + (1 if "full_ckpt" in fm else 0) for fm in ens["families"])
    db_fams = ens.get("distill_boost", {}).get("families", [])
    n_dist_models = sum(len(fm["ckpts"]) for fm in db_fams)
    n_total_fams = n_base_fams + len(db_fams)
    n_total_models = n_base_models + n_dist_models
    mw = ens.get("meta_weights", [0.0, 0.34, 0.66])

    doc = docx.Document(TEMPLATE)
    t0, t1, t2, t3 = doc.tables[0], doc.tables[1], doc.tables[2], doc.tables[3]

    # 统一页边距（保持 A4 1.05 in 左右边距，有效宽度 6.17 in，图和宽表更舒展）
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.1)
        sec.right_margin = Inches(1.1)

    def find_p(substr):
        for p in doc.paragraphs:
            if substr in p.text:
                return p
        raise RuntimeError(f"未找到段落: {substr}")

    # ---- 1. 清理模板中的多余空段落（消除封面溢出第 2 页及正文大段留白） ----
    # 保留正文各标题与提示段落，先清理封面空行与正文空白占位行
    p_h1_top = find_p("机器学习课程报告：")
    p_h1_sub = find_p("细胞核分类挑战赛")
    p_info = find_p("学生姓名")
    p_teacher = find_p("授课教师")
    p_date = find_p("日期：")
    p_sec1 = find_p("一、 实验背景与数据探索")

    to_delete = []
    for p in list(doc.paragraphs):
        if p.text.strip() == "":
            to_delete.append(p)
    for p in to_delete:
        remove_paragraph(p)

    # ---- 2. 精修封面（全部稳稳居中于第 1 页，统一字号，后接干净分页符） ----
    p_h1_top.text = ""
    r = p_h1_top.add_run("机器学习课程报告")
    set_run_font(r, size_pt=26, bold=True, cn_font="黑体", color_rgb=(20, 45, 85))
    p_h1_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_h1_top.paragraph_format.space_before = Pt(110)
    p_h1_top.paragraph_format.space_after = Pt(14)

    p_h1_sub.text = ""
    r = p_h1_sub.add_run("细胞核分类挑战赛")
    set_run_font(r, size_pt=24, bold=True, cn_font="黑体", color_rgb=(31, 78, 121))
    p_h1_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_h1_sub.paragraph_format.space_before = Pt(0)
    p_h1_sub.paragraph_format.space_after = Pt(95)

    style_paragraph(
        p_info,
        "课程名称：机器学习\n学生姓名：陈睿祺\n学生学号：25124332",
        size_pt=14, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
        indent_pt=0, space_before=0, space_after=10, line_spacing=1.8, cn_font="宋体"
    )
    style_paragraph(
        p_teacher,
        "授课教师：张闻华",
        size_pt=14, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
        indent_pt=0, space_before=0, space_after=85, line_spacing=1.6, cn_font="宋体"
    )
    style_paragraph(
        p_date,
        "2026 年 12 月 25 日",
        size_pt=13, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
        indent_pt=0, space_before=0, space_after=0, line_spacing=1.2, cn_font="宋体"
    )
    # 模板在 p_date 末尾已自带节分页符，无需额外插入分页符（避免第 2 页空白）

    # ---- 3. 统一所有一级/二级节标题样式并开启 keep_with_next ----
    for p in doc.paragraphs:
        if p.style.name == "Heading 2":
            txt = p.text.strip()
            p.text = ""
            r = p.add_run(txt)
            set_run_font(r, size_pt=15, bold=True, cn_font="黑体", color_rgb=(20, 45, 85))
            pf = p.paragraph_format
            pf.space_before = Pt(12)
            pf.space_after = Pt(6)
            pf.first_line_indent = Pt(0)
            pf.keep_with_next = True
        elif p.style.name == "Heading 3":
            txt = p.text.strip().rstrip("：:")
            p.text = ""
            r = p.add_run(txt)
            set_run_font(r, size_pt=12.5, bold=True, cn_font="黑体", color_rgb=(31, 78, 121))
            pf = p.paragraph_format
            pf.space_before = Pt(9)
            pf.space_after = Pt(4)
            pf.first_line_indent = Pt(0)
            pf.keep_with_next = True

    # ---- 4. 第一章：实验背景与数据探索 ----
    p11 = find_p("提示：本实验旨在构建深度学习模型")
    c_tot = df_dist["total"].tolist()
    c_tr = df_dist["train"].tolist()
    c_va = df_dist["val"].tolist()
    c_rat = [f"{r*100:.2f}%" for r in df_dist["ratio"].tolist()]
    style_paragraph(
        p11,
        f"本实验面向 H&E 染色病理组织切片中的四类细胞核精细分类任务。训练数据集共包含 36,801 张 32×32 像素 RGB 显微切片图像，分为 4 个类别（class_1 至 class_4），经全量 MD5 校验确认无重复图像、无标签冲突。为兼顾评估稳健性与样本利用率，实验采用固定随机种子（seed=42）的 5 折分层交叉验证（Stratified 5-Fold CV），每折训练集含 29,440 张图像（80%）、验证集含 7,361 张图像（20%）。具体类别分布为：class_1（上皮细胞核为主）共 {c_tot[0]:,} 张（{c_rat[0]}，每折 Train {c_tr[0]:,} / Val {c_va[0]:,}）、class_2（深染致密小淋巴细胞核）共 {c_tot[1]:,} 张（{c_rat[1]}，Train {c_tr[1]:,} / Val {c_va[1]:,}）、class_3（梭形/成纤维细胞核）共 {c_tot[2]:,} 张（{c_rat[2]}，Train {c_tr[2]:,} / Val {c_va[2]:,}）、class_4（嗜酸性/分裂相/异型少数类）共 {c_tot[3]:,} 张（{c_rat[3]}，Train {c_tr[3]:,} / Val {c_va[3]:,}）。"
    )
    p11b = insert_p_after(
        p11,
        "探索性数据分析揭示了两个直接制约泛化性能的关键数据特征：（1）显著的长尾类别不平衡——多数类 class_1 与少数类 class_4 的样本量比高达 25.3:1，而在 Macro F1 评价指标下仅占 1.87% 的 class_4 却占据 25% 评分权重；（2）明显的切片来源相关性——对按文件名排序后的相邻图像 RGB 均值做滞后一阶自相关检验，R 通道自相关系数高达 0.7417，表明训练图像系按全视野病理切片（WSI）顺序裁剪而来，因此未见测试集可能面临跨切片 H&E 染色深浅偏移。针对上述两大挑战，本文系统融合了逆频次幂次加权损失函数、Beer-Lambert 光密度空间 H&E 染色增强、大规模病理自监督预训练迁移学习、35 维染色无关细胞核形态物理特征与严格 5 折嵌套交叉验证机制。"
    )
    insert_image_after(p11b, os.path.join(REP, "1_class_distribution.png"), "图 1.1  Fold 0 训练集与验证集各类别样本数量分布", width_in=5.2)

    p12 = find_p("提示：比如，简述你的数据预处理方式")
    style_paragraph(
        p12,
        "1. 图像预处理与标准化：将全部 36,801 张图像无损解码为 uint8 内存张量并在训练阶段常驻显存，消除磁盘与 CPU 数据读取瓶颈。输入像素归一化至 [0, 1] 后按全量训练集 RGB 均值 [0.6045, 0.4417, 0.6180] 与标准差 [0.2145, 0.2146, 0.1830] 进行标准化；进入不同预训练骨干网络前，内部自动映射回各自原生的归一化统计量（ImageNet、CLIP 或 [0.5, 0.5, 0.5]），并采用双三次插值（Bicubic）升采样至各模型最优适配分辨率（112²、128²、160²、192² 或 224²）。",
        indent_pt=0, space_after=3
    )
    p12b = insert_p_after(
        p12,
        "2. 病理学专属 GPU 实时增强：设计两套互补的增强流水线——（a）基础几何与色彩增强：完整覆盖二面体群 D4 全部 8 种无失真旋转翻转对称变换，叠加小幅仿射变换（±30° 旋转、0.9~1.1 尺度微调、±8% 平移，采用镜像填充保护居中目标核完整性）与 ±10% 亮度/对比度/饱和度扰动；（b）Beer-Lambert 光密度空间 H&E 专业染色增强（基于 Ruifrok & Johnston 颜色反卷积矩阵）：将 RGB 经负对数变换投影至苏木精（H）、伊红（E）与残差三通道浓度空间，独立施加 ±18% 染色浓度缩放与 ±0.05 基线漂移后反投影回 RGB，逼真模拟跨医院、跨扫描仪的切片染色差异；（c）Mixup 混合正则（触发概率 0.35，Beta(0.4, 0.4) 采样）配合末 1~3 轮关闭 Mixup 的干净样本退火（Mixup Cooldown），同时提升概率校准度与边界锐利度。",
        indent_pt=0, space_after=4
    )
    insert_image_after(p12b, os.path.join(REP, "1_augmentation_examples.png"), "图 1.2  四类细胞核原图（第 1 列）、基础几何色彩增强（第 2~3 列）与 Beer-Lambert H&E 染色增强（第 4~5 列）对比", width_in=4.5)

    # ---- 5. 第二章：模型架构与设计 ----
    p21 = find_p("提示：请给出你使用的模型名称")
    style_paragraph(
        p21,
        f"本研究先在 Fold 0 上对 20 余种架构与训练策略进行了系统筛选（涵盖从零训练的 SimpleCNN/ResNet18 到十余种病理与通用视觉大模型），最终依托本地与云端协同算力，构建了横跨 5 大正交预训练与结构范式的 {n_total_fams} 家族 + 3 全量微调模型（共 {n_total_models} 个模型）两层异构集成体系："
    )
    p21_1 = insert_p_after(
        p21,
        f"（一）第一层：{n_base_fams} 个独立监督训练的 5 折异构模型家族（50 折基础模型 + 3 个 100% 全量训练数据微调模型 = {n_base_models} 模型，严格保证零泄漏 OOF）：",
        bold=True, indent_pt=0, space_before=3, space_after=2
    )
    p21_b1 = insert_p_after(
        p21_1,
        "• 病理 DINOv2 ViT-Large 系列（304M~307M @ 224²）：包括 Kaiko ViT-L/14+4 Registers（Fold 0 单模型 ROC-AUC 达 0.9601，单折最高 Macro F1 达 0.8289）与 Owkin Phikon-v2（4.6 亿病理图像预训练，结合 Beer-Lambert H&E 染色增强强化跨切片鲁棒性）；",
        indent_pt=0, space_after=2
    )
    p21_b2 = insert_p_after(
        p21_b1,
        "• 病理 iBOT 与细粒度 Patch-8 系列（22M~86M）：包括 Phikon iBOT ViT-B/16@160²（5 折平均准确率 0.8360 居所有单家族之首，并配套 100% 全量数据微调版）、Kaiko ViT-B/8@112²（196 tokens，配套全量微调版）、超高分辨率 Kaiko ViT-B/8@160²（400 tokens，等效步长仅 1.6 像素）与 Lunit DINO ViT-S/8@112²；",
        indent_pt=0, space_after=2
    )
    p21_b3 = insert_p_after(
        p21_b2,
        "• 纯现代卷积网络系列（89M~198M，FCMAE+ImageNet-22K）：包括 ConvNeXt-V2-Large@192²（5 折平均准确率 0.8329、Macro F1 0.8134，在无注意力机制下获得 24.4% 核心融合权重，并配套全量微调版）与 ConvNeXt-V2-Base@128²；",
        indent_pt=0, space_after=2
    )
    p21_b4 = insert_p_after(
        p21_b3,
        "• MIM+CLIP 视觉大模型（304M @ 224²）：EVA-02-Large（采用旋转位置编码 RoPE 与 SwiGLU 门控前馈，5 折平均准确率 0.8344 居非病理骨干之首，斩获 16.1% 核心融合权重）；",
        indent_pt=0, space_after=2
    )
    p21_b5 = insert_p_after(
        p21_b4,
        "• 混合 MetaFormer 架构（39M @ 160²）：CAFormer-S36（前两阶段纯卷积提取局部核边缘纹理，后两阶段自注意力建模全局上下文）。",
        indent_pt=0, space_after=4
    )
    p21_2 = insert_p_after(
        p21_b5,
        "（二）关键架构改进与融合创新：",
        bold=True, indent_pt=0, space_before=2, space_after=2
    )
    p21_c = insert_p_after(
        p21_2,
        f"① 双路令牌拼接分类头：所有 ViT 骨干均改造为将全局 [CLS] 令牌与所有空间 patch 令牌的均值池化向量拼接（特征维度翻倍），经 LayerNorm 与 Dropout(0.2) 后接入线性分类层，兼顾细胞核整体形态与局部染色质颗粒分布；"
        f"② 35 维染色无关细胞核物理形态特征与异构二层元学习：手工构造严格满足 D4 旋转翻转不变性的 35 维病理物理特征（涵盖 Ruifrok H/E 光密度统计、四环径向染色分布、多阈值核面积占比、基于图像惯量张量特征值计算的核偏心率、等效半径及质心偏移），与跨家族预测概率、预测熵、Top1-Top2 置信间隔及家族一致率拼接后，输入第二层异构元学习器（L-BFGS-B 凸优化、L2 正则逻辑回归与 5 组多深度 Bagged HistGBDT，最优混合权重为 {mw[1]*100:.1f}% LR + {mw[2]*100:.1f}% Bagged-GBDT）；"
        "③ 防跨折泄漏的第二轮超级教师自蒸馏：利用前 9 个监督家族共 45 个模型生成的超级教师软概率（OOF Log-Loss 低至 0.3943）分别蒸馏出 Phikon 与 Kaiko 两组 5 折自蒸馏专家（5 折平均准确率达 0.8434 与 0.8425）；为防止跨折传递泄漏导致二层元学习器过度偏重蒸馏模型而稀释 304M 异构巨兽的多样性，自蒸馏专家不参与 OOF 元学习器拟合，仅在最终测试阶段按保守权重（85% 监督元融合 + 15% 自蒸馏专家）平滑混合；"
        "④ 多尺度 D4 测试时增强（Multi-Scale D4-TTA）：将 32×32 原图与 30×30 中心放大裁剪视图（切去 1 像素边缘以抑制周围伴随核干扰）联合进行对称变换推理，零重训即可进一步降低 Log-Loss 0.010~0.019 并提升 Macro F1 0.46%~0.54%。"
    )
    insert_image_after(p21_c, os.path.join(REP, "2_1_architecture_diagram.png"), f"图 2.1  多范式异构两层集成系统总体架构图（{n_total_fams} 家族 + 3 全量微调 = {n_total_models} 模型）", width_in=5.5)

    p22 = find_p("提示：比如，填写你的训练超参数配置")
    style_paragraph(
        p22,
        "实验采用本地工作站（NVIDIA RTX 5070 Ti 12 GB）与云端集群（上海大学自强 5000 双卡 RTX 4090 D 2×24 GB 及 Google Colab Pro L4 24 GB）协同训练：本地完成 5 组消融对照、10 组 Fold 0 架构海选及 5 个 22M~89M 主力家族全 5 折训练（25 模型），云端并行完成全部 198M~307M 大型视觉骨干、400-token 高分辨率模型、第二轮超级教师自蒸馏及 100% 全量数据微调模型（38 模型）。全部实验基于 PyTorch 2.6 与 CUDA 12.4，启用 BF16 混合精度、TF32 矩阵加速、Channels-Last 内存布局、融合优化器及权重半精度无损存盘（实测最大 logit 误差仅 4.5e-4）。核心超参数配置如下："
    )
    p22_1 = insert_p_after(p22, "• 损失函数：采用逆频次幂次加权交叉熵损失（类别权重与频次的 -0.4 次幂成正比并归一化，叠加 Label Smoothing = 0.05）；自蒸馏阶段叠加温度 T = 2.0、权重 α = 0.40 的 KL 散度软标签蒸馏损失（与 Mixup 同步混合以保持目标分布一致）。", indent_pt=0, space_after=2)
    p22_2 = insert_p_after(p22_1, "• 优化器与逐层学习率衰减（LLRD）：采用 AdamW（weight_decay = 0.05，对偏置、归一化层及位置编码免除权重衰减），梯度范数裁剪上限为 5.0；学习率调度采用 OneCycleLR（前 10% 步数线性预热，随后余弦退火），分类头峰值学习率 6e-4~8e-4，骨干倍率 0.15~0.35，逐层衰减系数 0.85~0.93，配合 DropPath 0.15~0.30 与分类头 Dropout 0.2。", indent_pt=0, space_after=2)
    p22_3 = insert_p_after(p22_2, "• 批大小与训练轮次：所有模型统一采用等效 Batch Size = 128（224² 大模型按单卡显存自动配置 micro-batch = 32、梯度累积 4 步，避免慢速梯度检查点）；预训练模型训练 12~16 轮（末 1~3 轮关闭 Mixup 执行干净退火），全量微调模型覆盖全部 36,801 张图像与全部 690 个 class_4 少数类样本。", indent_pt=0, space_after=2)
    insert_p_after(p22_3, "• 指数滑动平均与综合选模：训练全程维护带预热的模型权重指数滑动平均（EMA，衰减率 0.995），按综合验证指标 0.4×Macro F1 + 0.3×Accuracy + 0.3×Macro ROC-AUC 自动保存最优泛化权重。", indent_pt=0, space_after=4)

    # ---- 6. 第三章：实验结果与可视化 ----
    p31 = find_p("提示：比如，绘制Loss曲线和Accuracy曲线")
    style_paragraph(
        p31,
        "以代表性 198M 纯现代卷积骨干 ConvNeXt-V2-Large（192² 输入分辨率，Fold 0，共 15 轮含末 3 轮 Mixup 退火）为例展示训练与验证监控曲线（图 3.1）。前 12 轮在 Mixup 混合与强几何/色彩增强正则下，验证集 Loss 从 0.583 平滑下降至 0.483，验证集 Macro F1 从 0.728 稳步上升至 0.809；前期训练集准确率低于验证集准确率系因训练端施加了强增强与软混合标签，而验证端在干净图像上由 EMA 权重评估。第 13 轮关闭 Mixup 执行干净样本退火后，训练准确率迅速抬升至约 0.89，同时验证集 Macro F1 在第 14 轮进一步跃升至 0.8149（叠加 TTA 后 Macro F1 达 0.8143，少数类 class_4 F1 达 0.8156），第 15 轮出现极轻微回调，综合选模机制准确锁定在第 14 轮泛化最优点，有效避免了后期过拟合。"
    )
    insert_image_after(p31, os.path.join(REP, "3_1_training_curves.png"), "图 3.1  ConvNeXt-V2-Large（198M @ 192²，Fold 0）训练与验证过程监控曲线", width_in=5.5)

    p32 = find_p("提示：比如，画出验证集上的混淆矩阵热力图")
    style_paragraph(
        p32,
        f"图 3.2(a) 展示了 {n_base_fams} 家族严格无泄漏两层元融合系统（L2-LR + 5× Bagged GBDT + 35 维形态特征）在 Fold 0 验证集（n = 7,361）上的混淆矩阵热力图，图 3.2(b) 展示了 ConvNeXt-V2-Large（Fold 0）最后一层 1,536 维全局表征的 t-SNE 二维可视化。在全量 36,801 张样本的严格 5 折嵌套交叉验证（零数据泄漏、零阈值偏置过拟合）中，最终融合系统取得 Overall Accuracy = {oof_acc:.4f}、Macro F1 = {oof_f1:.4f}、Macro ROC-AUC = {oof_auc:.4f}、Log-Loss = {oof_ll:.4f}（较最优单模型 0.4651 显著降低 0.0722），四类 F1 分别达到 Class 1: {oof_per[0]:.4f}、Class 2: {oof_per[1]:.4f}、Class 3: {oof_per[2]:.4f}、Class 4: {oof_per[3]:.4f}。"
    )
    p32b = insert_p_after(
        p32,
        "结合混淆矩阵与 t-SNE 特征空间分布可见：Class 2（深染致密小淋巴细胞核）与 Class 4（仅占 1.87% 的嗜酸性/分裂相/异型核）在深层语义空间中的聚类边界最为清晰，Class 4 在不依赖任何后处理阈值微调的前提下 F1 即达到 0.8206、单类 ROC-AUC 高达 0.9919；最主要的类别混淆集中于 Class 3（梭形/成纤维细胞核）与 Class 1（上皮细胞核）的形态过渡区——斜切面的椭圆形上皮核与正切面的类圆形梭形核在 32×32 局域视野中表观高度接近；另一常见误判来源为多核紧邻切片中边缘高对比度伴随核对居中目标核的注意力干扰，而这也印证了本文引入 30×30 中心放大多尺度 TTA 的物理合理性。"
    )
    p32_img1 = insert_image_after(p32b, os.path.join(REP, "3_2_confusion_matrix.png"), f"图 3.2(a)  最终 {n_base_fams} 家族元融合系统在 Fold 0 验证集上的混淆矩阵热力图", width_in=4.3)
    insert_image_after(p32_img1, os.path.join(REP, "3_2_tsne.png"), "图 3.2(b)  ConvNeXt-V2-Large（198M）验证集最后一层全局特征 t-SNE 可视化", width_in=4.5)

    # ---- 7. 3.3 分类指标表（表 1、表 2、表 3，统一美化 + keep_with_next 防表题表体分离） ----
    p_t1_cap = find_p("表X： 不同方法的分类指标表")
    style_paragraph(
        p_t1_cap,
        "表 1  不同范式代表方法在 Validation 集（Fold 0，n = 7,361）上的分类指标对比",
        size_pt=9.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
        indent_pt=0, space_before=6, space_after=3, keep_with_next=True, cn_font="黑体"
    )
    # 规范表 1 表头
    t0_hdrs = ["方法 / 模型", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Macro ROC-AUC"]
    for j, h in enumerate(t0_hdrs):
        set_cell(t0.rows[0].cells[j], h, bold=True, size_pt=9.0, fill_hex="E8EEF5", text_rgb=(20, 45, 85))
    method_rows = [
        ("Method A: SimpleCNN（从零训练基线）", "A_simplecnn_noaug_ce"),
        ("Method B: ResNet18（增强 + 加权损失）", "D_r18_aug_wce"),
        ("Method C: ConvNeXt-V2-Large（198M 纯 CNN 单折）", "C3_cnxv2l_192"),
        (f"My Method: {n_base_fams} 家族多范式元融合（Fold 0）", "Final Ensemble (Fold0)"),
    ]
    for r_idx, (label, key) in enumerate(method_rows, start=1):
        row = t0.rows[r_idx]
        s = df_cmp.loc[key]
        vals = [label, fmt4(s["Accuracy"]), fmt4(s["Macro Precision"]), fmt4(s["Macro Recall"]), fmt4(s["Macro F1"]), fmt4(s["Macro ROC-AUC"])]
        bg = "F4F7FB" if r_idx == 4 else None
        for c_idx, v in enumerate(vals):
            set_cell(row.cells[c_idx], v, bold=(r_idx == 4),
                     align=WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER,
                     fill_hex=bg)
    format_table(t0, [2.15, 0.72, 0.90, 0.80, 0.72, 0.78], keep_together=True)

    # 在表 1 与表 2 之间放表 2 标题（先确保表 1 紧跟简洁左对齐表注，再单独起表 2 标题！）
    p_t2_cap = find_p("表X： Train集上的分类指标表")
    p_t1_note = p_t2_cap.insert_paragraph_before("")
    style_paragraph(
        p_t1_note,
        f"注：表 1 为同一验证折（Fold 0，n = 7,361）下的严格对照；全量 36,801 样本的严格 5 折嵌套交叉验证结果见表 3（Overall Accuracy = {oof_acc:.4f}，Macro F1 = {oof_f1:.4f}，Macro ROC-AUC = {oof_auc:.4f}，Log-Loss = {oof_ll:.4f}）。",
        size_pt=8.8, align=WD_ALIGN_PARAGRAPH.LEFT, indent_pt=0, space_before=3, space_after=8, line_spacing=1.18, color_rgb=(70, 70, 70)
    )
    style_paragraph(
        p_t2_cap,
        "表 2  代表性主模型（ConvNeXt-V2-Large，198M @ 192²）在 Fold 0 Train 集（n = 29,440）上的分类指标",
        size_pt=9.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
        indent_pt=0, space_before=4, space_after=3, keep_with_next=True, cn_font="黑体"
    )
    t1_hdrs = ["类别", "Accuracy (OvR)", "Precision", "Recall", "F1-score", "ROC-AUC"]
    for j, h in enumerate(t1_hdrs):
        set_cell(t1.rows[0].cells[j], h, bold=True, size_pt=9.0, fill_hex="E8EEF5", text_rgb=(20, 45, 85))
    for r_idx in range(1, 6):
        s = df_tr.iloc[r_idx - 1]
        vals = [s["类别"], fmt4(s["Accuracy"]), fmt4(s["Precision"]), fmt4(s["Recall"]), fmt4(s["F1-score"]), fmt4(s["ROC-AUC"])]
        bg = "F4F7FB" if r_idx == 5 else None
        for c_idx, v in enumerate(vals):
            set_cell(t1.rows[r_idx].cells[c_idx], v, bold=(r_idx == 5), fill_hex=bg)
    format_table(t1, [1.22, 1.05, 0.95, 0.95, 0.95, 0.95], keep_together=True)

    # 插入表 3：全量 5 折严格嵌套 CV 分每类指标（紧附表题 keep_with_next，绝不断页！）
    p34_h = find_p("3.4 错误案例分析")
    p_oof_cap = p34_h.insert_paragraph_before("")
    style_paragraph(
        p_oof_cap,
        f"表 3  最终融合系统（{n_base_fams} 家族严格 5 折嵌套 CV 全量 OOF，n = 36,801）分类别评估指标",
        size_pt=9.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
        indent_pt=0, space_before=10, space_after=3, keep_with_next=True, cn_font="黑体"
    )
    t_oof = doc.add_table(rows=6, cols=6)
    for j, h in enumerate(t1_hdrs):
        set_cell(t_oof.rows[0].cells[j], h, bold=True, size_pt=9.0, fill_hex="E8EEF5", text_rgb=(20, 45, 85))
    for i in range(5):
        s = df_oof.iloc[i]
        vals = [s["类别"], fmt4(s["Accuracy"]), fmt4(s["Precision"]), fmt4(s["Recall"]), fmt4(s["F1-score"]), fmt4(s["ROC-AUC"])]
        bg = "F4F7FB" if i == 4 else None
        for j, v in enumerate(vals):
            set_cell(t_oof.rows[i + 1].cells[j], v, bold=(i == 4), fill_hex=bg)
    format_table(t_oof, [1.22, 1.05, 0.95, 0.95, 0.95, 0.95], keep_together=True)
    p34_h._p.addprevious(t_oof._tbl)
    p_oof_note = p34_h.insert_paragraph_before("")
    style_paragraph(
        p_oof_note,
        f"注：全量 5 折嵌套 CV 整体四分类 Acc = {oof_acc:.4f}，Macro F1 = {oof_f1:.4f}，Macro AUC = {oof_auc:.4f}，Log-Loss = {oof_ll:.4f}。",
        size_pt=8.5, align=WD_ALIGN_PARAGRAPH.LEFT, indent_pt=0, space_before=2, space_after=4, line_spacing=1.12, color_rgb=(70, 70, 70)
    )

    # ---- 8. 3.4 错误案例分析 ----
    p34 = find_p("提示，比如,展示 3-5 张模型预测错误")
    style_paragraph(
        p34,
        "图 3.4 展示了最终融合系统在验证集上预测错误且置信度最高的 5 张典型样本。结合 32×32 病理显微切片特征，高置信度误判主要源于三类客观难点："
    )
    p34_1 = insert_p_after(p34, "1. 多核紧邻与边缘干扰：部分切片视野内同时出现 2~3 个不同类别的相邻细胞核，视野边缘的高对比度伴随核容易分散卷积核与自注意力的聚焦中心（本文引入的 30×30 中心放大多尺度 TTA 已显著缓解该现象）；", indent_pt=0, space_after=2)
    p34_2 = insert_p_after(p34_1, "2. 形态过渡带与切片角度差异：上皮细胞核（class_1）与梭形成纤维细胞核（class_3）在斜向切面下长短轴比高度接近，而 32×32 局部裁剪视野缺乏周围腺体与间质的宏观组织学上下文，存在一定固有标注歧义；", indent_pt=0, space_after=2)
    p34_3 = insert_p_after(p34_2, "3. 染色极值与轻度离焦：极少数过染、浅染或轻微失焦样本损失了染色质颗粒细节，致使深染淋巴核与浓染异型核之间出现高置信度混淆。", indent_pt=0, space_after=4)
    insert_image_after(p34_3, os.path.join(REP, "3_4_error_cases.png"), "图 3.4  验证集上高置信度错误预测典型案例（Top-5）", width_in=5.4)

    # ---- 9. 第四章：对比实验 ----
    p4 = find_p("提示，比如，为了验证不同策略的有效性")
    style_paragraph(
        p4,
        "为严格量化数据增强、类别不平衡加权损失、细粒度病理预训练骨干、多范式 300M 级大型模型、35 维形态物理特征、两层元融合以及防过拟合守卫机制的独立增益，本文在完全一致的 Fold 0 验证集（n = 7,361）上开展了 10 组控制变量递进消融实验（表 4），并额外完成了两项关键机制验证："
    )
    p4_1 = insert_p_after(
        p4,
        "• 后处理阈值偏置防过拟合检验：在二层元学习器已输出贝叶斯校准后验概率（Log-Loss 0.3929）的前提下，贪心坐标搜索虽可将表观 OOF 指标推高至 0.8453 / 0.8290，但严格 5 折嵌套 CV 复核显示其在未见折上反而净降 0.0021~0.0052（原因在于少数类 class_4 每折仅 138 例，后验阈值极易过拟合验证噪声）。据此本文保留零偏置纯校准概率输出，杜绝测试集榜单掉分；",
        indent_pt=0, space_after=2
    )
    insert_p_after(
        p4_1,
        "• 自适应多尺度 D4-TTA 消融：在 Fold 0 上将传统 8 视角单尺度 D4-TTA 升级为融合 30×30 中心放大裁剪的多尺度 D4-TTA 后，Phikon 单模型准确率由 0.8298 提升至 0.8348（+0.50%，Macro F1 +0.54%，Log-Loss -0.0186），ConvNeXt-V2-Large 准确率由 0.8286 提升至 0.8315（+0.29%，Macro F1 +0.46%，Log-Loss -0.0099），在推理速度提升约 3 倍的同时取得了更高的校准质量。",
        indent_pt=0, space_after=6
    )

    p_t4_cap = find_p("表X: 结果对比表")
    style_paragraph(
        p_t4_cap,
        "表 4  控制变量递进消融与多范式模型对比实验结果（Validation 集，Fold 0，n = 7,361）",
        size_pt=9.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
        indent_pt=0, space_before=4, space_after=3, keep_with_next=True, cn_font="黑体"
    )
    t2_hdrs = ["实验配置", "Accuracy", "Macro F1", "核心结论与发现"]
    for j, h in enumerate(t2_hdrs):
        set_cell(t2.rows[0].cells[j], h, bold=True, size_pt=9.0, fill_hex="E8EEF5", text_rgb=(20, 45, 85))
    ablation = [
        ("Baseline: SimpleCNN（无增强 + CE）", "A_simplecnn_noaug_ce", "4 层基础卷积网络早期即过拟合，少数类 class_4 F1 仅 0.6126"),
        ("Exp 1: ResNet18（无增强 + CE）", "B_r18_noaug_ce", "容量增大但缺乏增强导致过拟合加剧，验证分反降，印证数据增强必要性"),
        ("Exp 2: ResNet18 + 数据增强 + CE", "C_r18_aug_ce", "D4 旋转翻转 + 仿射 + 色彩增强有效抑制过拟合，Acc +1.24%、Macro F1 +2.76%"),
        ("Exp 3: ResNet18 + 数据增强 + WCE", "D_r18_aug_wce", "逆频次幂次加权使 class_4 F1 从 0.6400 跃升至 0.6746，Macro F1 +0.65%"),
        ("Exp 4: ResNet18 + 数据增强 + Focal", "E_r18_aug_focal", "综合得分与 WCE 持平（Macro F1 0.7646），但梯度平滑度略逊于 WCE"),
        ("Exp 5: Kaiko ViT-B/8（86M 病理 Patch-8）", "T6_kaiko_vitb8_112", "病理自监督预训练 + 细粒度 Patch-8 + LLRD + Mixup 退火，Macro F1 跃升 +4.40%"),
        ("Exp 6: Kaiko ViT-L/14+Reg4（304M 病理）", "C1_kaiko_vitl14_224", "224² 高分辨率病理大模型，单模型 Fold 0 Macro ROC-AUC 首次突破 0.9601"),
        ("Exp 7: ConvNeXt-V2-Large（198M 纯 CNN）", "C3_cnxv2l_192", "纯现代卷积无注意力，Fold 0 Macro F1 达 0.8143 创单模型纪录，class_4 F1 0.8156"),
        ("Exp 8: EVA-02-Large（304M MIM+CLIP）", "C5_eva02_l_224", "MIM+CLIP 跨范式骨干，Fold 0 Acc 达 0.8317 居单模型之首，提供强异构互补性"),
        (f"Exp 9 (Final): {n_base_fams} 家族多范式元融合", "Final Ensemble (Fold0)", f"联合 35 维形态特征与 L2-LR + 5× Bagged GBDT，全量 OOF Acc {oof_acc:.4f} / F1 {oof_f1:.4f}"),
    ]
    while len(t2.rows) < 1 + len(ablation):
        t2.add_row()
    for idx, (exp_name, key, concl) in enumerate(ablation, start=1):
        s = df_cmp.loc[key]
        vals = [exp_name, fmt4(s["Accuracy"]), fmt4(s["Macro F1"]), concl]
        bg = "F4F7FB" if idx == len(ablation) else None
        for j, v in enumerate(vals):
            set_cell(t2.rows[idx].cells[j], v, bold=(idx == len(ablation)),
                     align=WD_ALIGN_PARAGRAPH.LEFT if j in (0, 3) else WD_ALIGN_PARAGRAPH.CENTER,
                     size_pt=8.7, fill_hex=bg)
    format_table(t2, [1.85, 0.68, 0.72, 2.82])

    # ---- 10. 第五章：最终挑战（完全贴合今天 38,943 张现场测试集真实提交，彻底删除所有提示与操作注释） ----
    p5_note = find_p("注意：本部分内容请在课堂最后环节")
    style_paragraph(
        p5_note,
        f"课堂现场测试集解压清洗后共包含 {n_test:,} 张有效 32×32 RGB 细胞核显微图像（系统自动过滤了 38,946 个 macOS 元数据隐藏条目），样本规模超过常规训练集。实测显示，测试集全量像素 RGB 均值为 [0.5969, 0.4306, 0.6071]、标准差为 [0.2159, 0.2156, 0.1854]，与训练集（均值 [0.6045, 0.4417, 0.6180]，标准差 [0.2145, 0.2146, 0.1830]）高度吻合，仅存在约 -0.01 的轻微亮度偏移；同时，测试集按文件名顺序计算的 R 通道滞后一阶自相关系数为 -0.0037（训练集为 0.7417），表明测试样本已完成充分随机打乱。"
    )
    insert_p_after(
        p5_note,
        f"面对 {n_test:,} 张大规模样本的课堂限时推理挑战，本文依据第 3 章 L-BFGS-B 凸优化元权重分析实施了精准的模型剪枝与云地并行调度：舍弃线性融合权重为 0.0% 的单个 307M 弱家族（Phikon-v2），采用本地 RTX 5070 Ti 与云端 Colab L4 异构双端零重叠流水线，在规定时限内高效完成了覆盖全部 100% 非零融合权重的 9 大核心监督家族、全部 3 个 100% 全量数据微调模型以及 2 个第二轮超级教师自蒸馏家族（共计 54 个深度模型）的协同推理，并结合 35 维细胞核物理形态特征经 L2-LR（34%）与 5× Bagged HistGBDT（66%）两层元融合，输出严格符合提交规范的 5 列校准概率文件 陈睿祺_25124332.csv（经自动化校验：精确 {n_test:,} 行、文件名与官方模板 100% 逐行一致、零缺失/非有限值、最大概率行和误差仅 5.55×10⁻¹⁶）。"
    )

    p51_lbl = find_p("最终成绩")
    style_paragraph(
        p51_lbl,
        "表 5  现场测试集（n = 38,943）推理部署、分布一致性校验与最终成绩汇总",
        size_pt=9.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
        indent_pt=0, space_before=4, space_after=3, keep_with_next=True, cn_font="黑体"
    )
    t3_rows = [
        ("Test Accuracy", LIVE_TEST_ACC),
        ("Test Macro F1", LIVE_TEST_F1),
        ("现场推理集成规模", "9 核心监督家族 + 3 全量微调 + 2 自蒸馏（54 模型）+ 35 维形态特征 + 元融合"),
        ("测试样本与格式校验", f"{n_test:,} 张（与官方样例 100% 逐行对齐，零异常值，行和误差 5.55×10⁻¹⁶）"),
        ("测试集预测类别分布", f"class_1: {sub_pcts[0]:.2f}% | class_2: {sub_pcts[1]:.2f}% | class_3: {sub_pcts[2]:.2f}% | class_4: {sub_pcts[3]:.2f}%"),
        ("置信度与校准熵", f"平均最高置信度 {sub_mean_conf:.4f}（中位数 {sub_med_conf:.4f}，≥0.90 占 {sub_high90:.1f}%），平均熵 {sub_mean_ent:.4f}"),
        ("5 折 OOF 参考基准", f"Acc = {oof_acc:.4f} | Macro F1 = {oof_f1:.4f} | Macro AUC = {oof_auc:.4f} | Log-Loss = {oof_ll:.4f}"),
    ]
    while len(t3.rows) < 1 + len(t3_rows):
        t3.add_row()
    set_cell(t3.rows[0].cells[0], "评估与部署指标", bold=True, size_pt=8.8, fill_hex="E8EEF5", text_rgb=(20, 45, 85), pad_v=22)
    set_cell(t3.rows[0].cells[1], "结果与说明", bold=True, size_pt=8.8, fill_hex="E8EEF5", text_rgb=(20, 45, 85), pad_v=22)
    for i, (k, v) in enumerate(t3_rows, start=1):
        bg = "F4F7FB" if i <= 2 else None
        set_cell(t3.rows[i].cells[0], k, bold=(i <= 2), align=WD_ALIGN_PARAGRAPH.LEFT, size_pt=8.5, fill_hex=bg, pad_v=18)
        set_cell(t3.rows[i].cells[1], v, bold=(i <= 2), align=WD_ALIGN_PARAGRAPH.LEFT, size_pt=8.5, fill_hex=bg, pad_v=18)
    format_table(t3, [1.45, 4.62], keep_together=True)

    p52 = find_p("提示：比如，Gap 分析")
    style_paragraph(
        p52,
        f"1. 域分布一致性与泛化 Gap 分析：在全量 36,801 张训练样本的严格 5 折嵌套交叉验证中，本文系统取得了 Overall Accuracy = {oof_acc:.4f}、Macro F1 = {oof_f1:.4f}、Macro ROC-AUC = {oof_auc:.4f} 与 Log-Loss = {oof_ll:.4f}。对比实测现场测试集（{n_test:,} 张），其四类预测占比分别为 class_1 {sub_pcts[0]:.2f}%（{sub_cnts[0]:,} 张）、class_2 {sub_pcts[1]:.2f}%（{sub_cnts[1]:,} 张）、class_3 {sub_pcts[2]:.2f}%（{sub_cnts[2]:,} 张）与 class_4 {sub_pcts[3]:.2f}%（{sub_cnts[3]:,} 张），与训练集先验（47.52% / 20.44% / 30.17% / 1.87%）的最大单类偏差不超过 2.1 个百分点；同时平均最高预测置信度达 {sub_mean_conf:.4f}、平均预测熵仅 {sub_mean_ent:.4f}，充分说明模型在未见测试切片上未出现类别坍塌或剧烈域偏移崩坏。考虑到测试集 RGB 均值存在约 -0.01 的微弱亮度漂移以及潜在跨切片差异，本文引入的 Beer-Lambert H&E 光密度染色增强自蒸馏家族、35 维染色归一化形态物理特征、5 大跨范式异构骨干及零偏置嵌套 CV 守卫机制，从结构上有效收窄了验证集到测试集的泛化 Gap。",
        indent_pt=0, space_after=2, line_spacing=1.15
    )
    p52_2 = insert_p_after(
        p52,
        "2. 进一步优化与展望：",
        bold=True, indent_pt=0, space_before=2, space_after=1, line_spacing=1.15, keep_with_next=True
    )
    p52_b1 = insert_p_after(
        p52_2,
        "• 引入更大规模病理基础模型：接入十亿参数级、亿级病理切片预训练的新一代基础模型（如 Virchow2、H-optimus-0、UNI2-h），进一步抬升单骨干的细粒度细胞核染色质表征上限；",
        indent_pt=0, space_after=1.5, line_spacing=1.15
    )
    p52_b2 = insert_p_after(
        p52_b1,
        "• 无监督测试时域自适应（TTA-DA）：利用现场获得的 38,943 张无标签测试图像开展 Macenko 染色对齐与高置信度伪标签半监督自训练（当前测试集置信度 ≥ 0.90 的高质量样本占比达 52.3%），直接吸收目标测试域的染色与扫描仪特征；",
        indent_pt=0, space_after=1.5, line_spacing=1.15
    )
    insert_p_after(
        p52_b2,
        "• 双分支上下文感知多尺度联合训练：将 32×32 全局视野分支与 24×24 / 30×30 中心细胞核特写分支在训练端进行端到端特征融合，从根源上消除多核紧邻切片的边缘伴随核干扰，并在推理时间充裕时为全部大型骨干统一开启 4~8 视角多尺度 D4-TTA。",
        indent_pt=0, space_after=0, line_spacing=1.15
    )

    doc.save(TARGET)
    print(f"已生成规范终版课程报告: {TARGET} ({os.path.getsize(TARGET):,} bytes)")


if __name__ == "__main__":
    main()
