"""Build classic, restrained Academic Presentation PPTX (12 slides, 16:9, pure white canvas,
academic three-line tables, zero flashy cards/emojis, step-by-step principle clarity)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

from config import DELIVERABLES_DIR, FIGURES_DIR, OUTPUTS_DIR

# Classic University Academic Palette (Restrained & Clean)
C_PRIMARY = RGBColor(0x1F, 0x3A, 0x60)   # Academic Deep Blue
C_SUBTLE = RGBColor(0xED, 0xF2, 0xF8)    # Very Soft Academic Tint
C_TEXT = RGBColor(0x1F, 0x29, 0x37)      # Charcoal Black
C_MUTED = RGBColor(0x5A, 0x65, 0x77)     # Neutral Slate Gray
C_RULE = RGBColor(0xCB, 0xD5, 0xE1)      # Thin Divider Gray
C_ACCENT = RGBColor(0xB8, 0x3B, 0x3B)    # Muted Academic Brick Red (sparingly for winner/emphasis)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_ROW_ALT = RGBColor(0xF8, 0xFA, 0xFC)

FONT_CN = "Microsoft YaHei"


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def set_white_bg(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = C_WHITE


def add_line_rect(slide, x, y, w, h, color: RGBColor):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    return shp


def add_box(slide, x, y, w, h, fill: RGBColor = C_WHITE, border: RGBColor | None = C_RULE, lw: float = 0.75):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is not None:
        shp.line.color.rgb = border
        shp.line.width = Pt(lw)
    else:
        shp.line.fill.background()
    return shp


def add_text(slide, x, y, w, h, text: str = "", size: float = 13.5, bold: bool = False,
             color: RGBColor = C_TEXT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_CN
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_academic_bullets(slide, x, y, w, h, items: list[tuple[str, str]], size: float = 12.8, space_after: float = 10.0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.28
        r0 = p.add_run()
        r0.text = "▪  "
        r0.font.name = FONT_CN
        r0.font.size = Pt(size - 1.5)
        r0.font.color.rgb = C_PRIMARY
        if lead:
            r1 = p.add_run()
            r1.text = lead + "："
            r1.font.name = FONT_CN
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = C_TEXT
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_CN
        r2.font.size = Pt(size)
        r2.font.color.rgb = C_MUTED


def add_header(slide, section: str, title: str, page: int, total: int = 12, speaker: str = "") -> None:
    set_white_bg(slide)
    # Thin classic top accent bar
    add_line_rect(slide, 0, 0, 13.333, 0.06, C_PRIMARY)

    # Breadcrumb + title
    add_text(slide, 0.65, 0.22, 6.0, 0.26, section, size=10.0, bold=True, color=C_MUTED)
    add_text(slide, 0.65, 0.46, 11.8, 0.46, title, size=21.0, bold=True, color=C_PRIMARY)
    add_line_rect(slide, 0.65, 0.96, 12.03, 0.018, C_PRIMARY)

    # Clean academic footer
    add_line_rect(slide, 0.65, 7.04, 12.03, 0.01, C_RULE)
    foot = "自然语言处理课程项目汇报  |  中文医疗问询意图识别与智能分诊原型"
    if speaker:
        foot += f"  （{speaker}）"
    add_text(slide, 0.65, 7.10, 10.2, 0.28, foot, size=9.0, color=C_MUTED)
    add_text(slide, 11.4, 7.10, 1.28, 0.28, f"{page} / {total}", size=9.2, bold=True, color=C_PRIMARY, align=PP_ALIGN.RIGHT)


def add_picture_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float) -> None:
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if ratio > (max_w / max_h):
        w, h = max_w, max_w / ratio
    else:
        h, w = max_h, max_h * ratio
    slide.shapes.add_picture(str(img_path), Inches(x + (max_w - w) / 2), Inches(y + (max_h - h) / 2), width=Inches(w), height=Inches(h))


def set_cell_borders(cell, top: tuple[str, int] | None = None, bottom: tuple[str, int] | None = None) -> None:
    """Apply clean three-line academic borders (no vertical gridlines) to a PPTX table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tcPr.find(f"{{{tcPr.nsmap['a']}}}{tag[2:]}")
        if old is not None:
            tcPr.remove(old)
    # Remove left & right borders
    tcPr.append(parse_xml(f'<a:lnL {nsdecls("a")} w="0"><a:noFill/></a:lnL>'))
    tcPr.append(parse_xml(f'<a:lnR {nsdecls("a")} w="0"><a:noFill/></a:lnR>'))
    if top:
        tcPr.append(parse_xml(f'<a:lnT {nsdecls("a")} w="{top[1]}"><a:solidFill><a:srgbClr val="{top[0]}"/></a:solidFill></a:lnT>'))
    else:
        tcPr.append(parse_xml(f'<a:lnT {nsdecls("a")} w="0"><a:noFill/></a:lnT>'))
    if bottom:
        tcPr.append(parse_xml(f'<a:lnB {nsdecls("a")} w="{bottom[1]}"><a:solidFill><a:srgbClr val="{bottom[0]}"/></a:solidFill></a:lnB>'))
    else:
        tcPr.append(parse_xml(f'<a:lnB {nsdecls("a")} w="0"><a:noFill/></a:lnB>'))


def add_three_line_table(slide, x, y, w, h, headers: list[str], rows: list[list[str]], col_widths: list[float],
                         highlight_row: int | None = None, font_size: float = 10.5, left_cols: set[int] | None = None):
    lcols = left_cols if left_cols is not None else {0}
    tbl_shp = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shp.table
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)

    # Header row
    for j, ht in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_SUBTLE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_cell_borders(cell, top=("1F3A60", 19050), bottom=("1F3A60", 12700))
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j in lcols else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = ht
        r.font.name = FONT_CN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_PRIMARY

    n_rows = len(rows)
    for i, rdata in enumerate(rows):
        is_last = (i == n_rows - 1)
        hl = (highlight_row is not None and i == highlight_row)
        bg = C_ROW_ALT if (hl or i % 2 == 1) else C_WHITE
        for j, val in enumerate(rdata):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            set_cell_borders(cell, bottom=("1F3A60", 19050) if is_last else ("E2E8F0", 6350))
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j in lcols else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_CN
            r.font.size = Pt(font_size - 0.3)
            r.font.bold = hl or (j == 0)
            r.font.color.rgb = C_ACCENT if (hl and j in {0, 2, 3}) else C_TEXT
    return tbl_shp


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build_pptx() -> None:
    res = load_json(OUTPUTS_DIR / "results.json")
    m_rule = res["models"]["rule"]
    m_lr = res["models"]["tfidf_lr"]
    m_med = res["models"]["medbert"]
    err = res["medbert_error_summary"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 12

    # =========================================================================
    # P1: Restrained Classic White Academic Cover
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_white_bg(s1)
    add_line_rect(s1, 0, 0, 13.333, 0.14, C_PRIMARY)
    add_line_rect(s1, 0, 7.36, 13.333, 0.14, C_PRIMARY)
    add_line_rect(s1, 1.15, 2.02, 11.03, 0.03, C_PRIMARY)
    add_line_rect(s1, 1.15, 4.46, 11.03, 0.015, C_RULE)

    add_text(s1, 1.15, 1.45, 11.03, 0.42, "自然语言处理（Natural Language Processing）课程项目汇报", size=14.5, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s1, 1.15, 2.38, 11.03, 1.05, "中文医疗问询意图识别与智能分诊原型系统", size=34, bold=True, color=C_PRIMARY, align=PP_ALIGN.CENTER)
    add_text(s1, 1.15, 3.48, 11.03, 0.72, "基于 CBLUE KUAKE-QIC 基准的三代 NLP 方法对比与可解释演示实现", size=16.0, color=C_MUTED, align=PP_ALIGN.CENTER)

    add_text(s1, 1.15, 4.92, 11.03, 0.42, "汇报小组（3人一组）：[成员1姓名]   [成员2姓名]   [成员3姓名]", size=14.5, bold=True, color=C_TEXT, align=PP_ALIGN.CENTER)
    add_text(s1, 1.15, 5.48, 11.03, 0.40, "任课教师：冷元博 老师    |    汇报日期：2026 年 12 月 25 日（15 分钟）", size=13.0, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_notes(s1, "冷老师、各位同学大家好！我们小组汇报的课程项目题目是《中文医疗问询意图识别与智能分诊原型系统》。本项目针对在线看病提问场景，基于真实公开的 CBLUE 医疗基准语料，对比实现了三代自然语言处理方法，并构建了一个可直接运行、原理透明的本地智能分诊演示原型。汇报总计 15 分钟，下面由我们三人分工展示。")

    # =========================================================================
    # P2: Outline & Division (Strictly aligned with template)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "目录  |  OUTLINE", "汇报提纲与小组分工安排（15 分钟）", 2, TOTAL)

    outline_rows = [
        ["一、项目意义", "P3 – P4", "约 3 分钟", "成员 A", "在线医疗问询分诊背景、同病异意痛点与项目目标"],
        ["二、数据介绍", "P5 – P6", "约 3 分钟", "成员 A", "CBLUE KUAKE-QIC 来源、零泄漏三集划分与分布特征"],
        ["三、初步分析与演示", "P7 – P10", "约 6 分钟", "成员 B / C", "三代 NLP 原理图解、测试集对比与原型系统现场演示"],
        ["四、预期结果", "P11 – P12", "约 3 分钟", "成员 C", "混淆矩阵误差剖析、实际落地优化路径与工作总结"],
    ]
    add_three_line_table(
        s2, 0.65, 1.55, 12.03, 3.35,
        ["汇报章节", "页码", "预计时长", "主讲成员", "核心内容概述"],
        outline_rows,
        [2.35, 1.35, 1.45, 1.50, 5.38],
        font_size=12.0,
        left_cols={0, 4},
    )

    add_box(s2, 0.65, 5.35, 12.03, 1.25, fill=C_SUBTLE, border=None)
    add_line_rect(s2, 0.65, 5.35, 0.07, 1.25, C_PRIMARY)
    add_text(s2, 0.92, 5.48, 11.5, 0.34, "项目主线说明", size=13.0, bold=True, color=C_PRIMARY)
    add_text(s2, 0.92, 5.84, 11.5, 0.66, "围绕“提出实际问题 → 规范数据审计 → 拆解三代 NLP 方法原理 → 量化实验对比与原型现场演示 → 误差归因与后续改进”形成完整闭环，确保方法原理清晰易懂、实验结论可复现。", size=12.0, color=C_TEXT)
    add_notes(s2, "我们的汇报严格按照课程项目模板分为四个部分：项目意义、数据介绍、初步分析与系统演示、以及预期结果。成员 A 负责前两部分，成员 B 负责讲解三代 NLP 方法的原理图解与量化对比，成员 C 负责现场打开原型系统演示、做误差剖析并总结。")

    # =========================================================================
    # P3: Section 1 - Background & Task Definition
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "一、项目意义", "应用背景与任务定义：从“关键词检索”走向“意图理解”", 3, TOTAL, "主讲：成员 A")

    add_text(s3, 0.65, 1.18, 12.0, 0.34, "1. 现实需求：患者口语提问多样，同一疾病词背后对应完全不同的临床服务路由", size=13.8, bold=True, color=C_PRIMARY)
    add_academic_bullets(s3, 0.65, 1.60, 12.0, 1.75, [
        ("在线医疗问询激增", "公众在搜索引擎与问诊平台输入的健康提问多为简短口语句子，缺乏规范医学术语结构。"),
        ("精准意图的工程价值", "仅匹配病名无法区分用户真实诉求；准确识别 11 类细粒度意图，可将请求精准分流至科普、导诊、用药禁忌或费用查询模块，亦可作为医疗大模型（RAG）的前置路由底座。"),
    ], size=12.5, space_after=8)

    add_text(s3, 0.65, 3.45, 12.0, 0.34, "2. 任务定义：输入单条中文医疗问询文本 → 输出 11 类临床意图及对应导诊路由（典型示例）", size=13.8, bold=True, color=C_PRIMARY)
    add_three_line_table(
        s3, 0.65, 3.88, 12.03, 2.85,
        ["真实患者提问示例", "真实意图类别", "对应的下游医疗服务模块"],
        [
            ["关于肾结石的症状一般会有什么啊？", "疾病表述", "权威疾病百科与症状科普卡片"],
            ["输卵管堵塞造成不孕是怎么造成呢？", "病因分析", "发病机制与诱因科普解析"],
            ["成都哪家医院治疗尖锐湿疣公认最好", "就医建议", "医院专科推荐与挂号科室导诊"],
            ["贵阳治脑萎缩医院做ct检查多少钱", "医疗费用", "诊疗价格参考与医保报销查询"],
            ["治疗失眠的中药喝了可以同时吃安眠药吗", "注意事项", "用药相互作用与饮食禁忌提醒"],
        ],
        [5.55, 2.15, 4.33],
        font_size=11.0,
        left_cols={0, 2},
    )
    add_notes(s3, "第一部分阐述项目意义。现实中患者上网查病很少输入标准病名，而且即便围绕同一个疾病，不同用户的诉求完全不同。下方表格列举了 5 条真实患者提问：从问症状、问病因到找医院、查费用、问用药禁忌，分别对应截然不同的下游业务模块。因此，医疗问询意图识别是智能导诊系统最核心的第一道入口。")

    # =========================================================================
    # P4: Section 1 - Challenges & Technical Route
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "一、项目意义", "任务核心难点与项目研究路线", 4, TOTAL, "主讲：成员 A")

    # Left: 3 core NLP challenges
    add_box(s4, 0.65, 1.22, 5.75, 5.45, fill=C_WHITE, border=C_RULE)
    add_line_rect(s4, 0.65, 1.22, 5.75, 0.05, C_PRIMARY)
    add_text(s4, 0.90, 1.44, 5.25, 0.38, "中文医疗短文本的三项主要难点", size=14.8, bold=True, color=C_PRIMARY)
    add_academic_bullets(s4, 0.88, 2.00, 5.30, 4.45, [
        ("短句稀疏与口语噪声", "问询中位长度仅 12 字，信息高度压缩，且常见错别字（如“胃媳肉”）及中英缩写（CT、IgG、hcg），通用分词器易切碎医学专有名词。"),
        ("长尾类别显著不平衡", "11 类意图样本量差异悬殊，高频类样本数是低频专业类的 14 倍以上，需兼顾整体准确率与小类识别效果。"),
        ("表面词汇重叠的语义歧义", "如“什么原因”可同时出现在“病情诊断”和“病因分析”中，“3度”既可能是数值指标也可能是手术背景，仅靠字面关键词难以分辨。"),
    ], size=12.4, space_after=15)

    # Right: Project technical route
    add_box(s4, 6.68, 1.22, 6.00, 5.45, fill=C_SUBTLE, border=C_RULE)
    add_line_rect(s4, 6.68, 1.22, 6.00, 0.05, C_PRIMARY)
    add_text(s4, 6.94, 1.44, 5.48, 0.38, "本项目采用的三代递进方案与原型落地方案", size=14.8, bold=True, color=C_PRIMARY)
    add_academic_bullets(s4, 6.92, 2.00, 5.52, 4.45, [
        ("第 1 代：关键词规则匹配", "利用 jieba 分词与卡方统计构建 11 类特征词典，建立透明可解释的规则基线。"),
        ("第 2 代：字级 TF-IDF + 逻辑回归", "采用免分词 1–3 字切片特征克服错别字，结合类别加权逻辑回归实现高效统计分类。"),
        ("第 3 代：MedBERT 医学预训练模型", "基于 6.5 亿字临床语料预训练的中文医学模型微调，通过自注意力建模整句医学语义。"),
        ("原理透明的本地交互演示原型", "持久化保存 3 套模型，搭建本地 Web 系统，直观展示实时分诊、中间特征依据与三代方法对照。"),
    ], size=12.2, space_after=13)
    add_notes(s4, "这项任务在 NLP 上有三个典型难点：第一是句子极短且口语错别字多；第二是 11 个类别样本量相差 14 倍以上；第三是字面词汇高度重叠，容易产生语义歧义。为此，我们设计了“关键词规则 → 字级 TF-IDF 逻辑回归 → MedBERT 医学模型”三代递进的技术路线，并把三套模型全部封装到本地原型系统中方便现场验证。")

    # =========================================================================
    # P5: Section 2 - Dataset Source & Leak-Free Split
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "二、数据介绍", "数据来源（CBLUE KUAKE-QIC）与防泄漏三集划分", 5, TOTAL, "主讲：成员 A")

    add_academic_bullets(s5, 0.65, 1.18, 12.03, 1.35, [
        ("权威公开来源", "采用中文生物医学自然语言理解评测基准 CBLUE（ACL 2022）中的 KUAKE-QIC 医疗搜索意图数据集，原始标注源自真实医疗搜索日志。"),
        ("自动化数据质量审计", "对全部 8,886 条有标注样本执行空值、非法标签、集内重复与跨集重复核查，各项异常数均为 0，数据洁净度高。"),
    ], size=12.6, space_after=7)

    add_three_line_table(
        s5, 0.65, 2.68, 12.03, 2.55,
        ["数据子集", "来源与划分方式", "样本量", "占比", "字符长度(均值/中位)", "在本项目中的职责"],
        [
            ["训练集 (Train)", "官方 Train 分层抽样 85%", "5,891 条", "66.3%", "13.8 / 11.0 字", "构建词典、拟合 TF-IDF 与微调模型参数"],
            ["验证集 (Val)", "官方 Train 分层抽样 15%", "1,040 条", "11.7%", "13.9 / 11.0 字", "超参数选择（C 值）与早停轮次判定"],
            ["锁定测试集 (Test)", "官方 Dev 全量严格锁定", "1,955 条", "22.0%", "16.2 / 14.0 字", "全程不可见，用于三代方法统一公平评测"],
        ],
        [2.20, 2.65, 1.25, 0.95, 1.85, 3.13],
        highlight_row=2,
        font_size=10.8,
        left_cols={0, 1, 5},
    )

    add_box(s5, 0.65, 5.52, 12.03, 1.22, fill=C_SUBTLE, border=None)
    add_line_rect(s5, 0.65, 5.52, 0.07, 1.22, C_PRIMARY)
    add_text(s5, 0.90, 5.64, 11.55, 0.34, "方法论严谨性说明：为何锁定官方 Dev 作为测试集？", size=12.5, bold=True, color=C_PRIMARY)
    add_text(s5, 0.90, 6.00, 11.55, 0.64, "CBLUE 官方 Test 集用于线上榜单提交，未公开标注答案。若直接用官方 Dev 既调参选模型又汇报最终成绩，会引入测试集信息泄漏。本研究从官方 Train 分层切出 15% 作为验证集，将官方 Dev 完整隔离为最终测试集，确保评测结果客观无水分。", size=11.5, color=C_TEXT)
    add_notes(s5, "第二部分介绍数据。我们采用 ACL 2022 发布的中文医学权威基准 CBLUE 中的 KUAKE-QIC 语料，共 8,886 条人工标注样本，经审计空值和跨集重复均为 0。需要特别说明的是，官方 Test 未公开标签，为了避免用官方 Dev 调参造成数据泄漏，我们从官方 Train 中分层切出 15% 作为验证集，将官方 Dev 1,955 条严格锁定为最终测试集。")

    # =========================================================================
    # P6: Section 2 - Data Distribution EDA (fig01)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "二、数据介绍", "数据分布特征：长尾类别不平衡与短文本长度分布", 6, TOTAL, "主讲：成员 A")

    add_picture_fit(s6, FIGURES_DIR / "fig01_data_overview.png", 0.65, 1.08, 12.03, 4.45)

    add_box(s6, 0.65, 5.66, 12.03, 1.22, fill=C_SUBTLE, border=None)
    add_line_rect(s6, 0.65, 5.66, 0.07, 1.22, C_PRIMARY)
    add_academic_bullets(s6, 0.88, 5.74, 11.6, 1.08, [
        ("类别不平衡决定评测指标", "“治疗方案”(27.3%) 与“其他”(22.6%) 占全集一半，而“指标解读”(1.9%)、“病因分析”(2.0%) 占比极低（最大/最小比 14.4×），因此需同时采用 Accuracy 与 11 类等权的 Macro-F1 进行评价。"),
        ("短句分布指导序列长度设置", "问询平均仅 14.3 字（99% 不超过 52 字），故深度模型统一设置最大长度 max_len=96 即可无损覆盖绝大部分样本。"),
    ], size=11.2, space_after=4)
    add_notes(s6, "图 1 给出了数据的两个核心分布特征。左图可以看到 11 个意图呈明显长尾分布，头两类占一半，尾类不足 2%，因此我们不能只看总体准确率，必须同时汇报 11 类平等平均的 Macro-F1。右图显示提问非常短，平均 14.3 个字，99% 不超过 52 字，所以后面 MedBERT 设最大长度 96 就足够完整保留整句信息。下面请 B 同学拆解三代方法原理与实验结果。")

    # =========================================================================
    # P7: Section 3 - Step-by-Step Principle Walkthrough (fig02 — Core Clarity Slide!)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "三、初步分析", "核心原理解析：以同一真实病例看懂三代 NLP 方法工作机制", 7, TOTAL, "主讲：成员 B")

    add_picture_fit(s7, FIGURES_DIR / "fig02_method_principles.png", 0.55, 1.04, 12.23, 5.45)

    add_text(s7, 0.65, 6.56, 12.03, 0.38, "原理演进主线：从“孤立词查表”（方法 1）→“局部字片段线性加权”（方法 2）→“医学知识预训练 + 整句上下文自注意力编码”（方法 3）。", size=11.6, bold=True, color=C_PRIMARY, align=PP_ALIGN.CENTER)
    add_notes(s7, "这一页是我们最核心的原理图解。我们直接用测试集里同一句真实患者提问——“我是半月膜损伤3度需要手术吗”（真实标签：治疗方案）——来看三种方法内部是怎么一步步得出结论的。第一行是方法 1 关键词规则：先用 jieba 分词，再去查 11 张卡方词表，结果它只命中了一个“度”字，就被误导判成了指标解读。第二行是方法 2 TF-IDF 加逻辑回归：它不依赖分词，直接把句子切成 1 到 3 个字的片段算重要度做线性加权，虽然不怕错别字、速度极快，但它只看局部片段，高权重分散在“膜、吗、我、要”几个孤立字上，缺少整句关联，误判成了其他。第三行是方法 3 MedBERT：它预先在 6.5 亿字医学文本上学懂了医学常识，再通过多层自注意力把“半月膜损伤”和后面的核心问句“需要手术吗”联系起来，以 93.2% 的高置信度准确判成了治疗方案。")

    # =========================================================================
    # P8: Section 3 - Core Quantitative Benchmark (fig03 + Three-Line Table)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "三、初步分析", "核心实验对比：三代方法在锁定测试集（n = 1,955）上的表现", 8, TOTAL, "主讲：成员 B")

    add_picture_fit(s8, FIGURES_DIR / "fig03_model_comparison.png", 0.55, 1.10, 7.25, 5.65)

    add_text(s8, 8.05, 1.18, 4.65, 0.34, "表 1  锁定测试集核心指标与端到端延迟", size=11.8, bold=True, color=C_PRIMARY)
    add_three_line_table(
        s8, 8.05, 1.56, 4.65, 2.25,
        ["方法", "Acc", "Macro-F1", "延迟(ms)"],
        [
            ["关键词规则", f"{m_rule['accuracy']*100:.2f}%", f"{m_rule['macro_f1']*100:.2f}%", f"{m_rule['e2e_ms_per_query']:.4f}"],
            ["TF-IDF+LR", f"{m_lr['accuracy']*100:.2f}%", f"{m_lr['macro_f1']*100:.2f}%", f"{m_lr['e2e_ms_per_query']:.4f}"],
            ["MedBERT", f"{m_med['accuracy']*100:.2f}%", f"{m_med['macro_f1']*100:.2f}%", f"{m_med['e2e_ms_per_query']:.4f}"],
        ],
        [1.35, 1.05, 1.15, 1.10],
        highlight_row=2,
        font_size=10.2,
    )

    add_box(s8, 8.05, 4.08, 4.65, 2.70, fill=C_SUBTLE, border=None)
    add_line_rect(s8, 8.05, 4.08, 0.06, 2.70, C_PRIMARY)
    add_text(s8, 8.26, 4.20, 4.30, 0.34, "实验结果分析", size=13.0, bold=True, color=C_PRIMARY)
    add_academic_bullets(s8, 8.24, 4.60, 4.35, 2.08, [
        ("规则 → 机器学习", "准确率提升 +12.38pp，Macro-F1 提升 +16.14pp；免分词字特征使端到端单条耗时低至 0.0123 ms。"),
        ("机器学习 → MedBERT", "准确率进一步跃升至 81.23%（+5.37pp），Macro-F1 达 77.44%，批量推理仍低于 1 ms。"),
    ], size=11.0, space_after=8)
    add_notes(s8, "这张图和右表汇总了三代方法在 1,955 条锁定测试集上的定量评测结果。从关键词规则到字级 TF-IDF 逻辑回归，准确率提升 12.4 个百分点，Macro-F1 暴涨 16.1 个百分点，且单条端到端耗时只要 0.012 毫秒；进一步升级到 MedBERT 医学模型后，总体准确率达到 81.23%，Macro-F1 达到 77.44%，验证集更是达到 82.61%。")

    # =========================================================================
    # P9: Section 3 - Per-Class Breakdown & Typical Cases (fig04)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "三、初步分析", "细粒度类别分析与典型测试病例对照", 9, TOTAL, "主讲：成员 B")

    add_picture_fit(s9, FIGURES_DIR / "fig04_per_class_f1.png", 0.55, 1.08, 6.70, 5.75)

    add_text(s9, 7.45, 1.14, 5.23, 0.34, "表 2  测试集典型难例对照（MedBERT 纠正前两代误判）", size=11.2, bold=True, color=C_PRIMARY)
    add_three_line_table(
        s9, 7.45, 1.52, 5.23, 3.45,
        ["真实问询", "规则/LR", "MedBERT"],
        [
            ["我是半月膜损伤3度需要手术吗", "指标/其他", "治疗方案"],
            ["近视眼激光治疗有后遗症吗？", "疾病/疾病", "后果表述"],
            ["孩子感冒了怎么会喘息呀？", "治疗/治疗", "病情诊断"],
            ["腿抽筋的原因是什么?", "病因/病因", "病情诊断"],
            ["忧郁症的表现及注意点", "疾病/疾病", "注意事项"],
        ],
        [2.78, 1.25, 1.20],
        font_size=9.5,
        left_cols={0},
    )

    add_box(s9, 7.45, 5.18, 5.23, 1.62, fill=C_SUBTLE, border=None)
    add_line_rect(s9, 7.45, 5.18, 0.06, 1.62, C_PRIMARY)
    add_academic_bullets(s9, 7.64, 5.28, 4.92, 1.44, [
        ("强显性词类", "“医疗费用”达 99.0%，“治疗方案”、“就医建议”均超 90%。"),
        ("语境推理增量显著", "在“注意事项”(+13.5pp)、“疾病表述”(+9.1pp) 与“后果表述”(+7.4pp) 上，MedBERT 显著拉开传统模型。"),
    ], size=10.8, space_after=6)
    add_notes(s9, "将 11 个类别拆开分析：左图表明像医疗费用这种强触发词类别，传统模型和 MedBERT 都很高（MedBERT 达 99%）；而在需要结合上下文判断的注意事项、疾病表述、后果表述上，MedBERT 领先 7 到 13 个百分点。右表列出了 5 个真实测试病例，直观看到规则和逻辑回归为何被表面词误导，而 MedBERT 能够准确抓住核心临床诉求。下面请 C 同学现场演示原型系统。")

    # =========================================================================
    # P10: Section 3 - Prototype System Live Demo (fig06)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "三、初步分析 · 原型系统演示", "本地智能分诊原型系统界面与现场演示", 10, TOTAL, "主讲：成员 C")

    add_picture_fit(s10, FIGURES_DIR / "fig06_demo_interface.png", 0.65, 1.04, 12.03, 5.05)

    add_box(s10, 0.65, 6.20, 12.03, 0.72, fill=C_SUBTLE, border=None)
    add_line_rect(s10, 0.65, 6.20, 0.06, 0.72, C_PRIMARY)
    add_text(s10, 0.88, 6.28, 11.6, 0.56, "演示说明：运行根目录「启动演示系统.bat」自动打开本地浏览器（http://127.0.0.1:8000），离线加载三套已保存权重，实时输出导诊路由、Top-4 概率、逐字遮挡重要度及三种方法的中间判别依据对照。", size=11.0, color=C_TEXT, valign=MSO_ANCHOR.MIDDLE)
    add_notes(s10, "【现场演示环节，约 2 分钟】这是我们搭建的本地智能分诊原型系统界面。现在切换至浏览器进行实时演示：首先点击默认病例“我是半月膜损伤3度需要手术吗”，大家可以在页面下方对照表里清楚看到：方法 1 命中了“度”所以误判指标解读，方法 2 的字片段权重分散判成了其他，而方法 3 MedBERT 的逐字遮挡热力图清晰标出了“手术”二字，以 93.2% 置信度准确判为治疗方案并推荐了对应导诊模块。下面也请冷老师或同学现场输入任意医疗问题进行实测。")

    # =========================================================================
    # P11: Section 4 - Error Diagnosis & Confusion Matrix (fig05)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "四、预期结果", f"误差诊断：10 类明确意图分离度高，{err['other_involved_share']*100:.1f}% 误差集中于“其他”类", 11, TOTAL, "主讲：成员 C")

    add_picture_fit(s11, FIGURES_DIR / "fig05_confusion_matrix.png", 0.55, 1.06, 6.65, 5.82)

    add_text(s11, 7.45, 1.16, 5.23, 0.36, "混淆矩阵关键发现与误差归因", size=14.2, bold=True, color=C_PRIMARY)
    add_box(s11, 7.45, 1.60, 5.23, 1.24, fill=C_SUBTLE, border=None)
    add_line_rect(s11, 7.45, 1.60, 0.06, 1.24, C_ACCENT)
    add_text(s11, 7.68, 1.72, 4.88, 1.02, f"核心量化定位：1,955 条测试样本共误判 {err['total_errors']} 条，其中 {err['other_involved_errors']} 条（占 {err['other_involved_share']*100:.1f}%）发生于最右列与最底行——即开放兜底类“其他”的双向混淆。", size=11.5, bold=True, color=C_TEXT)

    add_academic_bullets(s11, 7.45, 3.05, 5.23, 3.75, [
        ("明确临床意图表现扎实", "“医疗费用”召回率达 100%（50/50），“就医建议”96%，“注意事项”91%，“治疗方案”90%，“病情诊断”89%。"),
        ("误差根因 1：开放类边界模糊", "如“水痘第三天可以洗澡”原标为“其他”，模型判为“注意事项”在临床导诊语义上具备合理性，说明部分误差受限于人工标注边界。"),
        ("误差根因 2：单标签难以覆盖复合问询", "部分患者一句同时询问两类诉求（如“手术去哪好，花费多少”），强制单选必然导致二选一错判。"),
    ], size=11.6, space_after=12)
    add_notes(s11, "第四部分汇报误差诊断与预期改进。图 5 是 MedBERT 在锁定测试集上的混淆矩阵。可以看到 10 个明确医疗意图的召回率非常高：医疗费用 100% 全对，就医建议 96%，注意事项 91%，治疗方案 90%。全部 367 条错例中，有 73.8% 集中发生在与开放类“其他”的边界混淆上，另一部分则来自患者一句话同时包含两个意图的复合问询。")

    # =========================================================================
    # P12: Section 4 - Improvements, Summary & Q&A
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "四、预期结果", "后续改进路径与项目总结", 12, TOTAL, "主讲：成员 C")

    add_text(s12, 0.65, 1.18, 12.03, 0.36, "1. 面向实际医疗平台的三项预期优化方向", size=14.2, bold=True, color=C_PRIMARY)
    add_three_line_table(
        s12, 0.65, 1.60, 12.03, 2.45,
        ["优化方向", "针对的实证问题", "具体改进机制与预期收益"],
        [
            ["快慢双模型级联路由", "CPU 轻量模型 0.012ms vs GPU 模型 0.70ms", "高置信强词查询由字级 LR 直出，难句路由至 MedBERT，预期降本 60%+"],
            ["“其他”类解耦与双意图输出", "73.8% 误判集中于“其他”类与复合问询", "改为 10 类明确分类 + 低置信拒识，Top-2 均高时并列推送双意图卡片"],
            ["衔接医疗大模型（RAG）", "单轮分诊后需生成规范专业回复", "以本系统作为毫秒级前置意图路由器，按意图检索权威医学库抑制幻觉"],
        ],
        [2.75, 3.65, 5.63],
        font_size=10.8,
        left_cols={0, 1, 2},
    )

    add_text(s12, 0.65, 4.30, 12.03, 0.36, "2. 项目工作总结", size=14.2, bold=True, color=C_PRIMARY)
    add_academic_bullets(s12, 0.65, 4.72, 12.03, 1.45, [
        ("规范实证闭环", "基于 CBLUE 8,886 条真实问询构建零泄漏三集评测协议，清晰验证三代 NLP 方法从 63.48% → 75.86% → 81.23% 的准确率跃升。"),
        ("原理透明可演示", "落地可离线运行的本地分诊原型系统，支持实时展示各代方法的中间特征依据与逐字遮挡解释，完整支持跨电脑一键共享部署。"),
    ], size=12.0, space_after=8)

    add_line_rect(s12, 0.65, 6.26, 12.03, 0.015, C_PRIMARY)
    add_text(s12, 0.65, 6.40, 12.03, 0.44, "汇报完毕，感谢冷元博老师与各位同学聆听！敬请批评指正（Q & A）", size=15.0, bold=True, color=C_PRIMARY, align=PP_ALIGN.CENTER)
    add_notes(s12, "最后总结我们的三项后续预期改进：一是用字级逻辑回归和 MedBERT 做快慢级联分流节省算力；二是针对 73.8% 的误差源把“其他”类解耦为置信度拒识并支持复合双意图展示；三是作为前置路由器衔接医疗大模型 RAG。以上就是我们小组的全部汇报，感谢冷老师和各位同学的聆听，欢迎提问指正！")

    out_path = DELIVERABLES_DIR / "课程项目展示.pptx"
    prs.save(str(out_path))
    print(f"[PPTX] Saved classic academic 12-slide presentation to {out_path}")


if __name__ == "__main__":
    build_pptx()
