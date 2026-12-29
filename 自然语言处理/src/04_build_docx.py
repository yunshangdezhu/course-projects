"""Build Classic Chinese University Academic Report DOCX:
- Pure white traditional thesis/course-report cover (no flashy colored banners)
- Restrained black/deep-blue typography (SimSun + Times New Roman, SimHei headings)
- Strict black three-line academic tables
- Running concrete medical query example explaining all 3 NLP methods with crystal clarity
- Strictly aligned with 5-chapter template + GB/T 7714 1-to-1 References + Deployment Appendix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

from config import DELIVERABLES_DIR, FIGURES_DIR, INTENT_GUIDE, INTENT_LABELS, OUTPUTS_DIR

BLACK = RGBColor(0x00, 0x00, 0x00)
DARK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x55, 0x55, 0x55)
ACAD_BLUE = RGBColor(0x1F, 0x3A, 0x60)


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def set_font(run, cn_font: str = "宋体", en_font: str = "Times New Roman", size_pt: float = 12.0,
             bold: bool = False, color: RGBColor = DARK) -> None:
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rf = rPr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rPr.insert(0, rf)
    rf.set(qn("w:ascii"), en_font)
    rf.set(qn("w:hAnsi"), en_font)
    rf.set(qn("w:cs"), en_font)
    rf.set(qn("w:eastAsia"), cn_font)


def add_field(paragraph, field_text: str, size_pt: float = 9.5) -> None:
    run = paragraph.add_run()
    set_font(run, size_pt=size_pt, color=MUTED)
    r = run._element
    for tag, attr, val in [
        ("w:fldChar", "w:fldCharType", "begin"),
        ("w:instrText", "xml:space", "preserve"),
        ("w:fldChar", "w:fldCharType", "separate"),
        ("w:fldChar", "w:fldCharType", "end"),
    ]:
        el = OxmlElement(tag)
        el.set(qn(attr), val)
        if tag == "w:instrText":
            el.text = f" {field_text} "
        r.append(el)


def configure_doc(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin = sec.right_margin = Cm(2.8)
    sec.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12.0)  # 小四号
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(4)
    rPr = normal._element.get_or_add_rPr()
    rf = rPr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rPr.insert(0, rf)
    rf.set(qn("w:eastAsia"), "宋体")

    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(hp.add_run("自然语言处理课程项目报告——中文医疗问询意图识别与智能分诊原型系统"), size_pt=9.0, color=MUTED)
    hp._p.get_or_add_pPr().append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="4" w:color="999999"/></w:pBdr>'))

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(fp.add_run("第 "), size_pt=9.5, color=MUTED)
    add_field(fp, "PAGE", 9.5)
    set_font(fp.add_run(" 页 / 共 "), size_pt=9.5, color=MUTED)
    add_field(fp, "NUMPAGES", 9.5)
    set_font(fp.add_run(" 页"), size_pt=9.5, color=MUTED)

    uf = OxmlElement("w:updateFields")
    uf.set(qn("w:val"), "true")
    doc.settings.element.append(uf)


def add_h1(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.first_line_indent = Cm(0)
    set_font(p.add_run(text), cn_font="黑体", size_pt=15.0, bold=True, color=BLACK)


def add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.first_line_indent = Cm(0)
    set_font(p.add_run(text), cn_font="黑体", size_pt=13.0, bold=True, color=BLACK)


def add_h3(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 3")
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.first_line_indent = Cm(0)
    set_font(p.add_run(text), cn_font="黑体", size_pt=12.0, bold=True, color=DARK)


def add_body(doc: Document, text: str, indent: bool = True, bold_prefix: str = "") -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.38
    p.paragraph_format.space_after = Pt(4.5)
    p.paragraph_format.first_line_indent = Cm(0.84) if indent else Cm(0)  # 2 chars at 12pt
    if bold_prefix:
        set_font(p.add_run(bold_prefix), cn_font="黑体", size_pt=12.0, bold=True, color=BLACK)
    set_font(p.add_run(text), cn_font="宋体", size_pt=12.0, color=DARK)


def add_item(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.left_indent = Cm(0.84)
    p.paragraph_format.first_line_indent = Cm(-0.42)
    set_font(p.add_run("• "), size_pt=11.5, bold=True, color=BLACK)
    if lead:
        set_font(p.add_run(lead + "："), cn_font="黑体", size_pt=11.5, bold=True, color=BLACK)
    set_font(p.add_run(text), cn_font="宋体", size_pt=11.5, color=DARK)


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 14.8) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.paragraph_format.first_line_indent = Cm(0)
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    p_cap.paragraph_format.first_line_indent = Cm(0)
    set_font(p_cap.add_run(caption), cn_font="黑体", size_pt=10.5, bold=True, color=DARK)


def add_three_line_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]],
                         widths_cm: list[float], bold_row: int | None = None, font_size: float = 10.0,
                         left_cols: set[int] | None = None, footnote: str = "") -> None:
    """Classic black-and-white Chinese academic three-line table (标准学术三线表)."""
    lcols = left_cols if left_cols is not None else {0}
    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_before = Pt(8)
    pc.paragraph_format.space_after = Pt(3)
    pc.paragraph_format.keep_with_next = True
    pc.paragraph_format.first_line_indent = Cm(0)
    set_font(pc.add_run(caption), cn_font="黑体", size_pt=10.5, bold=True, color=BLACK)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    ))

    def pad(cell):
        cell._tc.get_or_add_tcPr().append(parse_xml(
            f'<w:tcMar {nsdecls("w")}><w:top w:w="60" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/>'
            f'<w:left w:w="75" w:type="dxa"/><w:right w:w="75" w:type="dxa"/></w:tcMar>'
        ))

    hdr = tbl.rows[0]
    hdr._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    hdr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for j, ht in enumerate(headers):
        c = hdr.cells[j]
        c.width = Cm(widths_cm[j])
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        pad(c)
        c._tc.get_or_add_tcPr().append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>'))
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in lcols else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Cm(0)
        set_font(p.add_run(ht), cn_font="黑体", size_pt=font_size, bold=True, color=BLACK)

    for i, rdata in enumerate(rows):
        robj = tbl.rows[i + 1]
        robj._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        hl = (bold_row is not None and i == bold_row)
        for j, val in enumerate(rdata):
            c = robj.cells[j]
            c.width = Cm(widths_cm[j])
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            pad(c)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in lcols else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.first_line_indent = Cm(0)
            set_font(p.add_run(str(val)), cn_font="黑体" if hl else "宋体", size_pt=font_size - 0.3, bold=hl, color=BLACK if hl else DARK)

    if footnote:
        pf = doc.add_paragraph()
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.paragraph_format.space_before = Pt(2)
        pf.paragraph_format.space_after = Pt(5)
        pf.paragraph_format.first_line_indent = Cm(0)
        set_font(pf.add_run(footnote), size_pt=9.0, color=MUTED)
    else:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)


def build_cover(doc: Document) -> None:
    """Traditional restrained Chinese university academic report cover."""
    p1 = doc.add_paragraph()
    p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p1.paragraph_format.space_before = Pt(42)
    p1.paragraph_format.space_after = Pt(36)
    set_font(p1.add_run("《自然语言处理》课程项目报告"), cn_font="黑体", size_pt=16.0, bold=True, color=BLACK)

    pt = doc.add_paragraph()
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt.paragraph_format.space_after = Pt(14)
    set_font(pt.add_run("中文医疗问询意图识别与智能分诊原型系统"), cn_font="黑体", size_pt=22.0, bold=True, color=ACAD_BLUE)

    ps = doc.add_paragraph()
    ps.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ps.paragraph_format.space_after = Pt(56)
    set_font(ps.add_run("基于 CBLUE KUAKE-QIC 基准的三代 NLP 方法对比与可解释演示实现"), cn_font="宋体", size_pt=13.0, color=MUTED)

    add_three_line_table(
        doc,
        "小组成员及分工（3人一组）",
        ["角色", "姓名", "学号", "主要负责内容"],
        [
            ["组员 1（组长）", "[请填写姓名]", "[请填写学号]", "选题规划、数据审计分析与报告统稿"],
            ["组员 2", "[请填写姓名]", "[请填写学号]", "三代 NLP 方法实现、实验评测与图表绘制"],
            ["组员 3", "[请填写姓名]", "[请填写学号]", "本地 Web 原型系统开发、现场演示与 PPT 制作"],
        ],
        [2.6, 2.8, 2.8, 7.2],
        font_size=10.5,
        left_cols={0, 3},
    )

    pm = doc.add_paragraph()
    pm.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pm.paragraph_format.space_before = Pt(64)
    pm.paragraph_format.line_spacing = 1.8
    for idx, line in enumerate([
        "任课教师：冷元博 老师",
        "课堂汇报日期：2026 年 12 月 25 日",
        "报告提交截止：2027 年 1 月 4 日",
    ]):
        set_font(pm.add_run(line + ("\n" if idx < 2 else "")), cn_font="宋体", size_pt=12.5, bold=(idx == 0), color=BLACK)
    doc.add_page_break()


def build_report() -> None:
    audit = load_json(OUTPUTS_DIR / "data_audit.json")
    res = load_json(OUTPUTS_DIR / "results.json")
    trace = load_json(OUTPUTS_DIR / "example_trace.json")

    m_rule = res["models"]["rule"]
    m_lr = res["models"]["tfidf_lr"]
    m_med = res["models"]["medbert"]
    err = res["medbert_error_summary"]

    doc = Document()
    configure_doc(doc)
    build_cover(doc)

    # Abstract & TOC
    p_at = doc.add_paragraph()
    p_at.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_at.paragraph_format.space_after = Pt(8)
    set_font(p_at.add_run("摘  要"), cn_font="黑体", size_pt=15.0, bold=True, color=BLACK)

    add_body(
        doc,
        "随着互联网医疗与在线健康检索的普及，患者每日输入大量简短、口语化的中文看病问询。准确识别问询背后的细粒度临床意图（如病情诊断、病因分析、治疗方案、就医建议、指标解读、医疗费用等），并将请求精准路由至对应业务模块，是智慧医疗智能导诊中的基础自然语言处理（NLP）任务。",
    )
    add_body(
        doc,
        f"本研究基于中文生物医学语言理解权威基准 CBLUE [1] 中的 KUAKE-QIC 数据集（共 8,886 条人工标注问询，涵盖 11 类临床意图），在严格防数据泄漏的三集隔离协议下（训练集 5,891 条、验证集 1,040 条、锁定测试集 1,955 条，跨集重复为 0），依次实现并对比了三代经典 NLP 方法：（1）基于卡方统计的关键词规则匹配；（2）免分词字符级 TF-IDF 结合类别加权逻辑回归；（3）面向医学领域预训练的 MedBERT 模型微调 [3]。进一步地，本项目将三套已训练模型持久化保存，开发了一套支持跨电脑离线运行的本地 Web 智能分诊原型系统，可实时展示导诊建议、逐字遮挡决策依据 [5] 以及三代方法的中间计算过程对照。",
    )
    add_body(
        doc,
        f"锁定测试集（n = 1,955）上的实验结果表明，三代方法呈现清晰的阶梯式提升：关键词规则匹配准确率为 {m_rule['accuracy']*100:.2f}%（Macro-F1 为 {m_rule['macro_f1']*100:.2f}%）；字级 TF-IDF + 逻辑回归提升至 {m_lr['accuracy']*100:.2f}%（Macro-F1 为 {m_lr['macro_f1']*100:.2f}%），且单条端到端耗时仅 {m_lr['e2e_ms_per_query']:.4f} 毫秒；微调后的 MedBERT 医学模型进一步将准确率提升至 {m_med['accuracy']*100:.2f}%（Macro-F1 达 {m_med['macro_f1']*100:.2f}%），在“医疗费用”（99.0%）、“治疗方案”（91.0%）、“就医建议”（90.2%）与“注意事项”（81.7%）等核心意图上表现突出。混淆矩阵误差分析显示，剩余 {err['total_errors']} 条误判中有 {err['other_involved_errors']} 条（{err['other_involved_share']*100:.1f}%）集中于开放兜底类“其他”的边界混淆，据此我们提出了快慢双模型级联路由与置信度拒识的工程落地建议。",
    )
    add_body(doc, "自然语言处理；医疗意图识别；CBLUE KUAKE-QIC；TF-IDF；MedBERT；原型系统", indent=False, bold_prefix="关键词：")

    p_tt = doc.add_paragraph()
    p_tt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_tt.paragraph_format.space_before = Pt(18)
    p_tt.paragraph_format.space_after = Pt(6)
    set_font(p_tt.add_run("目  录"), cn_font="黑体", size_pt=14.0, bold=True, color=BLACK)
    p_toc = doc.add_paragraph()
    p_toc.paragraph_format.first_line_indent = Cm(0)
    add_field(p_toc, 'TOC \\o "1-2" \\h \\z \\u', 10.5)
    p_tn = doc.add_paragraph()
    p_tn.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p_tn.add_run("（在 Word/WPS 中右键上方目录域选择“更新域”可自动同步页码）"), size_pt=9.0, color=MUTED)
    doc.add_page_break()

    # =========================================================================
    # 1. 项目意义
    # =========================================================================
    add_h1(doc, "1. 项目意义")

    add_h2(doc, "1.1 研究背景与现实需求")
    add_body(
        doc,
        "在线健康搜索与互联网问诊已成为公众获取医疗信息的重要入口。在实际检索场景中，普通患者往往不熟悉规范的医学术语，输入的问询通常较为简短、口语化并伴随错别字。同时，即便围绕同一疾病实体，不同用户的真实诉求也存在本质差异：例如搜索“肾结石”时，患者可能分别想查询疾病典型症状（疾病表述）、了解诱发原因（病因分析）、寻找擅长医院（就医建议）、咨询检查手术花费（医疗费用）或确认饮食禁忌（注意事项）。",
    )
    add_body(
        doc,
        "传统的表层关键词检索难以理解问询背后的临床意图，容易造成检索结果偏离需求，在用药安全或初诊分流场景中更可能带来信息误导。此外，在当前医疗大语言模型结合检索增强生成（RAG）[4] 的系统架构中，毫秒级、高精度的细粒度意图分类器依然是前置路由的核心组件，能够先识别用户诉求类型，再定向检索对应的权威药品库、检验参考库或挂号排班库，从而在降低算力成本的同时抑制模型幻觉。",
    )

    add_h2(doc, "1.2 核心任务难点与项目目标")
    add_body(doc, "中文医疗短文本意图识别面临三项典型自然语言处理挑战：其一，问询文本极短（中位长度 12 字）且含口语错别字与中英文医学缩写，中文分词器容易切碎专业名词；其二，11 类意图在真实流量中呈明显长尾分布，样本量差距超过 14 倍；其三，不同意图间共享大量疑问词（如“什么原因”、“正常吗”），仅依靠字面词频难以分辨深层语境。")
    add_body(doc, "围绕课程考核要求，本项目制定了三项明确目标：（1）基于权威公开基准建立零数据泄漏的标准评测流程；（2）由浅入深实现关键词规则、传统机器学习与医学预训练模型三代代表方法，通过同一真实病例清晰拆解其内部工作机理与性能演进规律；（3）将训练保存好的模型封装为支持跨电脑离线运行的本地 Web 原型系统，使算法原理可视、可验证、便于现场展示。")

    # =========================================================================
    # 2. 数据介绍
    # =========================================================================
    add_h1(doc, "2. 数据介绍")

    add_h2(doc, "2.1 数据来源与 11 类意图体系")
    add_body(
        doc,
        "本研究选用中文生物医学语言理解权威基准 CBLUE（Chinese Biomedical Language Understanding Evaluation）[1] 中的医疗搜索查询意图分类数据集 KUAKE-QIC。该数据集采集自真实中文医疗搜索引擎的用户提问日志，由专业医学标注团队依据统一临床意图规范标注为 11 个单标签类别。表 1 汇总了全部 11 类意图的样本规模、对应导诊模块及真实问询示例。",
    )
    counts = audit["splits"]["all_labeled_clean"]["label_counts"]
    order = sorted(INTENT_LABELS, key=lambda l: counts[l], reverse=True)
    add_three_line_table(
        doc,
        "表 1  CBLUE KUAKE-QIC 11 类临床意图分布、路由模块与真实问询示例",
        ["意图类别", "样本数(占比)", "对应导诊路由模块", "真实问询示例"],
        [[lbl, f"{counts[lbl]:,} ({counts[lbl]/8886*100:.1f}%)", INTENT_GUIDE[lbl]["module"], audit["examples_per_class"][lbl][0]] for lbl in order],
        [2.0, 2.5, 4.6, 6.3],
        font_size=9.0,
        left_cols={0, 2, 3},
    )

    add_h2(doc, "2.2 数据质量审计与防泄漏划分")
    add_body(
        doc,
        "官方 KUAKE-QIC 包含有标注训练集（6,931 条）、有标注开发集（1,955 条）以及供线上榜单提交的无标注测试集（1,994 条）。经自动化脚本核验，全部 8,886 条有标注样本中空文本、非法标签、集内重复与跨集精确重复均为 0 条。为严格杜绝在超参数调优与模型早停过程中接触最终测试集，本研究将官方开发集（1,955 条）全程锁定为不可见最终测试集，将官方训练集按固定种子（seed=42）进行 85% / 15% 分层抽样，得到训练集（5,891 条）与验证集（1,040 条），详见表 2。",
    )
    add_three_line_table(
        doc,
        "表 2  KUAKE-QIC 数据集零泄漏三集划分方案",
        ["数据划分", "来源与抽样方式", "样本量", "占比", "在项目中的职责"],
        [
            ["训练集 (Train)", "官方 Train 分层 85%", "5,891 条", "66.3%", "构建词典、拟合 TF-IDF 与训练模型参数"],
            ["验证集 (Val)", "官方 Train 分层 15%", "1,040 条", "11.7%", "调节正则系数 C 与选择最佳训练轮次"],
            ["锁定测试集 (Test)", "官方 Dev 全量锁定", "1,955 条", "22.0%", "全程隔离，作为三代方法统一最终评测基准"],
        ],
        [2.7, 3.0, 1.8, 1.4, 6.5],
        bold_row=2,
        font_size=9.5,
        left_cols={0, 1, 4},
    )

    add_h2(doc, "2.3 探索性数据分析")
    add_body(
        doc,
        "图 1 呈现了 8,886 条标注问询的类别规模分布与字符长度统计。由图可知：（1）类别分布呈显著长尾特征，最高的“治疗方案”（2,426 条，27.3%）与最低的“指标解读”（169 条，1.9%）样本数相差 14.36 倍，故评测时除总体准确率（Accuracy）外，还必须采用对 11 类一视同仁的宏观平均 F1（Macro-F1）作为关键平衡指标；（2）问询文本高度简短，平均长度为 14.3 字，中位长度 12.0 字，99% 的样本不超过 52 字，因此深度模型统一设定最大截断长度 96 即可保留绝大部分完整语义。",
    )
    add_figure(doc, FIGURES_DIR / "fig01_data_overview.png", "图 1  11 类医疗意图样本分布（左）与问询文本字符长度分布（右）")

    # =========================================================================
    # 3. 分析方法与步骤
    # =========================================================================
    add_h1(doc, "3. 分析方法与步骤")

    add_h2(doc, "3.1 实验与系统构建总体步骤")
    add_body(
        doc,
        "项目按四个标准化步骤推进：（1）数据审计与三集隔离划分；（2）在同一套划分上依次训练并保存三代 NLP 意图分类模型（`src/01_train_models.py`）；（3）在锁定测试集上统一评测准确率、Macro-F1、Weighted-F1 及包含预处理的真实端到端单条耗时，并绘制学术对比图表（`src/02_make_charts.py`）；（4）基于保存的离线模型构建本地 Web 原型系统（`src/app_demo.py`），实现实时交互分诊与算法中间过程透明展示。",
    )

    add_h2(doc, "3.2 三代 NLP 核心方法原理解析（结合同一病例拆解）")
    add_body(
        doc,
        f"为了清晰展示三代方法内部工作机理的本质差异，图 2 以锁定测试集中的同一条真实患者提问「{trace['query']}」（真实标签：治疗方案）为例，直观对比了三种方法从原始文本到最终预测的完整处理路径。",
    )
    add_figure(doc, FIGURES_DIR / "fig02_method_principles.png", "图 2  以同一条真实医疗问询为例对比三代 NLP 方法的内部处理机制")

    add_h3(doc, "（1）方法 1：基于卡方统计的关键词规则匹配（传统规则方法）")
    add_body(
        doc,
        f"原理与步骤：首先使用 jieba 对训练集问询执行中文分词并去除常见停用词；随后对每个意图类别计算词级 1–2gram 的卡方统计量（χ²），挑选出与该类强正相关的 Top-80 关键词并按对数权重归一化，形成 11 张意图词典表。预测新句子时，统计其命中各张词典的词权重之和，取总分最高者为输出。如图 2 第一行所示，当输入「{trace['query']}」时，分词后词典仅匹配到孤立词「度」，由于该词常见于体温/度数类指标查询，模型误判为「{trace['rule']['label']}」，暴露出纯关键词规则无法理解整句诉求的局限。",
    )

    add_h3(doc, "（2）方法 2：字符级 TF-IDF + 逻辑回归（传统统计机器学习）")
    add_body(
        doc,
        f"原理与步骤：考虑到患者口语错别字多、中文分词容易切碎医学专有名词，该方法省略中文分词步骤，直接将句子按 1 至 3 个连续汉字切片（Char 1–3gram），利用 TF-IDF 计算每个字片段的区分权重（本句出现频率高且在全语料中稀缺的字片权重更大），再送入开启类别平衡加权（class_weight='balanced'）的多分类逻辑回归模型学习线性分类权重（在验证集上寻优得最佳正则参数 C=4.0）。该方法具备极高的运算速度与抗错别字能力，但如图 2 第二行所示，其决策仍局限于局部字片段（本例中正向贡献最高片段为「膜」、「吗」、「我」、「要」），缺乏对“半月膜损伤”与“需要手术吗”的跨词语义关联，因而误判为「{trace['tfidf_lr']['label']}」。",
    )

    add_h3(doc, "（3）方法 3：MedBERT 中文医学预训练模型微调（预训练深度学习）")
    add_body(
        doc,
        f"原理与步骤：基于双向 Transformer 编码器架构 [2]，采用在约 6.5 亿字中文临床电子病历、医学教材与生物医学问答语料上预先完成掩码语言建模（“完形填空”）的 MedBERT 模型（`trueto/medbert-base-chinese`）[3]。预训练阶段赋予了模型丰富的医学实体与常识表征；在下游微调阶段，模型通过 12 层多头自注意力机制让句子中每个字彼此交互建立上下文关联，并将句首 `[CLS]` 聚合向量映射至 11 类意图空间。我们在 5,891 条训练集上采用 AdamW 优化器（学习率 3e-5，批大小 32，最大长度 96，结合温和逆频平方根加权交叉熵缓解类别不平衡）微调 5 轮，按验证集 Macro-F1 选取第 4 轮最佳权重保存。如图 2 第三行所示，MedBERT 精准关联了病灶状态与核心问句“需要手术吗”，以 {trace['medbert']['confidence']*100:.1f}% 的置信度准确判定为「{trace['medbert']['label']}」。",
    )

    add_h2(doc, "3.3 本地智能分诊原型系统与原理透明机制")
    add_body(
        doc,
        "为方便课堂展示与直观理解，本项目采用 Python 内置 `ThreadingHTTPServer` 构建了零外部 Web 框架依赖的本地演示原型（`src/app_demo.py`）。系统直接离线加载 `saved_models/` 下已保存的三套模型，对任意输入问询并行完成三代方法推理，并在网页界面中同步呈现四块信息：（1）主模型（MedBERT）预测类别、置信度与对应导诊模块建议（低置信或次选概率 ≥25% 时自动提示边界/复合意图）；（2）Top-4 候选意图概率条；（3）基于逐字 `[MASK]` 遮挡重要度 [5] 的决策热力条（依次将每个字替换为 `[MASK]` 并计算预测概率降幅，直观展示模型真正依赖哪几个字）；（4）三代方法实时对照表，直接列出方法 1 命中词、方法 2 Top 贡献字片段与方法 3 关键遮挡字符。",
    )

    # =========================================================================
    # 4. 分析结果与比较
    # =========================================================================
    add_h1(doc, "4. 分析结果与比较")

    add_h2(doc, "4.1 三代 NLP 方法锁定测试集定量对比")
    add_body(
        doc,
        "全部实验均在 Python 3.12 + PyTorch 2.9.1 (CUDA 12.8) + NVIDIA RTX 5070 Ti 环境下完成。表 3 与图 3 汇总了三代方法在 1,955 条锁定测试集上的核心评测结果与真实端到端耗时（计时均完整包含从原始字符串分词/编码到输出标签的全流程）。",
    )
    add_three_line_table(
        doc,
        "表 3  三代 NLP 方法在锁定测试集（n = 1,955）上的性能与端到端延迟对比",
        ["方法名称", "技术范式", "Accuracy", "Macro-F1", "Weighted-F1", "端到端延迟(ms/条)*"],
        [
            ["方法 1：关键词规则匹配", "传统规则", f"{m_rule['accuracy']*100:.2f}%", f"{m_rule['macro_f1']*100:.2f}%", f"{m_rule['weighted_f1']*100:.2f}%", f"{m_rule['e2e_ms_per_query']:.4f}"],
            ["方法 2：字级 TF-IDF + 逻辑回归", "传统机器学习", f"{m_lr['accuracy']*100:.2f}%", f"{m_lr['macro_f1']*100:.2f}%", f"{m_lr['weighted_f1']*100:.2f}%", f"{m_lr['e2e_ms_per_query']:.4f}"],
            ["方法 3：MedBERT 医学预训练模型", "预训练深度学习", f"{m_med['accuracy']*100:.2f}%", f"{m_med['macro_f1']*100:.2f}%", f"{m_med['weighted_f1']*100:.2f}%", f"{m_med['e2e_ms_per_query']:.4f}"],
        ],
        [4.3, 2.5, 1.85, 2.0, 2.15, 2.6],
        bold_row=2,
        font_size=9.2,
        left_cols={0, 1},
        footnote="注：*端到端延迟为 1,955 条测试样本从原始字符串输入（含分词/向量化/编码）至输出预测标签的平均单条耗时。",
    )
    add_figure(doc, FIGURES_DIR / "fig03_model_comparison.png", "图 3  三代 NLP 方法在锁定测试集（n = 1,955）上的核心评测结果对比", width_cm=13.8)

    add_body(
        doc,
        f"实验数据清晰展现出两阶段能力跃升：首先，从方法 1 到方法 2，准确率提升 +12.38 个百分点，Macro-F1 提升 +16.14 个百分点，且免分词字级逻辑回归在 CPU 上端到端仅需 {m_lr['e2e_ms_per_query']:.4f} 毫秒/条（吞吐超 8 万条/秒），性价比极高；其次，从方法 2 到方法 3，引入医学领域预训练表征的 MedBERT 将准确率进一步推升至 {m_med['accuracy']*100:.2f}%（+5.37pp），Macro-F1 达 {m_med['macro_f1']*100:.2f}%（验证集达 {m_med['val_macro_f1']*100:.2f}%），在保持亚毫秒级批量延迟（{m_med['e2e_ms_per_query']:.4f} 毫秒/条）的前提下实现了显著的语义理解跨越。",
    )

    add_h2(doc, "4.2 11 类细粒度性能比较与典型病例分析")
    add_body(
        doc,
        "图 4 展示了全部 11 类意图在三代方法上的细分 F1-Score。可以观察到清晰的分层规律：对于“医疗费用”（MedBERT 99.0%，TF-IDF+LR 96.9%）这类具有高度显性触发词的类别，传统机器学习即可达到较高水准；而在“注意事项”（81.7% vs 68.2%，+13.5pp）、“疾病表述”（77.0% vs 67.9%，+9.1pp）与“后果表述”（62.1% vs 54.7%，+7.4pp）等需要结合上下文语境理解的类别上，MedBERT 展现出明显优势。表 4 选取了 5 条真实测试病例，直观对比三代模型的判别差异。",
    )
    add_figure(doc, FIGURES_DIR / "fig04_per_class_f1.png", "图 4  11 类医疗意图在三代 NLP 方法上的细分 F1-Score 对比", width_cm=14.4)

    add_three_line_table(
        doc,
        "表 4  锁定测试集典型病例对照分析",
        ["真实医疗问询", "真实标签", "规则", "LR", "MedBERT", "判别差异解析"],
        [
            ["我是半月膜损伤3度需要手术吗", "治疗方案", "指标解读", "其他", "治疗方案", "规则受“3度”误导；MedBERT 聚焦“需要手术吗”"],
            ["近视眼激光治疗有后遗症吗？", "后果表述", "疾病表述", "疾病表述", "后果表述", "准确理解“后遗症”指向手术风险后果"],
            ["孩子感冒了怎么会喘息呀？", "病情诊断", "治疗方案", "治疗方案", "病情诊断", "区分症状原因初诊与直接求治疗方案"],
            ["腿抽筋的原因是什么?", "病情诊断", "病因分析", "病因分析", "病情诊断", "仅给单一症状查因属病情初诊评估"],
            ["忧郁症的表现及注意点", "注意事项", "疾病表述", "疾病表述", "注意事项", "捕捉句末落脚点“注意点”对应护理提醒"],
        ],
        [4.2, 1.5, 1.45, 1.45, 1.6, 5.2],
        font_size=8.6,
        left_cols={0, 5},
    )

    add_h2(doc, "4.3 原型系统实机演示与可解释性验证")
    add_body(
        doc,
        f"图 5 给出了本地 Web 原型系统对病例「{trace['query']}」的实机运行界面。界面第三板块通过逐字遮挡重要度清晰标出了「手」「术」与第一人称主语「我」对「治疗方案」判定的高贡献度；第四板块的三代对照表直接呈现出三种方法各自的中间计算依据，使算法原理在现场演示时一目了然。",
    )
    add_figure(doc, FIGURES_DIR / "fig06_demo_interface.png", "图 5  本地智能分诊原型系统实时运行与三代方法中间判别依据展示", width_cm=14.8)

    add_h2(doc, "4.4 混淆矩阵与误差剖析")
    add_body(
        doc,
        f"图 6 绘制了 MedBERT 在 1,955 条锁定测试集上的行归一化混淆矩阵。在 10 个明确临床意图中，模型表现十分扎实：“医疗费用”召回率达 100%（50/50 全部正确），“就医建议”达 96%，“注意事项”达 91%，“治疗方案”达 90%，“病情诊断”达 89%。全部 {err['total_errors']} 条残余误判中，有 {err['other_involved_errors']} 条（占全部错误的 {err['other_involved_share']*100:.1f}%）集中发生于最右列与最底行——即开放兜底类“其他”与其他明确类别之间的双向混淆。",
    )
    add_figure(doc, FIGURES_DIR / "fig05_confusion_matrix.png", "图 6  MedBERT 医学模型在锁定测试集（n = 1,955）上的混淆矩阵", width_cm=13.5)
    add_body(
        doc,
        "人工审阅典型错例表明，误差主要源于两类结构性原因：一是开放类“其他”标注边界天然较宽（例如“水痘第三天可以洗澡”在测试集中标为“其他”，模型判为“注意事项”在导诊逻辑上具有合理性）；二是部分患者单次提问同时涵盖两项诉求（例如同时询问就诊医院与治疗费用），而单标签评测体系仅允许输出唯一类别。针对上述现象，我们在原型系统中已加入低置信度与高次选概率双意图提示机制。",
    )

    # =========================================================================
    # 5. 结论
    # =========================================================================
    add_h1(doc, "5. 结论")

    add_h2(doc, "5.1 核心结论")
    add_body(doc, "本项目围绕中文医疗问询细粒度意图识别任务，完成了从零泄漏数据审计、三代 NLP 算法对比到可交互原型系统落地的全流程工作，核心结论如下：")
    add_item(doc, "三代 NLP 方法演进规律清晰显著", f"在 1,955 条锁定测试集上，准确率由关键词规则的 {m_rule['accuracy']*100:.2f}% 提升至字级 TF-IDF 逻辑回归的 {m_lr['accuracy']*100:.2f}%，最终在 MedBERT 医学预训练模型上达到 {m_med['accuracy']*100:.2f}%（Macro-F1 达 {m_med['macro_f1']*100:.2f}%），验证了医学领域预训练与上下文编码对短文本语义消歧的关键作用。")
    add_item(doc, "轻量字级特征与预训练模型各具工程优势", f"免分词字级 TF-IDF 逻辑回归端到端单条耗时仅 {m_lr['e2e_ms_per_query']:.4f} 毫秒，适合作为高并发轻量基线；MedBERT 在“注意事项”、“疾病表述”等语境类上大幅领先，是高精度分诊的核心选择。")
    add_item(doc, "原理透明的本地原型有效提升可解释性", "结合逐字遮挡热力图与三代方法中间线索对照表，使模型决策逻辑公开透明，便于教学展示与实际导诊复核。")

    add_h2(doc, "5.2 后续改进与落地建议")
    add_body(
        doc,
        "面向真实互联网医疗平台部署，本研究提出三项具体改进路径：（1）快慢双模型级联路由：对于字级逻辑回归置信度超过 95% 的强关键词问询由 CPU 直接响应，仅将低置信长难句交由 GPU 上的 MedBERT 精判，实现精度与成本兼顾；（2）“其他”类解耦与双意图推送：将 11 分类改造为 10 类明确意图加低置信度拒识兜底，并对复合问询并列返回 Top-2 导诊卡片；（3）衔接医疗大语言模型（RAG）[4]：以本系统作为前置意图路由器，依据识别意图定向检索权威医学知识库，辅助生成更安全可靠的健康问答内容。",
    )

    # =========================================================================
    # References (GB/T 7714 — exact 1-to-1 match [1]-[5])
    # =========================================================================
    add_h1(doc, "参考文献")
    refs = [
        "[1] ZHANG N, CHEN M, BI Z, et al. CBLUE: A Chinese Biomedical Language Understanding Evaluation Benchmark[C]//Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL). Dublin: ACL, 2022: 7888-7915.",
        "[2] DEVLIN J, CHANG M W, LEE K, et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding[C]//Proceedings of NAACL-HLT 2019. Minneapolis: ACL, 2019: 4171-4186.",
        "[3] ZHANG N, JIA Q, YIN K, et al. Conceptualized Representation Learning for Chinese Biomedical Text Mining[C]//WSDM 2020 Health Search and Data Mining Workshop (HSDM). Houston: ACM, 2020: 1-8.",
        "[4] LEWIS P, PEREZ E, PIKTUS A, et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks[C]//Advances in Neural Information Processing Systems (NeurIPS). 2020: 9459-9474.",
        "[5] ZEILER M D, FERGUS R. Visualizing and Understanding Convolutional Networks[C]//European Conference on Computer Vision (ECCV). Zurich: Springer, 2014: 818-833.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.28
        p.paragraph_format.space_after = Pt(3.5)
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        set_font(p.add_run(ref), size_pt=10.5, color=DARK)

    # =========================================================================
    # Appendix: Portability & New-PC Deployment
    # =========================================================================
    add_h1(doc, "附录：项目文件结构与全新电脑部署运行说明")
    add_body(
        doc,
        "本项目已打包为可跨电脑共享的离线部署压缩包（包含全部源码、数据、已保存好的 3 套离线模型权重及本报告与 PPT，无需联网下载预训练模型）。在一台未配置过环境的全新 Windows 电脑上仅需两步即可运行演示系统：（1）安装 Python 3.10–3.12（勾选 Add to PATH）并双击运行 `全新电脑一键安装依赖.bat`（无独立显卡的普通笔记本使用 CPU 版依赖约 2 分钟即可完成）；（2）双击 `启动演示系统.bat`，浏览器自动打开 `http://127.0.0.1:8000` 即可现场交互演示。项目核心文件清单见附表 1。",
    )
    add_three_line_table(
        doc,
        "附表 1  项目工程文件与部署清单",
        ["文件/目录路径", "核心用途说明"],
        [
            ["全新电脑部署说明.md", "面向全新电脑的详细软硬件依赖清单、安装步骤与常见排查"],
            ["全新电脑一键安装依赖.bat", "在新电脑上自动创建虚拟环境并按国内镜像安装演示依赖"],
            ["启动演示系统.bat", "自适应检测环境并一键启动本地 Web 原型系统"],
            ["requirements_demo.txt / requirements.txt", "仅运行演示的极简依赖清单 / 全流程训练与文档生成依赖清单"],
            ["saved_models/", "已微调保存好的离线规则词典、TF-IDF 逻辑回归与 MedBERT 权重"],
            ["src/01_train_models.py ~ 04_build_docx.py", "模型训练、图表绘制、Web 演示系统及 PPT/Word 自动生成源码"],
        ],
        [6.1, 9.3],
        font_size=9.0,
        left_cols={0, 1},
    )

    out_path = DELIVERABLES_DIR / "课程项目报告.docx"
    doc.save(str(out_path))
    print(f"[DOCX] Saved classic academic report to {out_path}")


if __name__ == "__main__":
    build_report()
