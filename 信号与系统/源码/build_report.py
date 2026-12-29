# -*- coding: utf-8 -*-
"""Generate course project report (docx)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "交付"
RES = ROOT / "实验结果"
SRC = ROOT / "源码"
OMEGA = "\u03c9"

def fx(name="X"):
    return f"{name}(e^j{OMEGA})"

def set_run_font(run, name_cn="宋体", name_en="Times New Roman", size_pt=10.5, bold=False):
    run.bold = bold
    run.font.size = Pt(size_pt)
    run.font.name = name_en
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn("w:ascii"), name_en)
    rFonts.set(qn("w:hAnsi"), name_en)
    rFonts.set(qn("w:eastAsia"), name_cn)

def set_para_format(p, line_spacing=1.2, space_before_pt=0, space_after_pt=0, first_line_cm=None, align=None):
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_before = Pt(space_before_pt)
    pf.space_after = Pt(space_after_pt)
    if first_line_cm is not None:
        pf.first_line_indent = Cm(first_line_cm)
    if align is not None:
        p.alignment = align

def add_text_para(doc, text, size=10.5, bold=False, line_spacing=1.2, space_before_pt=0, space_after_pt=0, first_line_cm=0.74, align=None, font_en="Times New Roman"):
    p = doc.add_paragraph()
    set_para_format(p, line_spacing=line_spacing, space_before_pt=space_before_pt, space_after_pt=space_after_pt, first_line_cm=first_line_cm, align=align)
    run = p.add_run(text)
    set_run_font(run, size_pt=size, bold=bold, name_en=font_en)
    return p

def add_heading1(doc, text):
    p = doc.add_paragraph()
    set_para_format(p, line_spacing=1.2, space_before_pt=6, space_after_pt=0, first_line_cm=0)
    run = p.add_run(text)
    set_run_font(run, size_pt=12, bold=True)
    return p

def add_heading2(doc, text):
    p = doc.add_paragraph()
    set_para_format(p, line_spacing=1.2, space_before_pt=0, space_after_pt=0, first_line_cm=0)
    run = p.add_run(text)
    set_run_font(run, size_pt=10.5, bold=True)
    return p

def add_picture(doc, path, width_cm=14.5):
    path = Path(path)
    if not path.exists():
        add_text_para(doc, "[缺少图片: %s]" % path.name, first_line_cm=0)
        return
    p = doc.add_paragraph()
    set_para_format(p, first_line_cm=0, align=WD_ALIGN_PARAGRAPH.CENTER)
    p.add_run().add_picture(str(path), width=Cm(width_cm))

def add_code_block(doc, text, size=7.0):
    nbsp = chr(0xA0)
    for line in text.splitlines():
        p = doc.add_paragraph()
        set_para_format(p, line_spacing=1.0, space_before_pt=0, space_after_pt=0, first_line_cm=0)
        leading = len(line) - len(line.lstrip(" "))
        body = (nbsp * leading) + line.lstrip(" ")
        if not line.strip():
            body = nbsp
        run = p.add_run(body)
        set_run_font(run, name_cn="宋体", name_en="Consolas", size_pt=size, bold=False)



def build(metrics_path=None, run_note=None):
    metrics_path = Path(metrics_path) if metrics_path else (RES / "metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if run_note is None:
        run_note = metrics.get(
            "run_note",
            "下列图表与指标来自项目批处理脚本对合成示例的运行结果，详见实验结果目录中的日志与 metrics.json。",
        )

    doc = Document()
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.2)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.7)
        sec.right_margin = Cm(2.3)
        footer = sec.footer
        footer.is_linked_to_previous = False
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = fp.add_run()
        set_run_font(run, size_pt=10.5)
        fldChar1 = OxmlElement("w:fldChar")
        fldChar1.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = " PAGE "
        fldChar2 = OxmlElement("w:fldChar")
        fldChar2.set(qn("w:fldCharType"), "end")
        run._r.append(fldChar1)
        run._r.append(instr)
        run._r.append(fldChar2)

    for i, (line, size, bold) in enumerate([
        ("上海大学 20  ～ 20  学年    季学期", 16, False),
        ("《信号与系统（1）》课程项目", 14, True),
    ]):
        para = doc.add_paragraph()
        set_para_format(para, line_spacing=1.2, space_before_pt=12 if i == 0 else 0, first_line_cm=0, align=WD_ALIGN_PARAGRAPH.CENTER)
        run = para.add_run(line)
        set_run_font(run, size_pt=size, bold=bold)

    def cover_field(text):
        para = doc.add_paragraph()
        set_para_format(para, line_spacing=1.2, first_line_cm=0, space_before_pt=6)
        run = para.add_run(text)
        set_run_font(run, size_pt=12)

    cover_field("题    目：基于谱减法的语音噪声抑制与频谱分析实现")
    cover_field("组    号：第九组")
    cover_field("任课教师：")
    doc.add_paragraph()
    for label, sid, name in [
        ("组    长：", "            ", "            "),
        ("成    员：", "25124325    ", "唐兴鸿      "),
        ("成    员：", "25124332    ", "陈睿祺      "),
        ("成    员：", "25124330    ", "郭福宁      "),
        ("成    员：", "25124329    ", "韦钧骝      "),
    ]:
        para = doc.add_paragraph()
        set_para_format(para, line_spacing=1.2, first_line_cm=0, space_before_pt=3)
        run = para.add_run(f"{label}  学号 {sid} 姓名 {name} 工作量比例        签名")
        set_run_font(run, size_pt=10.5)
    for line in ["联系方式：", "课程项目得分："]:
        para = doc.add_paragraph()
        set_para_format(para, line_spacing=1.2, first_line_cm=0, space_before_pt=6)
        run = para.add_run(line)
        set_run_font(run, size_pt=10.5)
    para = doc.add_paragraph()
    set_para_format(para, line_spacing=1.2, first_line_cm=0, space_before_pt=18, align=WD_ALIGN_PARAGRAPH.CENTER)
    run = para.add_run("二零  年  月   日")
    set_run_font(run, size_pt=12)

    doc.add_page_break()

    para = doc.add_paragraph()
    set_para_format(para, line_spacing=1.2, space_before_pt=16, space_after_pt=8, first_line_cm=0, align=WD_ALIGN_PARAGRAPH.CENTER)
    run = para.add_run("基于谱减法的语音噪声抑制与频谱分析实现")
    set_run_font(run, size_pt=16, bold=True)

    abstract = (
        "摘要：本文围绕信号与系统课程中的频谱分析、滤波与系统函数等核心内容，复现并实现 "
        "Boll（1979）提出的谱减法语音噪声抑制算法。算法在短时傅里叶域估计非语音段噪声幅度谱，"
        "构造频域抑制滤波器并对带噪语音幅度谱作半波整流式相减，保留原相位后经逆变换与重叠相加重建时域信号；"
        "可选地采用相邻帧最小值抑制残留噪声，并在判定为非语音时附加衰减。"
        "在固定随机种子合成的类语音加平稳噪声示例（非论文直升机录音）上实测："
        "全局信噪比由 %.2f dB 提升至 %.2f dB，分段信噪比由 %.2f dB 提升至 %.2f dB。"
        "配套图形界面支持生成或载入信号、显示波形与语谱、导出结果；完整程序见源码目录与附录 A。"
    ) % (
        metrics["snr_in_db"],
        metrics["snr_out_db"],
        metrics["segmental_snr_in_db"],
        metrics["segmental_snr_out_db"],
    )
    para = doc.add_paragraph()
    set_para_format(para, line_spacing=1.0, space_before_pt=6, space_after_pt=6, first_line_cm=0.74)
    run = para.add_run(abstract)
    set_run_font(run, size_pt=9)

    add_heading1(doc, "1. 引言")
    add_text_para(
        doc,
        "实际环境中采集的语音常叠加背景噪声，影响后续识别、压缩或听觉质量。信号与系统课程强调用频谱分析理解信号成分，"
        "用系统函数与卷积描述滤波过程。谱减法将噪声抑制表述为短时频域中的幅度偏置去除：先估计噪声幅度谱期望，"
        "再从带噪幅度谱中减去该偏置，等价于对每一帧施加一个与频率有关的实值系统函数，再与原相位组合后重建波形。"
        "Boll 于 1979 年在 IEEE Transactions on Acoustics, Speech, and Signal Processing 发表的经典工作给出了可独立于具体声码器的波形域预处理方案，"
        "并在直升机座舱录音上用诊断押韵测试（DRT）验证可懂度与质量。本文精读该文献，提取其案例分析与算法步骤，"
        "用 Python 实现主要功能，并通过合成可复现示例定量评估降噪效果，同时提供图形界面以便演示与验收。",
    )

    add_heading1(doc, "2. 案例阐述及方案设计（谱减法语音噪声抑制）")
    add_heading2(doc, "2.1 文献案例与课程知识点对应")
    add_text_para(
        doc,
        "Boll（1979）假设背景噪声加性叠加于语音，且在局部平稳意义下，语音开始前非语音段估计的噪声幅度谱期望可代表语音活动期间的噪声偏置。"
        "记窗后带噪信号 x(k)=s(k)+n(k)，其傅里叶变换满足 %s=%s+%s。"
        "谱减估计用非语音段平均幅度 μ(e^j%s) 代替 |N|，并用带噪相位代替噪声相位，得到估计 "
        "Ŝ(e^j%s)=[|%s|−μ(e^j%s)]·exp(j∠X)（对负幅度再作半波整流置零）。"
        "该过程对应频域滤波：H(e^j%s)=max(1−μ/|X|, 0)，Ŝ=H·X；由卷积定理，频域相乘对应时域与滤波器冲激响应的卷积，即对每一分析帧做线性滤波。"
        "实现上采用半重叠 Hanning 窗与 FFT/IFFT 重叠相加，保证在不做谱修改时系统近似为恒等系统，这与课程中短时傅里叶分析、滤波与卷积的内容直接对应。"
        % (fx("X"), fx("S"), fx("N"), OMEGA, OMEGA, fx("X"), OMEGA, OMEGA),
    )
    add_text_para(
        doc,
        "论文给出的主要实现规格包括：采样率约 8 kHz 时窗长 256 点、帧移 128 点（半重叠）；噪声偏置由约 300 ms 非语音段平均得到；"
        "半波整流去掉负幅度；可用三帧幅度平均降低谱误差，但超过约 38.4 ms 的平均会降低可懂度；"
        "半波整流后残留噪声可用相邻三帧幅度最小值替换（当当前幅度低于非语音段测得的最大残留时）加以抑制；"
        "若帧能量相对噪声偏置的功率比 T 低于 −12 dB，则判定为非语音并将输出衰减约 −30 dB。"
        "论文在直升机环境录音上展示短时谱，并用 DRT 表明单独谱减不明显降低可懂度但可改善质量；作为 LPC 声码器前置处理时可提高可懂度与可接受度。"
        "例如 Table I 中原始总分为 84，无平均谱减为 83，三帧平均为 82；Table III 中 LPC 处理原始为 66，无平均谱减为 70，有平均为 72。"
        "本文复现算法主体，实验信号采用固定种子合成的谐波类语音加平稳噪声，并保留片头非语音用于估噪，不将合成信号表述为论文中的直升机录音。",
    )

    add_heading2(doc, "2.2 实现方案与软件结构")
    add_text_para(
        doc,
        "软件分为四部分：（1）spectral_subtraction.py 实现分帧、加窗、FFT、噪声幅度谱估计、幅度谱相减与半波整流、"
        "可选残留最小值抑制、可选非语音衰减、保留相位、IFFT 与重叠相加；（2）signal_gen.py 以固定随机种子生成可复现示例并读写 WAV；"
        "（3）run_experiment.py 批处理实验，计算全局/分段 SNR 并输出波形、幅度谱、语谱对比图；（4）app_gui.py 基于 tkinter 的图形界面，"
        "支持生成示例、打开 WAV、运行谱减、保存输出与导出图像；若安装 sounddevice 且存在麦克风，则提供现场录音，否则界面仍可用预置/生成信号。"
        "相对论文的简化如实说明：默认关闭三帧幅度平均（论文亦指出三帧最小值抑制可达到相近降噪且避免高能谱平滑副作用）；"
        "未实现将两路实窗打包进一次 FFT 的存储优化；噪声估计默认使用信号起始固定校准段，GUI 载入外部 WAV 时默认取前 0.3 s。",
    )
    add_text_para(
        doc,
        "关键参数与论文对齐：帧长 256、帧移 128、Hanning 窗、噪声估计约 0.3–0.35 s、非语音门限 −12 dB、非语音衰减 −30 dB。"
        "评价指标采用全局 SNR 与分段 SNR（仅在语音能量足够的帧上平均）。完整代码见附录 A 与源码目录。",
    )

    add_heading1(doc, "3. 实验结果与分析")
    add_text_para(
        doc,
        (
            "实验信号类型：合成示例（seed=%s），采样率 %s Hz，时长 %.3f s，"
            "片头噪声估计 %.3f s，混合目标约 %s dB（按语音活动区功率设定）。"
            "实测带噪全局 SNR 为 %.2f dB；经谱减（开启残留最小值抑制与非语音衰减）后为 %.2f dB，"
            "改善 %.2f dB。"
            "分段 SNR 由 %.2f dB 升至 %.2f dB，改善 %.2f dB。"
            "分析帧数 %s，噪声估计帧数 %s，判定为语音的帧比例约 %.3f。"
            "%s"
        )
        % (
            metrics["seed"],
            metrics["sample_rate"],
            metrics["duration_sec"],
            metrics["noise_est_sec"],
            metrics["target_snr_db"],
            metrics["snr_in_db"],
            metrics["snr_out_db"],
            metrics["snr_improvement_db"],
            metrics["segmental_snr_in_db"],
            metrics["segmental_snr_out_db"],
            metrics["segmental_snr_improvement_db"],
            metrics["n_frames"],
            metrics["n_noise_frames"],
            metrics["speech_frame_ratio"],
            run_note,
        ),
    )
    add_text_para(doc, "图 1 给出干净、带噪与增强信号的时域波形对比。")
    add_picture(doc, RES / "waveform_compare.png", 14.5)
    add_text_para(doc, "图 1  合成示例时域波形对比（上：干净；中：带噪；下：谱减后）", first_line_cm=0, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_text_para(
        doc,
        "图 2 为整段信号幅度谱对比。增强谱相对带噪谱在部分频段有所调整，但噪声底仍明显高于干净信号在谐波间隙处的极低电平；"
        "全局与分段 SNR 的改善更多体现在时域误差与语谱结构上，不宜将图 2 理解为噪声底已被大幅压低到接近干净谱。",
    )
    add_picture(doc, RES / "spectrum_compare.png", 14.5)
    add_text_para(doc, "图 2  幅度谱对比（带噪 / 增强 / 干净）", first_line_cm=0, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_text_para(doc, "图 3 为语谱图对比，对应课程中的短时频谱分析直观展示。")
    add_picture(doc, RES / "spectrogram_compare.png", 15.0)
    add_text_para(doc, "图 3  语谱图对比（左：带噪；中：增强；右：干净）", first_line_cm=0, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_text_para(doc, "图 4 为非语音段估计得到的噪声幅度谱偏置 μ，对应论文中的 bias estimation。")
    add_picture(doc, RES / "noise_bias_spectrum.png", 14.0)
    add_text_para(doc, "图 4  非语音段估计的噪声幅度谱", first_line_cm=0, align=WD_ALIGN_PARAGRAPH.CENTER)

    add_text_para(
        doc,
        "使用方法：在已安装依赖的环境中运行 python app_gui.py 打开界面；或运行 python run_experiment.py 复现本报告指标与图像。"
        "Windows 下亦可使用交付目录中的启动脚本。现场录音取决于是否成功安装音频库及是否有麦克风；批处理自检日志记录了该环境探测结果。",
    )
    add_heading2(doc, "3.1 代码位置说明")
    add_text_para(
        doc,
        "核心函数 spectral_subtraction(x, params, noise_end_sample) 完成分析—修改—合成；"
        "BollParams 集中存放与论文一致的帧长、门限等超参数；snr_db 与 segmental_snr_db 用于客观评价。"
        "图形界面在处理前后绘制波形与语谱，并可保存 WAV。完整可执行代码电子版与本报告一并提交；"
        "源码文件位于项目「源码」目录，附录 A 给出 spectral_subtraction.py 全文（等宽字体，保留缩进）。",
    )

    add_heading1(doc, "4. 结论")
    add_text_para(
        doc,
        "本课程项目精读 Boll 谱减法文献，将短时频谱分析、频域系统函数与重叠相加重建等环节与《信号与系统》知识点对照实现。"
        "在合成可复现示例上，算法有效提升全局与分段信噪比，图形界面便于演示波形与语谱变化。"
        "与论文直升机实测及 DRT 主观评价不同，本文客观指标仅针对合成信号，现场麦克风采集需在验收机器上根据设备条件启用。"
        "后续可增加更稳健的语音活动检测、自适应噪声更新，以及与课程中系统频率响应测量相关的对比实验。",
    )

    add_heading1(doc, "参考文献")
    refs = [
        "Boll S F, Suppression of Acoustic Noise in Speech Using Spectral Subtraction, IEEE Transactions on Acoustics, Speech, and Signal Processing, 1979, 27(2): 113-120",
        "Allen J, Short Term Spectral Analysis, Synthesis, and Modification by Discrete Fourier Transform, IEEE Transactions on Acoustics, Speech, and Signal Processing, 1977, 25(3): 235-239",
        "Lim J S, and Oppenheim A V, All-Pole Modeling of Degraded Speech, IEEE Transactions on Acoustics, Speech, and Signal Processing, 1978, 26(3): 197-210",
    ]
    for rtext in refs:
        para = doc.add_paragraph()
        set_para_format(para, line_spacing=1.0, first_line_cm=0, space_before_pt=0, space_after_pt=0)
        run = para.add_run(rtext)
        set_run_font(run, size_pt=9)

    doc.add_page_break()
    add_heading1(doc, "附录 A  spectral_subtraction.py 完整源码")
    add_text_para(
        doc,
        "以下为项目源码目录中 spectral_subtraction.py 的全文，采用等宽字体排版并保留缩进。其余模块见源码目录。",
    )
    code_text = (SRC / "spectral_subtraction.py").read_text(encoding="utf-8")
    add_code_block(doc, code_text, size=7.0)

    OUT.mkdir(parents=True, exist_ok=True)
    out_docx = OUT / "信号与系统课程项目报告.docx"
    doc.save(str(out_docx))
    print("saved", out_docx)

    with ZipFile(out_docx) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    print("has_caret_brace", "^{" in xml)
    print("has_truncated_marker", bool(re.search(r"sample_rate: i(?!nt)", xml)))
    print("has_appendix", "附录 A" in xml)
    return out_docx


if __name__ == "__main__":
    note = sys.argv[1] if len(sys.argv) > 1 else None
    build(run_note=note)
