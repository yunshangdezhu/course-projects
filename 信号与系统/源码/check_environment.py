# -*- coding: utf-8 -*-
"""
36-item automated environment, algorithm, ablation, and deliverable self-check
for Group 09 — Boll (1979) Spectral Subtraction Course Project.
"""
from __future__ import annotations

import importlib
import json
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
RES = ROOT / "实验结果"
DELIV = ROOT / "交付"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from signal_gen import generate_example
from spectral_subtraction import (
    BollParams,
    hanning_window,
    segmental_snr_db,
    snr_db,
    spectral_subtraction,
)


def main() -> int:
    results: list[tuple[int, str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = ""):
        idx = len(results) + 1
        results.append((idx, name, bool(cond), detail))

    # --- A. 运行环境与依赖检查 (8 项) ---
    check(
        "Python 版本 >= 3.10",
        sys.version_info >= (3, 10),
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    )
    for mod in ("numpy", "scipy", "matplotlib", "soundfile", "docx", "tkinter"):
        try:
            importlib.import_module(mod)
            check(f"依赖库 {mod} 可导入", True, "OK")
        except Exception as e:
            check(f"依赖库 {mod} 可导入", False, repr(e))

    try:
        import sounddevice  # noqa: F401
        check("音频库 sounddevice 可导入", True, "现场录音与播放可用")
    except Exception as e:
        check("音频库 sounddevice 可导入", False, repr(e))

    # --- B. 核心算法与数学性质验证 (8 项) ---
    N, H = 256, 128
    w = hanning_window(N)
    cola_err = float(np.max(np.abs(w[:H] + w[H:] - 1.0)))
    check("周期 Hann 窗 50% 重叠满足 COLA (w[n]+w[n+N/2]=1)", cola_err < 1e-12, f"max_err={cola_err:.2e}")

    y_empty, info_empty = spectral_subtraction(np.array([], dtype=np.float64))
    check("空信号输入安全返回 0 帧", len(y_empty) == 0 and info_empty.get("n_frames") == 0, "OK")

    raised_invalid = False
    try:
        spectral_subtraction(np.zeros(512), BollParams(frame_len=0, hop=128))
    except ValueError:
        raised_invalid = True
    check("非法帧长/帧移参数正确抛出 ValueError", raised_invalid, "OK")

    data = generate_example(seed=20261212, snr_db=5.0)
    sr = data["sample_rate"]
    clean, noisy = data["clean"], data["noisy"]
    noise_end = data["noise_end_sample"]
    check("合成示例参数 (sr=8000, N=20000, seed=20261212)", sr == 8000 and len(clean) == 20000 and len(noisy) == 20000, f"sr={sr}, len={len(clean)}")

    speech_sample_ratio = float(np.mean(np.abs(clean) > 0.02))
    check("合成示例语音活动样本比例约 37.7%", abs(speech_sample_ratio - 0.37735) < 0.002, f"{speech_sample_ratio:.4%}")

    default_params = BollParams(
        sample_rate=sr,
        frame_len=256,
        hop=128,
        noise_est_sec=noise_end / sr,
        use_residual_min=True,
        use_nonspeech_atten=True,
        magnitude_averaging=1,
    )
    enhanced, info = spectral_subtraction(noisy, default_params, noise_end_sample=noise_end)
    check("主实验分帧数=155 且噪声估计帧数=20", info["n_frames"] == 155 and info["n_noise_frames"] == 20, f"frames={info['n_frames']}, noise={info['n_noise_frames']}")

    n_bins = len(info["mu"])
    df = sr / default_params.frame_len
    check("单帧实 FFT 频点数=129 且 Δf=31.25 Hz", n_bins == 129 and abs(df - 31.25) < 1e-9, f"bins={n_bins}, df={df} Hz")

    # Identity OLA check on interior samples [H : 19968 - H] when mu=0 (zero-noise clean signal)
    zero_pad_sig = clean.copy()
    p_id = BollParams(sample_rate=sr, frame_len=256, hop=128, use_residual_min=False, use_nonspeech_atten=False)
    y_id, _ = spectral_subtraction(zero_pad_sig, p_id, noise_end_sample=noise_end)
    id_err = float(np.max(np.abs(y_id[H : 19968 - H] - zero_pad_sig[H : 19968 - H])))
    check("纯信号无噪声恒等 OLA 重建误差 < 1e-10", id_err < 1e-10, f"max_err={id_err:.2e}")

    # --- C. 主实验指标与五组消融数值复算 (9 项) ---
    snr_in = snr_db(clean, noisy)
    snr_out = snr_db(clean, enhanced)
    ssnr_in = segmental_snr_db(clean, noisy)
    ssnr_out = segmental_snr_db(clean, enhanced)
    speech_ratio = float(np.mean(info["speech_flags"]))

    check("输入全局 SNR ≈ 0.79 dB", abs(snr_in - 0.79) < 0.02, f"{snr_in:.2f} dB")
    check("默认输出全局 SNR ≈ 9.65 dB (Δ≈+8.86 dB)", abs(snr_out - 9.65) < 0.02 and abs((snr_out - snr_in) - 8.86) < 0.02, f"{snr_out:.2f} dB (+{snr_out-snr_in:.2f})")
    check("输入分段 SNR ≈ -5.76 dB", abs(ssnr_in - (-5.76)) < 0.02, f"{ssnr_in:.2f} dB")
    check("默认输出分段 SNR ≈ 2.36 dB (Δ≈+8.13 dB)", abs(ssnr_out - 2.36) < 0.02 and abs((ssnr_out - ssnr_in) - 8.13) < 0.02, f"{ssnr_out:.2f} dB (+{ssnr_out-ssnr_in:.2f})")
    check("语音判定帧比例 ≈ 0.716", abs(speech_ratio - 0.716) < 0.005, f"{speech_ratio:.3f}")

    ablation_targets = [
        ("消融① 仅幅度谱减 ≈ 7.87 / 0.50 dB", dict(use_residual_min=False, use_nonspeech_atten=False, magnitude_averaging=1), 7.87, 0.50),
        ("消融② 仅残留噪声抑制 ≈ 9.40 / 1.92 dB", dict(use_residual_min=True, use_nonspeech_atten=False, magnitude_averaging=1), 9.40, 1.92),
        ("消融③ 仅非语音衰减 ≈ 7.89 / 0.50 dB", dict(use_residual_min=False, use_nonspeech_atten=True, magnitude_averaging=1), 7.89, 0.50),
        ("消融⑤ 三帧幅度平均+两项 ≈ 11.96 / 5.98 dB", dict(use_residual_min=True, use_nonspeech_atten=True, magnitude_averaging=3), 11.96, 5.98),
    ]
    for label, kw, exp_g, exp_s in ablation_targets:
        p = BollParams(sample_rate=sr, frame_len=256, hop=128, noise_est_sec=noise_end / sr, **kw)
        y_ab, _ = spectral_subtraction(noisy, p, noise_end_sample=noise_end)
        g_o, s_o = snr_db(clean, y_ab), segmental_snr_db(clean, y_ab)
        check(label, abs(g_o - exp_g) < 0.02 and abs(s_o - exp_s) < 0.02, f"{g_o:.2f} / {s_o:.2f} dB")

    # --- D. 实验结果文件完整性检查 (6 项) ---
    metrics_path = RES / "metrics.json"
    metrics_ok = False
    if metrics_path.exists():
        m_json = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics_ok = (
            abs(m_json.get("snr_out_db", -99) - snr_out) < 1e-6
            and len(m_json.get("ablation", [])) == 5
        )
    check("实验结果/metrics.json 完整且与实时复算一致", metrics_ok, str(metrics_path.name))

    log_path = RES / "experiment_log.txt"
    check("实验结果/experiment_log.txt 存在且非空", log_path.exists() and log_path.stat().st_size > 100, f"{log_path.stat().st_size if log_path.exists() else 0} B")

    wav_ok = True
    for wname in ("example_clean.wav", "example_noisy.wav", "example_enhanced.wav"):
        wp = RES / wname
        if not wp.exists():
            wav_ok = False
            break
        with wave.open(str(wp), "rb") as wf:
            if wf.getframerate() != 8000 or wf.getnchannels() != 1 or wf.getnframes() != 20000:
                wav_ok = False
    check("三份实验 WAV 音频格式正确 (8kHz/单声道/20000点)", wav_ok, "clean/noisy/enhanced")

    def _png_ok(names: tuple[str, ...]) -> bool:
        for nm in names:
            p = RES / nm
            if not p.exists():
                return False
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception:
                return False
        return True

    check("波形图与幅度谱对比图可读", _png_ok(("waveform_compare.png", "spectrum_compare.png")), "PNG OK")
    check("语谱图与噪声偏置谱图可读", _png_ok(("spectrogram_compare.png", "noise_bias_spectrum.png")), "PNG OK")
    check("五组消融对比图可读", _png_ok(("ablation_compare.png",)), "ablation_compare.png")

    # --- E. 交付物与工程规范检查 (5 项) ---
    src_files = ("spectral_subtraction.py", "signal_gen.py", "run_experiment.py", "app_gui.py", "build_report.py", "check_environment.py")
    check("源码目录全部核心脚本齐全", all((SRC / f).exists() for f in src_files), f"{len(src_files)} files")

    rep_docx = DELIV / "信号与系统课程项目报告.docx"
    rep_pdf = DELIV / "信号与系统课程项目报告.pdf"
    rep_ok = False
    if rep_docx.exists() and rep_pdf.exists():
        try:
            with zipfile.ZipFile(rep_docx) as z:
                rep_ok = z.testzip() is None and rep_pdf.read_bytes()[:5] == b"%PDF-"
        except Exception:
            rep_ok = False
    check("课程项目报告 Word 与 PDF 完整有效", rep_ok, "docx + pdf")

    check(
        "启动脚本与使用说明齐全",
        all((DELIV / f).exists() for f in ("启动界面.bat", "复现实验.bat", "使用说明.md")),
        "bat + md",
    )

    exe_path = DELIV / "SpectralSubtraction" / "SpectralSubtraction.exe"
    leftover_dir = DELIV / "SpectralSubtraction" / "实验结果"
    check(
        "可执行文件存在且无多余自检残留目录",
        exe_path.exists() and not leftover_dir.exists(),
        "exe OK" if exe_path.exists() else "missing exe",
    )

    ppt_path = ROOT / "演示汇报_第九组_谱减法语音降噪.pptx"
    prep_path = ROOT / "第九组_汇报演示与答辩准备文档.docx"
    pres_ok = False
    if ppt_path.exists() and prep_path.exists():
        try:
            with zipfile.ZipFile(ppt_path) as z1, zipfile.ZipFile(prep_path) as z2:
                pres_ok = z1.testzip() is None and z2.testzip() is None
        except Exception:
            pres_ok = False
    check("演示 PPT 与准备文档完整有效", pres_ok, "pptx + docx")

    # Print summary
    passed = sum(1 for _, _, ok, _ in results if ok)
    total = len(results)
    print(f"=== 第九组谱减降噪项目 {total} 项自动化自检 ===")
    for idx, name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"[{idx:02d}/{total:02d}] {tag}  {name}{suffix}")
    print(f"\n总计：{passed}/{total} 项通过")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
