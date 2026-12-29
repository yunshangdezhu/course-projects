# -*- coding: utf-8 -*-
"""
Tkinter GUI for Boll (1979) spectral subtraction demo.
Supports: generate example / load wav / optional microphone record / playback / process / save / export plots.
Batch self-check: python app_gui.py --selftest
"""
from __future__ import annotations

import argparse
import sys
import threading
import traceback
from pathlib import Path

import numpy as np

if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

from signal_gen import generate_example, load_wav, save_wav
from spectral_subtraction import (
    BollParams,
    segmental_snr_db,
    snr_db,
    spectral_subtraction,
)

HAS_SOUNDDEVICE = False
try:
    import sounddevice as sd

    HAS_SOUNDDEVICE = True
except Exception:
    sd = None


class AppState:
    def __init__(self):
        self.sr = 8000
        self.noisy = None
        self.clean = None
        self.enhanced = None
        self.noise_end = None
        self.last_info = None


def _default_outdir() -> Path:
    if getattr(sys, "frozen", False):
        # 交付/SpectralSubtraction/SpectralSubtraction.exe -> project_root/实验结果
        cand = Path(sys.executable).resolve().parents[2] / "实验结果"
        if cand.parent.exists():
            return cand
        return Path(sys.executable).resolve().parent / "实验结果"
    return Path(__file__).resolve().parents[1] / "实验结果"


def run_process(state: AppState, use_residual: bool = True, use_atten: bool = True):
    if state.noisy is None:
        raise RuntimeError("当前无输入信号，请先生成示例、打开 WAV 或录音。")
    params = BollParams(
        sample_rate=state.sr,
        use_residual_min=use_residual,
        use_nonspeech_atten=use_atten,
    )
    y, info = spectral_subtraction(
        state.noisy, params, noise_end_sample=state.noise_end
    )
    state.enhanced = y
    state.last_info = info
    return y, info


def selftest(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    ok = True
    try:
        data = generate_example(seed=20261212)
        st = AppState()
        st.sr = data["sample_rate"]
        st.noisy = data["noisy"]
        st.clean = data["clean"]
        st.noise_end = data["noise_end_sample"]
        y, info = run_process(st)
        snr_i = snr_db(st.clean, st.noisy)
        snr_o = snr_db(st.clean, y)
        ssnr_i = segmental_snr_db(st.clean, st.noisy)
        ssnr_o = segmental_snr_db(st.clean, y)
        log.append(f"selftest OK frames={info['n_frames']}")
        log.append(f"SNR {snr_i:.2f} -> {snr_o:.2f} dB")
        log.append(f"segSNR {ssnr_i:.2f} -> {ssnr_o:.2f} dB")
        log.append(f"HAS_SOUNDDEVICE={HAS_SOUNDDEVICE}")

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        t = np.arange(len(st.noisy)) / st.sr
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(t, st.noisy, label="带噪 (noisy)", lw=0.7, color="#D96B27", alpha=0.8)
        ax.plot(t, y, label="增强 (enhanced)", lw=0.75, color="#008787")
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("幅值")
        ax.legend(loc="upper right")
        ax.grid(True, linestyle="--", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "gui_selftest_waveform.png", dpi=140)
        plt.close(fig)
        save_wav(out_dir / "gui_selftest_enhanced.wav", y, st.sr)
    except Exception as e:
        ok = False
        log.append("selftest FAIL: " + repr(e))
        log.append(traceback.format_exc())
    (out_dir / "gui_selftest_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    for line in log:
        print(line)
    return 0 if ok else 1


def build_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    import matplotlib

    matplotlib.use("TkAgg")
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    from scipy.signal import spectrogram as scipy_spectrogram

    state = AppState()
    is_recording = {"flag": False}

    root = tk.Tk()
    root.title("Boll 谱减法语音降噪演示 — 信号与系统课程项目（第九组）")
    root.geometry("1040x730")
    root.minsize(920, 640)

    frm = ttk.Frame(root, padding=10)
    frm.pack(fill=tk.BOTH, expand=True)

    status = tk.StringVar(
        value="就绪。可生成示例、打开 WAV"
        + ("，或现场录音与试听。" if HAS_SOUNDDEVICE else "（未检测到 sounddevice，现场录音/播放不可用）。")
    )
    rec_seconds = tk.StringVar(value="3.0")
    use_residual = tk.BooleanVar(value=True)
    use_atten = tk.BooleanVar(value=True)

    fig = Figure(figsize=(9.6, 5.4), dpi=100, facecolor="#FAFAFA")
    axes = fig.subplots(2, 2)
    canvas = FigureCanvasTkAgg(fig, master=frm)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=(0, 8))

    def _safe_spec(sig: np.ndarray, sr: int):
        freqs, times, Sxx = scipy_spectrogram(
            sig, fs=sr, window="hann", nperseg=256, noverlap=128, nfft=256, mode="psd"
        )
        return freqs, times, 10.0 * np.log10(np.maximum(Sxx, 1e-12))

    def redraw():
        for ax in axes.ravel():
            ax.clear()
        y_lim = None
        vmax = None
        vmin = None
        if state.noisy is not None:
            t = np.arange(len(state.noisy)) / state.sr
            y_lim = max(float(np.max(np.abs(state.noisy))) * 1.08, 0.5)
            axes[0, 0].plot(t, state.noisy, lw=0.75, color="#D96B27")
            axes[0, 0].set_ylim(-y_lim, y_lim)
            axes[0, 0].set_title("带噪波形", fontsize=11, fontweight="bold")
            axes[0, 0].set_xlabel("时间 / s")
            axes[0, 0].set_ylabel("幅值")
            axes[0, 0].grid(True, linestyle="--", alpha=0.25)

            f_n, t_n, S_n = _safe_spec(state.noisy, state.sr)
            vmax = float(np.percentile(S_n, 99.5))
            vmin = vmax - 65.0
            axes[1, 0].pcolormesh(t_n, f_n, S_n, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax)
            axes[1, 0].set_title("带噪语谱", fontsize=11, fontweight="bold")
            axes[1, 0].set_xlabel("时间 / s")
            axes[1, 0].set_ylabel("频率 / Hz")

        if state.enhanced is not None:
            t = np.arange(len(state.enhanced)) / state.sr
            axes[0, 1].plot(t, state.enhanced, lw=0.75, color="#008787")
            if y_lim is not None:
                axes[0, 1].set_ylim(-y_lim, y_lim)
            axes[0, 1].set_title("处理后波形", fontsize=11, fontweight="bold")
            axes[0, 1].set_xlabel("时间 / s")
            axes[0, 1].set_ylabel("幅值")
            axes[0, 1].grid(True, linestyle="--", alpha=0.25)

            f_e, t_e, S_e = _safe_spec(state.enhanced, state.sr)
            axes[1, 1].pcolormesh(t_e, f_e, S_e, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax)
            axes[1, 1].set_title("处理后语谱", fontsize=11, fontweight="bold")
            axes[1, 1].set_xlabel("时间 / s")
            axes[1, 1].set_ylabel("频率 / Hz")
        else:
            axes[0, 1].set_title("处理后波形（点击“运行谱减法”生成）", fontsize=10, color="#667785")
            axes[1, 1].set_title("处理后语谱（等待运行）", fontsize=10, color="#667785")

        fig.tight_layout(pad=1.4)
        canvas.draw_idle()

    def on_generate():
        data = generate_example(seed=20261212)
        state.sr = data["sample_rate"]
        state.noisy = data["noisy"]
        state.clean = data["clean"]
        state.noise_end = data["noise_end_sample"]
        state.enhanced = None
        status.set(
            f"已生成合成示例 seed={data['seed']}，活动区目标 SNR={data['target_snr_db']} dB（非论文直升机录音）。点击“运行谱减法”查看结果。"
        )
        redraw()

    def on_load():
        path = filedialog.askopenfilename(
            filetypes=[("WAV 音频", "*.wav"), ("所有文件", "*.*")]
        )
        if not path:
            return
        try:
            x, sr = load_wav(path)
            if len(x) < 256:
                raise ValueError("音频过短（不足 256 采样点），无法分帧处理。")
            state.sr = sr
            state.noisy = x
            state.clean = None
            state.noise_end = int(0.3 * sr)
            state.enhanced = None
            status.set(f"已载入 {Path(path).name}（sr={sr} Hz，时长 {len(x)/sr:.2f} s），默认前 0.3 s 用作噪声估计。")
            redraw()
        except Exception as e:
            messagebox.showerror("打开 WAV 失败", f"无法读取音频文件：\n{e}")

    def on_record():
        if not HAS_SOUNDDEVICE:
            messagebox.showwarning("录音不可用", "未安装 sounddevice 或无可用音频设备。请使用“生成示例”或“打开 WAV”。")
            return
        if is_recording["flag"]:
            return
        try:
            sec = float(rec_seconds.get().strip())
            if not (0.5 <= sec <= 60.0):
                raise ValueError("录音秒数需在 0.5 到 60.0 之间。")
        except Exception as e:
            messagebox.showerror("参数错误", f"无效录音秒数：{e}")
            return

        sr = state.sr
        is_recording["flag"] = True
        btn_record.config(state=tk.DISABLED)
        status.set(f"正在录音 {sec:.1f} s … 请保持开头 0.3 s 安静以便估计环境噪声。")

        def _rec():
            try:
                audio = sd.rec(int(sec * sr), samplerate=sr, channels=1, dtype="float64")
                sd.wait()
                arr = audio.reshape(-1)

                def _on_ok():
                    state.noisy = arr
                    state.clean = None
                    state.noise_end = int(0.3 * sr)
                    state.enhanced = None
                    is_recording["flag"] = False
                    btn_record.config(state=tk.NORMAL)
                    status.set(f"录音完成（{sec:.1f} s，sr={sr} Hz）。前 0.3 s 用作噪声估计，请点击“运行谱减法”。")
                    redraw()

                root.after(0, _on_ok)
            except Exception as exc:
                err_msg = str(exc)

                def _on_err():
                    is_recording["flag"] = False
                    btn_record.config(state=tk.NORMAL)
                    status.set("录音失败：" + err_msg)
                    messagebox.showerror("录音失败", err_msg)

                root.after(0, _on_err)

        threading.Thread(target=_rec, daemon=True).start()

    def _play_signal(sig: np.ndarray | None, label: str):
        if not HAS_SOUNDDEVICE:
            messagebox.showwarning("播放不可用", "未安装 sounddevice，无法播放音频。")
            return
        if sig is None:
            messagebox.showinfo("提示", f"当前没有可播放的{label}信号。")
            return
        try:
            sd.stop()
            peak = float(np.max(np.abs(sig))) + 1e-12
            sd.play(np.clip(sig / max(peak, 1.0), -1.0, 1.0), samplerate=state.sr)
            status.set(f"正在播放：{label}（sr={state.sr} Hz，时长 {len(sig)/state.sr:.2f} s）")
        except Exception as e:
            messagebox.showerror("播放失败", str(e))

    def on_process():
        try:
            y, info = run_process(state, use_residual.get(), use_atten.get())
            msg = f"处理完成：frames={info['n_frames']}"
            if state.clean is not None:
                s_in = snr_db(state.clean, state.noisy)
                s_out = snr_db(state.clean, y)
                ss_in = segmental_snr_db(state.clean, state.noisy)
                ss_out = segmental_snr_db(state.clean, y)
                msg += f"，SNR {s_in:.2f}->{s_out:.2f} dB（+{s_out - s_in:.2f}），分段 SNR {ss_in:.2f}->{ss_out:.2f} dB"
            status.set(msg)
            redraw()
        except Exception as e:
            messagebox.showerror("处理失败", str(e))

    def on_save():
        if state.enhanced is None:
            messagebox.showinfo("提示", "请先运行谱减法")
            return
        path = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")])
        if not path:
            return
        try:
            save_wav(path, state.enhanced, state.sr)
            status.set("已保存输出 WAV：" + path)
        except Exception as e:
            messagebox.showerror("保存失败", str(e))

    def on_export_fig():
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if not path:
            return
        try:
            fig.savefig(path, dpi=200)
            status.set("已导出图像：" + path)
        except Exception as e:
            messagebox.showerror("导出失败", str(e))

    # Row 1: Signal input & algorithm controls
    bar1 = ttk.Frame(frm)
    bar1.pack(fill=tk.X, pady=(0, 4))
    ttk.Button(bar1, text="生成示例", command=on_generate).pack(side=tk.LEFT, padx=3)
    ttk.Button(bar1, text="打开 WAV", command=on_load).pack(side=tk.LEFT, padx=3)
    btn_record = ttk.Button(bar1, text="现场录音", command=on_record)
    btn_record.pack(side=tk.LEFT, padx=3)
    ttk.Label(bar1, text="录音秒数").pack(side=tk.LEFT, padx=(4, 2))
    ttk.Entry(bar1, textvariable=rec_seconds, width=5).pack(side=tk.LEFT, padx=2)
    ttk.Separator(bar1, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
    ttk.Checkbutton(bar1, text="残留噪声抑制", variable=use_residual).pack(side=tk.LEFT, padx=4)
    ttk.Checkbutton(bar1, text="非语音衰减", variable=use_atten).pack(side=tk.LEFT, padx=4)
    ttk.Button(bar1, text="运行谱减法", command=on_process).pack(side=tk.LEFT, padx=6)

    # Row 2: Audio playback & export controls
    bar2 = ttk.Frame(frm)
    bar2.pack(fill=tk.X, pady=(0, 4))
    btn_play_noisy = ttk.Button(bar2, text="播放带噪", command=lambda: _play_signal(state.noisy, "带噪输入"))
    btn_play_enh = ttk.Button(bar2, text="播放增强", command=lambda: _play_signal(state.enhanced, "谱减增强"))
    if not HAS_SOUNDDEVICE:
        btn_play_noisy.config(state=tk.DISABLED)
        btn_play_enh.config(state=tk.DISABLED)
    btn_play_noisy.pack(side=tk.LEFT, padx=3)
    btn_play_enh.pack(side=tk.LEFT, padx=3)
    ttk.Separator(bar2, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
    ttk.Button(bar2, text="保存输出 WAV", command=on_save).pack(side=tk.LEFT, padx=3)
    ttk.Button(bar2, text="导出当前图", command=on_export_fig).pack(side=tk.LEFT, padx=3)

    ttk.Label(frm, textvariable=status, wraplength=980).pack(fill=tk.X, pady=(4, 0))

    on_generate()
    root.mainloop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--outdir", default=str(_default_outdir()))
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(selftest(Path(args.outdir)))
    build_gui()


if __name__ == "__main__":
    main()
