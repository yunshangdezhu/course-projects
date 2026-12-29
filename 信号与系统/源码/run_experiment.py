# -*- coding: utf-8 -*-
"""Batch experiment: generate example, run Boll spectral subtraction + 5-group ablation, save figures/metrics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram as scipy_spectrogram

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from signal_gen import generate_example, save_wav
from spectral_subtraction import (
    BollParams,
    segmental_snr_db,
    snr_db,
    spectral_subtraction,
)

# Configure clean Chinese + academic plot styling
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ABLATION_CONFIGS = [
    (
        "only_sub",
        "仅谱减\n无后处理",
        "仅幅度谱减（两项关）",
        dict(use_residual_min=False, use_nonspeech_atten=False, magnitude_averaging=1),
    ),
    (
        "only_resid",
        "仅残留\n抑制",
        "仅残留噪声抑制",
        dict(use_residual_min=True, use_nonspeech_atten=False, magnitude_averaging=1),
    ),
    (
        "only_atten",
        "仅非语音\n衰减",
        "仅非语音衰减",
        dict(use_residual_min=False, use_nonspeech_atten=True, magnitude_averaging=1),
    ),
    (
        "default",
        "默认配置\n两项均开",
        "两项均开（默认）",
        dict(use_residual_min=True, use_nonspeech_atten=True, magnitude_averaging=1),
    ),
    (
        "avg3_both",
        "三帧平均\n+两项",
        "三帧幅度平均 + 两项后处理",
        dict(use_residual_min=True, use_nonspeech_atten=True, magnitude_averaging=3),
    ),
]


def _compute_spec_db(sig: np.ndarray, sr: int, nfft: int = 256, noverlap: int = 128):
    """Compute power spectrogram in dB with a safe floor (avoids log10(0) warnings & white blanks)."""
    freqs, times, Sxx = scipy_spectrogram(
        sig,
        fs=sr,
        window="hann",
        nperseg=nfft,
        noverlap=noverlap,
        nfft=nfft,
        mode="psd",
    )
    spec_db = 10.0 * np.log10(np.maximum(Sxx, 1e-12))
    return freqs, times, spec_db


def plot_results(
    out_dir: Path,
    clean: np.ndarray,
    noisy: np.ndarray,
    enhanced: np.ndarray,
    sr: int,
    mu: np.ndarray | None,
    frame_len: int = 256,
    ablation_rows: list[dict] | None = None,
    title_prefix: str = "",
):
    out_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(len(noisy)) / sr
    y_lim = max(float(np.max(np.abs(noisy))) * 1.08, 0.85)

    # 1. Waveform comparison
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.8), sharex=True)
    series = [
        (clean, "干净参考 (clean)", "#1B6CA8"),
        (noisy, "带噪输入 (noisy)", "#D96B27"),
        (enhanced, "谱减增强 (enhanced)", "#008787"),
    ]
    for ax, (sig, lab, col) in zip(axes, series):
        ax.plot(t, sig, lw=0.75, color=col)
        ax.set_ylim(-y_lim, y_lim)
        ax.set_ylabel(lab, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_title(title_prefix + "时域波形对比（合成示例，seed=20261212）", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("时间 / s", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out_dir / "waveform_compare.png", dpi=200)
    plt.close(fig)

    # 2. Amplitude spectra comparison
    def mag_db(x: np.ndarray) -> np.ndarray:
        X = np.fft.rfft(x * np.hanning(len(x)))
        return 20.0 * np.log10(np.abs(X) + 1e-12)

    f = np.fft.rfftfreq(len(noisy), 1.0 / sr)
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    ax.plot(f, mag_db(noisy), label="带噪输入 (noisy)", lw=0.9, color="#D96B27", alpha=0.88)
    ax.plot(f, mag_db(enhanced), label="谱减增强 (enhanced)", lw=0.9, color="#008787", alpha=0.92)
    ax.plot(f, mag_db(clean), label="干净参考 (clean)", lw=0.85, color="#1B6CA8", alpha=0.80)
    ax.set_xlim(0, sr / 2)
    ax.set_xlabel("频率 / Hz", fontsize=10.5)
    ax.set_ylabel("幅度 / dB", fontsize=10.5)
    ax.set_title(title_prefix + "整段信号幅度谱对比", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_dir / "spectrum_compare.png", dpi=200)
    plt.close(fig)

    # 3. Unified-scale spectrograms (no divide-by-zero warnings, no white blanks)
    specs = [_compute_spec_db(s, sr, nfft=frame_len, noverlap=frame_len // 2) for s in (noisy, enhanced, clean)]
    vmax = float(np.percentile(specs[0][2], 99.5))
    vmin = vmax - 65.0

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), sharey=True)
    titles = ["带噪输入 (noisy)", "谱减增强 (enhanced)", "干净参考 (clean)"]
    mesh = None
    for ax, (freqs, times, Sdb), lab in zip(axes, specs, titles):
        mesh = ax.pcolormesh(
            times,
            freqs,
            Sdb,
            shading="gouraud",
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(lab, fontsize=11, fontweight="bold", color="#0F1D2E", pad=6)
        ax.set_xlabel("时间 / s", fontsize=10)
        ax.set_ylim(0, sr / 2)
    axes[0].set_ylabel("频率 / Hz", fontsize=10)
    cbar = fig.colorbar(mesh, ax=axes.ravel().tolist(), pad=0.015, fraction=0.022)
    cbar.set_label("功率谱密度 / dB", fontsize=9.5)
    fig.suptitle(title_prefix + "短时语谱图对比（统一 dB 色阶）", fontsize=12.5, fontweight="bold", color="#0F1D2E", y=1.01)
    fig.savefig(out_dir / "spectrogram_compare.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 4. Noise bias spectrum
    if mu is not None:
        f_mu = np.fft.rfftfreq(frame_len, 1.0 / sr)
        fig, ax = plt.subplots(figsize=(8.4, 3.6))
        ax.plot(f_mu, 20.0 * np.log10(mu + 1e-12), color="#008787", lw=1.6)
        ax.fill_between(f_mu, 20.0 * np.log10(mu + 1e-12), np.min(20.0 * np.log10(mu + 1e-12)) - 1.0, color="#008787", alpha=0.10)
        ax.set_xlim(0, sr / 2)
        ax.set_xlabel("频率 / Hz", fontsize=10.5)
        ax.set_ylabel("噪声幅度偏置 / dB", fontsize=10.5)
        ax.set_title("非语音段估计的噪声幅度谱偏置 μ(k)（片头 20 帧均值）", fontsize=11.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_dir / "noise_bias_spectrum.png", dpi=200)
        plt.close(fig)

    # 5. Ablation comparison chart (matches PPT aesthetic)
    if ablation_rows:
        labels = [r["short_label"] for r in ablation_rows]
        g_vals = [r["snr_out_db"] for r in ablation_rows]
        s_vals = [r["segmental_snr_out_db"] for r in ablation_rows]
        x = np.arange(len(labels))
        width = 0.35

        fig, ax = plt.subplots(figsize=(9.2, 5.1), facecolor="white")
        ax.set_facecolor("white")

        # Highlight default config column subtly
        default_idx = next((i for i, r in enumerate(ablation_rows) if r["key"] == "default"), None)
        if default_idx is not None:
            ax.axvspan(default_idx - 0.44, default_idx + 0.44, color="#DEF3F0", alpha=0.55, zorder=0)

        bars1 = ax.bar(
            x - width / 2,
            g_vals,
            width,
            label="全局 SNR",
            color="#008787",
            edgecolor="none",
            zorder=3,
        )
        bars2 = ax.bar(
            x + width / 2,
            s_vals,
            width,
            label="分段 SNR",
            color="#D48C2E",
            edgecolor="none",
            zorder=3,
        )

        for b in bars1:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.25,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
                color="#0F1D2E",
            )
        for b in bars2:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.25,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
                color="#7A4E10",
            )

        ax.set_ylabel("输出 SNR / dB", fontsize=11.5, fontweight="bold", color="#0F1D2E")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10.5, color="#1C2834")
        ax.set_ylim(0, 14.0)
        ax.yaxis.grid(True, linestyle="-", color="#DCE4E5", linewidth=0.8, zorder=1)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#8FA1AC")
        ax.tick_params(axis="y", colors="#5B6C7C", labelsize=10)
        ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=11)

        if default_idx is not None:
            ax.text(
                default_idx,
                13.15,
                "默认推荐",
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="#006666",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#DEF3F0", edgecolor="#008787", lw=0.8),
            )

        fig.tight_layout()
        fig.savefig(out_dir / "ablation_compare.png", dpi=260, facecolor="white")
        plt.close(fig)


def main():
    out_dir = Path(__file__).resolve().parents[1] / "实验结果"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(msg: str):
        print(msg)
        log_lines.append(msg)

    data = generate_example(seed=20261212, snr_db=5.0)
    sr = data["sample_rate"]
    clean, noisy = data["clean"], data["noisy"]
    noise_end = data["noise_end_sample"]

    save_wav(out_dir / "example_clean.wav", clean, sr)
    save_wav(out_dir / "example_noisy.wav", noisy, sr)

    params = BollParams(
        sample_rate=sr,
        frame_len=256,
        hop=128,
        noise_est_sec=noise_end / sr,
        use_residual_min=True,
        use_nonspeech_atten=True,
        magnitude_averaging=1,
    )
    enhanced, info = spectral_subtraction(noisy, params, noise_end_sample=noise_end)
    m = min(len(clean), len(enhanced), len(noisy))
    clean, noisy, enhanced = clean[:m], noisy[:m], enhanced[:m]
    save_wav(out_dir / "example_enhanced.wav", enhanced, sr)

    snr_in = snr_db(clean, noisy)
    snr_out = snr_db(clean, enhanced)
    ssnr_in = segmental_snr_db(clean, noisy)
    ssnr_out = segmental_snr_db(clean, enhanced)
    speech_sample_ratio = float(np.mean(np.abs(clean) > 0.02))
    speech_ratio = float(np.mean(info["speech_flags"]))

    # Run 5-group ablation with the exact same spectral_subtraction function
    ablation_rows = []
    for key, short_label, label, kw in ABLATION_CONFIGS:
        p = BollParams(
            sample_rate=sr,
            frame_len=params.frame_len,
            hop=params.hop,
            noise_est_sec=noise_end / sr,
            **kw,
        )
        y_ab, _ = spectral_subtraction(noisy, p, noise_end_sample=noise_end)
        y_ab = y_ab[:m]
        g_o = snr_db(clean, y_ab)
        s_o = segmental_snr_db(clean, y_ab)
        ablation_rows.append(
            {
                "key": key,
                "label": label,
                "short_label": short_label,
                "snr_out_db": g_o,
                "snr_improvement_db": g_o - snr_in,
                "segmental_snr_out_db": s_o,
                "segmental_snr_improvement_db": s_o - ssnr_in,
                "params": kw,
            }
        )

    log("=== Boll spectral subtraction batch experiment ===")
    log(f"signal: SYNTHETIC (seed={data['seed']}), NOT Boll helicopter recording")
    log(f"sample_rate={sr}, length={m/sr:.3f}s, noise_est={noise_end/sr:.3f}s")
    log(f"target mix SNR={data['target_snr_db']} dB, speech_sample_ratio={speech_sample_ratio:.4f}")
    log(f"frames={info['n_frames']}, noise_frames={info['n_noise_frames']}")
    log(f"SNR_in={snr_in:.2f} dB, SNR_out={snr_out:.2f} dB, delta={snr_out-snr_in:.2f} dB")
    log(f"segSNR_in={ssnr_in:.2f} dB, segSNR_out={ssnr_out:.2f} dB, delta={ssnr_out-ssnr_in:.2f} dB")
    log(f"speech_frame_ratio={speech_ratio:.3f}")
    log("--- 5-group ablation ---")
    for r in ablation_rows:
        log(
            f"  [{r['key']}] {r['label']}: "
            f"SNR={r['snr_out_db']:.2f} dB (+{r['snr_improvement_db']:.2f}), "
            f"segSNR={r['segmental_snr_out_db']:.2f} dB (+{r['segmental_snr_improvement_db']:.2f})"
        )

    metrics = {
        "signal_type": "synthetic_harmonic_plus_stationary_noise",
        "seed": data["seed"],
        "sample_rate": sr,
        "duration_sec": m / sr,
        "noise_est_sec": noise_end / sr,
        "target_snr_db": data["target_snr_db"],
        "speech_sample_ratio": speech_sample_ratio,
        "snr_in_db": snr_in,
        "snr_out_db": snr_out,
        "snr_improvement_db": snr_out - snr_in,
        "segmental_snr_in_db": ssnr_in,
        "segmental_snr_out_db": ssnr_out,
        "segmental_snr_improvement_db": ssnr_out - ssnr_in,
        "n_frames": int(info["n_frames"]),
        "n_noise_frames": int(info["n_noise_frames"]),
        "speech_frame_ratio": speech_ratio,
        "params": {
            "frame_len": params.frame_len,
            "hop": params.hop,
            "use_residual_min": params.use_residual_min,
            "use_nonspeech_atten": params.use_nonspeech_atten,
            "nonspeech_thresh_db": params.nonspeech_thresh_db,
            "nonspeech_atten_db": params.nonspeech_atten_db,
            "magnitude_averaging": params.magnitude_averaging,
        },
        "ablation": [
            {k: v for k, v in r.items() if k != "short_label"}
            for r in ablation_rows
        ],
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "experiment_log.txt").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )

    plot_results(
        out_dir,
        clean,
        noisy,
        enhanced,
        sr,
        info["mu"],
        frame_len=params.frame_len,
        ablation_rows=ablation_rows,
    )
    log(f"figures saved under {out_dir}")
    print("DONE")
    return metrics


if __name__ == "__main__":
    main()
