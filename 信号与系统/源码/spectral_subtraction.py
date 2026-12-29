"""
Boll (1979) spectral subtraction for acoustic noise suppression in speech.

Implements the main analysis-synthesis pipeline from:
Steven F. Boll, "Suppression of Acoustic Noise in Speech Using Spectral
Subtraction," IEEE Trans. Acoust., Speech, Signal Process., vol. ASSP-27,
no. 2, pp. 113-120, Apr. 1979.

Core steps (paper Sec. III):
  - half-overlapped Hanning windows (256 @ 8 kHz, hop 128)
  - FFT magnitude, noise magnitude bias from nonspeech
  - bias removal + half-wave rectification
  - optional residual noise reduction (3-frame minimum)
  - optional nonspeech attenuation (T < -12 dB -> -30 dB)
  - keep original phase, IFFT, overlap-add

Simplifications vs. paper (documented in report):
  - magnitude averaging across frames is optional but default OFF
    (paper found residual-min superior to 3-frame averaging)
  - no dual-real packing of two windows into one FFT
  - speech/nonspeech for bias: either a fixed initial calibration
    interval, or energy-based detection using the paper's T criterion
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class BollParams:
    sample_rate: int = 8000
    frame_len: int = 256
    hop: int = 128  # 50% overlap
    noise_est_sec: float = 0.30  # ~300 ms calibration (paper)
    use_residual_min: bool = True
    use_nonspeech_atten: bool = True
    nonspeech_thresh_db: float = -12.0  # T threshold
    nonspeech_atten_db: float = -30.0  # c
    magnitude_averaging: int = 1  # 1 = off; 3 = paper averaging option
    spectral_floor: float = 0.0  # after half-wave; paper uses 0


def hanning_window(n: int) -> np.ndarray:
    """Periodic-style Hanning used for COLA with 50% overlap.
    w[k] = 0.5 - 0.5*cos(2*pi*k/N), k=0..N-1  (same as np.hanning for N+1 trimmed)
    For exact COLA with hop=N/2: sum of shifted Hann = 1 for the common form
    0.5*(1-cos(2*pi*n/(N-1))) is approximate; we use periodic Hann.
    """
    n = int(n)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def estimate_noise_magnitude(
    frames_mag: np.ndarray,
    n_noise_frames: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Average magnitude spectrum over first n_noise_frames (nonspeech).
    Returns (mu, max_residual) where max_residual is max |X|-mu over noise frames
    after half-wave (for residual reduction).
    """
    n_noise_frames = max(1, min(n_noise_frames, frames_mag.shape[0]))
    mu = np.mean(frames_mag[:n_noise_frames], axis=0)
    residuals = np.maximum(frames_mag[:n_noise_frames] - mu, 0.0)
    max_resid = np.max(residuals, axis=0) if n_noise_frames > 0 else np.zeros_like(mu)
    return mu, max_resid


def spectral_subtraction(
    x: np.ndarray,
    params: Optional[BollParams] = None,
    noise_end_sample: Optional[int] = None,
) -> Tuple[np.ndarray, dict]:
    """
    Apply Boll spectral subtraction to mono signal x.

    Parameters
    ----------
    x : 1-D float array
    params : BollParams
    noise_end_sample : if given, use x[:noise_end_sample] as nonspeech for bias;
        otherwise use params.noise_est_sec from the start.

    Returns
    -------
    y : enhanced signal (same length as x, float64)
    info : dict with mu, frame count, SNR helpers, etc.
    """
    if params is None:
        params = BollParams()
    if params.frame_len <= 0 or params.hop <= 0:
        raise ValueError("frame_len and hop must be positive integers")
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    orig_len = len(x)
    if orig_len == 0:
        return x.copy(), {"n_frames": 0, "n_noise_frames": 0}
    n = orig_len
    N = int(params.frame_len)
    H = int(params.hop)
    win = hanning_window(N)

    if noise_end_sample is None:
        noise_end_sample = int(params.noise_est_sec * params.sample_rate)
    noise_end_sample = int(np.clip(noise_end_sample, N, max(N, n)))

    # Frame the signal
    n_frames = 1 + max(0, (n - N) // H)
    if n_frames < 1:
        return x.copy(), {"n_frames": 0}

    # Pad so last frame fits
    need = (n_frames - 1) * H + N
    if need > n:
        x = np.pad(x, (0, need - n))
        n = len(x)

    mags = np.zeros((n_frames, N // 2 + 1), dtype=np.float64)
    phases = np.zeros((n_frames, N // 2 + 1), dtype=np.float64)
    for i in range(n_frames):
        seg = x[i * H : i * H + N] * win
        X = np.fft.rfft(seg)
        mags[i] = np.abs(X)
        phases[i] = np.angle(X)

    n_noise_frames = 1 + max(0, (noise_end_sample - N) // H)
    n_noise_frames = max(1, min(n_noise_frames, n_frames))
    mu, max_resid = estimate_noise_magnitude(mags, n_noise_frames)

    # Optional magnitude averaging (paper Sec. II-E / III-D)
    M = max(1, int(params.magnitude_averaging))
    if M > 1:
        avg = np.copy(mags)
        for i in range(n_frames):
            lo = max(0, i - (M - 1) // 2)
            hi = min(n_frames, lo + M)
            lo = max(0, hi - M)
            avg[i] = np.mean(mags[lo:hi], axis=0)
        work = avg
    else:
        work = mags

    # Bias removal + half-wave rectification
    S = np.maximum(work - mu, params.spectral_floor)

    # Residual noise reduction: min over 3 adjacent frames when below max residual
    if params.use_residual_min and n_frames >= 3:
        S_min = np.copy(S)
        for i in range(n_frames):
            lo = max(0, i - 1)
            hi = min(n_frames, i + 2)
            local_min = np.min(S[lo:hi], axis=0)
            mask = S[i] < max_resid
            S_min[i] = np.where(mask, local_min, S[i])
        S = S_min
        # one-frame delay is inherent when using future frame; we keep causal+1 look

    # Nonspeech attenuation (paper Sec. II-H / III-H)
    atten = 10.0 ** (params.nonspeech_atten_db / 20.0)
    speech_flags = np.ones(n_frames, dtype=bool)
    if params.use_nonspeech_atten:
        # T = 10*log10( mean(|S|^2) / mean(mu^2) )  — paper: average power ratio
        mu_pow = np.mean(mu ** 2) + 1e-12
        for i in range(n_frames):
            T = 10.0 * np.log10(np.mean(S[i] ** 2) / mu_pow + 1e-12)
            if T < params.nonspeech_thresh_db:
                speech_flags[i] = False
                S[i] = atten * work[i]  # c * X (paper uses c*X during nonspeech)

    # Reconstruct with original phase, overlap-add.
    # Paper: analysis Hanning + OLA of unmodified IFFT frames recovers identity
    # because half-overlapped Hann sums to 1. Do NOT window again on synthesis.
    y = np.zeros(n, dtype=np.float64)
    for i in range(n_frames):
        mag = S[i]
        Y = mag * np.exp(1j * phases[i])
        frame = np.fft.irfft(Y, n=N).real
        start = i * H
        y[start : start + N] += frame
    y = y[:orig_len]
    info = {
        "n_frames": n_frames,
        "n_noise_frames": n_noise_frames,
        "mu": mu,
        "max_resid": max_resid,
        "speech_flags": speech_flags,
        "params": params,
    }
    return y, info


def snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    clean = np.asarray(clean, dtype=np.float64).reshape(-1)
    noisy = np.asarray(noisy, dtype=np.float64).reshape(-1)
    m = min(len(clean), len(noisy))
    clean, noisy = clean[:m], noisy[:m]
    noise = noisy - clean
    p_s = np.mean(clean ** 2) + 1e-12
    p_n = np.mean(noise ** 2) + 1e-12
    return float(10.0 * np.log10(p_s / p_n))


def segmental_snr_db(
    clean: np.ndarray,
    est: np.ndarray,
    frame_len: int = 256,
    hop: int = 128,
) -> float:
    clean = np.asarray(clean, dtype=np.float64).reshape(-1)
    est = np.asarray(est, dtype=np.float64).reshape(-1)
    m = min(len(clean), len(est))
    clean, est = clean[:m], est[:m]
    vals = []
    for i in range(0, m - frame_len + 1, hop):
        c = clean[i : i + frame_len]
        e = est[i : i + frame_len]
        err = e - c
        p_s = np.mean(c ** 2)
        if p_s < 1e-10:
            continue
        p_e = np.mean(err ** 2) + 1e-12
        vals.append(10.0 * np.log10(p_s / p_e))
    if not vals:
        return float("nan")
    return float(np.mean(vals))
