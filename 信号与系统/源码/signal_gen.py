# -*- coding: utf-8 -*-
"""Synthetic speech-like signal + stationary noise (reproducible).

NOT the helicopter recording from Boll 1979. Used only for our local demo:
harmonic vowel-like bursts with silence for noise estimation, plus additive
stationary colored noise.
"""
from __future__ import annotations

import numpy as np
from pathlib import Path

try:
    import soundfile as sf
except ImportError:
    sf = None


def generate_example(
    sample_rate: int = 8000,
    duration_sec: float = 2.5,
    seed: int = 20261212,
    snr_db: float = 5.0,
    noise_only_sec: float = 0.35,
) -> dict:
    """Return dict with clean, noise, noisy, sr, noise_end_sample."""
    rng = np.random.default_rng(seed)
    n = int(sample_rate * duration_sec)
    clean = np.zeros(n, dtype=np.float64)

    syllables = [
        (0.40, 0.75, 120.0, [1.0, 0.55, 0.30, 0.18]),
        (0.90, 1.30, 150.0, [1.0, 0.45, 0.35, 0.12]),
        (1.50, 2.05, 100.0, [1.0, 0.60, 0.25, 0.20]),
    ]
    for t0, t1, f0, amps in syllables:
        i0, i1 = int(t0 * sample_rate), int(t1 * sample_rate)
        tt = np.arange(i1 - i0) / sample_rate
        env = np.hanning(len(tt))
        s = np.zeros_like(tt)
        for k, a in enumerate(amps, start=1):
            s += a * np.sin(2 * np.pi * (k * f0) * tt)
        clean[i0:i1] += env * s

    peak = np.max(np.abs(clean)) + 1e-12
    clean /= peak
    clean *= 0.7

    white = rng.standard_normal(n)
    b = np.array([1.0, 0.6, 0.3])
    b /= np.sum(np.abs(b))
    noise = np.convolve(white, b, mode="same")
    speech_mask = np.abs(clean) > 0.02
    if not np.any(speech_mask):
        speech_mask[:] = True
    p_s = np.mean(clean[speech_mask] ** 2) + 1e-12
    p_n = np.mean(noise[speech_mask] ** 2) + 1e-12
    scale = np.sqrt(p_s / (p_n * 10 ** (snr_db / 10.0)))
    noise *= scale
    noisy = clean + noise

    noise_end = int(noise_only_sec * sample_rate)
    return {
        "clean": clean,
        "noise": noise,
        "noisy": noisy,
        "sample_rate": sample_rate,
        "noise_end_sample": noise_end,
        "target_snr_db": snr_db,
        "seed": seed,
    }


def save_wav(path, data, sample_rate: int):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(data, dtype=np.float64)
    peak = np.max(np.abs(x)) + 1e-12
    x = np.clip(x / max(peak, 1.0), -1.0, 1.0)
    if sf is not None:
        sf.write(str(path), x, sample_rate)
    else:
        import wave
        pcm = (x * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(pcm.tobytes())


def load_wav(path):
    path = Path(path)
    if sf is not None:
        data, sr = sf.read(str(path), always_2d=False)
        if getattr(data, "ndim", 1) > 1:
            data = np.mean(data, axis=1)
        return np.asarray(data, dtype=np.float64), int(sr)
    import wave
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
        sw = w.getsampwidth()
        ch = w.getnchannels()
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    else:
        pcm = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        pcm = (pcm - 128.0) / 128.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, int(sr)
