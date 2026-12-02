"""Deterministic background-noise augmentation, dependency-light (numpy + hashing only), so the
isolated IndicF5/torchaudio venv can rebuild exactly the same noisy clips as the main pipeline."""

from __future__ import annotations

import numpy as np

from naturalness.common import sha_int

TRAIN_SNR, TEST_SNR = (15.0, 40.0), (20.0, 28.0)


def add_noise(wave: np.ndarray, key: str, tag: str, snr_range: tuple[float, float]) -> np.ndarray:
    """Coloured noise (white to brown) plus occasional mains hum, at a speech-to-floor
    ratio drawn from snr_range. Speech level = 90th-percentile frame RMS."""
    rng = np.random.default_rng(sha_int(f"noise|{tag}|{key}") % 2**32)
    target = rng.uniform(*snr_range)
    frames = np.lib.stride_tricks.sliding_window_view(wave, 400)[::160]
    speech_db = 20 * np.log10(np.percentile(np.sqrt((frames ** 2).mean(axis=1)), 90) + 1e-9)
    n = len(wave)
    spec = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / 16000)
    spec[1:] *= freqs[1:] ** (-rng.uniform(0, 2) / 2)
    noise = np.fft.irfft(spec, n)
    if rng.random() < 0.3:
        t = np.arange(n) / 16000
        noise = noise / noise.std() + 0.5 * sum(np.sin(2 * np.pi * 50 * h * t + rng.uniform(0, 6.28)) / h for h in (1, 2, 3))
    noise *= 10 ** ((speech_db - target) / 20) / (noise.std() + 1e-12)
    return np.clip(wave + noise, -1.0, 1.0).astype(np.float32)
