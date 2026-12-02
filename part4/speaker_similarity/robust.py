"""Robust audio pre-processing for embedding models: silence trimming, loudness normalisation, 3 crops."""

from __future__ import annotations

import numpy as np

SR = 16_000


def frame_energy_db(x: np.ndarray, win: int = 400, hop: int = 160) -> np.ndarray:
    if len(x) < win:
        return np.zeros(0)
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    e = (x[idx].astype(np.float64) ** 2).mean(1)
    return 10 * np.log10(np.maximum(e, 1e-14))


def trim_silence(x: np.ndarray, pad_s: float = 0.1) -> np.ndarray:
    """Cut leading/trailing non-speech. Threshold = noise floor (10th percentile of frame energy) +
    max(6 dB, 25% of the distance to the 95th percentile): adapts to noisy recordings."""
    e = frame_energy_db(x)
    if len(e) < 5:
        return x
    floor, top = np.percentile(e, 10), np.percentile(e, 95)
    thr = floor + max(6.0, 0.25 * (top - floor))
    on = np.flatnonzero(e > thr)
    if len(on) == 0:
        return x
    pad = int(pad_s * SR)
    a = max(0, on[0] * 160 - pad)
    b = min(len(x), on[-1] * 160 + 400 + pad)
    return x[a:b]


def normalise_rms(x: np.ndarray, target_db: float = -26.0) -> np.ndarray:
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2))
    if rms < 1e-8:
        return x
    g = 10 ** (target_db / 20) / rms
    return np.clip(x * g, -1.0, 1.0).astype(np.float32)


def crops(x: np.ndarray, n: int = 3, seconds: float = 3.0) -> list[np.ndarray]:
    """n evenly spaced crops of `seconds`; the whole clip if shorter than 1.2 * seconds."""
    L = int(seconds * SR)
    if len(x) < 1.2 * L:
        return [x]
    starts = np.linspace(0, len(x) - L, n).astype(int)
    return [x[s:s + L] for s in starts]


def prepare(x: np.ndarray) -> np.ndarray:
    return normalise_rms(trim_silence(np.asarray(x, np.float32)))


def embed_robust(model, x: np.ndarray) -> np.ndarray | None:
    """Embedding averaged over 3 crops of a trimmed, loudness-normalised clip, renormalised."""
    p = prepare(x)
    embs = [e for e in (model.embed(c) for c in crops(p)) if e is not None]
    if not embs:
        return None
    m = np.mean(embs, 0)
    return (m / max(np.linalg.norm(m), 1e-12)).astype(np.float32)
