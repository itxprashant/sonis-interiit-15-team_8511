"""Shared helpers: audio loading, Spearman, and the Appendix A hashing rules."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from scipy.stats import spearmanr

TARGET_SR = 16_000
MAX_SECONDS = 30.0  # longer audio is cut; Part 4 clips are at most 20 s


def load_audio_16k(path: str | Path) -> np.ndarray:
    """Read any WAV/FLAC, downmix to mono, resample to 16 kHz, float32 in [-1, 1]."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        g = gcd(int(sr), TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return audio[: int(MAX_SECONDS * TARGET_SR)]


def spearman(x, y) -> float:
    """Spearman correlation; 0 when either vector is constant (Part 4 rule)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return 0.0
    return float(spearmanr(x, y).statistic)


def sha_int(text: str) -> int:
    """SHA-256 of the exact UTF-8 text, read as an unsigned hex integer."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


@lru_cache(maxsize=64)
def bootstrap_draws(seed: int, measure: str, n: int, replicates: int = 1000) -> np.ndarray:
    """Appendix A draws: position of draw j in replicate r is sha(seed|bootstrap|measure|r|j) mod n."""
    return np.array([
        [sha_int(f"{seed}|bootstrap|{measure}|{r}|{j}") % n for j in range(n)]
        for r in range(1, replicates + 1)
    ])


def ci_from_replicates(values) -> tuple[float, float]:
    """95% interval: sorted values at zero-based positions 24 and 974, no interpolation."""
    ordered = sorted(values)
    return ordered[24], ordered[974]
