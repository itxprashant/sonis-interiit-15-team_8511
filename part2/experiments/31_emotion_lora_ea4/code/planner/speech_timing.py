"""Measure speech span and internal quiet gaps consistently across B1 listening panels."""
from functools import lru_cache

import numpy as np
import soundfile as sf


@lru_cache(maxsize=1024)
def speech_timing(path):
    """Trim outer silence at 32 dB below peak 20-ms RMS and retain internal pauses."""
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    y = audio.mean(axis=1)
    size, hop = round(.020 * sr), round(.005 * sr)
    power = np.pad(y.astype(np.float64)**2, (size//2, size//2))
    sums = np.r_[0., np.cumsum(power)]
    starts = np.arange(0, len(power) - size + 1, hop)
    energy = sums[starts + size] - sums[starts]
    active = np.flatnonzero(energy > energy.max() * 10**(-32/10))
    if len(active) == 0:
        raise ValueError(f"No measurable speech in {path}")
    duration = (min(len(y), (active[-1]+1)*hop) - active[0]*hop) / sr
    gaps = (np.diff(active)-1) * hop / sr
    return duration, float(gaps[gaps >= .150].sum())
