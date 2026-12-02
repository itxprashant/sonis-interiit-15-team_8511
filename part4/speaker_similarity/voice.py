"""Pitch and voice-quality features (praat-parselmouth) and the modified-voice generators for known-order tests.

Features per clip: f0_med (semitones re 100 Hz), f0_range (5-95 percentile, semitones), tilt (dB per octave,
regression of the long-term mel spectrum on log2 frequency, 150 Hz - 5 kHz), log F1/F2/F3 medians (Burg formants
on voiced frames) and a vocal-tract-length proxy vtl_cm = mean_i (2i-1)*c/(4*Fi), c = 35000 cm/s.
"""

from __future__ import annotations

import numpy as np

from . import mel as melmod

SR = 16_000
FEATURES = ("f0_med", "f0_range", "tilt", "lF1", "lF2", "lF3", "vtl")
# A-priori scales (no tuning): a difference of one scale unit counts as "clearly different voice".
SCALES = {"f0_med": 3.0, "f0_range": 4.0, "tilt": 2.0, "lF1": 0.08, "lF2": 0.08, "lF3": 0.08, "vtl": 1.0}
MIN_VOICED = 30  # frames (0.3 s)


def _sound(audio: np.ndarray):
    import parselmouth

    return parselmouth.Sound(np.asarray(audio, np.float64), sampling_frequency=SR)


def extract(audio: np.ndarray) -> dict | None:
    """Feature dict, or None if there is too little voiced speech."""
    snd = _sound(audio)
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=70.0, pitch_ceiling=500.0)
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0
    if voiced.sum() < MIN_VOICED:
        return None
    st = 12 * np.log2(f0[voiced] / 100.0)
    med_hz = float(np.median(f0[voiced]))
    out = {"f0_med": float(np.median(st)), "f0_range": float(np.percentile(st, 95) - np.percentile(st, 5))}
    # long-term spectral tilt from the same binarisation front end (speech frames only)
    cfg = melmod.MelBinConfig()
    lm, edb = melmod.log_mel(audio, cfg)
    sp = melmod.speech_mask(edb, cfg)
    if sp.sum() < 10:
        return None
    ltas_db = 10 * np.log10(np.exp(lm[sp]).mean(0) + 1e-12)
    centres = _mel_centres(cfg)
    sel = (centres >= 150) & (centres <= 5000)
    out["tilt"] = float(np.polyfit(np.log2(centres[sel]), ltas_db[sel], 1)[0])
    # formants on voiced frames; max formant by sex-typical F0
    fmax = 5500.0 if med_hz > 165 else 5000.0
    form = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=fmax)
    times = pitch.xs()[voiced]
    vals = np.array([[form.get_value_at_time(i, t) for i in (1, 2, 3)] for t in times], float)
    vals = vals[np.all(np.isfinite(vals), axis=1)]
    if len(vals) < MIN_VOICED // 2:
        return None
    med = np.median(vals, axis=0)
    for i, m in enumerate(med, 1):
        out[f"lF{i}"] = float(np.log(m))
    out["vtl"] = float(np.mean([(2 * i - 1) * 35000.0 / (4 * m) for i, m in enumerate(med, 1)]))
    return out


def _mel_centres(cfg) -> np.ndarray:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    pts = 700.0 * (10.0 ** (np.linspace(hz2mel(cfg.fmin), hz2mel(cfg.fmax), cfg.n_mels + 2) / 2595.0) - 1.0)
    return pts[1:-1]


def distance(fa: dict, fb: dict, terms=FEATURES) -> float:
    """Mean over terms of |difference| / scale (absolute differences between reference and clip)."""
    return float(np.mean([abs(fa[t] - fb[t]) / SCALES[t] for t in terms]))


def similarity(fa: dict, fb: dict, terms=FEATURES) -> float:
    return -distance(fa, fb, terms)


# ------------------------------------------------------------ modified voices (known-order tests)
def change_voice(audio: np.ndarray, pitch_semitones: float = 0.0, formant_ratio: float = 1.0) -> np.ndarray | None:
    """Praat 'Change gender' (PSOLA/LPC-free overlap-add resynthesis). Pitch is moved by `pitch_semitones` relative to
    the clip's own median F0 (formants preserved when formant_ratio == 1); formant_ratio scales formant frequencies.
    The unmodified version (0, 1.0) is returned as is. Returns None if the clip has no usable pitch."""
    if pitch_semitones == 0.0 and formant_ratio == 1.0:
        return np.asarray(audio, np.float32)
    from parselmouth.praat import call

    snd = _sound(audio)
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=70.0, pitch_ceiling=500.0)
    f0 = pitch.selected_array["frequency"]
    f0 = f0[f0 > 0]
    if len(f0) < MIN_VOICED:
        return None
    med = float(np.median(f0))
    floor, ceil = (70.0, 400.0) if med < 165 else (100.0, 600.0)
    new_med = med * 2 ** (pitch_semitones / 12.0)
    out = call(snd, "Change gender", floor, ceil, formant_ratio, new_med, 1.0, 1.0)
    y = np.asarray(out.values[0], np.float32)
    peak = np.abs(y).max()
    return y / peak * min(1.0, np.abs(audio).max()) if peak > 0 else None
