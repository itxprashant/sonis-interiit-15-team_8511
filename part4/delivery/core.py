"""Delivery measures for Hindi and Tamil TTS (Part 4 optional direction "Delivery"). No model, no training.

pace(audio, sr, text, language)
    syllables  = orthographic syllables of the text: independent vowels + consonants not followed by a virama
                 (Devanagari U+094D, Tamil pulli U+0BCD). Characters outside the script are ignored (counted in
                 n_other, so a caller can see when the count is unreliable).
    active     = 25 ms frames (frames of digital silence, below -90 dB, are ignored when setting levels) whose energy is within ACTIVE_DB of the clip's loud level (95th percentile) and above
                 its noise floor (10th percentile) + FLOOR_DB; gaps shorter than MIN_PAUSE_S are bridged.
    articulation_rate = syllables / active seconds  (pauses and leading / trailing silence removed)   <- the measure
    speech_rate       = syllables / seconds from the first to the last active frame (pauses kept)

final_rise(audio, sr)
    Praat autocorrelation pitch (75-500 Hz, 10 ms), voiced frames in semitones re the clip's median F0, a 5-frame
    median filter against octave jumps. rise_st = median over the last RISE_END_S (0.2 s) of voiced speech minus
    the 10th percentile (the low point) over the RISE_PRE_S (0.5 s) before that. This definition was chosen on
    DEV among 9 candidates (evaluate2.py). A yes/no question marked only by pitch ends high (rise_st > 0); a
    statement ends level or falling. NaN when either window has fewer than 3 voiced frames.
"""
import math

import numpy as np
import parselmouth
from scipy.signal import medfilt

FRAME_S, HOP_S = 0.025, 0.010
ACTIVE_DB, FLOOR_DB, MIN_PAUSE_S = 35.0, 6.0, 0.25   # MIN_PAUSE_S chosen on DEV (evaluate.py)
RISE_END_S, RISE_PRE_S = 0.20, 0.50
DIGITAL_SILENCE_DB = -90.0
FLOOR_CAP_DB = 25.0

SCRIPT = {
    "Hindi": dict(cons=set(range(0x0915, 0x093A)) | set(range(0x0958, 0x0960)) | {0x0979, 0x097A},
                  vow=set(range(0x0904, 0x0915)) | {0x0960, 0x0961}, virama=0x094D, block=range(0x0900, 0x0980)),
    "Tamil": dict(cons=set(range(0x0B95, 0x0BBA)), vow=set(range(0x0B85, 0x0B95)), virama=0x0BCD,
                  block=range(0x0B80, 0x0C00)),
}


def syllables(text, language):
    s = SCRIPT[language]
    cps = [ord(c) for c in str(text)]
    n = other = 0
    for i, c in enumerate(cps):
        if c in s["vow"]:
            n += 1
        elif c in s["cons"]:
            nxt = cps[i + 1] if i + 1 < len(cps) else None
            if nxt != s["virama"]:
                n += 1
        elif c not in s["block"] and not chr(c).isspace() and chr(c).isalnum():
            other += 1                                   # Latin letters, digits: not counted
    return n, other


def active_frames(y, sr, min_pause=MIN_PAUSE_S):
    y = np.asarray(y, np.float64)
    fl, hp = int(FRAME_S * sr), int(HOP_S * sr)
    if len(y) < fl:
        return np.zeros(0, bool)
    n = 1 + (len(y) - fl) // hp
    idx = np.arange(fl)[None, :] + hp * np.arange(n)[:, None]
    db = 10 * np.log10(np.mean(y[idx] ** 2, axis=1) + 1e-12)
    real = db > DIGITAL_SILENCE_DB          # exact-zero padding must not drag the noise floor down (bug fix, 28 Nov)
    if not real.any():
        return np.zeros(n, bool)
    loud = np.percentile(db[real], 95)
    floor = min(np.percentile(db[real], 10), loud - FLOOR_CAP_DB)   # a clip with no silence has no floor to measure
    act = (db > loud - ACTIVE_DB) & (db > floor + FLOOR_DB)
    # bridge short gaps (stops, short closures) so only real pauses are removed
    gap = int(round(min_pause / HOP_S))
    on = np.flatnonzero(act)
    if len(on):
        for a, b in zip(on[:-1], on[1:]):
            if 1 < b - a <= gap:
                act[a:b] = True
    return act


def pace(y, sr, text, language, min_pause=MIN_PAUSE_S):
    n, other = syllables(text, language)
    act = active_frames(y, sr, min_pause)
    on = np.flatnonzero(act)
    active_s = act.sum() * HOP_S
    span_s = (on[-1] - on[0] + 1) * HOP_S if len(on) else 0.0
    pauses = int(np.sum(np.diff(act[on[0]:on[-1] + 1].astype(int)) == -1)) if len(on) else 0
    return dict(syllables=n, n_other=other, active_s=round(active_s, 3), span_s=round(span_s, 3), pauses=pauses,
                articulation_rate=n / active_s if active_s > 0 else math.nan,
                speech_rate=n / span_s if span_s > 0 else math.nan)


def f0_semitones(y, sr):
    snd = parselmouth.Sound(np.asarray(y, np.float64), sampling_frequency=sr)
    p = snd.to_pitch_ac(time_step=0.01, pitch_floor=75.0, pitch_ceiling=500.0)
    f = p.selected_array["frequency"]
    t = p.xs()
    v = f > 0
    if v.sum() < 10:
        return t[v], np.zeros(int(v.sum()))
    st = 12 * np.log2(f[v] / np.median(f[v]))
    return t[v], medfilt(st, 5)


def final_rise(y, sr):
    t, st = f0_semitones(y, sr)
    if len(t) < 10:
        return math.nan
    T = t[-1]
    end = st[t >= T - RISE_END_S]
    pre = st[(t < T - RISE_END_S) & (t >= T - RISE_END_S - RISE_PRE_S)]
    if len(end) < 3 or len(pre) < 3:
        return math.nan
    return float(np.median(end) - np.percentile(pre, 10))
