"""Phrase stage: every phrase louder than the file's median momentary loudness is pulled down to that median.

Reference M = median BS.1770 momentary loudness over all speech windows; a phrase's level = median of the windows
centred inside it; a phrase with level - M > T is reduced by (level - M - T)(1 - 1/ratio) dB (T 0, ratio inf: capped
at M), constant over the phrase, starting `lookahead` early, smoothed. Fewer than PHRASE_MIN_WINDOWS speech windows:
unchanged. The gain only ever goes down."""
import numpy as np

from include import config as C
from src.inference.loudness.helpers import (apply_reduction, find_phrases, frame_db, momentary, reduction_curve,
                                            span_median, window_speech_mask)


def phrase_stage(x, sr):
    """x: mono float32 -> (y, info: reference_db (None if no reference), phrases [dicts i, start, end, dur, level, gr])."""
    import pyloudnorm as pyln
    meter = pyln.Meter(sr)
    fd = frame_db(x, sr)
    L, tc = momentary(x, sr, meter)
    speech = window_speech_mask(fd, tc, C.PHRASE_SPEECH_DB, C.PHRASE_SPEECH_FRAC)
    M = float(np.median(L[speech])) if speech.sum() >= C.PHRASE_MIN_WINDOWS else None
    rows = []
    for k, (s, e) in enumerate(find_phrases(fd, C.PHRASE_SPEECH_DB, C.PHRASE_MIN_PAUSE, C.PHRASE_MIN_LEN)):
        e = min(e, len(x) / sr)
        rows.append(dict(i=k, start=s, end=e, dur=e - s, level=span_median(L, tc, s, e)))
    for r in rows:
        ok = M is not None and r['level'] == r['level']
        r['gr'] = max(0.0, (r['level'] - M - C.PHRASE_T) * (1 - 1 / C.PHRASE_RATIO)) if ok else 0.0
    y = x
    if any(r['gr'] > 0 for r in rows):
        s = reduction_curve(len(x), rows, sr, C.PHRASE_LOOKAHEAD, C.PHRASE_ATTACK, C.PHRASE_RELEASE)
        y = apply_reduction(x, s, sr)
    return y, dict(reference_db=M, phrases=rows)
