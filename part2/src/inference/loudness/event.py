"""Event stage: short, very loud events are capped relative to the median of the whole audio.

A 50 ms window (10 ms hop) is an event when its level is >= EVENT_H dB above the median of all speech windows
(within 30 dB of the 95th-percentile window level); neighbouring event windows (gaps <= 30 ms) form one event,
reduced by the largest excess over median + EVENT_CAP, padded, starting `lookahead` early, smoothed. Gain only goes
down."""
import numpy as np

from include import config as C
from src.inference.loudness.helpers import apply_reduction, groups, levels, reduction_curve


def event_stage(x, sr):
    """x: mono float32 -> (y, info: median_db (None if too little speech), events [dicts start, end, gr, excess])."""
    lvl, t0 = levels(x, sr)
    speech = lvl > np.percentile(lvl, 95) - C.EVENT_SPEECH_DB
    if speech.sum() < C.EVENT_MIN_SPEECH:
        return x, dict(median_db=None, events=[])
    med = float(np.median(lvl[speech]))
    events = []
    for a, b in groups(speech & (lvl - med >= C.EVENT_H)):
        top = float(np.max(lvl[a:b + 1]))
        events.append(dict(start=float(t0[a]), end=float(t0[b] + C.EVENT_WIN), gr=max(0.0, top - (med + C.EVENT_CAP)),
                           excess=top - med))
    events = [e for e in events if e['gr'] > 0]
    y = x
    if events:
        rows = [dict(start=max(0.0, e['start'] - C.EVENT_PAD), end=min(len(x) / sr, e['end'] + C.EVENT_PAD), gr=e['gr'])
                for e in events]
        s = reduction_curve(len(x), rows, sr, C.EVENT_LOOKAHEAD, C.EVENT_ATTACK, C.EVENT_RELEASE)
        y = apply_reduction(x, s, sr)
    return y, dict(median_db=med, events=events)
