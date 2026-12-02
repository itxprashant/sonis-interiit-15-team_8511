"""Signal helpers of the loudness stage: frame levels, phrases, BS.1770 momentary loudness, smoothed gain-reduction
curves and the look-ahead peak limiter."""
import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from include import config as C

CR = C.CONTROL_RATE


def frame_db(x, sr, win=0.02, hop=0.01):
    """Energy of 20 ms frames (10 ms hop) in dB."""
    w, h = int(win * sr), int(hop * sr)
    n = max(1, 1 + (len(x) - w) // h)
    idx = np.minimum(np.arange(w)[None, :] + h * np.arange(n)[:, None], len(x) - 1)
    return 10 * np.log10(np.maximum(np.mean(x[idx] ** 2, axis=1), 1e-12))


def find_phrases(fd, speech_db, min_pause, min_len, hop=0.01):
    """Speech runs (frames within speech_db of the 95th-percentile frame level) merged across pauses shorter than
    min_pause; runs shorter than min_len dropped. -> [(start_s, end_s)]"""
    sp = fd > np.percentile(fd, 95) - speech_db
    runs, i = [], 0
    while i < len(sp):
        if sp[i]:
            j = i
            while j < len(sp) and sp[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and (r[0] - merged[-1][1]) * hop < min_pause:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a * hop, b * hop + hop) for a, b in merged if (b - a) * hop >= min_len]


def momentary(x, sr, meter, win=0.4, hop=0.1):
    """BS.1770 momentary loudness (K-weighted, 400 ms windows, 100 ms hop) -> (LUFS array, window centre times)."""
    y = x.astype(np.float64)
    for _, f in meter._filters.items():
        y = f.apply_filter(y)
    w, h = int(win * sr), int(hop * sr)
    n = max(0, 1 + (len(y) - w) // h)
    c = np.concatenate([[0.0], np.cumsum(y ** 2)])
    s = np.arange(n) * h
    return -0.691 + 10 * np.log10(np.maximum((c[s + w] - c[s]) / w, 1e-12)), (s + w / 2) / sr


def window_speech_mask(fd, tc, speech_db, frac):
    """Which 400 ms windows (centres tc) are speech: at least `frac` of their 40 frames are speech frames."""
    sp = fd > np.percentile(fd, 95) - speech_db
    return np.array([sp[a0:a0 + 40].mean() >= frac for a0 in (int(round((t - 0.2) / 0.01)) for t in tc)])


def span_median(L, tc, s, e):
    """Median of the window loudness values whose centres lie in [s, e] (nan if none)."""
    sel = L[(tc >= s) & (tc <= e)]
    return float(np.median(sel)) if len(sel) else float('nan')


def reduction_curve(n, rows, sr, lookahead, attack, release):
    """Gain reduction (dB) at the control rate for n samples. rows: dicts start, end (s), gr (dB). Each reduction
    starts `lookahead` early, is smoothed with attack / release time constants; the state starts at the first target."""
    nc = int(np.ceil(n / sr * CR)) + 2
    target = np.zeros(nc)
    for r in rows:
        if r['gr'] > 0:
            lo = max(0, int((r['start'] - lookahead) * CR))
            hi = int(np.ceil(r['end'] * CR)) + 1
            target[lo:hi] = np.maximum(target[lo:hi], r['gr'])
    aa, ar = 1 - np.exp(-1 / (attack * CR)), 1 - np.exp(-1 / (release * CR))
    s, cur = np.zeros(nc), float(target[0])
    for k in range(nc):
        cur += (aa if target[k] > cur else ar) * (target[k] - cur)
        s[k] = cur
    return s


def apply_reduction(x, s, sr):
    """Apply a reduction curve (dB at the control rate) -> float32; the gain is always <= 1."""
    gr = np.interp(np.arange(len(x)) / sr * CR, np.arange(len(s)), s)
    return (x * 10 ** (-gr / 20)).astype(np.float32)


def levels(x, sr, win=C.EVENT_WIN, hop=0.01):
    """Energy of 50 ms windows (10 ms hop) in dB -> (levels, window start times)."""
    w, h = int(win * sr), int(hop * sr)
    n = max(1, 1 + (len(x) - w) // h)
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    st_ = np.arange(n) * h
    ms = (c[np.minimum(st_ + w, len(x))] - c[st_]) / w
    return 10 * np.log10(np.maximum(ms, 1e-12)), st_ / sr


def groups(mask, max_gap=C.EVENT_MAX_GAP):
    """Runs of True, bridging gaps of up to max_gap frames -> [(first, last)]."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > max_gap + 1)
    return list(zip(np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]]))


def limit(y, sr, ceiling, lookahead=C.MAKEUP_LIMITER_LOOKAHEAD, release=C.MAKEUP_LIMITER_RELEASE):
    """Look-ahead peak limiter -> (limited signal, per-sample gain); |output| <= ceiling by construction."""
    need = np.minimum(1.0, ceiling / np.maximum(np.abs(y).astype(np.float64), 1e-12))
    if need.min() >= 1.0:
        return y, np.ones(len(y))
    half = max(1, int(round(lookahead * sr)))
    g = uniform_filter1d(minimum_filter1d(need, size=2 * half + 1, mode='nearest'), size=2 * half + 1, mode='nearest')
    ar = 1 - np.exp(-1 / (release * sr))
    out, prev = np.empty_like(g), 1.0
    for n in range(len(g)):
        r = prev + (1.0 - prev) * ar
        prev = g[n] if g[n] < r else r
        out[n] = prev
    return (y * out).astype(np.float32), out
