"""Step 6a: loudness + spectrum alignment of the chunks of a bridged clip (no pitch shift).

The bridged clip is split at its pauses (runs of exact zeros, located by `locate`); each chunk's long-term spectrum
(24 bands, 80 Hz - 10 kHz, active speech) is moved toward the clip's mean (at most +-3 dB per band, smoothed over
3 bands, STFT magnitude EQ), then its active-speech RMS toward the median over chunks (at most +-4 dB). Chunk
lengths and the zero runs are kept exactly; the clip is scaled down if its peak exceeds 0.99. A one-chunk clip, or
one whose pauses cannot be located, is returned unchanged.
"""
import numpy as np

from include import config as C
from src.inference.chunking import split_text, weight

BANDS = np.geomspace(*C.BANDS)


def frames_db(x, sr):
    """RMS of 10 ms frames in dB -> (levels, hop in samples)."""
    hop = int(C.FRAME_S * sr)
    n = max(1, len(x) // hop)
    r = np.array([np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])
    return 20 * np.log10(r), hop


def locate(x, sr, chunks):
    """[(start, end)] sample indices of each pause's zero run, or None if a pause is not found. The expected time of
    pause k comes from the chunk weights scaled to the clip's speech length; the nearest exact-zero run at least as
    long as the pause (and within 6 s) is taken."""
    z = np.concatenate([[False], x == 0.0, [False]])
    d = np.diff(z.astype(np.int8))
    runs = [(s, e) for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0])
            if e - s >= (min(C.PAUSE.values()) - 0.005) * sr]
    ws, ps = [weight(c) for c, _ in chunks], [p for _, p in chunks]
    dur = len(x) / sr
    scale = max(dur - sum(ps), 1e-3) / max(sum(ws), 1e-3)
    out, t = [], 0.0
    for k in range(len(chunks) - 1):
        t += ws[k] * scale
        cand = [(abs(s / sr - t), (s, e)) for s, e in runs
                if (e - s) / sr >= ps[k] - 0.005 and all(s >= o[1] for o in out)]
        if not cand or min(cand)[0] > 6.0:
            return None
        r = min(cand)[1]
        out.append(r)
        t = r[1] / sr
    return out


def split_at(x, breaks, n):
    """The n chunks between the located zero runs."""
    b = [0] + [v for r in breaks for v in r] + [len(x)]
    return [x[b[2 * i]:b[2 * i + 1]] for i in range(n)]


def active(x, sr, rel_db=C.ALIGN_ACTIVE_DB):
    db, hop = frames_db(x, sr)
    keep = db > np.percentile(db, 95) + rel_db
    return np.concatenate([x[i * hop:(i + 1) * hop] for i in np.where(keep)[0]]) if keep.any() else x


def bands_db(x, sr):
    """Long-term average spectrum in 24 log bands (dB) over active speech."""
    import librosa
    a = active(x, sr)
    S = np.abs(librosa.stft(a.astype(np.float32), n_fft=C.N_FFT, hop_length=C.STFT_HOP)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=C.N_FFT)
    P = S.mean(1)
    return np.array([10 * np.log10(P[(f >= lo) & (f < hi)].mean() + 1e-12) for lo, hi in zip(BANDS[:-1], BANDS[1:])])


def eq(x, sr, gains_db):
    """Fixed EQ: per-band gains (dB) interpolated over log frequency, applied as STFT magnitude scaling."""
    import librosa
    S = librosa.stft(x.astype(np.float32), n_fft=C.N_FFT, hop_length=C.STFT_HOP)
    f = librosa.fft_frequencies(sr=sr, n_fft=C.N_FFT)
    centers = np.sqrt(BANDS[:-1] * BANDS[1:])
    g = np.interp(np.log(np.maximum(f, 1)), np.log(centers), gains_db, left=gains_db[0], right=gains_db[-1])
    return librosa.istft(S * (10 ** (g / 20))[:, None], hop_length=C.STFT_HOP, n_fft=C.N_FFT,
                         length=len(x)).astype(np.float32)


def eq_gains(bands, mean_bands):
    """Per-band EQ toward the mean: clipped to +-ALIGN_MAX_EQ_DB, then a 3-band moving average (edges repeated)."""
    g = np.clip(mean_bands - bands, -C.ALIGN_MAX_EQ_DB, C.ALIGN_MAX_EQ_DB)
    return np.convolve(np.pad(g, 1, mode='edge'), np.ones(3) / 3, mode='valid')


def level_gains(rms_db):
    """Per-chunk gain (dB) to the median active RMS, clipped to +-ALIGN_MAX_GAIN_DB."""
    med = np.median(rms_db)
    return [float(np.clip(med - r, -C.ALIGN_MAX_GAIN_DB, C.ALIGN_MAX_GAIN_DB)) for r in rms_db]


def align(chunks, sr):
    """Chunks nudged toward the clip's own average voice (timbre, then level) -> (chunks, what was applied)."""
    if len(chunks) < 2:
        return chunks, []
    ys = [c.astype(np.float32) for c in chunks]
    applied = [{} for _ in ys]
    bands = [bands_db(y, sr) for y in ys]
    mean_b = np.mean(bands, 0)
    for i, b in enumerate(bands):
        g = eq_gains(b, mean_b)
        ys[i] = eq(ys[i], sr, g)
        applied[i]['eq_max_db'] = round(float(np.abs(g).max()), 2)
    rms = [float(20 * np.log10(np.sqrt(np.mean(active(y, sr) ** 2)) + 1e-12)) for y in ys]
    for i, gdb in enumerate(level_gains(rms)):
        ys[i] = ys[i] * 10 ** (gdb / 20)
        applied[i]['gain_db'] = round(gdb, 2)
    return ys, applied


def align_clip(x, sr, text):
    """The bridged clip with its chunks aligned and its pauses untouched -> (clip, applied or None)."""
    ch = split_text(text, C.MAX_W)
    if len(ch) == 1:
        return x, None
    br = locate(x, sr, ch)
    if br is None:
        return x, None
    segs = split_at(x, br, len(ch))
    al, applied = align(segs, sr)
    out = []
    for i, s in enumerate(al):
        s = np.asarray(s, dtype=np.float32)[:len(segs[i])]
        if len(s) < len(segs[i]):
            s = np.pad(s, (0, len(segs[i]) - len(s)))
        out.append(s)
        if i < len(br):
            out.append(x[br[i][0]:br[i][1]])
    y = np.concatenate(out)
    pk = float(np.abs(y).max())
    if pk > C.JOIN_PEAK:
        y *= C.JOIN_PEAK / pk
    return y, applied
