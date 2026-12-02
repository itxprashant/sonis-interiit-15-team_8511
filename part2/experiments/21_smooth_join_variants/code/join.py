"""Joining the long-text bridge's chunks (team decision, 2026-11-30): no audible break at a join, and chunks generated separately
from the same voice nudged toward one consistent voice. Post-processing of the chunk waveforms only; nothing is
regenerated and the words are untouched.

Why: each chunk is a separate OmniVoice call. (1) Every call ends in ~0.2 s of EXACT digital zeros and the bridge then
inserts its silence as exact zeros too, while the speech itself sits on a background floor of about -47 to -60 dB:
at every join the background drops out completely, which is heard as a break. (2) Separate calls drift slightly in
pitch, loudness and spectral colour (timbre), heard as a small speaker change between chunks.

join_chunks(chunks, pauses, sr, level=..., timbre=..., pitch=...):
  smooth join (always): each chunk trimmed to its speech (-50 dB edge threshold, 60 ms kept before / 80 ms after), 10 ms raised-cosine
      fades at both ends, and the bridge's pause filled with ROOM TONE (noise shaped like the quietest frames of the
      neighbouring chunks, at their level) instead of digital silence. The heard gap (silent tail + inserted room tone + silent head of the next chunk) is then the bridge's
      value (0.25 s full stop / 0.15 s comma / 0.075 s between words) instead of that value + ~0.2 s of model padding.
  level: each chunk's active-speech RMS moved to the median over the clip's chunks, at most +-4 dB.
  timbre: each chunk's long-term average spectrum (24 bands, 80 Hz-10 kHz) moved toward the clip's mean, at most
      +-3 dB per band, smoothed across bands, applied as a fixed per-chunk EQ (STFT magnitude scaling).
  pitch: each chunk's median F0 (YIN over voiced frames) moved toward the median over chunks, at most +-100 cents,
      only when it is more than 30 cents away (librosa pitch shift).
stats(chunks, sr): per-chunk median F0, active RMS (dB) and band spectrum, used for the before/after numbers and plots.
"""
import os

import numpy as np

FADE_S, HOP_S = 0.010, 0.010
HEAD_S, TAIL_S = 0.060, 0.080   # kept before the first / after the last speech frame (team decision, 2026-11-30: never cut letters)
EDGE_DB = -50.0          # frames this far below the chunk's 95th-percentile level count as silence at its edges
TRIM_LOG = []            # (seconds cut at start, at end, loudest cut frame dB re the chunk's 95th percentile)
BANDS = np.geomspace(80, 10000, 25)
N_FFT, HOP = 1024, 256


def _frames_db(x, sr):
    hop = int(HOP_S * sr)
    n = max(1, len(x) // hop)
    r = np.array([np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])
    return 20 * np.log10(r), hop


def edge_silence(x, sr, rel_db=EDGE_DB):
    """seconds of near-silence left at the start and at the end of a (trimmed) chunk"""
    db, hop = _frames_db(x, sr)
    act = np.where(db > np.percentile(db, 95) + rel_db)[0]
    if not len(act):
        return 0.0, 0.0
    return act[0] * hop / sr, (len(db) - 1 - act[-1]) * hop / sr


def trim(x, sr, rel_db=EDGE_DB):
    """cut leading / trailing silence (frames below the chunk's 95th-percentile frame level + rel_db), keeping 60 ms
    before the first and 80 ms after the last speech frame, so soft onsets / endings (s, h, f, released stops) stay"""
    db, hop = _frames_db(x, sr)
    p95 = np.percentile(db, 95)
    act = np.where(db > p95 + rel_db)[0]
    if not len(act):
        return x
    a = max(0, act[0] * hop - int(HEAD_S * sr))
    b = min(len(x), (act[-1] + 1) * hop + int(TAIL_S * sr))
    cut = np.concatenate([db[: a // hop], db[(b + hop - 1) // hop:]])
    TRIM_LOG.append((a / sr, (len(x) - b) / sr, float(cut.max() - p95) if len(cut) else float("-inf")))
    return x[a:b]


W_HEAD_S, W_TAIL_S, W_EXT_DB, W_EXT_MAX_S = 0.060, 0.100, -40.0, 0.250
W_SPEECH_DB = -30.0      # v3 guard: no frame louder than this (re the chunk's 95th percentile) is ever cut
GAP_LOG = []             # (bridge pause, heard gap = kept non-word tail + inserted room tone + kept non-word head)


def _cut_max(db, i, j, p95):
    cut = np.concatenate([db[:i], db[j:]])
    return float(cut.max() - p95) if len(cut) else float("-inf")


def trim_words(x, sr, w0, w1):
    """cut a chunk to its words (Whisper word timestamps: first word start w0, last word end w1, seconds), keeping
    60 ms before / 100 ms after, then extending outward while frames stay within 40 dB of the chunk's speech level
    (at most 250 ms more), so an onset or final consonant the timestamps miss is never cut.
    v3 guard (2026-11-30 17:30): Whisper's timestamps sometimes end before the real last word (v2 cut frames at full
    speech level in ~20-35 % of chunks), so the kept span is then widened to every frame louder than -30 dB re the
    speech level (plus the same <= 250 ms -40 dB extension around it): nothing speech-loud is ever cut.
    Returns (chunk, head_s, tail_s) = the kept non-word audio before the first / after the last word (counted in the
    heard gap)."""
    db, hop = _frames_db(x, sr)
    p95 = np.percentile(db, 95)
    a = max(0.0, w0 - W_HEAD_S)
    b = min(len(x) / sr, w1 + W_TAIL_S)
    ext = int(W_EXT_MAX_S / HOP_S)

    def grow(i, j):
        k = 0
        while i - 1 >= 0 and k < ext and db[i - 1] > p95 + W_EXT_DB:
            i -= 1
            k += 1
        k = 0
        while j < len(db) and k < ext and db[j] > p95 + W_EXT_DB:
            j += 1
            k += 1
        return i, j

    i, j = grow(int(a / HOP_S), int(np.ceil(b / HOP_S)))
    v2_max = _cut_max(db, i, j, p95)
    loud = np.where(db > p95 + W_SPEECH_DB)[0]
    guard = bool(len(loud)) and (loud[0] < i or loud[-1] + 1 > j)
    if guard:
        i, j = grow(min(i, int(loud[0])), max(j, int(loud[-1]) + 1))
    a_s, b_s = i * hop, min(len(x), j * hop)
    TRIM_LOG.append((a_s / sr, (len(x) - b_s) / sr, _cut_max(db, i, j, p95), float(guard), v2_max))
    return x[a_s:b_s], max(0.0, w0 - a_s / sr), max(0.0, b_s / sr - w1)


V4_HEAD_S, V4_TAIL_S, V4_MAX_PAUSE_S, V4_XFADE_S = 0.060, 0.100, 0.300, 0.010
V4_LOG = []              # per chunk: (s cut at start, s cut at end, s removed inside, internal cuts, loudest removed dB re p95)
RESCUED = []             # per chunk: Whisper words the VAD missed entirely (kept as speech)
_VAD = None


def vad_segments(x, sr):
    """speech segments (s) by Silero VAD 5.1.2 (envs/vad), on 16 kHz audio, default settings"""
    global _VAD
    import librosa
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    if _VAD is None:
        _VAD = load_silero_vad()
    s16 = librosa.resample(np.asarray(x, dtype=np.float32), orig_sr=sr, target_sr=16000)
    ts = get_speech_timestamps(torch.from_numpy(s16), _VAD, sampling_rate=16000, return_seconds=True)
    return [(float(t["start"]), float(t["end"])) for t in ts]


def _merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _xcat(pieces, sr):
    """concatenate with a short equal-power crossfade at each seam (both sides are background noise)"""
    n = int(V4_XFADE_S * sr)
    y = pieces[0]
    for p in pieces[1:]:
        k = min(n, len(y), len(p))
        if k < 2:
            y = np.concatenate([y, p])
            continue
        w = np.sin(np.linspace(0, np.pi / 2, k)) ** 2
        y = np.concatenate([y[:-k], y[-k:] * (1 - w) + p[:k] * w, p[k:]])
    return y


def trim_speech(x, sr, words):
    """v4 (2026-11-30 21:00): speech = Whisper words UNION Silero VAD speech. The chunk is cut 60 ms before its first
    speech and 100 ms after its last, and every non-speech stretch inside it longer than 0.30 s is shortened to 0.30 s
    (the middle removed, 10 ms crossfade). Nothing inside a Whisper word or a VAD speech segment is ever removed.
    Replaces v3's loudness guard, which kept the model's ~-30 dB noise / breath stretches as if they were speech.
    Returns (chunk, head_s, tail_s) = non-speech kept before the first / after the last speech."""
    n = len(x) / sr
    vad = vad_segments(x, sr)
    # v5 (2026-11-30 21:00): Silero VAD decides what is speech; a Whisper word is added only when the VAD missed it
    # ENTIRELY (no overlap with any VAD segment). The v4 union kept the noise because Whisper's word times are loose
    # (first word placed at ~0 s when speech starts at 1.4 s; words stretched across 1.1 s pauses).
    if os.environ.get("JOIN_SPEECH", "vad") == "union":     # v4 behaviour: every Whisper word counts as speech
        rescued = list(words)
    else:
        rescued = [(a, b) for a, b in words if not any(min(b, e) > max(a, s) for s, e in vad)]
    RESCUED.append(len(rescued))
    sp = _merge([(max(0.0, a), min(n, b)) for a, b in vad + rescued if b > a])
    if not sp:
        V4_LOG.append((0.0, 0.0, 0.0, 0, float("-inf")))
        return x, 0.0, 0.0
    a, b = max(0.0, sp[0][0] - V4_HEAD_S), min(n, sp[-1][1] + V4_TAIL_S)
    keep, cur, rem, cuts = [], a, 0.0, 0
    for k in range(len(sp) - 1):
        g0, g1 = sp[k][1], sp[k + 1][0]
        if g1 - g0 > V4_MAX_PAUSE_S:
            keep.append((cur, g0 + V4_MAX_PAUSE_S / 2))
            cur = g1 - V4_MAX_PAUSE_S / 2
            rem += (g1 - g0) - V4_MAX_PAUSE_S
            cuts += 1
    keep.append((cur, b))
    db, hop = _frames_db(x, sr)
    mask = np.zeros(len(db), dtype=bool)
    for s, e in keep:
        mask[int(s / HOP_S):int(np.ceil(e / HOP_S))] = True
    p95 = np.percentile(db, 95)
    V4_LOG.append((a, n - b, rem, cuts, float(db[~mask].max() - p95) if (~mask).any() else float("-inf")))
    y = _xcat([x[int(s * sr):int(e * sr)] for s, e in keep], sr)
    return y.astype(np.float32), sp[0][0] - a, b - sp[-1][1]


def fade(x, sr):
    n = min(int(FADE_S * sr), len(x) // 2)
    if n < 2:
        return x
    w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    y = x.copy()
    y[:n] *= w
    y[-n:] *= w[::-1]
    return y


def _quiet_spectrum(x, sr):
    """mean power spectrum of the quietest non-silent 10 % of frames (the background floor), and its RMS"""
    import librosa
    S = np.abs(librosa.stft(x.astype(np.float32), n_fft=N_FFT, hop_length=HOP)) ** 2
    e = S.sum(0)
    ok = e > 0
    if ok.sum() < 5:
        return None
    idx = np.where(ok)[0][np.argsort(e[ok])[: max(5, int(0.1 * ok.sum()))]]
    return S[:, idx].mean(1)


def room_tone(n, specs, sr, seed=0):
    """n samples of noise with the average of the given background spectra (random phase), level matched"""
    import librosa
    specs = [s for s in specs if s is not None]
    if n <= 0 or not specs:
        return np.zeros(max(n, 0), dtype=np.float32)
    P = np.mean(specs, 0)
    frames = n // HOP + 3
    rng = np.random.default_rng(seed)
    ph = np.exp(2j * np.pi * rng.random((len(P), frames)))
    y = librosa.istft(np.sqrt(P)[:, None] * ph, hop_length=HOP, n_fft=N_FFT, length=n)
    return y.astype(np.float32)


def _active(x, sr, rel_db=-35.0):
    db, hop = _frames_db(x, sr)
    keep = db > np.percentile(db, 95) + rel_db
    return np.concatenate([x[i * hop:(i + 1) * hop] for i in np.where(keep)[0]]) if keep.any() else x


def _bands(x, sr):
    """long-term average spectrum in 24 log bands (dB) over active speech"""
    import librosa
    a = _active(x, sr)
    S = np.abs(librosa.stft(a.astype(np.float32), n_fft=N_FFT, hop_length=HOP)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    P = S.mean(1)
    return np.array([10 * np.log10(P[(f >= lo) & (f < hi)].mean() + 1e-12) for lo, hi in zip(BANDS[:-1], BANDS[1:])])


def _f0(x, sr):
    """median F0 (Hz) over voiced frames (YIN 60-450 Hz on active frames), and the per-frame F0s"""
    import librosa
    a = _active(x, sr, -30.0)
    if len(a) < sr // 5:
        return np.nan, np.array([])
    f = librosa.yin(a.astype(np.float32), fmin=60, fmax=450, sr=sr, frame_length=2048, hop_length=256)
    f = f[(f > 62) & (f < 440)]
    return (float(np.median(f)) if len(f) else np.nan), f


def stats(chunks, sr):
    out = []
    for c in chunks:
        f0, fr = _f0(c, sr)
        out.append({"f0": f0, "f0_frames": fr, "rms_db": float(20 * np.log10(np.sqrt(np.mean(_active(c, sr) ** 2)) + 1e-12)),
                    "bands": _bands(c, sr)})
    return out


def _eq(x, sr, gains_db):
    import librosa
    S = librosa.stft(x.astype(np.float32), n_fft=N_FFT, hop_length=HOP)
    f = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    centers = np.sqrt(BANDS[:-1] * BANDS[1:])
    g = np.interp(np.log(np.maximum(f, 1)), np.log(centers), gains_db, left=gains_db[0], right=gains_db[-1])
    return librosa.istft(S * (10 ** (g / 20))[:, None], hop_length=HOP, n_fft=N_FFT, length=len(x)).astype(np.float32)


def align(chunks, sr, level=True, timbre=True, pitch=False):
    """chunks (already trimmed) -> chunks nudged toward the clip's own average voice; also returns what was applied.
    Order: pitch first (a pitch shift moves the spectrum), then timbre and level measured on the shifted chunks."""
    if len(chunks) < 2:
        return chunks, []
    ys = [c.astype(np.float32) for c in chunks]
    applied = [{} for _ in ys]
    if pitch:
        import librosa
        f0s = np.array([_f0(y, sr)[0] for y in ys])
        if np.isfinite(f0s).sum() >= 2:
            med = np.nanmedian(f0s)
            for i, f in enumerate(f0s):
                if np.isfinite(f):
                    cents = float(np.clip(1200 * np.log2(med / f), -100, 100))
                    if abs(cents) > 30:
                        ys[i] = librosa.effects.pitch_shift(ys[i], sr=sr, n_steps=cents / 100).astype(np.float32)
                        applied[i]["pitch_cents"] = round(cents, 1)
    if timbre:
        bands = [_bands(y, sr) for y in ys]
        mean_b = np.mean(bands, 0)
        for i, b in enumerate(bands):
            g = np.clip(mean_b - b, -3, 3)
            g = np.convolve(np.pad(g, 1, mode="edge"), np.ones(3) / 3, mode="valid")
            ys[i] = _eq(ys[i], sr, g)
            applied[i]["eq_max_db"] = round(float(np.abs(g).max()), 2)
    if level:
        rms = [float(20 * np.log10(np.sqrt(np.mean(_active(y, sr) ** 2)) + 1e-12)) for y in ys]
        med = np.median(rms)
        for i, r in enumerate(rms):
            gdb = float(np.clip(med - r, -4, 4))
            ys[i] = ys[i] * 10 ** (gdb / 20)
            applied[i]["gain_db"] = round(gdb, 2)
    return ys, applied


def join_chunks(chunks, pauses, sr, level=False, timbre=False, pitch=False, seed=0, return_breaks=False, words=None,
                speech=None):
    """chunk waveforms + pause after each (s) -> one waveform with smooth joins (and optional voice alignment).
    speech: [[(word start, word end), ...]] per chunk -> v4 trim (words + VAD, long inner pauses shortened)."""
    edges = None
    if speech is not None:
        tw = [trim_speech(np.asarray(c, dtype=np.float32).squeeze(), sr, w) for c, w in zip(chunks, speech)]
        cs, edges = [t[0] for t in tw], [(t[1], t[2]) for t in tw]
    elif words is not None:        # [(first word start, last word end)] per chunk: speech-aware trim (team decision, 2026-11-30)
        tw = [trim_words(np.asarray(c, dtype=np.float32).squeeze(), sr, w0, w1) for c, (w0, w1) in zip(chunks, words)]
        cs, edges = [t[0] for t in tw], [(t[1], t[2]) for t in tw]
    else:
        cs = [trim(np.asarray(c, dtype=np.float32).squeeze(), sr) for c in chunks]
    applied = []
    if level or timbre or pitch:
        cs, applied = align(cs, sr, level, timbre, pitch)
    bg = [_quiet_spectrum(c, sr) for c in cs]
    out, pos, breaks = [], 0, []
    for i, c in enumerate(cs):
        out.append(fade(c, sr))
        pos += len(c)
        if i < len(cs) - 1 and pauses[i] > 0:
            # the HEARD gap = this chunk's silent tail + the inserted pause + the next chunk's silent head: insert only
            # what is missing so the heard gap equals the bridge's pause (team decision, 2026-11-30: gaps felt too long)
            left = (edges[i][1] + edges[i + 1][0]) if edges else edge_silence(c, sr)[1] + edge_silence(cs[i + 1], sr)[0]
            n = int(round(max(0.0, pauses[i] - left) * sr))
            if edges:
                GAP_LOG.append((pauses[i], left + n / sr))
            if n > 0:
                out.append(fade(room_tone(n, [bg[i], bg[i + 1]], sr, seed + i), sr))
            breaks.append((pos / sr, (pos + n) / sr))
            pos += n
    peak = max(1e-6, max(float(np.abs(o).max()) for o in out if len(o)))
    y = np.concatenate(out)
    if peak > 0.99:
        y = y * (0.99 / peak)
    return (y, applied, breaks) if return_breaks else (y, applied)
