"""Step 6b: the smooth join (v4, "union" speech): no audible break at a join, no long silences inside a chunk.

The clip is split at its pauses (align.locate). Each chunk is cut to its speech, where speech = whisper-large-v3
words UNION Silero VAD segments: 60 ms kept before the first speech and 100 ms after the last; every non-speech
stretch inside the chunk longer than 0.30 s is shortened to 0.30 s (its middle removed, 10 ms equal-power
crossfade). Nothing inside a word or a VAD segment is removed. Each chunk gets 10 ms raised-cosine fades, and the
pause after it is filled with ROOM TONE (noise with the average spectrum of the quietest 10 % of frames of the two
neighbouring chunks, random phase) so that the HEARD gap (kept non-speech tail + room tone + kept non-speech head of
the next chunk) equals the pause. The clip is scaled down if its peak exceeds 0.99. A one-chunk text is only cut to
its speech (start / end and inner pauses).
"""
import numpy as np

from include import config as C
from src.inference.align import frames_db, locate, split_at
from src.inference.chunking import split_text


def merge(iv):
    """Union of intervals -> sorted, non-overlapping [[a, b]]."""
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def xcat(pieces, sr):
    """Concatenate with a short equal-power crossfade at each seam."""
    n = int(C.JOIN_XFADE_S * sr)
    y = pieces[0]
    for p in pieces[1:]:
        k = min(n, len(y), len(p))
        if k < 2:
            y = np.concatenate([y, p])
            continue
        w = np.sin(np.linspace(0, np.pi / 2, k)) ** 2
        y = np.concatenate([y[:-k], y[-k:] * (1 - w) + p[:k] * w, p[k:]])
    return y


def keep_spans(speech, n):
    """Spans (s) to keep of a chunk of n seconds whose speech intervals are `speech` (merged, sorted):
    -> (spans, start, end); inner gaps longer than JOIN_MAX_PAUSE_S keep only their outer halves of it."""
    a, b = max(0.0, speech[0][0] - C.JOIN_HEAD_S), min(n, speech[-1][1] + C.JOIN_TAIL_S)
    keep, cur = [], a
    for k in range(len(speech) - 1):
        g0, g1 = speech[k][1], speech[k + 1][0]
        if g1 - g0 > C.JOIN_MAX_PAUSE_S:
            keep.append((cur, g0 + C.JOIN_MAX_PAUSE_S / 2))
            cur = g1 - C.JOIN_MAX_PAUSE_S / 2
    keep.append((cur, b))
    return keep, a, b


def trim_speech(x, sr, words, vad):
    """Cut a chunk to its speech (words UNION vad, both [(start_s, end_s)]) -> (chunk, head_s, tail_s), head / tail =
    non-speech kept before the first / after the last speech."""
    n = len(x) / sr
    sp = merge([(max(0.0, a), min(n, b)) for a, b in list(vad) + list(words) if b > a])
    if not sp:
        return x, 0.0, 0.0
    keep, a, b = keep_spans(sp, n)
    y = xcat([x[int(s * sr):int(e * sr)] for s, e in keep], sr)
    return y.astype(np.float32), sp[0][0] - a, b - sp[-1][1]


def fade(x, sr):
    n = min(int(C.FADE_S * sr), len(x) // 2)
    if n < 2:
        return x
    w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    y = x.copy()
    y[:n] *= w
    y[-n:] *= w[::-1]
    return y


def quiet_spectrum(x, sr):
    """Mean power spectrum of the quietest non-silent 10 % of STFT frames (None if fewer than 5 such frames)."""
    import librosa
    S = np.abs(librosa.stft(x.astype(np.float32), n_fft=C.N_FFT, hop_length=C.STFT_HOP)) ** 2
    e = S.sum(0)
    ok = e > 0
    if ok.sum() < 5:
        return None
    idx = np.where(ok)[0][np.argsort(e[ok])[: max(5, int(0.1 * ok.sum()))]]
    return S[:, idx].mean(1)


def room_tone(n, specs, sr, seed=0):
    """n samples of noise with the average of the given background spectra (random phase from the seed)."""
    import librosa
    specs = [s for s in specs if s is not None]
    if n <= 0 or not specs:
        return np.zeros(max(n, 0), dtype=np.float32)
    P = np.mean(specs, 0)
    frames = n // C.STFT_HOP + 3
    rng = np.random.default_rng(seed)
    ph = np.exp(2j * np.pi * rng.random((len(P), frames)))
    y = librosa.istft(np.sqrt(P)[:, None] * ph, hop_length=C.STFT_HOP, n_fft=C.N_FFT, length=n)
    return y.astype(np.float32)


def join_chunks(chunks, pauses, sr, speech, seed=0):
    """Chunk waveforms + pause after each + [(words, vad)] per chunk -> (one waveform, [(gap start, gap end) s])."""
    tw = [trim_speech(np.asarray(c, dtype=np.float32).squeeze(), sr, w, v) for c, (w, v) in zip(chunks, speech)]
    cs, edges = [t[0] for t in tw], [(t[1], t[2]) for t in tw]
    bg = [quiet_spectrum(c, sr) for c in cs]
    out, pos, breaks = [], 0, []
    for i, c in enumerate(cs):
        out.append(fade(c, sr))
        pos += len(c)
        if i < len(cs) - 1 and pauses[i] > 0:
            left = edges[i][1] + edges[i + 1][0]
            n = int(round(max(0.0, pauses[i] - left) * sr))
            if n > 0:
                out.append(fade(room_tone(n, [bg[i], bg[i + 1]], sr, seed + i), sr))
            breaks.append((pos / sr, (pos + n) / sr))
            pos += n
    pk = max(1e-6, max(float(np.abs(o).max()) for o in out if len(o)))
    y = np.concatenate(out)
    if pk > C.JOIN_PEAK:
        y = y * (C.JOIN_PEAK / pk)
    return y, breaks


def postjoin(x, sr, text, lang, words_fn, vad_fn, seed=0):
    """The bridged (and aligned) clip -> (joined clip, gaps or None if the pauses were not located: unchanged).
    words_fn(wav, lang) -> [(text, start, end)]; vad_fn(wav, sr) -> [(start, end)]."""
    ch = split_text(text, C.MAX_W)
    if len(ch) > 1 and not (x == 0.0).any():
        return x, None
    br = locate(x, sr, ch) if len(ch) > 1 else []
    if br is None:
        return x, None
    segs = split_at(x, br, len(ch))
    speech = []
    for s in segs:
        s = np.asarray(s, dtype=np.float32)
        ws = [(w[1], w[2]) for w in words_fn(s, lang) if w[1] is not None and w[2] is not None]
        speech.append((ws, vad_fn(s, sr)))
    return join_chunks(segs, [p for _, p in ch], sr, speech, seed=seed)
