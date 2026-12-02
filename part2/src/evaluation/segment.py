"""Long-clip segmentation for ASR: Whisper sees at most 30 s and indic-transcribe refuses > 30 s, so a clip longer than
28 s is cut into <= 28 s pieces, each cut at the quietest 200 ms inside the middle half of the too-long span (the
long-text bridge leaves 0.075-0.25 s pauses between chunks)."""
from pathlib import Path

import numpy as np

from include import config as C
from include.text import safe
from src.evaluation import settings as S


def cut_spans(x, sr=C.SR_16K, max_s=S.SEG_MAX_S):
    """[(start, end)] sample spans covering x, each <= max_s seconds."""
    if len(x) <= max_s * sr:
        return [(0, len(x))]
    hop = int(S.SEG_HOP_S * sr)
    e = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2) + 1e-12) for i in range(0, len(x), hop)])
    e = np.convolve(e, np.ones(S.SEG_SMOOTH) / S.SEG_SMOOTH, mode='same')

    def cut(a, b):
        if b - a <= max_s * sr:
            return [(a, b)]
        fa, fb = (a + (b - a) // 4) // hop, (a + 3 * (b - a) // 4) // hop
        m = (fa + int(np.argmin(e[fa:fb]))) * hop
        return cut(a, m) + cut(m, b)
    return cut(0, len(x))


def segments(path, tmp_dir, max_s=S.SEG_MAX_S):
    """[path] if the clip is <= max_s, else the pieces written as 16 kHz WAVs under tmp_dir."""
    import soundfile as sf
    from include.audio import load16
    x = load16(path)
    spans = cut_spans(x, C.SR_16K, max_s)
    if len(spans) == 1:
        return [str(path)]
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    out = []
    for k, (a, b) in enumerate(spans):
        f = Path(tmp_dir) / f'{safe(str(path))[-120:]}__{k}.wav'
        sf.write(f, x[a:b], C.SR_16K)
        out.append(str(f))
    return out


def seg_asr(fn, path, tmp_dir):
    """fn(piece_path) -> text over the clip's pieces, joined with single spaces."""
    return ' '.join(t for t in (fn(q).strip() for q in segments(path, tmp_dir)) if t)
