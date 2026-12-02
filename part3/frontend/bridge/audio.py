"""Numpy signal helpers of the bridge: where speech starts and ends in a clip, and the join of phrases generated apart.

No model in here. The silence detector is the one the study measured with (``eval/experiments/prosody_research``), so what
the join cuts and what the study counted agree.
"""
from __future__ import annotations

import numpy as np

FRAME_S, HOP_S = 0.020, 0.005
FLOOR_DB = -35.0            # a frame is silent when it is this far below the clip's speech level
MIN_SILENCE_S = 0.030


def frame_db(wave: np.ndarray, rate: int) -> np.ndarray:
    """RMS level in dBFS of 20 ms frames every 5 ms (frame k covers ``[k * HOP_S, k * HOP_S + FRAME_S)``)."""
    wave = np.asarray(wave, dtype=np.float64).reshape(-1)
    n, hop = int(round(FRAME_S * rate)), int(round(HOP_S * rate))  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
    if wave.size < n:
        wave = np.pad(wave, (0, n - wave.size))
    power = np.concatenate([[0.0], np.cumsum(wave ** 2)])
    starts = np.arange(0, wave.size - n + 1, hop)
    return 10 * np.log10(np.maximum((power[starts + n] - power[starts]) / n, 1e-12))


def speech_level(db: np.ndarray) -> float:
    """The 95th percentile frame level: the level of the loud speech frames, not of the clip average."""
    return float(np.percentile(db, 95))


def silences(wave: np.ndarray, rate: int, floor_db: float = FLOOR_DB, min_s: float = MIN_SILENCE_S) -> list[tuple[float, float]]:
    """[(start, end)] in seconds of every stretch whose frames stay ``floor_db`` below the speech level for ``min_s``."""
    db = frame_db(wave, rate)
    quiet = db < speech_level(db) + floor_db
    out, k = [], 0
    while k < quiet.size:
        if not quiet[k]:
            k += 1
            continue
        j = k
        while j < quiet.size and quiet[j]:
            j += 1
        start, end = k * HOP_S, (j - 1) * HOP_S + FRAME_S          # a quiet frame lies wholly inside the silence
        start = 0.0 if k == 0 else start
        end = np.asarray(wave).size / rate if j == quiet.size else end
        if end - start >= min_s:
            out.append((round(float(start), 4), round(float(end), 4)))
        k = j
    return out


def speech_span(wave: np.ndarray, rate: int, floor_db: float = FLOOR_DB) -> tuple[float, float]:
    """(first, last) second with speech: the clip without its leading and trailing silence."""
    sil, total = silences(wave, rate, floor_db, min_s=0.0), np.asarray(wave).size / rate
    start = sil[0][1] if sil and sil[0][0] == 0.0 else 0.0
    end = sil[-1][0] if sil and sil[-1][1] >= total - 1e-9 else total
    return (start, end) if end > start else (0.0, total)


def loud_onset(wave: np.ndarray, rate: int, drop_db: float = 10.0) -> float:
    """Second of the first frame within ``drop_db`` of the clip's speech level: where the first word is at full voice.
    Every generated clip may open with a quieter non-speech sound (a breath, a soft hum) before it."""
    db = frame_db(wave, rate)
    at = np.flatnonzero(db >= speech_level(db) - drop_db)
    return float(at[0] * HOP_S) if at.size else 0.0


def join_segments(parts: list[np.ndarray], rate: int, pauses: list[float], edge_pad_s: float = 0.1, fade_s: float = 0.005,
                  margin_s: float = 0.010, onset_db: float = 10.0, onset_margin_s: float = 0.060) -> np.ndarray:
    """Parts generated one by one -> one waveform. Each part is cut to its speech (``margin_s`` kept each side, edges faded
    over ``fade_s``); after part k comes ``pauses[k]`` seconds of silence measured from speech to speech (the kept margins
    count towards it); ``edge_pad_s`` of silence at both ends.

    The generator opens most clips with a quiet non-speech sound before the first word. That is right once, at the start of
    a reply; repeated at every join it would put a breath and extra silence after every pause. So every part after the first
    starts ``onset_margin_s`` before its first frame within ``onset_db`` of its own speech level; the first part keeps the
    generator's own opening."""
    if len(pauses) != len(parts) - 1:
        raise ValueError("one pause per join")
    out = [np.zeros(int(round(edge_pad_s * rate)), dtype=np.float32)]  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
    for k, part in enumerate(parts):
        part = np.asarray(part, dtype=np.float32).reshape(-1)
        start, end = speech_span(part, rate)
        if k:
            start = max(start, loud_onset(part, rate, onset_db) - onset_margin_s + margin_s)
        a, b = max(0, int(round((start - margin_s) * rate))), min(part.size, int(round((end + margin_s) * rate)))  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
        cut = part[a:b].copy()
        n = min(int(round(fade_s * rate)), cut.size // 2)  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
        if n > 0:
            ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
            cut[:n] *= ramp
            cut[-n:] *= ramp[::-1]
        out.append(cut)
        if k < len(pauses):
            out.append(np.zeros(max(0, int(round((pauses[k] - 2 * margin_s) * rate))), dtype=np.float32))  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
    out.append(np.zeros(int(round(edge_pad_s * rate)), dtype=np.float32))  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
    return np.concatenate(out)
