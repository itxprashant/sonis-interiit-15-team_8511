"""Signal measurements with no model in them: silences, CTC forced alignment, and the silence at each word boundary.

Numpy only, so every function is tested on a laptop. A silence is found from the waveform's energy; which word boundary
it belongs to comes from a forced alignment. Neither is trusted alone: ``job`` validates the pair on clips whose
boundaries are known because they were assembled from separately generated pieces.
"""
from __future__ import annotations

import itertools

import numpy as np
from frontend.handoff.audio import (  # noqa: F401
    FLOOR_DB,
    FRAME_S,
    HOP_S,
    MIN_SILENCE_S,
    frame_db,
    join_segments,
    loud_onset,
    silences,
    speech_level,
    speech_span,
)

PAUSE_S, LONG_PAUSE_S = 0.150, 0.400


# -------------------------------------------------------------------------------------------------- forced alignment
def forced_align(emission: np.ndarray, blank: np.ndarray, tokens: list) -> tuple[list[tuple[int, int]], float]:
    """Viterbi CTC alignment. ``emission[t, s]``: log-probability of target symbol ``s`` at frame ``t`` (one column per
    position of the target sequence), ``blank[t]``: log-probability of blank, ``tokens``: the target symbols (only their
    equality matters: two equal neighbours must have a blank between them).

    -> ([(first frame, last frame)] per target symbol, mean log-probability per frame of the best path)."""
    T, S = emission.shape
    if S == 0 or T < S:
        raise ValueError("fewer frames than symbols")
    n = 2 * S + 1                                              # blank, s0, blank, s1, ..., blank
    score = np.full(n, -np.inf)
    score[0], score[1] = blank[0], emission[0, 0]
    back = np.zeros((T, n), dtype=np.int8)                     # 0 stay, 1 from the state before, 2 from two before
    skip = np.zeros(n, dtype=bool)                             # may a symbol state be entered straight from the last symbol?
    for s in range(1, S):
        skip[2 * s + 1] = tokens[s] != tokens[s - 1]
    col = np.empty(n)
    for t in range(1, T):
        col[0::2] = blank[t]
        col[1::2] = emission[t]
        stay = score
        one = np.concatenate([[-np.inf], score[:-1]])
        two = np.concatenate([[-np.inf, -np.inf], score[:-2]])
        two[~skip] = -np.inf
        best = np.maximum(np.maximum(stay, one), two)
        back[t] = np.where(best == stay, 0, np.where(best == one, 1, 2))
        score = best + col
    state = n - 1 if score[n - 1] >= score[n - 2] else n - 2
    total = float(score[state])
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    spans = []
    for s in range(S):
        at = np.flatnonzero(path == 2 * s + 1)
        if at.size == 0:
            raise ValueError("a target symbol got no frame")
        spans.append((int(at[0]), int(at[-1])))
    return spans, total / T


def word_times(spans: list[tuple[int, int]], word_of: list[int], frame_s: float) -> list[tuple[float, float]]:
    """(start, end) seconds of every word from the frames of its symbols (``word_of[s]``: word index, -1 for a
    separator symbol). A symbol frame covers ``[t * frame_s, (t + 1) * frame_s)``."""
    out: dict[int, list[float]] = {}
    for (a, b), w in zip(spans, word_of):
        if w < 0:
            continue
        lo, hi = a * frame_s, (b + 1) * frame_s
        out[w] = [min(out[w][0], lo), max(out[w][1], hi)] if w in out else [lo, hi]
    return [tuple(out[w]) for w in sorted(out)]


# ---------------------------------------------------------------------------------------------------- boundary gaps
def boundary_gaps(words: list[tuple[float, float]], sil: list[tuple[float, float]], window: str = "edges",
                  tolerance: float = 0.040, mode: str = "sum") -> list[float]:
    """Seconds of silence at each of the ``len(words) - 1`` word boundaries.

    ``window="edges"``: silence between the end of the word before and the start of the word after, each widened by
    ``tolerance`` (a CTC model puts a letter somewhere inside its sound, not at its edge).
    ``window="centres"``: between the middles of the two words (more tolerant of a misplaced edge, but a closure inside
    the second half of a word counts).
    ``mode="sum"``: all silent time in the window (a breath or a click inside a pause does not split it).
    ``mode="longest"``: the longest single silence. ``mode="span"``: from the first silence to the end of the last."""
    out = []
    for (a0, a1), (b0, b1) in itertools.pairwise(words):
        if window == "edges":
            lo, hi = a1 - tolerance, b0 + tolerance
        else:
            lo, hi = (a0 + a1) / 2, (b0 + b1) / 2
        if hi < lo:
            lo, hi = hi, lo
        parts = [(max(s, lo), min(e, hi)) for s, e in sil if min(e, hi) > max(s, lo)]
        if not parts:
            out.append(0.0)
        elif mode == "sum":
            out.append(sum(e - s for s, e in parts))
        elif mode == "longest":
            out.append(max(e - s for s, e in parts))
        else:
            out.append(parts[-1][1] - parts[0][0])
    return out


def unassigned_silences(words: list[tuple[float, float]], sil: list[tuple[float, float]], tolerance: float = 0.040) -> list[tuple[float, float]]:
    """Silences inside the speech that touch no word boundary window: silence inside a word (a closure) or an alignment miss."""
    if not words:
        return []
    windows = [(a1 - tolerance, b0 + tolerance) for (_, a1), (b0, _) in itertools.pairwise(words)]
    first, last = words[0][0], words[-1][1]
    return [(s, e) for s, e in sil if s >= first and e <= last and not any(min(e, hi) > max(s, lo) for lo, hi in windows)]


# ----------------------------------------------------------------------------------------------------- prompt edits
TIGHT_CAP_S = 0.100


def tighten(wave: np.ndarray, rate: int, cap_s: float = TIGHT_CAP_S, fade_s: float = 0.005, floor_db: float = FLOOR_DB):
    """A clip with its own pauses cut short (the prompt-only arm of the fourth pilot): every silence inside the clip,
    touching neither end, that is longer than ``cap_s`` keeps ``cap_s`` of itself, half from each side; the two sides of
    a cut are faded over ``fade_s``. Speech samples are neither changed nor reordered.

    -> (waveform, [(start, end)] of every silence that was cut, in seconds of the original)."""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    total, pieces, cuts, at = wave.size / rate, [], [], 0
    for start, end in silences(wave, rate, floor_db, min_s=cap_s):
        if start <= 0.0 or end >= total - 1e-9 or end - start <= cap_s + 1e-9:
            continue
        a, b = int(round((start + cap_s / 2) * rate)), int(round((end - cap_s / 2) * rate))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
        if b <= a:
            continue
        pieces.append(wave[at:a].copy())
        cuts.append((start, end))
        at = b
    pieces.append(wave[at:].copy())
    n = int(round(fade_s * rate))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    for k, piece in enumerate(pieces):
        m = min(n, piece.size // 2)
        if m > 0 and k:
            piece[:m] *= np.linspace(0.0, 1.0, m, dtype=np.float32)
        if m > 0 and k < len(pieces) - 1:
            piece[-m:] *= np.linspace(1.0, 0.0, m, dtype=np.float32)
    return np.concatenate(pieces), cuts


def pause_stats(wave: np.ndarray, rate: int, pause_s: float = PAUSE_S) -> dict:
    """The pauses inside a clip as the study counts them: silences of ``pause_s`` or more that touch neither end."""
    total = np.asarray(wave).size / rate
    inner = [e - s for s, e in silences(wave, rate) if s > 0.0 and e < total - 1e-9 and e - s >= pause_s - 1e-9]
    return {"pauses": len(inner), "pause_seconds": round(float(sum(inner)), 3), "longest_pause": round(float(max(inner, default=0.0)), 3),
                "seconds": round(float(total), 3)}
