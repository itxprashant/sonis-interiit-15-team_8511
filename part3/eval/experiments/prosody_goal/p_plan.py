"""Phrase plans whose pauses come from Track P (README P6, L2). Opt-in, frontend-side; nothing here changes the default frontend.

    pauses = load_pauses("<folder with p_pauses_<set>.jsonl>")             # p_infer's output: case -> {boundary index: {p_pause, bins, seconds}}
    rows = p_plan(h, pauses[case_id], floor_rate=NATIVE_RATE["hi"]["p75"])  # the P6 arm ``PP``
    rows = l2_plan(h, pauses[case_id], floor_rate=...)                      # the L2 arm ``R2``: the rule plan + one cut per long unmarked run
    planned_cuts(rows)                                                      # the boundary indices the plan cuts at

Both return what ``frontend.handoff.delivery.phrase_rows`` returns (``{text, scale, pause_after_s, end_mark, words[, min_seconds]}`` per
phrase, the study's generation path takes them unchanged); the rule plan itself is ``delivery.phrase_rows`` with its floor.

P plan (P6): a cut at every boundary whose predicted bin (argmax of the five bin probabilities) is >= 2 (``<= 0.18 s`` or longer), never
inside a protected group (``Boundary.in_group``), never at a glued ending; the silence after the cut is P's predicted seconds clipped to
[0.05, 0.9]. The study's own guard stays, so that only the pause source changes: ``min_words`` (a cut that is not at a sentence mark leaves
no phrase shorter than 2 words next to a sentence cut or the reply's ends; sentence cuts are kept whenever P cuts there).
L2 plan: the rule plan (cuts after every source mark, ``min_words`` 2, 0.30 / 0.50 s) and, in each run of >= 12 words with no source mark,
one more cut at P's highest ``p_pause`` boundary outside protected groups and glued endings (>= 2 words each side inside the run), with the
rule's minor silence (0.30 s) and no mark added to the text.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from frontend.handoff import backend
from frontend.handoff import delivery as DL
from frontend.handoff import plan as PL
from frontend.handoff.sidecar import Boundary, Handoff

MIN_BIN = 2                      # README P6: bin >= `<=0.18`
CLIP_S = (0.05, 0.9)
L2_RUN = 12                      # README L2: a run of >= 12 unmarked words
MIN_WORDS = 2                    # the study's guard (delivery.phrase_rows)
CUT = DL.CUT
Cuts = dict                      # boundary index -> (seconds of silence after the cut, end_mark label)


# ----------------------------------------------------------------------------------------------------------- P's output
def load_pauses(spec: str | Path) -> dict[str, dict[int, dict]]:
    """``spec``: a p_pauses_*.jsonl file, a folder of them, or a comma list of either. -> {case: {index: {p_pause, bins, seconds}}}."""
    files: list[Path] = []
    for part in str(spec).split(","):
        p = Path(part.strip())
        files += sorted(p.glob("p_pauses_*.jsonl")) if p.is_dir() else [p]
    out: dict[str, dict[int, dict]] = {}
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out.setdefault(r["case"], {})[r["index"]] = r
    if not out:
        raise FileNotFoundError(f"no p_pauses rows in {spec}")
    return out


def predicted_bin(row: dict) -> int:
    bins = row["bins"]
    return max(range(len(bins)), key=lambda k: bins[k])


def clipped(seconds: float, clip: tuple[float, float] = CLIP_S) -> float:
    return round(min(max(float(seconds), clip[0]), clip[1]), 3)


def _row(per: dict[int, dict], b: Boundary) -> dict:
    if b.index not in per:
        raise KeyError(f"no P output for boundary {b.index}: p_infer was not run on this reply's handoff")
    return per[b.index]


# --------------------------------------------------------------------------------------------------------------- cuts
def cuttable(b: Boundary) -> bool:
    return not b.in_group and not b.glued


def keep_by_min_words(h: Handoff, candidates: Sequence[Boundary], min_words: int = MIN_WORDS) -> list[Boundary]:
    """``plan.cut_points``' guard on any candidate list: sentence-mark candidates stay; any other must leave ``min_words`` words before and
    after it, counted to the nearest kept sentence cut or the reply's end."""
    n_words = len(h.words())
    keep = [b for b in candidates if b.source_mark == "major"]
    for b in candidates:
        if b.source_mark == "major":
            continue
        edges = sorted([-1] + [k.index for k in keep] + [n_words - 1])
        before = max(e for e in edges if e < b.index)
        after = min(e for e in edges if e > b.index)
        if b.index - before >= min_words and after - b.index >= min_words:
            keep.append(b)
    return sorted(keep, key=lambda b: b.index)


def label_of(b: Boundary) -> str:
    return b.source_mark if b.source_mark != "none" else "minor"


def rule_cuts(h: Handoff, pauses: dict | None = None, min_words: int = MIN_WORDS) -> Cuts:
    pauses = dict(DL.PAUSES, **(pauses or {}))
    return {b.index: (pauses[b.source_mark], b.source_mark) for b in PL.cut_points(h, CUT, min_words)}


def p_cuts(h: Handoff, per: dict[int, dict], min_bin: int = MIN_BIN, min_words: int = MIN_WORDS, clip: tuple[float, float] = CLIP_S) -> Cuts:
    cand = [b for b in h.boundaries() if cuttable(b) and predicted_bin(_row(per, b)) >= min_bin]
    return {b.index: (clipped(per[b.index]["seconds"], clip), label_of(b)) for b in keep_by_min_words(h, cand, min_words)}


def unmarked_runs(h: Handoff) -> list[tuple[int, int]]:
    """(first, last) word positions of every maximal run of words with no source mark between them."""
    n = len(h.words())
    edges = [b.index for b in h.boundaries() if b.source_mark != "none"]
    starts, runs = [0] + [e + 1 for e in edges], []
    for s, e in zip(starts, edges + [n - 1]):
        runs.append((s, e))
    return runs


def l2_extra_cuts(h: Handoff, per: dict[int, dict], min_run: int = L2_RUN, side: int = MIN_WORDS, silence: float | None = None) -> Cuts:
    """One cut per run of >= ``min_run`` unmarked words: P's highest p_pause boundary outside protected groups and glued endings with
    ``side`` words on each side inside the run (none when no boundary qualifies)."""
    silence = DL.PAUSES["minor"] if silence is None else silence
    bs, out = h.boundaries(), {}
    for first, last in unmarked_runs(h):
        if last - first + 1 < min_run:
            continue
        cand = [b for b in bs if first + side - 1 <= b.index <= last - side and b.source_mark == "none" and cuttable(b)]
        if cand:
            best = max(cand, key=lambda b: (_row(per, b)["p_pause"], -b.index))
            out[best.index] = (silence, "minor")
    return out


# ------------------------------------------------------------------------------------------------------------ the rows
def phrases_at(h: Handoff, cut_after: Sequence[int], policy: str = "joined") -> list[dict]:
    """[{text, words: (first, last)}]: the reply's words as consecutive phrases that end after the given boundary indices
    (``plan.phrases`` with the cuts given; a token that is only marks goes with the phrase before it unless it only opens something)."""
    ws, edges = h.words(), [i + 1 for i in sorted(cut_after)] + [len(h.words())]
    phrase_of_word, k = {}, 0
    for n, tok in enumerate(ws):
        if n >= edges[k]:
            k += 1
        phrase_of_word[tok] = k
    owner = {}
    for i, t in enumerate(h.tokens):
        if t.core:
            owner[i] = phrase_of_word[i]
            continue
        before = next((j for j in range(i - 1, -1, -1) if h.tokens[j].core), None)
        after = next((j for j in range(i + 1, len(h.tokens)) if h.tokens[j].core), None)
        opens = all(c in PL._OPENING for c in t.text)
        pick = after if (opens and after is not None) or before is None else before
        owner[i] = phrase_of_word[pick] if pick is not None else 0
    texts = [""] * len(edges)
    for i, sep, piece in h.pieces(policy):
        texts[owner[i]] += (sep if texts[owner[i]] else "") + piece
    starts = [0] + edges[:-1]
    return [{"text": texts[k], "words": (starts[k], edges[k] - 1)} for k in range(len(edges))]


def rows_for(h: Handoff, cuts: Cuts, policy: str = "joined", floor_rate: float | None = None, scale: float = 1.0) -> list[dict]:
    """The plan's phrase rows for the given cuts, in ``delivery.phrase_rows``' shape (``floor_rate`` -> ``min_seconds`` per phrase)."""
    ws, order = h.words(), sorted(cuts)
    out = []
    for k, ph in enumerate(phrases_at(h, order, policy)):
        last = k == len(order)
        row = {"text": ph["text"], "scale": scale, "pause_after_s": 0.0 if last else round(float(cuts[order[k]][0]), 3),
                   "end_mark": "end" if last else cuts[order[k]][1], "words": list(ph["words"])}
        if floor_rate:
            syllables = sum(backend.syllables(h.tokens[ws[i]].core) for i in range(ph["words"][0], ph["words"][1] + 1))
            row["min_seconds"] = round(syllables / floor_rate + DL.EDGE_S, 3)
        out.append(row)
    return out


def planned_cuts(rows: Sequence[dict]) -> list[int]:
    """Boundary indices a plan cuts at (the last word of every phrase but the last)."""
    return [r["words"][1] for r in rows[:-1]]


def p_plan(h: Handoff, per: dict[int, dict], floor_rate: float | None = None, **kw) -> list[dict]:
    return rows_for(h, p_cuts(h, per, **kw), floor_rate=floor_rate)


def l2_plan(h: Handoff, per: dict[int, dict], floor_rate: float | None = None, min_run: int = L2_RUN) -> list[dict]:
    return rows_for(h, {**rule_cuts(h), **l2_extra_cuts(h, per, min_run)}, floor_rate=floor_rate)
