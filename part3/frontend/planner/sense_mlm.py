"""MuRIL picks the meaning of a tagged short form with several meanings (Dr, St, Dt, Cr, Sec, Pt, Col, Sr, min) that the rules
(the planner's D13, then the renderer's short_sense / TITLE readers) left as written. The rules come first: where they read the
form, their word stands.

    ranker = SenseRanker.load()                          # or SenseRanker(tl.scorer): the transliterator's MaskedLMScorer
    tr = {}; render(...trace=tr)                         # the rules' reading of the reply (SpanFrontend does this)
    picks = ranker.pick(words, labels, pair, trace=tr)   # only the forms the rules left as written (left_as_written)
    words, labels = apply(words, labels, picks)          # the form rewritten as its English word, labelled EN; read again

This is ``RIME_SENSE=l2r``; the default since 1 Dec is ``frontend/planner/sense_pair.py`` (MuRIL scorers: ``lora``, ``pair``), which
uses this module's targets (``_target``), the rules' meaning off the trace (``rules_sense``) and ``apply``.

Only a word the tagger tagged SHORT / TITLE (ABBREVIATION in v14 labels), or LETTERS written with its dot (``ST.``), is
read: a plain word stays the tagger's call (the tagger guard). Each meaning's spelling (``frontend/data/short_senses.tsv``)
is put in place of the form, and MuRIL scores it in the reply: for each of its subwords, log p(subword | that subword and the
ones after it masked), summed (PLL-word-l2r, Kauf & Ivanova 2023). margin = best score - second best, in nats; MuRIL's word is
written when margin >= TAU, else the form stays as the rules left it. Study: frontend/experiments/short_sense_rerank (dev-S,
30 Nov: rules first, MuRIL where they abstain, macro 79.6 vs the rules' 73.4; MuRIL first was 89.4 there but overrode right
readings on dev-R: Dr. Name -> "Dear", Dt. letter -> "District").
"""
from __future__ import annotations

import functools
import re
import time

from shared.paths import FRONTEND_DATA

TAU = 2.0                       # nats: the best meaning at least e^2 (about 7x) as likely as the next one
WINDOW = 40                     # words of context on each side of the form
_LEAVES = ("SHORT", "TITLE", "ABBREVIATION")
_TOKEN = re.compile(r"^([(\[{\"'“‘]*)([A-Za-z]+)(\.?)(.*)$", re.DOTALL)


@functools.lru_cache(maxsize=1)
def families() -> dict[str, dict[str, list[str]]]:
    """key -> {sense: [spellings]} from short_senses.tsv"""
    out: dict[str, dict[str, list[str]]] = {}
    for line in (FRONTEND_DATA / "short_senses.tsv").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith(("#", "key\t")):
            continue
        key, sense, spellings = line.split("\t")[:3]
        out.setdefault(key, {})[sense] = spellings.split("|")
    return out


def _target(words: list[str], labels: list[str], i: int):
    """-> (key, opening punctuation, written core, dot, rest) when word i is a form MuRIL reads, else None"""
    lab = labels[i]
    leaf = lab.split("-", 1)[1].split(".", 1)[0].split("~")[0] if "-" in lab else ""
    m = _TOKEN.match(words[i])
    if not m or not leaf:
        return None
    pre, core, dot, rest = m.groups()
    if leaf not in _LEAVES and not (leaf == "LETTERS" and dot):
        return None
    if rest[:1].isalpha() and rest[:1].isascii():                     # Dr.Mehta: not one form
        return None
    key = core.lower()
    fam = families()
    if key not in fam and key.endswith("s") and key[:-1] in fam:
        key = key[:-1]
    if key not in fam:
        return None
    if key == "st" and core.islower() and i and words[i - 1][-1:].isdigit():   # 21 st: an ordinal ending
        return None
    return key, pre, core, dot, rest


def _shape(word: str, core: str) -> str:
    return word[:1].upper() + word[1:] if core[:1].isupper() else word


def written_as(words: list[str], i: int, target: tuple, word: str) -> str:
    """the picked word in the form's place: opening punctuation and a glued ending kept, the dot dropped (the reply's last word
    keeps it: its full stop). A plural form (Drs., Cols.) gets an English plural (Doctors). A glued ending stays glued, hyphen
    included (Cr-ஐ -> Crore-ஐ, Dr.-ko -> Doctor-ko): the pick fills one word slot, so it cannot add a word."""
    key, pre, core, dot, rest = target
    if core.lower() == key + "s" and word.isascii() and word[-1:].isalpha() and not word.lower().endswith("s"):
        word += "s"
    return pre + word + (dot if (i == len(words) - 1 and not rest) else "") + rest


@functools.lru_cache(maxsize=1)
def word_senses() -> dict[str, str]:
    """spelling -> meaning, from short_senses.tsv"""
    return {sp.lower(): s for fam in families().values() for s, sps in fam.items() for sp in sps}


_PUNCT = ".,!?;:()\"'“”‘’-"


def _sense_of_text(text: str, written: str) -> str | None:
    """the meaning a rendered span says: None = said as written; 'other' = said, as no meaning of the table (letters, ...)"""
    for w in text.split():
        s = word_senses().get(w.strip(_PUNCT).lower())
        if s:
            return s
    norm = lambda x: re.sub(r"[^\w]", "", x.lower())
    return None if norm(text) == norm(written) or not text.strip() else "other"


# The planner's label repairs (plan.py: D19-D27) change a word's label, not the word: the reading over it says the meaning.
_REPAIRS = frozenset(f"D{k}" for k in range(19, 28))


def _decisions_at(plan: dict, i: int) -> list[dict]:
    return [d for d in plan.get("decisions", ()) if d.get("at") == i and d.get("decision") not in _REPAIRS]


def rules_sense(trace: dict, i: int, word: str) -> str | None:
    """the meaning the rules gave word ``i``, from the trace of the reply's reading (``frontend.planner.render``): a D13
    decision's meaning, else what the span over it says (``_sense_of_text``); 'other' for a word the planner moved. The study's
    reading of the rules (frontend/experiments/short_sense_rerank/bench.py ``rules_reading``), off the pipeline's own trace."""
    j, plan = i, trace.get("plan")
    if plan:
        ds = _decisions_at(plan, i)
        for d in ds:
            if d.get("decision") == "D13":
                m = d.get("meaning")
                return word_senses().get(str(m).lower(), "other") if m else "other"
        if ds:                                                        # another decision rewrote the word
            return "other"
        src = plan.get("src")
        if src is not None:
            if i not in src:
                return "other"
            j = src.index(i)
    for rec in trace.get("rendered", ()):
        if rec["i"] <= j < rec["j"]:
            return _sense_of_text(rec.get("text") or "", rec.get("written", word))
    return None


def left_as_written(trace: dict, i: int, word: str) -> bool:
    """whether the rules said word ``i`` of the reply as written, from the trace of its reading (``frontend.planner.render``):
    no D13 decision at it, and the span over it says the written letters (``Dr``, ``D R``), not a word (doctor, डॉक्टर)"""
    m = _TOKEN.match(word)
    if not m:
        return False
    j, plan = i, trace.get("plan")
    if plan:
        if _decisions_at(plan, i):
            return False
        src = plan.get("src")
        if src is not None:
            if i not in src:
                return False
            j = src.index(i)
    norm = lambda x: re.sub(r"[^\w]", "", x.lower())
    core = norm(m.group(2))
    for rec in trace.get("rendered", ()):
        if rec["i"] <= j < rec["j"]:
            text = rec.get("text") or ""
            return norm(text) == core or core in {norm(w) for w in text.split()}
    return True


class SenseRanker:
    def __init__(self, scorer, tau: float = TAU):
        """``scorer``: a ``frontend.common.mlm_scorer.MaskedLMScorer`` (``build_frontend`` shares the transliterator's)"""
        self.scorer, self.tau = scorer, tau
        self.stats = {"forms": 0, "left": 0, "picked": 0, "ms": 0.0}

    @classmethod
    def load(cls, name: str = "google/muril-base-cased", device: str | None = None, tau: float = TAU) -> SenseRanker:
        from frontend.common.mlm_scorer import MaskedLMScorer
        return cls(MaskedLMScorer.load(name, device), tau)

    # ------------------------------------------------------------------------------------------------------------ scoring
    def score(self, items: list[tuple[str, int, int]]) -> list[float]:
        """(sentence, start, end of the candidate) -> sum over the candidate's subwords of log p(subword | it and the later
        ones masked); the rows run in order, 32 at a time"""
        return self.scorer.score_spans(items, mode="l2r", max_len=320, chunk=32)

    # --------------------------------------------------------------------------------------------------------------- pick
    def pick(self, words: list[str], labels: list[str], pair: str | None = None, keep=None, trace: dict | None = None) -> dict[int, dict]:
        """-> {i: dict(word, sense, margin, written)} for every form whose best meaning beats the next by TAU; ``keep(i)``: read
        only the forms it accepts; ``trace`` (the rules' reading of the reply, as the pipeline passes it) without ``keep``: only
        the forms the rules left as written"""
        if keep is None and trace is not None:
            keep = lambda i: left_as_written(trace, i, words[i])
        targets = {i: t for i in range(len(words)) if (t := _target(words, labels, i))}
        self.stats["forms"] += len(targets)
        if keep is not None:
            targets = {i: t for i, t in targets.items() if keep(i)}
        if not targets:
            return {}
        t0 = time.perf_counter()
        items, meta = [], []
        for i, (key, pre, core, dot, rest) in targets.items():
            lo, hi = max(0, i - WINDOW), min(len(words), i + WINDOW + 1)
            head = " ".join(words[lo:i]) + (" " if i > lo else "") + pre
            tail = rest + (" " if i + 1 < hi else "") + " ".join(words[i + 1: hi])
            for sense, spellings in families()[key].items():
                for sp in spellings:
                    w = _shape(sp, core)
                    items.append((head + w + tail, len(head), len(head) + len(w)))
                    meta.append((i, sense, w))
        scores = self.score(items)
        best: dict[int, dict[str, tuple[float, str]]] = {}
        for (i, sense, w), sc in zip(meta, scores):
            cur = best.setdefault(i, {}).get(sense)
            if cur is None or sc > cur[0]:
                best[i][sense] = (sc, w)
        out = {}
        for i, by in best.items():
            ranked = sorted(by.items(), key=lambda kv: -kv[1][0])
            margin = ranked[0][1][0] - ranked[1][1][0] if len(ranked) > 1 else float("inf")
            if margin >= self.tau:
                out[i] = {"word": written_as(words, i, targets[i], ranked[0][1][1]), "sense": ranked[0][0], "margin": round(margin, 2),
                          "written": words[i]}
        self.stats["left"] += len(targets)
        self.stats["picked"] += len(out)
        self.stats["ms"] += (time.perf_counter() - t0) * 1000
        return out

    def summary(self) -> dict:
        s = self.stats
        return {"system": "l2r", "forms": s["forms"], "left": s["left"], "picked": s["picked"],
                "ms_per_form": round(s["ms"] / s["left"], 1) if s["left"] else 0.0, "tau": self.tau}


def apply(words: list[str], labels: list[str], picks: dict[int, dict]) -> tuple[list[str], list[str]]:
    """the picked forms written as their word, labelled as a plain English word; a span the form began goes on as its own"""
    words, labels = list(words), list(labels)
    for i, p in picks.items():
        words[i], labels[i] = p["word"], "EN"
        if i + 1 < len(labels) and labels[i + 1].startswith("I-") and i + 1 not in picks:
            labels[i + 1] = "B-" + labels[i + 1][2:]
    return words, labels
