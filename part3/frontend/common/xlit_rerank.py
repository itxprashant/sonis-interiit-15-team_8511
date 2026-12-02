"""Transliteration for the frontend: romanised Hindi / Tamil word -> native script, in context.

    tl = Transliterator(xlit_dir, mlm="google/muril-base-cased")
    natives = tl.reply(words, need)       # need[i] = "hi" / "ta" for words to convert, None otherwise
    tl.name("Senthil Vel", "ta")          # names: IndicXlit top-1 per part

Per word: (1) a short look-up table of unambiguous chat function words (IndicXlit reads `ji`, `ke`, `pe` as letters:
जेआई, केई, पीई); (2) else IndicXlit top-8 (``frontend/common/indicxlit.py``) reranked by MuRIL masked-LM in the reply:
score(c) = xlit_score(c) + LAM * PLL(c), PLL = sum over c's subwords of log p(subword | reply with it masked), the
other converted words taken as their IndicXlit top-1. LAM = 0.2 / sum, picked on Dakshina (research/xlit_eval/
muril_rerank: hi 63.9 -> 77.4, ta 68.2 -> 80.5 word exact). Words with digits or non-Latin letters are left alone.
"""
from __future__ import annotations

import os
import re
import unicodedata
from functools import lru_cache

import torch

from frontend.common import scripts
from frontend.common.indicxlit import load as load_xlit
from frontend.common.mlm_scorer import MaskedLMScorer
from shared.paths import FRONTEND_DATA

LAM, K = 0.2, 8
# unambiguous romanised function words -> native (chat spellings): frontend/data/function_words.tsv; ambiguous ones
# (main, me, the) go to the reranker
@lru_cache(maxsize=1)
def function_words() -> dict[str, dict[str, str]]:
    """lang -> {roman: native} from the table."""
    out: dict[str, dict[str, str]] = {code: {} for code in scripts.translit_langs()}
    for line in (FRONTEND_DATA / "function_words.tsv").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith(("#", "roman\t")):
            continue
        roman, lang, native, *_ = line.split("\t")
        out.setdefault(lang, {})[roman.lower()] = nfc(native)
    return out
_LATIN_WORD = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]+)?$")
_PUNCT = re.compile(r"^([\"'(\[{“‘«]*)(.*?)([" + scripts.mark_class(",!?;:") + r"\"')\]}”’»…]*)$", re.DOTALL)
nfc = lambda s: unicodedata.normalize("NFC", s)


class Transliterator:
    head = None                                                  # RIME_XLIT=head|freq: SpellHead or FreqSpellHead ranks instead
    xlit_fallback = None                                         # RIME_XLIT_FALLBACK=on: (words, i, typed, lang, draft) -> native | ""

    def __init__(self, xlit_dir: str, mlm: str | None = "google/muril-base-cased", device: str | None = None,
                 k: int = K, lam: float = LAM, use_lut: bool = True, *, tamil_spelling_punctuation: bool = False):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.xl = load_xlit(str(xlit_dir), self.device)
        self.k, self.lam, self.use_lut = k, lam, use_lut
        self.tamil_spelling_punctuation = tamil_spelling_punctuation
        self._cands: dict[tuple[str, str], list[tuple[str, float]]] = {}
        self.scorer = MaskedLMScorer.load(mlm, self.device) if mlm else None     # MuRIL PLL (frontend/common/mlm_scorer.py)
        self.freq_stats = {"ranked": 0, "fallback_flagged": 0, "fallback_called": 0, "fallback_changed": 0}

    @property
    def tok(self):
        return self.scorer.tok if self.scorer is not None else None

    @property
    def mlm(self):
        return self.scorer.model if self.scorer is not None else None

    # ------------------------------------------------------------------ candidates
    def candidates(self, words: list[str], lang: str) -> None:
        """Fill the n-best cache for these (lowercased) words in one batched IndicXlit call."""
        if len(self._cands) > 50_000:
            self._cands.clear()
        todo = sorted({w.lower() for w in words if (w.lower(), lang) not in self._cands})
        if todo:
            for w, c in zip(todo, self.xl.nbest(todo, lang, self.k)):
                self._cands[(w, lang)] = [(nfc(x), s) for x, s in c]

    def nbest(self, word: str, lang: str) -> list[str]:
        """IndicXlit's spellings of one Latin word, best first (the name reader's letter guard, ``name_reader.read_piece``)"""
        self.candidates([word], lang)
        return [c for c, _ in self._cands.get((word.lower(), lang), [])]

    def _lut(self, w, lang):
        return function_words().get(lang, {}).get(w.lower()) if self.use_lut else None

    # ------------------------------------------------------------------ MuRIL pseudo-log-likelihood
    def _pll(self, ctx: list[str], jobs: list[tuple[int, str]], budget: int = 24000, *,
             boundary_pieces: dict[int, tuple[list[int], list[int]]] | None = None) -> list[float]:
        """PLL of each (position, candidate) placed into ctx (the other words as given), only the candidate's subwords masked."""
        pieces = self.scorer.pieces
        items = []
        for j, cand in jobs:
            left = [x for w in ctx[:j] for x in pieces(w)]
            right = [x for w in ctx[j + 1:] for x in pieces(w)]
            if boundary_pieces and j in boundary_pieces:
                before, after = boundary_pieces[j]
                left.extend(before)
                right = after + right
            items.append((left, pieces(cand), right))
        return self.scorer.score_pieces(items, mode="bidirectional", max_len=256, budget=budget)

    # ------------------------------------------------------------------ public
    def reply(self, words: list[str], need: list[str | None]) -> list[str | None]:
        """Native form for every word with need[i] in ('hi', 'ta'); None where nothing is converted."""
        assert len(words) == len(need)
        cores, out = [], [None] * len(words)
        boundaries = {}
        for i, (w, lang) in enumerate(zip(words, need)):
            match = _PUNCT.match(w) if lang else None
            core = match.group(2) if match else ""
            if self.tamil_spelling_punctuation and lang == "ta" and (match.group(1) or match.group(3)):
                boundaries[i] = match.group(1), match.group(3)
            cores.append(core if lang and _LATIN_WORD.match(core or "") else None)
        for lang in scripts.translit_langs():
            self.candidates([c for c, l in zip(cores, need) if c and l == lang and not self._lut(c, lang)], lang)
        ctx, todo, single_unknown = list(words), [], []
        is_freq = self.head is not None and hasattr(self.head, "rank")
        for i, (c, lang) in enumerate(zip(cores, need)):
            if not c:
                continue
            fixed = self._lut(c, lang)
            if fixed:
                out[i] = ctx[i] = fixed
                continue
            cl = self._cands.get((c.lower(), lang)) or [(c, 0.0)]
            out[i] = ctx[i] = cl[0][0]
            if len(cl) > 1 and (self.scorer is not None or self.head is not None):
                todo.append((i, cl))
            elif is_freq and self.xlit_fallback is not None and self.head.count(lang, cl[0][0]) == 0:
                single_unknown.append((i, lang, cl[0][0]))
        if is_freq:                                              # RIME_XLIT=freq: shared MuRIL-large LoRA + freq MLP (+ optional E4B fallback)
            fb_jobs: list[tuple[tuple[int, float], int, str, str]] = []
            if todo:
                by_lang: dict[str, list[tuple[int, list[tuple[str, float]]]]] = {}
                for i, cl in todo:
                    by_lang.setdefault(need[i], []).append((i, cl))
                for lang, lang_todo in by_lang.items():
                    ranked = self.head.rank(lang, ctx, [(i, cores[i], cl) for i, cl in lang_todo])
                    for (i, _cl), r in zip(lang_todo, ranked):
                        pick = r["pick"]
                        out[i] = pick
                        self.freq_stats["ranked"] += 1
                        if r["fallback"]:
                            self.freq_stats["fallback_flagged"] += 1
                            if self.xlit_fallback is not None:
                                prio = (1 if r.get("count", 0) > 0 else 0, float(r.get("prob", 1.0)))
                                fb_jobs.append((prio, i, lang, pick))
            for i, lang, pick in single_unknown:
                self.freq_stats["fallback_flagged"] += 1
                fb_jobs.append(((0, 0.0), i, lang, pick))
            if fb_jobs and self.xlit_fallback is not None:
                fb_max = max(0, int(os.environ.get("RIME_XLIT_FALLBACK_MAX", "12")))
                if len(fb_jobs) > fb_max:
                    fb_jobs = sorted(fb_jobs, key=lambda x: (x[0], x[1]))[:fb_max]
                for _prio, i, lang, pick in fb_jobs:
                    self.freq_stats["fallback_called"] += 1
                    try:
                        fb = self.xlit_fallback(words, i, cores[i], lang, pick)
                    except Exception:
                        fb = ""
                    if fb:
                        fb = nfc(fb)
                        if fb != pick:
                            self.freq_stats["fallback_changed"] += 1
                        out[i] = fb
            return out
        if todo and self.head is not None:                       # the spelling adapter (spell_head.py) over the top-1 context
            picks = self.head.pick(ctx, [(i, cores[i], cl) for i, cl in todo])
            for (i, cl), k in zip(todo, picks):
                out[i] = cl[k][0]
            return out
        if todo:
            jobs = [(i, cand) for i, cl in todo for cand, _ in cl]
            # The candidate replaces the focal word, not its original question mark or brackets.
            # Only mask/score candidate subwords. Other words keep the usual top-one context.
            if boundaries:
                boundary_pieces = {i: (self.scorer.pieces(a) if a else [], self.scorer.pieces(b) if b else [])
                                   for i, (a, b) in boundaries.items()}
                pll = iter(self._pll(ctx, jobs, boundary_pieces=boundary_pieces))
            else:
                pll = iter(self._pll(ctx, jobs))
            for i, cl in todo:
                scored = [(s + self.lam * next(pll), cand) for cand, s in cl]
                out[i] = max(scored, key=lambda x: x[0])[1]
        return out

    def name(self, text: str, lang: str) -> str:
        """A name in Latin letters -> native script of `lang` (IndicXlit top-1 per part); native names unchanged."""
        parts = text.split()
        latin = [p for p in parts if _LATIN_WORD.match(p.strip(".,"))]
        self.candidates([p.strip(".,") for p in latin], lang)
        out = []
        for p in parts:
            core = p.strip(".,")
            if _LATIN_WORD.match(core):
                cl = self._cands.get((core.lower(), lang))
                out.append(cl[0][0] if cl else p)
            else:
                out.append(p)
        return " ".join(out)
