"""The shipped fallback reader plus retrieved bank rows: ``FastProposer`` with a few checked readings in the query turn.

    reader = build_reader()       # as frontend.fallback.reader.build_reader (SHIPPED settings, $FB_LLM), + retrieval

Everything the shipped reader does stays: same model, same prompts and example shots (ODD: 26, ordinary: 14), same parts and
number lock (the grammar is built from the request, not the prompt), same fast engine. Only the last user turn changes: the
retrieved rows go first, then the shipped query. The shared prefix (rules + shots) is unchanged, so the engine's prefix cache
and tail rendering still apply. Rows come from the span's pair and reading language (``en`` rows exist only in our golden
bank, so a span read in English gets rows for hi / ta replies only). No rows for a LETTERS span (code spells it) or an
English word with no digit (``hours``, ``Dolo``: said as written; the English word rows are unrelated number words).
``shown`` keeps what each span was shown, for the side-by-side report (``dump``).
"""
from __future__ import annotations

import json
import re

from fallback_retrieval.retrieve import K_WORDS, K, Retriever, block, from_env
from frontend.fallback.fast import FastProposer


class RetrievalFastProposer(FastProposer):
    def __init__(self, model_dir: str, *, retriever: Retriever, ret_k: int = K, **kw):
        self.retriever, self.ret_k, self.shown = retriever, ret_k, {}
        super().__init__(model_dir, **kw)

    def rows_for(self, req) -> list:
        if req["pair"] not in self.retriever.by_pair:
            return []
        lang = req.get("lang") or req.get("lang_hint")
        tag = req.get("tag") or req.get("hint")
        span = " ".join(req["words"][req["start"]:req["end"]])
        if tag == "LETTERS" or (lang == "en" and not re.search(r"\d", span)):   # letters: code spells them; an English word is said as written
            return []
        key = (req["pair"], span, tag, lang)
        if key not in self.shown:
            k = self.ret_k if re.search(r"\d", span) else min(self.ret_k, K_WORDS)
            self.shown[key] = self.retriever.top(span, req["pair"], tag, k, lang=lang)
        return self.shown[key]

    def _msgs(self, req):
        msgs = super()._msgs(req)
        rows = self.rows_for(req)
        if not rows:
            return msgs
        last = dict(msgs[-1], content=block(rows, parts=self._odd(req)) + "\n\n" + msgs[-1]["content"])
        return msgs[:-1] + [last]

    def dump(self, path) -> int:
        with open(path, "w", encoding="utf-8") as fh:
            for (pair, span, tag, lang), rows in sorted(self.shown.items(), key=lambda x: tuple(map(str, x[0]))):
                shown = [{"written": r["written"], "reading": r["reading"], "id": r["id"], "source": r.get("source"), "score": s} for r, s in rows]
                fh.write(json.dumps({"pair": pair, "span": span, "tag": tag, "lang": lang, "shown": shown}, ensure_ascii=False, sort_keys=True) + "\n")
        return len(self.shown)


def build_reader(model_dir: str | None = None, *, fake: bool = False, device: str | None = None, warm: bool = True):
    """``frontend.fallback.reader.build_reader`` with ``RetrievalFastProposer``; ``fake`` stays the shipped FakeProposer."""
    import os

    from frontend.fallback.escalator import Escalator
    from frontend.fallback.reader import ENV_DIR, SHIPPED
    if fake:
        from frontend.fallback.propose import FakeProposer
        return Escalator(FakeProposer(), kind="fake")
    model_dir = model_dir or os.environ.get(ENV_DIR, "")
    if not model_dir:
        raise ValueError(f"set {ENV_DIR}=<Gemma 4 E4B folder>")
    retriever = from_env(device)
    proposer = RetrievalFastProposer(model_dir, device=device, retriever=retriever, ret_k=int(os.environ.get("FB_RET_K", K)), **SHIPPED)
    reader = Escalator(proposer, kind="gemma-4-e4b+retrieval" + ("" if retriever.semantic else " (fuzzy only)"))
    print(f"retrieval reader: bank rows {retriever.sizes()}, semantic {retriever.semantic}, "
          f"k {proposer.ret_k}, fast E4B engine {getattr(proposer, '_fast_mode', None)}", flush=True)
    if warm:
        reader.warm_s = proposer.warm()
    return reader
