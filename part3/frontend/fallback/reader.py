"""The reader that ships: Gemma 4 E4B (prompted, no adapter) behind ``FastProposer``, as ``eval/experiments/fallback_speed``
measured it (65 ms a span on an A100).

    reader = build_reader()                  # model folder from $FB_LLM; warmed once
    reader = build_reader(fake=True)         # FakeProposer: no model, for CPU tests and the bench's FAKE=1

``SHIPPED`` is that setup: the ODD prompt with 26 example shots (``prompt.SHOTS_ODD``) in the system turn, 14 shots for the
ordinary prompt (used on a parse-failed span with Latin letters and no digit, where code offers no options and the model writes
freely), at most 64 new tokens, sdpa attention, every ``FastProposer`` part on (jump, tail, static cache, background grammar;
``torch.compile`` with CUDA). One greedy reading per span, no reranker.
"""
from __future__ import annotations

import os

from frontend.fallback.escalator import Escalator

SHIPPED = {"n_shots": 14, "odd_shots": 26, "odd_style": "system", "max_new": 64, "attn": "sdpa"}
ENV_DIR = "FB_LLM"


def build_reader(model_dir: str | None = None, *, fake: bool = False, device: str | None = None, warm: bool = True,
                 retrieval: str | bool | None = None, xlit_fallback: bool | None = None,
                 span_prefixes: bool = True) -> Escalator:
    """An ``Escalator`` over ``FastProposer`` (``model_dir``, default ``$FB_LLM``) or, with ``fake``, over ``FakeProposer``.
    ``retrieval`` (default ``RIME_FB_RETRIEVAL``, off): ``fuzzy`` / True loads ``FuzzyRetriever`` (no E5 model).
    ``xlit_fallback`` (default ``RIME_XLIT_FALLBACK``, off): warms the transliteration-word prefix on the same model.
    ``warm()`` runs once here (builds the prompt prefixes, captures CUDA graphs); its seconds are in ``summary()["warmup_s"]``."""
    if fake:
        from frontend.fallback.propose import FakeProposer
        return Escalator(FakeProposer(), kind="fake")
    model_dir = model_dir or os.environ.get(ENV_DIR, "")
    if not model_dir:
        raise ValueError(f"the fallback is on (RIME_FALLBACK=on, the default) but no Gemma 4 E4B folder is given: "
                         f"set {ENV_DIR}=<folder> or pass fallback_dir=; RIME_FALLBACK=off runs without it")
    from frontend import settings
    cfg = settings.current()
    ret_mode = cfg.fb_retrieval if retrieval is None else ("fuzzy" if retrieval is True else ("off" if retrieval is False else str(retrieval)))
    xlit_fb = cfg.xlit_fallback if xlit_fallback is None else bool(xlit_fallback)
    retriever = None
    ret_k = 6
    if ret_mode == "fuzzy":
        from frontend.fallback.retrieve import K as RET_K
        from frontend.fallback.retrieve import FuzzyRetriever
        retriever = FuzzyRetriever.from_env()
        ret_k = int(os.environ.get("FB_RET_K", str(RET_K)))
    from frontend.fallback.fast import FastProposer
    proposer = FastProposer(model_dir, device=device, retriever=retriever, ret_k=ret_k,
                            xlit_fallback=xlit_fb, ple_int8=cfg.e4b_ple_int8, engine=cfg.e4b_engine, **SHIPPED)
    parts = ["gemma-4-e4b"]
    if retriever is not None:
        parts.append("fuzzy")
    if xlit_fb:
        parts.append("xlit")
    reader = Escalator(proposer, kind="+".join(parts))
    if warm:
        reader.warm_s = proposer.warm(span_prefixes=span_prefixes)
    return reader
