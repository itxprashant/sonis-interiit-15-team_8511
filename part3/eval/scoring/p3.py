"""The value scorer (``p3_score.py``: fact_said, name_said, reply_score, cer, ...) is a plain module that imports what it needs
from the reading library; import it directly:

    from eval.scoring.p3_score import fact_said, name_said, reply_score, cer

This file keeps the older dict view for scripts that take the library and the scorer as ONE namespace: ``load_into(globals())`` or
``namespace()`` (a cached dict of the reading library's names plus the scorer's)."""
from __future__ import annotations

from eval.scoring import p3_score
from frontend.common.reading import namespace as _library

_cache: dict = {}


def load_into(ns: dict) -> dict:
    ns.update(_library())
    ns.update({k: v for k, v in vars(p3_score).items() if not k.startswith("__")})
    return ns


def namespace() -> dict:
    if not _cache: load_into(_cache)
    return _cache
