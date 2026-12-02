"""The renderer the Telugu study scores: since 29 Nov the span renderer (``frontend/renderer``, the final system), which
reads the Telugu rules ``telugu_spans.py`` writes. Until then the study scored the regex renderer (removed on
tagger-interim).

``render(text, labels, pair, trace)`` takes the study's whole-span 14-class labels (``B-MONEY.te``, ``I-MONEY.te``, ``TE``)
like the old ``render``, and returns the reading without the language tags. In ``trace["rendered"]`` every span record's
``rules`` lists the reader cases that fired (``te.amount#3``, ``en.time#1`` for an English hand-off), which the study's
checks read.
"""
from __future__ import annotations


def render(text, labels, pair="te-en", trace=None):
    from frontend.renderer.render import detag
    from frontend.renderer.render import render as _render
    t = {} if trace is None else trace
    out = detag(_render(text, labels, pair, trace=t, v14=True))
    for rec in t.get("rendered", []):
        rec["grammar_rules"] = rec.get("rules")
        rec["rules"] = list(rec.get("cases") or [])
    return out
