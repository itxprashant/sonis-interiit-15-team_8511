"""Reading planner: meaning decisions before the span renderer (frontend/planner/README.md).

    render(raw, labels, pair, word_native=None, name_translit=None, trace=None, attr_p=None, v14=None)
        # same arguments as frontend.renderer.render.render (reader: the fallback)
"""
from __future__ import annotations

from .plan import Plan, plan


def render(raw, labels, pair, word_native=None, name_translit=None, trace=None, attr_p=None, v14=None, reader=None):
    """plan the reply's ambiguous spans (P1 rules), then read it with the span renderer. With no decision the renderer gets
    the reply unchanged; with one, per-word side data (transliteration, attribute probabilities) follows ``Plan.src``."""
    from frontend.renderer.engine import reading
    from frontend.renderer.render import render as span_render
    if v14 is None:
        v14 = any("ABBREVIATION" in l for l in labels)
    with reading(pair):                         # an unregistered language (bho-en) plans with its own book's cues
        p = plan(raw.split(), labels, pair)
    if not p.decisions:
        return span_render(raw, labels, pair, word_native, name_translit, trace=trace, attr_p=attr_p, v14=v14, reader=reader)
    follow = lambda side: [(side[s] if s is not None and s < len(side) else None) for s in p.src] if side else None
    if trace is not None: trace["plan"] = {"words": p.words, "labels": p.labels, "decisions": p.decisions, "src": p.src}
    return span_render(" ".join(p.words), p.labels, pair, follow(word_native), name_translit, trace=trace,
                       attr_p=follow(attr_p), v14=v14, reader=reader)


__all__ = ["Plan", "plan", "render"]
