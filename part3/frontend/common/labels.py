"""The tagger's joint labels: HI / EN / TA for plain words, B-TYPE.lang / I-TYPE.lang for spans."""
from __future__ import annotations

from collections.abc import Sequence


def runs(labels: Sequence[str]) -> list[tuple[int, int, str, str]]:
    """-> (start, end_exclusive, TYPE or PLAIN, lang). A span starts at B- or when its type or language changes."""
    out = []
    for i, l in enumerate(labels):
        if l in ("HI", "EN", "TA"):
            out.append((i, i + 1, "PLAIN", l.lower())); continue
        bio, rest = l.split("-", 1)
        typ, _, lang = rest.partition(".")
        if bio == "I" and out and out[-1][2] == typ and out[-1][3] == (lang or "en") and out[-1][1] == i:
            s, _, t, lg = out[-1]; out[-1] = (s, i + 1, t, lg)
        else:
            out.append((i, i + 1, typ, lang or "en"))
    return out


def span_runs(labels: Sequence[str]) -> list[tuple[int, int, str]]:
    """-> (start, end_exclusive, TYPE) for spans only; language changes inside a span do not split it"""
    out = []
    for i, l in enumerate(labels):
        if l in ("HI", "EN", "TA"): continue
        bio, rest = l.split("-", 1); typ = rest.split(".")[0]
        if bio == "I" and out and out[-1][2] == typ and out[-1][1] == i: out[-1] = (out[-1][0], i + 1, typ)
        else: out.append((i, i + 1, typ))
    return out
