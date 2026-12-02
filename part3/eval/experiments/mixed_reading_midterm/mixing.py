"""Language-switch features of a reply from per-word labels (gold or tagger): plain words only, facts and names skipped."""
from __future__ import annotations

import itertools


def runs(labels):
    """[(lang, length)] over the plain words (EN/HI/TA), skipping fact and name spans."""
    plain = [t.lower() for t in labels if t in ("EN", "HI", "TA")]
    return [(k, len(list(g))) for k, g in itertools.groupby(plain)]


def features(labels):
    r = runs(labels)
    en = [n for k, n in r if k == "en"]; nat = [n for k, n in r if k != "en"]
    big = [k == "en" for k, n in r if n >= 2]          # phrase-level runs only (2+ words)
    return {"en_words": sum(en), "max_en": max(en, default=0), "max_native": max(nat, default=0),
                "phrase_switches": sum(a != b for a, b in itertools.pairwise(big))}


def genuine(f, min_run=3, min_switches=2):
    """English phrase and native phrase of min_run+ words each, and min_switches changes between 2+-word runs."""
    return f["max_en"] >= min_run and f["max_native"] >= min_run and f["phrase_switches"] >= min_switches
