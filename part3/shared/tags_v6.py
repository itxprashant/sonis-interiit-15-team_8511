"""Schema v6 (tagger v6, goal 2, 2026-11-19; docs/components/tags_v6.md): level 1 = parent classes, level 2 = leaf.context subclasses.

Stdlib only (loaded by the Gemma labelling client on the cluster). The v16 leaves are prompt v5a's classes
(dataset_generation/data/tagging_v5/prompt.py); leaf labels are unchanged in v6. Level 2 adds a context value per span:
`ORDINAL.fem`. `leaf.default` = "read as today" (the renderer's rule). A span whose leaf is known but whose context is not
carries the partial label `leaf.*`.

ASK[leaf] = {value: definition}: the values Gemma chooses from (attribute pass, `tagging_v6/attr.py`). Leaves not in ASK have
only `leaf.default`. The definitions are pasted into the attribute prompt verbatim.
"""
from __future__ import annotations

import re

PARENTS = ["NUM", "CODE", "ABBR", "NAME"]                         # + PLAIN (= O)
LEAVES = ["NAME", "TITLE", "SHORT", "LETTERS", "MONEY", "MEASURE", "DATETIME", "RANGE", "SCORE", "CARDINAL", "ORDINAL", "FRACTION",
          "PHONE", "EMAIL", "ID"]
PARENT = {**{c: "NUM" for c in ("MONEY", "MEASURE", "DATETIME", "RANGE", "SCORE", "CARDINAL", "ORDINAL", "FRACTION")},
          **{c: "CODE" for c in ("PHONE", "EMAIL", "ID", "LETTERS")}, "TITLE": "ABBR", "SHORT": "ABBR", "NAME": "NAME"}

# Frozen 2026-11-19 11:00 after F1: only context-decided values that the renderer gets wrong today and has a consumer for.
ASK: dict[str, dict[str, str]] = {
    "ORDINAL": {"fem": "an ordinal read in Hindi whose noun is FEMININE: the sentence agrees with it (aapki, hamari, thi, gayi, hogi) "
                       "or the noun is feminine (kisht, kist, baar, tareekh, class, manzil, EMI, rank, service, kaksha). "
                       "Yes: 'aapki 4th kist', '2nd baar', '5th class mein'. No (default): '10th floor se', '3rd number', '1st din', "
                       "Tamil or English ordinals."},
    "ID": {"as_number": "a code whose digits are said as ONE number (not digit by digit), usually a short label number with its head word "
                        "or letter: a seat, token, section, coach, gate, flat, model or bus number. Yes: 'Section 498A', 'coach B2', "
                        "'seat 23A', 'model X200'. No (default): OTP, PIN, PNR, account, phone-like, coupon FIRST150, Aadhaar, any long code."},
    "SCORE": {"by": "a/b that is two readings said 'X by Y' (or 'X over Y'), NOT a result: blood pressure (BP 130/85, 120/80), "
                    "a size or a format written with a slash. No (default): a match score or runs for wickets (245/3), marks or a "
                    "rating out of a maximum (56/100, 4.5/5), 1-0-1, 16:9, 24x7."},
}
# Surface-decided kinds (DATETIME date/time/year, RANGE kind, SCORE dose/ratio) stay with the renderer's code: no consumer needs
# them from the tagger, so they are not level-2 targets (decision 2026-11-19 11:30, sprint_state.md).


def subclasses(leaf):
    """every level-2 subclass of a leaf, `leaf.default` first"""
    return [f"{leaf}.default"] + [f"{leaf}.{v}" for v in ASK.get(leaf, {})]


def all_subclasses():
    return [s for leaf in LEAVES for s in subclasses(leaf)]


def parent_subclasses(parent):
    return [s for s in all_subclasses() if PARENT[leaf_of(s)] == parent]


def leaf_of(sub):
    return sub.split(".", 1)[0]


def attr_of(sub):
    """`ORDINAL.fem` -> 'fem'; `ORDINAL.default` / `ORDINAL.*` / None -> None"""
    if not sub or "." not in sub: return None
    v = sub.split(".", 1)[1]
    return None if v in ("default", "*") else v


def as_number_ok(words):
    """the surface shape `ID.as_number` may apply to (renderer consumer and training targets alike; 12:40 decision): a Latin letter in
    the span, a 1-3 digit run (S2022PB is digit by digit), no hyphen inside a word, no 2+ capitals right before the digits (flight / fleet codes SG-990, MH370,
    XXXX4521 are read digit by digit), no digit-separator-digit (versions 12.0.3). Yes: Section 498A, coach B2, X200, S24PLUS."""
    text = " ".join(words)
    if not re.search(r"[A-Za-z]", text) or not re.search(r"(?<!\d)[1-9]\d{0,2}(?!\d)", text): return False
    for w in words:
        w = w.strip(".,;:!?()'\"")
        if re.search(r"\d{4}", w) or re.search(r"[A-Za-z0-9]-[A-Za-z0-9]", w) or re.search(r"[A-Z]{2,}\d", w) or re.search(r"\d[./:,]\d", w): return False
    return True


def fem_ok(words):
    """`ORDINAL.fem` applies unless the writer wrote a masculine Devanagari ordinal (5वां): that form stands (12:45 decision)."""
    return not re.search(r"\d\s*-?\s*(वां|वाँ|वा)\b", " ".join(words)) and not any(w.rstrip(".,;:!?").endswith(("वां", "वाँ")) for w in words)


def attr_ok(sub, words):
    """True if the subclass `sub` (e.g. ID.as_number) may apply to this surface; training targets that fail go to leaf.default."""
    return {"ID.as_number": as_number_ok, "ORDINAL.fem": fem_ok}.get(sub, lambda w: True)(words)
