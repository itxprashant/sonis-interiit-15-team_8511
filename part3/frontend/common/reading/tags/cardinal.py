"""CARDINAL: plain numbers. Reader kind ``NUM`` (also the carrier of ORDINAL, FRACTION, MEASURE and number RANGE specs).

Spec: ``{"type": "num", "n": 7}`` (``n`` may be a float: 2.5) plus optional ``to`` (a range 3-5), ``by`` (24x7, 140/90,
4.5/5), ``ord`` (see ``ordinal``), ``fr`` (see ``fraction``), ``unit`` / ``per`` (see ``measure``), ``scale_w`` (5 million
users), ``neg``, ``plus`` (65+).

Written forms read: 7 · 1,20,000 · 2.5 · -5 · 3-5 · 10k · 2 lakh (people) · 5M · 24x7 · 24/7 · 140/90 · 4.5/5 · 65+ · 101.5.
"""
from __future__ import annotations

from frontend.common.reading.verbalisers import english as EN
from frontend.common.reading.verbalisers import hindi as HI

SCALE_WORDS = {10 ** 6: "million", 10 ** 9: "billion"}     # scales kept as a word after a count (5 million users): scale_readings.tsv


# ---------------------------------------------------------------------------------------- readings (languages/*/read.py)
def accepted_v1(f):
    n = f["n"]
    if not float(n).is_integer():
        return HI.quantity(n) + EN.quantity(n)
    return [HI.cardinal(int(n)), EN.cardinal(int(n))]


def accepted_by(f):
    a, b = f["n"], f["by"]
    return [f"{EN.cardinal(a)} into {EN.cardinal(b)}", f"{EN.cardinal(a)} {EN.cardinal(b)}", f"{HI.cardinal(a)} गुणा {HI.cardinal(b)}",
            f"{HI.cardinal(a)} इनटू {HI.cardinal(b)}", f"{EN.cardinal(a)} cross {EN.cardinal(b)}"]


def accepted_negative(core, accepted_v1_of):
    out = []
    for a in accepted_v1_of(dict(core, n=-core["n"])):
        out += [f"minus {a}", f"माइनस {a}", f"ऋण {a}", f"மைனஸ் {a}"]
    return out


def accepted_range(core, f, key, accepted_v1_of):
    """a-b ranges for numbers, amounts and percentages: every pair of base readings with every separator."""
    out = []
    for a in accepted_v1_of(core)[:8]:
        for b in accepted_v1_of(dict(core, **{key: f["to"]}))[:8]:
            for sep in ("से", "to", "முதல்", "-"):
                out.append(f"{a} {sep} {b}")
    return out
