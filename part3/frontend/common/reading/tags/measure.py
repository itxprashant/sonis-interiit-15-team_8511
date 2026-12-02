"""MEASURE: a number with a unit, a quantity per unit, or a percentage.

Specs: ``{"type": "num", "n": 5, "unit": "kg"}`` (units.tsv), ``{"type": "num", "n": 1.5, "unit": "gb", "per": "day"}``
(number_per_units.tsv), ``{"type": "pct", "v": 7.25}`` plus optional ``per`` ("annum": 8% p.a.) and ``to`` (10-15%).
Reader kinds: ``NUM`` for units, ``PCT`` for percentages.

Written forms read: 5kg · 2 GB · 1.5 kg · 48 hrs · 20 mins · 20-25°C · 100 SMS/day · 1.5GB/day · 7.25% · 18 percent ·
10-15% · 3.5%-4% · 8% p.a. · 10 सालाना प्रतिशत.
"""
from __future__ import annotations

from frontend.common.reading import languages, tables
from frontend.common.reading.verbalisers import english as EN
from frontend.common.reading.verbalisers import hindi as HI
from frontend.common.reading.verbalisers import tamil as TA


def unit_regex() -> str:
    return "|".join(sorted(tables.units(), key=len, reverse=True))


def per_unit_regex() -> str:
    return "|".join(sorted(tables.number_per_units(), key=len, reverse=True))


def accepted_unit(f, core, accepted_of):
    hi_u, sg, pl, ta_u = tables.units()[f["unit"]]
    out = []
    for r in accepted_of(core)[:10]:
        out += [f"{r} {u}" for u in dict.fromkeys((hi_u, sg, pl, ta_u, " ".join(f["unit"].upper())))]
    return out


# ------------------------------------------------------------------------------------------------------------- percent
def accepted_pct_v1(f):
    out = []
    for q in HI.quantity(f["v"]) + EN.quantity(f["v"]):
        out += [f"{q} {w}" for w in ("प्रतिशत", "परसेंट", "percent", "per cent")]
    return out


def accepted_pct_ta(f):
    return [languages.get("ta").read.percent(f)] + [f"{q} சதவீதம்" for q in TA.quantity(f["v"])]


def accepted_pct_per_annum(core, accepted_v1_of):
    base = accepted_v1_of(core)
    return base + [f"{a} {w}" for a in base for w in ("per annum", "सालाना", "प्रति वर्ष", "a year")]
