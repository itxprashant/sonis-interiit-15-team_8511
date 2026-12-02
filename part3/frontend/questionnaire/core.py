"""Families, fact fields, derived values, number atoms and the predicate library.

A *fact* is a small dict per family:
    time    h (hour as written, int), m (minutes, int), ap ("am" | "pm" | None)
    amount  v (Decimal as written), scale (None | thousand | lakh | crore | million | billion), cur (ISO-like code | None)

The number core (cardinals, idiomatic quantities, decimals, digits; Tamil attributive hour forms) is the one part that is
code: the existing ``frontend/common/reading/verbalisers``, declared as reused primitives. Every other word a reading uses
(बजे, मिनट, रुपये, लाख, a part-of-day word ...) comes from answers.
"""
from __future__ import annotations

import functools
import itertools
from decimal import Decimal, InvalidOperation

from frontend.common.reading.verbalisers import english as EN
from frontend.common.reading.verbalisers import hindi as HI
from frontend.common.reading.verbalisers import tamil as TA

FAMILIES = ("time", "amount")
FIELDS = {"time": ("h", "m", "ap"), "amount": ("v", "scale", "cur")}
SCALES = {None: 1, "thousand": 10 ** 3, "lakh": 10 ** 5, "crore": 10 ** 7, "million": 10 ** 6, "billion": 10 ** 9}
LANG_MODULE = {"hi": HI, "ta": TA, "en": EN}
MODULE_NAME = {"te": "telugu"}         # languages whose number core is a generated module (verbalisers/<name>.py)


def lang_module(lang):
    """The number core of a language: the rulebook's verbalisers, loaded on first use for languages added later."""
    if lang not in LANG_MODULE:
        import importlib
        LANG_MODULE[lang] = importlib.import_module("frontend.common.reading.verbalisers." + MODULE_NAME.get(lang, lang))
    return LANG_MODULE[lang]


def dec(x) -> Decimal | None:
    try:
        return Decimal(str(x).replace(",", ""))
    except (InvalidOperation, ValueError):
        return None


def canon(v: Decimal) -> Decimal:
    """One representation per value: integers without exponent (500, not 5E+2), decimals without trailing zeros."""
    return Decimal(int(v)) if v == v.to_integral() else v.normalize()


def normalise_fact(family: str, f: dict) -> dict | None:
    """Coerce an answerer's meaning into the family's fields, or None when it is malformed."""
    try:
        if family == "time":
            h, m = int(f.get("h", f.get("hour"))), int(f.get("m", f.get("minute")) or 0)
            ap = (f.get("ap", f.get("period")) or None)
            ap = str(ap).lower().replace(".", "").strip() if ap else None
            ap = ap if ap in ("am", "pm") else None
            if not (0 <= h <= 24 and 0 <= m < 60):
                return None
            return {"h": h, "m": m, "ap": ap}
        v = dec(f.get("v", f.get("value", f.get("amount"))))
        if v is None or v < 0:
            return None
        sc = f.get("scale")
        sc = str(sc).lower().strip() if sc else None
        sc = {"k": "thousand", "l": "lakh", "lac": "lakh", "lacs": "lakh", "lakhs": "lakh", "cr": "crore",
              "crores": "crore", "mn": "million", "m": "million", "bn": "billion", "b": "billion", "none": None,
              "null": None, "": None}.get(sc, sc)
        if sc not in SCALES:
            return None
        cur = f.get("cur", f.get("currency"))
        cur = str(cur).upper().strip() if cur else None
        cur = {"RS": "INR", "RUPEE": "INR", "RUPEES": "INR", "₹": "INR", "$": "USD", "DOLLAR": "USD", "DOLLARS": "USD",
               "£": "GBP", "€": "EUR", "NONE": None, "NULL": None}.get(cur, cur)
        return {"v": canon(v), "scale": sc, "cur": cur}
    except (TypeError, ValueError):
        return None


def derived(family: str, f: dict) -> dict:
    """Values a template or a condition may use, computed from the fact."""
    if family == "time":
        h, m, ap = f["h"], f["m"], f["ap"]
        h12 = h % 12 or 12
        h24 = h if (ap is None or h > 12) else (h % 12 + (12 if ap == "pm" else 0))
        nh = h12 % 12 + 1
        hm = Decimal(h12) + Decimal(m) / Decimal(60) if m in (0, 15, 30, 45) else None
        h24p = h24 if (ap or h > 12) else None          # the 24-hour hour only when the part of the day is known
        return {"h": h, "m": m, "ap": ap, "h12": h12, "h24": h24, "nh": nh, "hm": hm, "h24p": h24p}
    v, sc = f["v"], f["scale"]
    full = v * SCALES[sc]
    return {"v": v, "scale": sc, "cur": f["cur"], "full": full, "vint": int(v) if v == v.to_integral() else None,
            "fullint": int(full) if full == full.to_integral() else None}


# ------------------------------------------------------------------------------------------------------------- atoms
def _card(lang, x):
    if x is None or isinstance(x, str):
        return None
    x = Decimal(x)
    if x != x.to_integral() or x < 0 or x >= 10 ** 13:
        return None
    return lang_module(lang).cardinal(int(x))


def _qty(lang, x):
    """Idiomatic quantity (साढ़े चार, डेढ़, ஐந்தரை, two and a half); for integers the cardinal."""
    if x is None or isinstance(x, str):
        return None
    x = Decimal(x)
    if x == x.to_integral():
        return _card(lang, x)
    q = lang_module(lang).quantity(x)
    first = q[0]
    if lang == "en":            # english.quantity puts "two point five" first; the idiomatic form is the other one
        first = next((r for r in q if "point" not in r), None)
    return first if first and first != _dec(lang, x) else None


def _dec(lang, x):
    """Decimal reading (चार दशमलव पाँच, four point five)."""
    if x is None or isinstance(x, str):
        return None
    x = Decimal(x)
    if x == x.to_integral():
        return None
    q = lang_module(lang).quantity(x)
    for r in q:
        if any(w in r for w in ("दशमलव", "point", "புள்ளி")):
            return r
    return None


def _hourw(lang, x):
    """Tamil attributive hour forms (ஒரு மணி); other languages: none."""
    if lang != "ta" or not isinstance(x, int) or not 1 <= x <= 12:
        return None
    return TA.HOUR[x]


def _halfw(lang, x):
    if lang != "ta" or not isinstance(x, int) or not 1 <= x <= 12:
        return None
    return TA.HALF_HOUR[x]


def _dp(lang, x):
    """Part of the day for a 24-hour hour (a LEXICAL table: the decision sheet's N11, answered once per language; here
    the rulebook's own table stands in for that answer). Only with ``lexical("daypart")``."""
    if "daypart" not in LEXICAL or x is None or isinstance(x, str):
        return None
    x = int(x)
    if lang == "hi":
        return HI.daypart(x % 12 or 12, "am" if x < 12 else "pm")
    if lang == "ta":
        return TA.daypart(x).strip()
    return None


LEXICAL: set = set()                    # lexical tables the atoms may use (off by default)


class lexical:
    """``with lexical("daypart"): Pack.build(...)``: let the atoms use the named lexical tables."""
    def __init__(self, *names):
        self.names = set(names)

    def __enter__(self):
        self.prev = set(LEXICAL)
        LEXICAL.update(self.names)

    def __exit__(self, *exc):
        LEXICAL.clear()
        LEXICAL.update(self.prev)


ATOMS = {"card": _card, "qty": _qty, "dec": _dec, "hourw": _hourw, "halfw": _halfw, "dp": _dp}
# which derived values each family offers to atoms
ATOM_ARGS = {"time": ("h", "m", "h12", "h24", "nh", "hm", "h24p"), "amount": ("v", "full")}


@functools.cache
def number_words(lang: str) -> frozenset:
    """Every word the number core can say in a language (to spot unexplained number words in a reading)."""
    words = set()
    for n in itertools.chain(range(101), (1000, 100000, 10 ** 7)):
        words.update(_card(lang, n).split())
    for x in ("1.5", "2.5", "4.25", "4.75", "3.5"):
        for fn in (_qty, _dec):
            r = fn(lang, Decimal(x))
            if r:
                words.update(r.split())
    if lang == "ta":
        for h in range(1, 13):
            words.update(TA.HOUR[h].split())
            words.update(TA.HALF_HOUR[h].split())
    return frozenset(words)


def atom_outputs(family: str, lang: str, d: dict):
    """All (atom, arg) -> spoken words for a fact's derived values."""
    out = {}
    for a, fn in ATOMS.items():
        for arg in ATOM_ARGS[family]:
            r = fn(lang, d.get(arg))
            if r:
                out[(a, arg)] = r
    return out


# --------------------------------------------------------------------------------------------------------- predicates
def _time_predicates():
    P = {"true": lambda d: True}
    for mm in (0, 15, 30, 45):
        P[f"m=={mm}"] = (lambda mm: lambda d: d["m"] == mm)(mm)  # noqa: B023, PLC3002 - the outer lambda binds the loop variable
    P["m in q"] = lambda d: d["m"] in (15, 30, 45)
    P["m not in q0"] = lambda d: d["m"] not in (0, 15, 30, 45)
    for hh in (1, 2, 12):
        P[f"h12=={hh}"] = (lambda hh: lambda d: d["h12"] == hh)(hh)  # noqa: B023, PLC3002 - the outer lambda binds the loop variable
    P["h12 in 1,2"] = lambda d: d["h12"] in (1, 2)
    P["ap==am"] = lambda d: d["ap"] == "am"
    P["ap==pm"] = lambda d: d["ap"] == "pm"
    P["ap none"] = lambda d: d["ap"] is None
    P["ap set"] = lambda d: d["ap"] is not None
    P["nw==0"] = lambda d: d.get("nw", 0) == 0          # written words present (a cue or case ending to copy)
    P["nw>=1"] = lambda d: d.get("nw", 0) >= 1
    P["h>12"] = lambda d: d["h"] > 12
    P["h<=12"] = lambda d: d["h"] <= 12
    for lo in range(24):
        for hi in range(lo, 24):
            if hi - lo <= 7:
                P[f"h24 {lo}-{hi}"] = (lambda lo, hi: lambda d: lo <= d["h24"] <= hi)(lo, hi)  # noqa: B023, PLC3002 - the outer lambda binds the loop variable
    return P


def _amount_predicates():
    P = {"true": lambda d: True}
    for sc in SCALES:
        P[f"scale=={sc}"] = (lambda sc: lambda d: d["scale"] == sc)(sc)  # noqa: B023, PLC3002 - the outer lambda binds the loop variable
    for c in ("INR", "USD", "GBP", "EUR", None):
        P[f"cur=={c}"] = (lambda c: lambda d: d["cur"] == c)(c)  # noqa: B023, PLC3002 - the outer lambda binds the loop variable
    P["cur foreign"] = lambda d: d["cur"] not in ("INR", None)
    P["v int"] = lambda d: d["vint"] is not None
    P["v frac"] = lambda d: d["vint"] is None
    P["v half"] = lambda d: d["v"] % 1 == Decimal("0.5")
    P["v quarter"] = lambda d: d["v"] % 1 in (Decimal("0.25"), Decimal("0.75"))
    P["v 1dp"] = lambda d: d["vint"] is None and len(str(d["v"]).split(".")[1]) == 1
    P["v 2dp"] = lambda d: d["vint"] is None and len(str(d["v"]).split(".")[1]) == 2
    P["full int"] = lambda d: d["fullint"] is not None
    P["nw==0"] = lambda d: d.get("nw", 0) == 0
    P["nw>=1"] = lambda d: d.get("nw", 0) >= 1
    return P


PREDICATES = {"time": _time_predicates(), "amount": _amount_predicates()}


def conjunctions(family: str, base=("true",)):
    """Atomic predicates and pairwise conjunctions of the non-range ones (names joined by ' & ')."""
    P = PREDICATES[family]
    atomic = [k for k in P if k != "true"]
    simple = [k for k in atomic if not k.startswith("h24 ")]
    out = {"true": P["true"]}
    out.update({k: P[k] for k in atomic})
    for a, b in itertools.combinations(simple, 2):
        out[f"{a} & {b}"] = (lambda a, b: lambda d: P[a](d) and P[b](d))(a, b)  # noqa: B023, PLC3002 - the outer lambda binds the loop variable
    return out


def complexity(name: str) -> int:
    if name == "true":
        return 0
    return 1 + name.count("&") + (1 if name.startswith("h24") else 0)


# ---------------------------------------------------------------------------------------------------------- envelopes
def category(family: str, d: dict) -> tuple:
    """The categorical part of a fact. A case only applies to facts whose categories its supporting answers covered:
    cases generalise over numbers, never over an unseen category (minutes present, a different scale or currency)."""
    if family == "time":
        m = d["m"]
        return (("ap", d["ap"]), ("mclass", "0" if m == 0 else ("q" if m in (15, 30, 45) else "other")),
                ("clock", "24" if d["h"] > 12 else "12"))
    d["v"]
    return (("scale", d["scale"]), ("cur", d["cur"]), ("vclass", "int" if d["vint"] is not None else "frac"))


def within(envelope: dict | None, family: str, d: dict) -> bool:
    if envelope is None:
        return True
    return all(v in envelope.get(k, ()) for k, v in category(family, d))


def predicate(name: str, family: str):
    """A condition by name: atomic predicates joined by ' & ', optionally ending in ' @h12 in a,b,c' (rule questions
    answered per group of hours)."""
    base, _, hours = name.partition(" @h12 in ")
    P = PREDICATES[family]
    fns = [P[x] for x in base.split(" & ")]
    hs = {int(h) for h in hours.split(",")} if hours else None
    return lambda d: all(f(d) for f in fns) and (hs is None or d["h12"] in hs)
