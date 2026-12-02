"""Value builders the grammar's ``value=`` expressions call: how the parts of a written form combine into one value.

A value is a small dict with a ``kind`` (number, amount, measure, rate, range, time, date, year, month_year, weekday,
ordinal, fraction, score, code, handle, url, title, seq) and the fields its readers use. Values carry no language: one
value is read by every language's reader of its kind. These functions are generic: none knows a word of any language.
"""
from __future__ import annotations

import itertools
import re

from frontend.renderer.lexicons import currency_decimals

SCALE = {"thousand": 10 ** 3, "lakh": 10 ** 5, "million": 10 ** 6, "crore": 10 ** 7, "billion": 10 ** 9, "lakh crore": 10 ** 12}


def num(n, **extra):
    return {"kind": "number", "n": n, **{k: v for k, v in extra.items() if v is not None}}


def _clean(n):
    if isinstance(n, float) and n.is_integer():
        return int(n)
    return round(n, 9) if isinstance(n, float) else n


def scaled(q, s):
    """A number with a scale word: {n: 2.5, scale: "lakh"}; a scale of a scaled number multiplies (77 hazaar crore)."""
    w = {"scale_as": s["written"], "scale_stem": s["stem"]} if s.get("stem") else {}   # கோடியும்: the ending stays
    if q.get("scale"):
        return dict(q, n=_clean(q["n"] * SCALE[q["scale"]] / SCALE[s["scale"]]), scale=s["scale"], **w)
    return dict(q, scale=s["scale"], **w)


def scale_of_scale(q, a, s):
    """77 hazaar crore: 77,000 crore; 28 लाख करोड़: 28 'lakh crore' (said with both words)."""
    w = {"scale_as": s["written"], "scale_stem": s["stem"]} if s.get("stem") else {}
    if a["scale"] == "lakh":
        return dict(q, scale="lakh crore", **w)
    return dict(q, n=_clean(q["n"] * SCALE[a["scale"]]), scale=s["scale"], **w)


def compound(parts):
    """'4 lakh 50 thousand', '2 லட்சம் 35 ஆயிரம்': scaled parts in descending order -> one number (None if not descending)."""
    mults = [SCALE[p["scale"]] if p.get("scale") else 1 for p in parts]
    if any(b >= a for a, b in itertools.pairwise(mults)):
        return None
    return num(_clean(sum(p["n"] * m for p, m in zip(parts, mults))))


def amount(q, cur=None, **extra):
    """An amount from a quantity and the currency written with it (None: rupees by default, ``bare`` = no currency
    written at all, so the reading adds none when the scale word stands alone: 5 lakh)."""
    out = dict(q, kind="amount")
    out["cur"] = (cur or {}).get("cur") or "INR"
    if cur is None:
        out["bare"] = True
    elif cur.get("written"):
        out["cur_written"] = cur["written"]
    return dict(out, **{k: v for k, v in extra.items() if v is not None})


def thousands_dot(n_text: str, cur) -> bool:
    """'6.800 TL', '780.000.000 TL': a dot before three digits is a thousands mark when the currency has no 3-decimal minor
    unit."""
    return currency_decimals((cur or {}).get("cur") or "INR") != 3


def measure(q, unit, **extra):
    u = unit.get("unit") if isinstance(unit, dict) else unit
    return dict(q, kind="measure", unit=u, unit_written=unit.get("written") if isinstance(unit, dict) else None,
                **{k: v for k, v in extra.items() if v is not None})


def rate(of, per):
    """A value per unit: ₹500/kg, 1.5GB/day, 8% p.a."""
    u = per.get("unit") if isinstance(per, dict) else per
    return {"kind": "rate", "of": of, "per": u, "per_written": per.get("written") if isinstance(per, dict) else None}


_INHERIT = {"amount": ("cur", "cur_written", "scale"), "measure": ("unit", "unit_written"),
            "time": ("ap", "clock"), "date": ("mo", "y"), "rate": ("per", "per_written")}


def range_(lo, hi, joiner=None):
    """Two ends of one range. What is written once is shared: ₹2-3 lakh (the first end takes the currency and the scale),
    ₹500-1000 (the second end takes the currency), 4-7 PM, 10-12 Nov, 10-15%. A bare number end takes the other end's
    kind. A scale moves to the first end only when that keeps it the smaller end."""
    if lo is None or hi is None:
        return None
    lo, hi = dict(lo), dict(hi)
    if lo.get("kind") == hi.get("kind") and (lo.get("cur_written") or lo.get("unit_written")) \
            and lo.get("scale") == hi.get("scale"):                # ₹1,500 - ₹2,000, 10 km to 15 km: both ends written whole
        lo["whole"] = True
    elif lo.get("scale") and lo.get("scale") == hi.get("scale"):   # 10k to 15k, 5 lakhs to 7 lakhs: the scale written twice
        lo["scale_written"] = True
    if lo.get("kind") == "number" and hi.get("kind") not in ("number", None):
        lo = _take(lo, hi, hi["kind"])
    elif hi.get("kind") == "number" and lo.get("kind") not in ("number", None):
        hi = _take(hi, lo, lo["kind"])
    elif lo.get("kind") == hi.get("kind"):
        for k in _INHERIT.get(lo["kind"], ()):
            if k not in lo and k in hi and _scale_ok(k, lo, hi):
                lo[k] = hi[k]
            elif k not in hi and k in lo and k != "scale":
                hi[k] = lo[k]
        if lo.get("bare") != hi.get("bare"):          # a currency written on one end is the range's currency
            lo.pop("bare", None)
            hi.pop("bare", None)
    if lo.get("kind") != hi.get("kind"):
        return None
    if lo["kind"] == "time":                                     # also when a bare hour took its am / pm in _take (10-2 PM)
        _turn_of_noon(lo, hi)
    out = {"kind": "range", "lo": lo, "hi": hi, "of": lo["kind"]}
    if joiner:
        out["joiner"] = joiner
    return out


def _turn_of_noon(lo, hi):
    """An end that took am / pm from the other end crosses noon when its hour says so: 10am to 2:30 (pm), 10-2 pm (am)."""
    def h12(t):
        return t["h"] % 12
    if lo.get("h24") or hi.get("h24") or lo.get("ap") != hi.get("ap") or not lo.get("ap"):
        return
    if h12(hi) < h12(lo):
        if lo.get("part") and not hi.get("part"):        # raat 11 se 1 baje: the written part fixes the first end; past midnight
            hi["ap"] = "am" if lo["ap"] == "pm" else "pm"
        elif lo["ap"] == "am":
            hi["ap"] = "pm"
        else:
            lo["ap"] = "am"


def _scale_ok(k, lo, hi):
    if k != "scale":
        return True
    return "n" in lo and "n" in hi and lo["n"] < hi["n"]


def _take(end, other, kind):
    """A bare number end of a range becomes the other end's kind with the other end's shared fields."""
    if kind not in _INHERIT and kind not in ("percent",):
        if kind == "ordinal":
            return dict(end, kind="ordinal")
        return None if kind not in ("year", "weekday") else end
    out = dict(end, kind=kind)
    for k in _INHERIT.get(kind, ()):
        if k in other and k not in out and _scale_ok(k, out, other):
            out[k] = other[k]
    if kind == "time":
        out = {"kind": "time", "h": end["n"], "m": 0, **{k: other[k] for k in ("ap", "clock") if k in other}}
    if kind == "date":
        out = {"kind": "date", "d": end["n"], **{k: other[k] for k in ("mo", "y") if k in other}}
    return out


def time(h, m=0, ap=None, clock=None, h24=False, hrs=False, period=None):
    """A clock time. ``ap`` am / pm when written (or a period word sets it); ``h24``: written on a 24-hour clock (16:30, 2300
    hrs); ``clock``: a clock word was written (baje, மணி)."""
    if h is None or not (0 <= h <= 23) or not (0 <= (m or 0) <= 59):
        return None
    if ap and not 1 <= h <= 12:
        return None
    out = {"kind": "time", "h": h, "m": m or 0}
    if period and not ap:
        out["period"] = period
        if period.get("part"):
            out["part"] = period["part"]                # said as written: raat 2 baje is रात दो बजे, not दोपहर
        if 1 <= h <= 12:
            ap = period.get("ap")
            if period.get("night") and (h == 12 or h <= 4):
                ap = "am"                               # raat 2 baje, 12 midnight: after midnight
    if ap:
        out["ap"] = ap
    if clock:
        out["clock"] = clock.get("written") if isinstance(clock, dict) else clock
    if h24 or h > 12 or h == 0:
        out["h24"] = True
    if hrs:
        out["hrs"] = True
    return out


def date(d=None, mo=None, y=None, **extra):
    if d is not None and not 1 <= d <= 31:
        return None
    if mo is not None and not 1 <= mo <= 12:
        return None
    out = {"kind": "date", "d": d, "mo": mo}
    if y is not None:
        out["y"] = y
    return dict(out, **{k: v for k, v in extra.items() if v is not None})


def year2(y2: int, base: int) -> int:
    """A two-digit year after a four-digit one (2024-25 -> 2025; 1999-00 -> 2000, the century rolls over)."""
    y = base // 100 * 100 + y2
    return y + 100 if y < base else y


def full_year(y: int) -> int:
    """'25 in a date -> 2025."""
    return 2000 + y if y < 100 else y


def score(first, rest):
    """A score: numbers and how each relates to the one before, from the written separator (3-1 none, 178/6 runs for
    wickets, 4.9/10 out of, 16:9 a ratio, 24x7 'twenty four seven', 2x3 by, 3 × 10 times)."""
    parts = [{"n": first, "sep": None}]
    for s, n in rest:
        a = parts[-1]["n"]
        if s == ":":
            rel = "ratio"
        elif s == "/":
            ints = is_int_(a) and is_int_(n)
            if ints and (a, n) == (24, 7):
                rel = "week"                                  # 24/7 as 24x7
            elif ints and a > n and n <= 10:
                rel = "for"                                   # 178/6: runs for wickets
            elif ints and 70 <= a <= 250 and 40 <= n <= 150 and a > n:
                rel = "by"                                    # 130/85: a blood pressure shape
            else:
                rel = "out_of"
        elif s == "x":
            rel = "week" if (a, n) == (24, 7) else "x_by"
        elif s == "×":
            rel = "times"
        elif s == "×p":                                       # a product of a count and a measure (2 x 475 ml, MEASURE.star TIMES_STEP)
            rel = "x_into"
        else:
            rel = "none"
        parts.append({"n": n, "sep": s, "rel": rel})
    return {"kind": "score", "parts": parts}


def is_int_(x):
    return float(x).is_integer() and "." not in str(x)


def code(groups, **extra):
    """A code said character by character; ``groups`` are the written groups (a pause between them)."""
    groups = [re.sub(r"[*•]", "X", g) for g in groups if g]       # a mask said as X
    s = "".join(groups)
    out = {"kind": "code", "s": s, "groups": [len(g) for g in groups]}
    return dict(out, **{k: v for k, v in extra.items() if v is not None})


FUNCTIONS = {"num": num, "scaled": scaled, "compound": compound, "amount": amount, "thousands_dot": thousands_dot, "measure": measure,
                 "rate": rate, "range_": range_, "time": time, "date": date, "year2": year2, "full_year": full_year, "score": score, "code": code}


def range_lo(lo, hi):
    """The first end of a range as said before the joiner: what both ends share is said once, after the second end
    (₹2-3 lakh -> 'two' ... 'three lakh rupees'; 4-7 PM -> 'four' ... 'seven P M'; 10-12 Nov -> 'ten' ... 'twelve
    November'). A first end written whole (₹1,500 - ₹2,000, 10 km to 15 km) is said whole."""
    k = lo.get("kind")
    if lo.get("whole"):                                       # the writer wrote the first end whole: it is said whole
        return lo
    if k in ("amount", "measure") and lo.get("cur") == hi.get("cur") and lo.get("unit") == hi.get("unit"):
        out = {"kind": "number", "n": lo["n"]}
        if lo.get("scale") and (lo.get("scale") != hi.get("scale") or lo.get("scale_written")):
            out["scale"] = lo["scale"]
        if lo.get("neg"):
            out["neg"] = True                                 # -5 to -2 °C: the minus stays
        return out
    if k == "time" and lo.get("ap") == hi.get("ap"):
        return {kk: v for kk, v in lo.items() if kk not in ("ap", "clock", "period", "part")} | {"bare_clock": True}
    if k == "date" and lo.get("d") and lo.get("mo") == hi.get("mo") and lo.get("y") == hi.get("y"):
        return {"kind": "day", "d": lo["d"]}
    return lo


def minor_of(n, cur="INR"):
    """The minor units of an amount's fraction (634.50 rupees -> 50 paise; 3-decimal currencies -> 1000ths)."""
    return int(round((n - int(n)) * 10 ** currency_decimals(cur or "INR")))  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept


def minor_fits(n, cur="INR"):
    """Does the fraction fit the currency's minor unit (₹10.50 yes; ₹131.1205 and ₹10.005 no: read as a decimal number)?"""
    scaled = (n - int(n)) * 10 ** currency_decimals(cur or "INR")
    return abs(scaled - round(scaled)) < 1e-6


def seq_of(parts, joiners):
    """Dates and times written together (15 Nov 4:30 PM, 10 बजे और 2 बजे): the parts in order, a joiner word written between
    two of them (and, और, மற்றும், को) kept as its own item. ``joiners[k]`` stands between parts k and k+1 (None: none)."""
    items = []
    for k, p in enumerate(parts):
        items.append(p)
        j = joiners[k] if k < len(joiners) else None
        if j and k + 1 < len(parts):
            items.append({"kind": "joiner", "word": j.get("written") or j.get("word")})
    return {"kind": "seq", "items": items}


FUNCTIONS["seq_of"] = seq_of
FUNCTIONS["range_lo"] = range_lo
FUNCTIONS["minor_of"] = minor_of
FUNCTIONS["minor_fits"] = minor_fits
FUNCTIONS["scale_of_scale"] = scale_of_scale


def whole_scaled(v, scale):
    """₹3.25 lakh as a whole number of rupees (325000) when the decimal is not a half and has at most two places; else
    None (a half keeps its idiom: ढाई लाख, இரண்டரை லட்சம்)."""
    from decimal import Decimal
    if scale not in ("lakh", "crore") or v == int(v) or v * 2 == int(v * 2):
        return None
    d = Decimal(str(v))
    whole = d * (10 ** 5 if scale == "lakh" else 10 ** 7)
    if whole == int(whole) and -d.as_tuple().exponent <= 2:
        return int(whole)
    return None


FUNCTIONS["whole_scaled"] = whole_scaled
