"""``canonical(spec, lang)``: the one reading the renderer says; ``accepted(spec)``: every reading Appendix B accepts.

Specs come from ``parse.parse_fact``. The base value of each type is read by the language's reader
(``languages/<lang>/read.py``: ``amount``, ``time``, ``date`` ...); the extended keys (``parse.EXTENDED_KEYS``: ranges,
per-unit, ordinals, fractions, units, negatives ...) are composed here, in one fixed order for every language, from the base
readings and the language's function words (``languages/<lang>/words.py``). ``accepted`` stays per type in the tag modules: it
lists the readings of every language of the pair at once.

Spec types and fields (parsed by; read by ``languages/<lang>/read.<reader>``):
    amount  v scale [paise|sub] [cur] [per] [to] [neg] [plus]        tags/money.py      amount, amount_per
    time    h m [ap] [to_h to_m to_ap]                               tags/clock.py      time, clock
    date    d mo y [to_d] [ord] [year to_y decade] [until] [wd to_wd nth]   tags/dates.py   date, date_month_year, date_day_range, date_special
    num     n [ord] [fr] [unit] [per] [to] [by] [scale_w] [neg] [plus]   tags/cardinal.py   number, ordinal, fraction, by, per_unit
    pct     v [per] [to] [neg]                                       tags/measure.py    percent
    id      s [groups] [ussd]                                        tags/identifier.py identifier
    upi     s                                                        tags/email.py      upi
    name    key                                                      frontend/common/names.py   name
"""
from __future__ import annotations

from frontend.common import names
from frontend.common.reading import languages, tables
from frontend.common.reading.parse import EXTENDED_KEYS
from frontend.common.reading.tags import (
    cardinal,
    clock,
    dates,
    email,
    fraction,
    identifier,
    measure,
    money,
    ordinal,
)


def is_extended(f) -> bool:
    return any(k in f for k in EXTENDED_KEYS) or (f["type"] == "date" and f.get("d") is None) \
        or (f["type"] == "num" and float(f["n"]) < 0)


def _core(f, drop=EXTENDED_KEYS):
    return {k: v for k, v in f.items() if k not in drop}


# --------------------------------------------------------------------------------------------------------- canonical
def base_reading(f, lang):
    """The reading of a spec with no extended keys: the language's reader for its type."""
    read = languages.get(lang).read
    t = f["type"]
    if t == "amount":
        return read.amount(f)
    if t == "time":
        return read.time(f)
    if t == "date":
        return read.date(f)
    if t == "num":
        return read.number(f)
    if t == "pct":
        return read.percent(f)
    if t == "id":
        return read.identifier(f)
    if t == "upi":
        return read.upi(f)
    if t == "name":
        return read.name(f)
    raise ValueError(t)


def _strip_tail(s, tails):
    for tl in tails:
        if s.endswith(" " + tl):
            return s[: -len(tl) - 1].rstrip()
    return None


def _extended(f, L):
    """Readings composed from the base ones: units, 'by', fractions, ranges, ordinals, negatives, month+year, day ranges."""
    t, lang, W = f["type"], L.code, L.words
    core = _core(f)
    if t == "num" and "unit" in f:                                  # 5 kg, two kilos, ஒரு கிலோ
        one = float(f["n"]) == 1 and "to" not in f
        num = W.one_before_unit if (one and W.one_before_unit) else canonical(_core(f, ("unit",)), lang)
        return f"{num} {tables.unit_name(f['unit'], lang, plural=not one)}"
    if t == "num" and "by" in f:
        return L.read.by(f)
    if t == "num" and "fr" in f:
        return L.read.fraction(*f["fr"])
    if t == "amount" and "to" in f:                                 # ₹2-3 lakh: the home currency once, at the end
        a, b = canonical(core, lang), canonical(dict(core, v=f["to"]), lang)
        tails = W.currency_tails if not f.get("cur") else ()
        if f.get("each") and W.currency_on_each_end:
            tails = ()
        a_core = _strip_tail(a, tails) if tails else None
        if f.get("bare"):                                           # no currency word was added to either end
            a_core = a
        return f"{a_core} {W.range_to} {b}" if a_core else f"{a} {W.range_to} {b}"
    if t == "pct" and "per" in f:
        return f"{canonical(core, lang)} {W.per_annum_pct}"
    if t == "pct" and "to" in f:
        a, b = canonical(core, lang), canonical(dict(core, v=f["to"]), lang)
        pw = " " + W.percent
        a_core = a[: -len(pw)].rstrip() if a.endswith(pw) else a
        return f"{a_core} {W.range_to} {b}"
    if t == "num" and float(f["n"]) < 0:
        return f"{W.minus} " + canonical(dict(core, n=-f["n"]), lang)
    if t == "num":
        if f.get("ord"):
            return L.read.ordinal(f)
        if "to" in f:
            return f"{canonical(core, lang)} {W.range_to} {canonical(dict(core, n=f['to']), lang)}"
    if t == "time" and "to_h" in f:                                 # चार से छह बजे तक / four to six
        out = f"{canonical(core, lang)} {W.range_to} {canonical(clock.range_end(f), lang)}"
        return f"{out} {W.range_close}" if W.range_close else out
    if t == "date":
        if f.get("d") is None:
            return L.read.date_month_year(f)
        if "to_d" in f:
            return L.read.date_day_range(f)
    return canonical(core, lang)


def _weekday(f, L):
    """Saturday / Monday to Friday / second and fourth Saturday, in the reading language."""
    names = tables.weekdays()[0]
    day = names[f["wd"]][L.code]
    if "to_wd" in f:
        return f"{day} {L.words.range_to} {names[f['to_wd']][L.code]}"
    if "nth" in f:
        return f" {L.words.and_} ".join(L.read.ordinal_before_noun(n) for n in f["nth"]) + f" {day}"
    return day


def canonical(f, lang):
    """The reading the renderer says for ``f`` in ``lang`` (a code in ``languages.CODES``).

    The order below is the composition every language shares; each step names the reader or word it takes from the
    language. A language's own exceptions run as ``read.override`` (step 3)."""
    L = languages.get(lang)
    W, t = L.words, f["type"]
    # 1. two full dates (15 Jul 1903 - 2 Oct 1975)
    if t == "date" and "until" in f:
        return f"{canonical(_core(f, ('until',)), lang)} {W.range_to} {canonical(f['until'], lang)}"
    # 2. weekdays, years, decades, financial years, a day with no month
    if t == "date" and dates.is_special(f):
        return _weekday(f, L) if f.get("wd") else L.read.date_special(f)
    # 3. the language's exceptions (Hindi years in hundreds, Hindi 24-hour times, English 'one rupee')
    out = L.read.override(f)
    if out is not None:
        return out
    # 4. marks around a value: minus, a decimal 'by', a scale word, a rate, LPA, plus, USSD codes, a price per unit
    if f.get("neg"):
        return f"{W.minus} " + canonical(_core(f, ("neg",)), lang)
    if t == "num" and "by" in f and not float(f["n"]).is_integer():                       # 4.5/5: "four point five by five"
        return L.read.by(f)
    if t == "num" and f.get("scale_w"):                                                   # 5 million users
        return f"{canonical(_core(f, ('scale_w',)), lang)} {tables.scale_word(cardinal.SCALE_WORDS[f['scale_w']], lang)}"
    if t == "num" and "per" in f:                                                         # 1.5GB/day
        return f"{canonical(_core(f, ('per',)), lang)} {L.read.per_unit(tables.per_unit_name(f['per'], lang))}"
    if t == "amount" and "per" in f and f["per"] == "year" and f.get("scale") == "lakh":  # ₹12 LPA
        return f"{canonical(_core(f, ('per',)), lang)} {W.per_annum_amount}"
    if f.get("plus"):
        return f"{canonical(_core(f, ('plus',)), lang)} {W.plus}"
    if t == "id" and f.get("ussd"):
        return identifier.canonical_ussd(f, lang)
    if t == "amount" and "per" in f:                                                      # ₹500/kg
        return L.read.amount_per(f, _core(f))
    # 5. the base reading, or the composition of the extended keys
    return _extended(f, L) if is_extended(f) else base_reading(f, lang)


# ---------------------------------------------------------------------------------------------------------- accepted
def _accepted_base(f):
    """Hindi / English readings of a spec with no extended keys."""
    t = f["type"]
    if t == "amount":
        return money.accepted_v1(f)
    if t == "time":
        return clock.accepted_v1(f, canonical)
    if t == "date":
        return dates.accepted_v1(f)
    if t == "id":
        return identifier.accepted(f)
    if t == "upi":
        return email.accepted(f)
    if t == "name":
        return names.forms(f["key"], "hi") + names.forms(f["key"], "ta")
    if t == "num":
        return cardinal.accepted_v1(f)
    if t == "pct":
        return measure.accepted_pct_v1(f)
    raise ValueError(t)


def _accepted_ta(f):
    """Tamil readings Appendix B accepts ('either language of the pair'), for the types read in Tamil."""
    t = f["type"]
    if t in ("id", "upi", "name") or is_extended(f):
        return []
    if t == "time":
        return clock.accepted_ta(f)
    try:
        if t == "amount":
            return money.accepted_ta(f)
        if t == "pct":
            return measure.accepted_pct_ta(f)
        return [base_reading(f, "ta")]
    except (ValueError, KeyError, IndexError):
        return []


def _accepted_v20(f):
    """Readings of a spec with the first extended keys (ranges, per-unit, ordinals, negatives, month+year), else the base
    readings in every language."""
    if is_extended(f):
        core = _core(f)
        if f["type"] == "date" and f.get("d") is None:
            return dates.accepted_month_year(f, canonical)
        out = [canonical(f, l) for l in ("hi", "en", "ta")]
        if f["type"] in ("amount", "pct", "num") and "to" in f:
            key = "n" if f["type"] == "num" else "v"
            out += cardinal.accepted_range(core, f, key, _accepted_base)
        if f["type"] == "num" and float(f["n"]) < 0 and "to" not in f:
            out += cardinal.accepted_negative(core, _accepted_base)
        if f["type"] == "num" and f.get("ord"):
            out += ordinal.accepted(f)
        if f["type"] == "pct" and "per" in f:
            out += measure.accepted_pct_per_annum(core, _accepted_base)
        if f["type"] == "amount" and "per" in f:
            out += money.accepted_extended(f, core, _accepted_base)
        if f["type"] == "time" and "to_h" in f:
            out += clock.accepted_range(f, core, accepted)
        if f["type"] == "date" and "to_d" in f:
            out += [canonical(f, l) for l in ("hi", "en", "ta")]
        return list(dict.fromkeys(out))
    own = []
    for lang in ("en", "hi") if f["type"] not in ("id", "upi") else ("en",):
        try:
            own.append(canonical(f, lang))              # a reading we produce is always an accepted one
        except (ValueError, KeyError, AssertionError):
            pass
    return list(dict.fromkeys(_accepted_base(f) + own + _accepted_ta(f)))


def _accepted_v6(f):
    """Plus units, 'by' and fractions on numbers."""
    if f["type"] == "num" and any(k in f for k in ("by", "fr", "unit")):
        out = [canonical(f, l) for l in ("hi", "en", "ta")]
        if "by" in f:
            out += cardinal.accepted_by(f)
        if "fr" in f:
            out += fraction.accepted(f)
        if "unit" in f:
            out += measure.accepted_unit(f, _core(f, ("unit",)), _accepted_v20)
        return list(dict.fromkeys(out))
    return _accepted_v20(f)


def accepted(f):
    """Every reading Appendix B accepts for ``f``, in any language of the pair."""
    t = f["type"]
    if t == "date" and (f.get("ord") or f.get("year") or f.get("mo") is None):
        return dates.accepted_special(f, canonical, _accepted_v6)
    if f.get("neg") or f.get("plus") or f.get("ussd") or f.get("scale_w") or (t == "num" and "per" in f):
        core = _core(f, ("neg", "plus", "ussd", "scale_w", "per"))
        return list(dict.fromkeys([canonical(f, l) for l in ("hi", "en", "ta")] + _accepted_v6(core)))
    out = _accepted_v6(f)
    if t == "time" and f["h"] > 12 and "to_h" not in f:
        out = list(dict.fromkeys(out + [canonical(f, "hi")]))
    if t == "date" and f.get("y") and 1100 <= f["y"] <= 1999:
        out = list(dict.fromkeys(out + [canonical(f, "hi")]))
    return out
