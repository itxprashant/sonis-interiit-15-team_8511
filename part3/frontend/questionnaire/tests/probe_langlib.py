"""Fixed probe set for the generated language modules (G4): a wide grid over every public function of
``generated/<code>_core`` and ``generated/<code>_functions``. ``run(code)`` returns {function: [results]}; the golden
file ``langlib_golden.json`` holds one sha256 per function per language, taken on the modules before the helper code moved
into ``langlib`` / ``core_engine`` (output byte-identical)."""
from __future__ import annotations

import hashlib
import importlib
import json
import random

LANGS = ("hi", "ta", "te", "kn")


def _core_grid(core):
    r = random.Random(4)
    out = {}
    ns = list(range(1300)) + [10 ** k for k in range(3, 10)] + [r.randint(1000, 10 ** 9) for _ in range(1500)]
    ns += [99999, 100000, 100001, 1000000, 9999999, 10000000, 12345678, 250000, 4500000, 53000, 53001]
    for n in ns:
        for fl in ((False, False), (True, False), (False, True)):
            try:
                v = core.cardinal(n, followed=fl[0], comb_last=fl[1])
            except Exception as e:                     # an error is a result too: it must stay the same  # noqa: BLE001 - the failure is recorded and the run goes on
                v = f"!{type(e).__name__}: {e}"
            out.setdefault("cardinal", []).append(v)
    out["cardinal"].append(core.cardinal(-7))
    out["digits"] = [core.digits(s) for s in ("0", "123", "9.70", "+91 98765-43210", 2024, "")]
    vs = [0, 1, 2, 0.5, 1.5, 2.5, 3.5, 10.5, 99.5, 100.5, 0.25, 1.25, 2.75, 3.25, 7.75, 9.7, 3.14159, 12.05, 100.25, 99.75, 5, 1e5]
    vs += [round(r.random() * r.choice([1, 10, 100, 1000]), r.choice([1, 2, 3])) for _ in range(300)]
    out["quantity"] = [core.quantity(v) for v in vs]
    out["ordinal"] = [core.ordinal(n) for n in list(range(130)) + [1000, 100000, 12345]]
    out["T"] = [json.dumps(core.T, sort_keys=True, ensure_ascii=False, default=str)]
    out["NUM"] = [json.dumps(sorted(core.NUM.items()), ensure_ascii=False)]
    out["SCALES"] = [list(core.SCALES)]
    return out


def _fn_grid(fn, core):
    out = {}
    put = lambda k, v: out.setdefault(k, []).append(v)
    for k in sorted(fn.WORDS) + ["nope", "month.13"]:
        put("lg_word", fn.lg_word(k))
    for m in range(1, 13):
        put("lg_month", fn.lg_month(m))
    for w in range(1, 8):
        put("lg_weekday", fn.lg_weekday(w))
    parts = [None, "morning", "afternoon", "evening", "night", "noon", "zzz"]
    for h in [None] + list(range(25)):
        for ap in (None, "am", "pm"):
            for part in parts:
                if h is not None and h > 12 and ap:
                    continue
                put("lg_part", fn.lg_part(h, ap, part))
                put("lg_part_first", fn.lg_part_first(h, ap, part))
    for n in (0, 1, 5, 45000, 123456, 10 ** 7, 3.0):
        put("lg_comb_last", fn.lg_comb_last(n))
    for s in (core.cardinal(1), core.cardinal(2), "x", ""):
        put("lg_attr", fn.lg_attr(s))
    for n, t in ((9.7, "9.70"), (3, "3.5"), (2, "x"), (1.5, "1.50"), (12, "12.345"), (0, None), (7, "₹7.05 lakh")):
        put("lg_qw", fn.lg_qw(n, t))
    for t in ("15th", "the 3rd", "3 rd", "1stx", "12", "", None, "22ND"):
        put("lg_ordinal_written", fn.lg_ordinal_written(t))
    for t in ("₹3.20 lakh", "9.7", "3", "", None, "1.2345"):
        put("lg_dp", fn.lg_dp(t))
    for mk in (None, "approx", "gt", "lt", "plus_minus", "lead_plus", "at", "other", "ge"):
        for ap in (False, True):
            for side in (0, 1):
                put("lg_mark", fn.lg_mark(mk, ap, side))
    [k for k in fn.WORDS if k.startswith("sheet.date_noun")]
    for noun in ("tareekh", "date", "", None, fn.WORDS.get("sheet.date_noun") or "", (fn.WORDS.get("sheet.date_noun") or "") + "ಕ್ಕೆ",
                 "ತಾರೀಕು", "தேதிக்குள்", "तारीख", "తేదీ", "తేదీకి"):
        put("lg_noun", fn.lg_noun(noun))
    for w in ("வரைக்கும்", "வரை", "ab", "abc", "x", "మరియు", fn.WORDS.get("sheet.range_close") or "x"):
        for nxt in ("", None, "வரைக்கும்", "వరకు", "ab", "  ", fn.WORDS.get("sheet.range_close") or "y"):
            put("lg_unless_next", fn.lg_unless_next(w, nxt))
    for wn in (False, True):
        put("lg_unless", fn.lg_unless("w", wn))
        put("lg_cur", fn.lg_cur(wn))
    ck = fn.WORDS.get("sheet.clock_word") or "x"
    hu = fn.WORDS.get("unit.hour") or "x"
    readings = ["", "x", f"a b {ck}", f"a {ck} b", f"{hu} c", "ab cd ef", "நேரம்", "நேரம் நேரம்"]
    nexts = ["", None, "நேரம்", "நேரத்துக்கு", ",", f"{hu}.", ck, "x", hu + "ில்"]
    for r_ in readings:
        for nx in nexts:
            put("lg_unless_written", fn.lg_unless_written(r_, nx))
    for c_ in ("", None, ck, hu, hu.replace(" ", ""), ck + "க்கு", ck + "ுள்ள", hu[:2], "x", ck[:2]):
        for nx in ("", None, hu[len(hu) // 2:], hu[2:], "நேரம்", "x", ck):
            put("lg_hour_unit", fn.lg_hour_unit(c_, nx))
        for r_ in readings:
            put("lg_clock_written", fn.lg_clock_written(r_, c_))
    for ap in (None, "am", "pm", "xx"):
        for h in (None, 3, 12, 15):
            put("lg_ap", fn.lg_ap(ap, h))
    for d in range(1, 32):
        put("lg_dayform", fn.lg_dayform(d))
    for sc in ("thousand", "lakh", "crore", "million", "billion", "hundred", "zzz"):
        put("lg_scale_comb", fn.lg_scale_comb(sc))
        put("lg_scale", fn.lg_scale(sc))
        put("lg_mult", fn.lg_mult(sc))
    for cur in ("USD", "EUR", "GBP", "INR", "JPY", ""):
        put("lg_currency", fn.lg_currency(cur))
    for u in ("percent", "hourc", "kilometre", "kilometer", "kilogram", "gram", "litre", "liter", "meter", "metre", "centimetre",
              "centimeter", "minutes", "hours", "days", "months", "years", "seconds", "km", "kg", "g", "l", "m", "cm", "minute", "hour",
              "day", "month", "year", "second", "zzz"):
        put("lg_unit", fn.lg_unit(u))
        put("lg_unit", fn.lg_unit(u, 3))
        for wr in (None, "", "மணிக்குள்ள", "x", "50%", ck, hu):
            put("lg_unit_written", fn.lg_unit(u, None, wr))
    for y in list(range(1000, 2101)) + [999, 100, 2000, 1900, 12345, 0]:
        put("lg_year", fn.lg_year(y))
    for s, g in (("9876543210", None), ("98765 43210", [5, 5]), ("+919876543210", [3, 10]), ("AB12CD", [2, 2]), ("a1-2b", [1]),
                 ("", None), (None, None), ("PNR 123", [3, 3]), ("12345", [2, 2, 1, 7])):
        put("lg_code", fn.lg_code(s, g))
    joins = dict(fn.JOINS)
    sample = ["x", "நான்குஐ", "பூஜ்ஜியம்-ஐ", "a b, c.", "no joins here"]
    for t in sorted(joins):
        sample += [t, t + ",", "(" + t + ")", f"{t} {t}", t[:3] + "-" + t[3:], "pre " + t + " post."]
    for s in sample:
        put("tidy", fn.tidy(s))
    for k in ("PART_FIRST", "YEAR", "BLOCK", "PARTS", "MARKS", "ENGLISH_MARKS", "JOINS", "WORDS"):
        put(k, json.dumps(getattr(fn, k), sort_keys=True, ensure_ascii=False, default=str))
    return out


def run(code, core=None, fn=None):
    core = core or importlib.import_module(f"frontend.questionnaire.generated.{code}_core")
    fn = fn or importlib.import_module(f"frontend.questionnaire.generated.{code}_functions")
    return {**{f"core.{k}": v for k, v in _core_grid(core).items()}, **{f"fn.{k}": v for k, v in _fn_grid(fn, core).items()}}


def digest(res):
    return {k: hashlib.sha256(json.dumps(v, ensure_ascii=False, sort_keys=True).encode()).hexdigest() for k, v in sorted(res.items())}


if __name__ == "__main__":
    import sys
    code, path = sys.argv[1], sys.argv[2]
    res = run(code)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(res, handle, ensure_ascii=False, sort_keys=True)
    print(code, sum(len(v) for v in res.values()), "probe results")
