"""Lexicons that come from the shared tables in ``frontend/data`` (declared in the rules with ``table_lexicon(name, source)``),
and the spoken words of their entries per language.

A lexicon maps a written surface to a value. Small word lists live in the rule files (``lexicon(...)`` in a language folder);
the tables here are the large, cross-language ones that both frontends read. Each provider below is one ``source`` name.
"""
from __future__ import annotations

import re
from functools import cache

from frontend.common.reading import tables
from frontend.common.scripts import ANY as _ANY_NATIVE
from frontend.common.scripts import NATIVE as NATIVE_CLASS
from shared.paths import FRONTEND_DATA

SCALE_OF = {1000: "thousand", 10 ** 5: "lakh", 10 ** 6: "million", 10 ** 7: "crore", 10 ** 9: "billion"}
_NATIVE = re.compile(_ANY_NATIVE)


# ------------------------------------------------------------------------------------------------------- written side
@cache
def _measure_rows():
    """measure_units.tsv: key -> (surfaces, spoken columns, flags)."""
    cols = ("key", "surfaces", "en_singular", "en_plural", "hi_singular", "hi_plural", "ta_singular", "ta_plural", "flags")
    out = {}
    with open(FRONTEND_DATA / "measure_units.tsv", encoding="utf-8") as f:       # no header row: the columns are in its comment
        for line in f:
            if line.strip() and not line.startswith("#"):
                cells = line.rstrip("\n").split("\t")
                r = dict(zip(cols, cells + [""] * (len(cols) - len(cells))))
                out[r["key"]] = r
    for p in tables.overlay_paths("measure_units"):                  # a language's own columns (header row: key, surfaces, kn_singular, ...)
        _, rs = tables.read_tsv(p)
        for r in rs:
            hit = out.setdefault(r["key"], {c: "" for c in cols})
            for c, v in r.items():
                if v:
                    hit[c] = f"{hit[c]},{v}" if c == "surfaces" and hit.get(c) else v
    return out


@cache
def _abbreviations() -> frozenset:
    """Surfaces marked ``X!`` in measure_units.tsv: native-script abbreviations (किमी, सेमी) that are expanded, not read as written."""
    return frozenset(s.strip()[:-1] for r in _measure_rows().values() for s in r["surfaces"].split(",") if s.strip().endswith("!"))


def _units():
    """Written unit -> {"unit": key}. ``~stem`` surfaces (Tamil, case endings kept) become stems; ``=X`` case-sensitive
    surfaces and ``X!`` abbreviations are plain surfaces here (the case-sensitive ones go to the ``unit_cs`` lexicon)."""
    rows, stems = {}, {}
    for key, r in _measure_rows().items():
        for s in r["surfaces"].split(","):
            s = s.strip()
            if not s or s.startswith("="):
                continue
            if s.startswith("~"):
                stems[s[1:]] = {"unit": key}
            else:
                rows[s.rstrip("!")] = {"unit": key}
    for r in tables.rows("units"):                      # the spoken table's own surfaces (g/dl, lpa, lt), keyed by surface
        w = r["written"]
        if len(w) > 1 and w.lower() not in {k.lower() for k in rows}:
            rows[w] = {"unit": w.lower()}
    return rows, stems


def _units_cs():
    """Case-sensitive unit surfaces: ``=X`` surfaces, and the spoken table's one-letter units (5 g, not 5G)."""
    rows = {}
    for key, r in _measure_rows().items():
        for s in r["surfaces"].split(","):
            if s.strip().startswith("="):
                rows[s.strip()[1:]] = {"unit": key}
    for r in tables.rows("units"):
        if len(r["written"]) == 1:
            rows.setdefault(r["written"], {"unit": r["written"]})
    return rows, {}


def _per_units():
    """The unit after 'per' or a slash in a rate (₹500/kg, 1.5GB/day, 100 SMS/day): every unit, and the per-unit tables'
    own words (head, person, ticket, seat ...)."""
    rows, stems = _units()
    rows = dict(rows)
    for name in ("number_per_units", "amount_per_units"):
        for r in tables.rows(name):
            rows.setdefault(r["written"], {"unit": r["written"]})
    return rows, stems


def _scales():
    """Scale words (lakh, crore, hazaar, million, லட்சம் ...) -> {"scale": name}; the native spellings the table rewrites
    (kodi -> crore, lacham -> lakh) too. Single letters that are a scale only when glued to the digits are the
    ``scale_letter_cs`` lexicon (rules)."""
    rows = {}
    for r in tables.rows("scale_words"):
        w = r["word"]
        if len(w) == 1 and w.isascii():
            continue
        mult = int(r["multiplier"]) if r["multiplier"] else None
        if mult in SCALE_OF:
            rows[w] = {"scale": SCALE_OF[mult]}
        elif r["rewrite_to"] in ("lakh", "crore"):
            rows[w] = {"scale": r["rewrite_to"]}
        elif r["rewrite_to"] == "k":
            rows[w] = {"scale": "thousand"}
    return rows, {}


def _currencies():
    """Written currency -> {"cur": ISO code}. Rupees are INR: the symbol, the abbreviations and every rupee word
    (native_cue_words.tsv). Foreign currencies: currencies.tsv surfaces; one of its ``upper_only`` surfaces carries
    ``upper_only`` (matched only when written in capitals: ``Grammar``, ``Engine.lexicon_has`` / ``lexicon_prefix``)."""
    rows = {}
    _, codes = tables.currencies()
    upper = {s for r in tables.rows("currencies") for s in (r.get("upper_only") or "").split("|") if s}
    for s, code in codes.items():
        rows[s] = {"cur": code, "upper_only": True} if s in upper else {"cur": code}   # TRY, SAR, RM: try, sar, rm are words
    for w, kind in ((r["word"], r["kind"]) for r in tables.rows("native_cue_words")):
        if kind == "currency":
            rows.setdefault(w, {"cur": "INR"})
    return rows, {}


def _months():
    surfaces, _ = tables.month_surfaces()
    return {s: {"mo": n} for s, n in surfaces.items()}, {}


def _weekdays():
    _, _, written = tables.weekdays()
    return {s: {"wd": n} for s, n in written.items()}, {}


def _periods():
    period_of, _ = tables.period_words()
    parts = tables.period_parts()
    return {w: {"ap": ap, "part": parts.get(w), "night": parts.get(w) == "night"} for w, ap in period_of.items() if ap}, {}


def _fraction_words(use):
    def fn():
        rows = {}
        for r in tables.rows("fraction_words"):
            if r["use"] == use:
                rows[r["word"]] = {"frac": float(r["value"])}
        return rows, {}
    return fn


def _percent_words():
    rows = {}
    for r in tables.rows("native_cue_words"):
        if r["kind"] == "percent":
            rows[r["word"]] = {"unit": "percent"}
    return rows, {}


def _count_words():
    """unit_words.tsv: the count words written in full after a number (days, months, minutes, acres)."""
    return {r["written"]: {"word": r["written"]} for r in tables.rows("unit_words")}, {}


def _titles():
    rows = {}
    for r in tables.rows("name_titles"):
        rows[r["short"]] = {"title": r["short"]}
        rows[r["short"] + "."] = {"title": r["short"]}
    return rows, {}


PROVIDERS = {
    "measure_units": _units, "measure_units_cs": _units_cs, "per_units": _per_units, "scale_words": _scales,
    "currencies": _currencies, "month_surfaces": _months, "weekdays": _weekdays, "period_words": _periods,
    "fraction_words_with_number": _fraction_words("with_number"), "fraction_words_alone": _fraction_words("alone"),
    "percent_words": _percent_words, "name_titles": _titles, "count_words": _count_words,
}


def provide(source: str):
    """(surface -> value, stem -> value) of a table lexicon."""
    if source not in PROVIDERS:
        raise KeyError(f"no lexicon provider {source!r} (lexicons.PROVIDERS: {sorted(PROVIDERS)})")
    return PROVIDERS[source]()


# ------------------------------------------------------------------------------------------------------- spoken side
def _pick(cell: str) -> str:
    return cell.split(";")[0].strip()


@cache
def _spoken_units():
    """written unit -> row of the renderer's spoken unit tables (units.tsv, then unit_words.tsv: hi, en_singular,
    en_plural, ta, ta_plural)."""
    out = {}
    for name in ("units", "unit_words"):
        for r in tables.rows(name):
            out.setdefault(r["written"].lower(), r)
    return out


def per_unit_word(unit: str, lang: str, written: str | None = None) -> str:
    """The unit after 'per' (प्रति घंटा, ஒரு நிமிடத்துக்கு): the per-unit tables by the written form, then by the unit
    key; then the unit's singular."""
    script = NATIVE_CLASS.get(lang)
    if written and script and re.search(script, written) and written not in _abbreviations():       # प्रति माह: a unit written in the language is said as written
        return written
    for key in ((written or "").lower().rstrip("."), unit):
        for name in ("number_per_units", "amount_per_units"):
            for r in tables.rows(name):
                if r["written"] == key and r.get(lang):
                    return r[lang]
    r = _measure_rows().get(unit)
    if r and r.get(f"{lang}_singular"):
        return _pick(r[f"{lang}_singular"])
    return unit_word(unit, lang, False, written)


def unit_word(unit: str, lang: str, plural: bool, written: str | None = None) -> str:
    """A unit as said in ``lang``. A unit written in the reading language's own script is said as written (case endings
    kept: நாளுக்கு). Otherwise the renderer's spoken unit tables by the written form (units.tsv, unit_words.tsv); where
    they have no word in ``lang`` the unit is said as written (15 days); then the measure_units.tsv key's singular / plural
    in ``lang``; the key when unknown. (A language's ``units_as_written`` are said as written before this: Tamil 150 cc.)"""
    if written and _NATIVE.search(written) and _script(written) == lang and written not in _abbreviations():
        return written
    row = _spoken_units().get((written or "").lower().rstrip("."))
    if row is not None:
        if lang == "en":
            return row["en_plural" if plural else "en_singular"] or written
        said = (row.get(f"{lang}_plural") if plural else "") or row.get(lang) or ""
        return said or written
    r = _measure_rows().get(unit)
    if r is None:
        for name in ("number_per_units", "amount_per_units"):
            for row in tables.rows(name):
                if row["written"] == unit:
                    col = "en" if lang == "en" else lang
                    if row.get(col):
                        return row[col]
        return unit
    sg = _pick(r.get(f"{lang}_singular") or r.get("en_singular") or unit)
    pl = _pick(r.get(f"{lang}_plural") or "") or sg
    return pl if plural else sg


def unit_flags(unit: str) -> str:
    r = _measure_rows().get(unit)
    return r.get("flags") or "" if r else ""


def _script(word: str):
    for code, cls in NATIVE_CLASS.items():
        if re.search(cls, word):
            return code
    return "en"


def currency_words(code: str, lang: str):
    """(major, minor) of a currency in ``lang``; rupees from the language's terms (rules), others from currencies.tsv
    ('' where the table has no word in that language)."""
    names = tables.currency_names(lang)
    return names.get(code, ("", ""))


def currency_decimals(code: str) -> int:
    extra = tables.currency_extra()
    return extra[code][2] if code in extra else 2


def scale_word(scale: str, lang: str) -> str:
    """lakh / crore / million / billion as said in ``lang`` (scale_readings.tsv). A thousand has no row: readers say a
    thousands amount as its cardinal."""
    return tables.scale_word(scale, lang)


def month_name(mo: int, lang: str) -> str:
    return tables.month_names()[lang][mo]


def weekday_name(wd: int, lang: str) -> str:
    return tables.weekdays()[0][wd][lang]


def title_word(key: str):
    """(language, spoken title) of a title key: Dr -> Doctor (English), Smt -> Shrimati (Hindi)."""
    for r in tables.rows("name_titles"):
        if r["short"] == key:
            return r["lang"], r["spoken"]
    return "en", key
