"""Loader for the renderer's lookup tables (``frontend/data/*.tsv``, shared with the WFST frontend and the eval generator).

Every table is a TSV with ``# `` comment lines (hash + space), then a header row, then data rows. The functions below read one table each,
cache it, and hand back plain dicts / lists so the tag modules hold no inline tables. To change a reading, edit the TSV.
"""
from __future__ import annotations

import os
from functools import cache
from pathlib import Path

from shared.paths import FRONTEND_DATA as DATA

LANG_DIR = Path(os.environ["RIME_LANG_DATA"]) if os.environ.get("RIME_LANG_DATA") else DATA / "lang"      # the questionnaire's fixture / variant overlay
# Per-language overlay (E7): ``frontend/data/lang/<code>/<table>.tsv`` has the same layout as the shared table. A table in KEYS is merged by
# its key column: a row with a known key sets that row's non-empty cells (the columns of the language: ``kn``, ``kn_plural``, ...; a JOIN
# column adds its cells to the existing ones), a new key adds a row. A table not in KEYS only gains rows. Every row of the merged table has
# every column of every overlay header ("" where the row says nothing), so ``r[lang]`` works for a language the shared table lacks.
KEYS = {"currencies": "code", "scale_readings": "scale", "units": "written", "unit_words": "written", "amount_per_units": "written",
        "number_per_units": "written", "month_names": "month", "weekdays": "day", "symbol_words": "symbol", "measure_units": "key"}
JOIN = {"currencies": {"surfaces": "|"}, "weekdays": {"short": "|", "full": "|"}, "measure_units": {"surfaces": ","}}


def overlay_paths(name: str) -> list:
    """Overlay files of a table, in language-code order (none when there is no ``lang`` folder)."""
    return sorted(LANG_DIR.glob(f"*/{name}.tsv")) if LANG_DIR.is_dir() else []


def read_tsv(path, header=None):
    """(header, rows as dicts) of one TSV; ``header`` given: the file has none and these are its columns."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("# "):        # a comment; a data row may start with the '#' symbol
            continue
        cells = line.split("\t")
        if header is None:
            header = cells
            continue
        cells += [""] * (len(header) - len(cells))
        out.append(dict(zip(header, cells)))
    return header, out


def merge(name: str, base: list[dict], header=None) -> list[dict]:
    """``base`` (the rows of the shared table) with the overlay files of ``name`` merged in (see KEYS / JOIN)."""
    paths = overlay_paths(name)
    if not paths:
        return base
    key, join = KEYS.get(name), JOIN.get(name, {})
    out = [dict(r) for r in base]
    index = {r[key]: r for r in out} if key else {}
    cols: list[str] = []
    for p in paths:
        h, rs = read_tsv(p)
        cols += [c for c in h if c not in cols]
        for r in rs:
            hit = index.get(r[key]) if key else None
            if hit is None:
                out.append(dict(r))
                if key:
                    index[r[key]] = out[-1]
                continue
            for c, v in r.items():
                if not v:
                    continue
                hit[c] = hit[c] + join[c] + v if c in join and hit.get(c) else v
    cols = list(dict.fromkeys([c for r in base[:1] for c in r] + cols))
    for r in out:
        for c in cols:
            r.setdefault(c, "")
    return out


def rows(name: str) -> list[dict[str, str]]:
    """Data rows of ``frontend/data/<name>.tsv`` as dicts keyed by the header, with the per-language overlay merged."""
    return merge(name, read_tsv(DATA / f"{name}.tsv")[1])


@cache
def currencies() -> tuple[dict, dict]:
    """(code -> (en_major, en_minor, hi_major, hi_minor), surface -> code)"""
    words, codes = {}, {}
    for r in rows("currencies"):
        words[r["code"]] = (r["en_major"], r["en_minor"], r["hi_major"], r["hi_minor"])
        for s in r["surfaces"].split("|"):
            if s:
                codes[s] = r["code"]
    return words, codes


@cache
def currency_extra() -> dict[str, tuple[str, str, int]]:
    """code -> (Tamil major unit, Tamil minor unit, decimals); the Tamil words are empty where the amount is read in English"""
    return {r["code"]: (r["ta_major"], r["ta_minor"], int(r["decimals"] or 2)) for r in rows("currencies")}


@cache
def currency_names(lang: str) -> dict[str, tuple[str, str]]:
    """code -> (major unit, minor unit) in ``lang``, from the ``<lang>_major`` / ``<lang>_minor`` columns (empty where the
    table has no word in that language)."""
    return {r["code"]: (r[f"{lang}_major"], r[f"{lang}_minor"]) for r in rows("currencies")}


@cache
def scale_word(scale: str, lang: str) -> str:
    """lakh / crore / million / billion as said in ``lang`` (scale_readings.tsv, one column per language)."""
    return next(r[lang] for r in rows("scale_readings") if r["scale"] == scale)


@cache
def _unit_rows(table: str) -> dict[str, dict[str, str]]:
    return {r["written"]: r for r in rows(table)}


def unit_name(unit: str, lang: str, plural: bool, table: str = "units") -> str:
    """A written unit (kg, GB; ``table="unit_words"``: minutes, days) as said in ``lang``: English has en_singular /
    en_plural columns; another language its ``<lang>`` column and, where the plural differs, ``<lang>_plural``."""
    r = _unit_rows(table)[unit]
    if lang == "en":
        return r["en_plural" if plural else "en_singular"]
    return (r.get(f"{lang}_plural") if plural else "") or r[lang]


@cache
def amount_unit_name(unit: str, lang: str) -> str:
    """The unit of a price (amount_per_units.tsv, keyed by its English name) as said in ``lang``; the key when absent."""
    return next((r[lang] for r in rows("amount_per_units") if r["en"] == unit), unit)


@cache
def per_unit_name(unit: str, lang: str) -> str:
    """The unit of a quantity per unit (number_per_units.tsv) as said in ``lang``; the written key when the table lacks it."""
    return next((r[lang] for r in rows("number_per_units") if r["written"] == unit), unit)


@cache
def units() -> dict[str, tuple[str, str, str, str]]:
    """written unit -> (hi, en singular, en plural, ta)"""
    return {r["written"]: (r["hi"], r["en_singular"], r["en_plural"], r["ta"]) for r in rows("units")}


@cache
def amount_per_units() -> tuple[dict, dict]:
    """(written -> (hi, en), en -> ta) for prices per unit"""
    rs = rows("amount_per_units")
    return {r["written"]: (r["hi"], r["en"]) for r in rs}, {r["en"]: r["ta"] for r in rs if r["ta"]}


@cache
def number_per_units() -> dict[str, tuple[str, str, str]]:
    """written -> (hi, en, ta) for quantities per unit"""
    return {r["written"]: (r["hi"], r["en"], r["ta"]) for r in rows("number_per_units")}


@cache
def scale_words() -> tuple[dict, dict, dict]:
    """(compound-amount words -> multiplier, number scale words -> multiplier, native word -> English rewrite)"""
    amount, number, rewrite = {}, {}, {}
    for r in rows("scale_words"):
        mult = int(r["multiplier"]) if r["multiplier"] else None
        if r["in_amount"] == "1":
            amount[r["word"]] = mult
        if r["in_number"] == "1":
            number[r["word"]] = mult
        if r["rewrite_to"]:
            rewrite[r["word"]] = r["rewrite_to"]
    return amount, number, rewrite


@cache
def scale_readings() -> dict[str, tuple[str, str, str, int]]:
    """scale -> (hi, en, ta, value)"""
    return {r["scale"]: (r["hi"], r["en"], r["ta"], int(r["value"])) for r in rows("scale_readings")}


@cache
def native_cue_words() -> dict[str, list[str]]:
    """kind (currency / percent / time) -> words, in replacement order"""
    out: dict[str, list[str]] = {}
    for r in rows("native_cue_words"):
        out.setdefault(r["kind"], []).append(r["word"])
    return out


@cache
def period_words() -> tuple[dict, list]:
    """(word -> am/pm, words removed when the agent already wrote one)"""
    meridiem = {r["word"]: r["meridiem"] for r in rows("period_words") if r["meridiem"]}
    dedupe = sorted({r["word"] for r in rows("period_words") if r["dedupe"] == "1"}, key=len, reverse=True)
    return meridiem, dedupe


@cache
def period_parts() -> dict:
    """word -> the part of the day it names (morning, noon, afternoon, evening, night)"""
    return {r["word"]: r["part"] for r in rows("period_words") if r.get("part")}


@cache
def fraction_words() -> tuple[dict, dict]:
    """(words added to a number -> value, stand-alone words -> value)"""
    with_num = {r["word"]: float(r["value"]) for r in rows("fraction_words") if r["use"] == "with_number"}
    alone = {r["word"]: float(r["value"]) for r in rows("fraction_words") if r["use"] == "alone"}
    return with_num, alone


@cache
def symbol_words() -> dict[str, dict[str, str]]:
    """lang -> symbol -> word (one column per language)"""
    rs = rows("symbol_words")
    out = {lang: {} for lang in (rs[0] if rs else {}) if lang != "symbol"}
    for r in rs:
        for lang, by_symbol in out.items():
            if r[lang]:
                by_symbol[r["symbol"]] = r[lang]
    return out


@cache
def handle_words() -> tuple[list, set, dict]:
    """(words said as words in file order, acronyms spelled, whole label -> spoken)"""
    words, acro, split = [], set(), {}
    for r in rows("handle_words"):
        if r["kind"] == "word":
            words.append(r["piece"])
        elif r["kind"] == "acronym":
            acro.add(r["piece"])
        else:
            split[r["piece"]] = r["spoken"]
    return words, acro, split


@cache
def domain_words() -> set[str]:
    return {r["word"] for r in rows("domain_words")}


@cache
def url_separators() -> dict[str, str]:
    return {r["char"]: r["spoken"] for r in rows("url_separators")}


@cache
def titles() -> tuple[dict, dict]:
    """(expanded abbreviations short -> (lang, word), spoken titles short -> (lang, word))"""
    expand = {r["short"]: (r["lang"], r["spoken"]) for r in rows("name_titles") if r["mode"] == "expand"}
    title = {r["short"]: (r["lang"], r["spoken"]) for r in rows("name_titles") if r["mode"] == "title"}
    return expand, title


@cache
def dotted_titles() -> set[str]:
    """titles that are near-certain when written capitalised with a dot before a capitalised word: 'Dr.', 'Smt.'"""
    return {r["short"].capitalize() + "." for r in rows("name_titles") if r.get("dot_cue") == "1"}


@cache
def acronyms() -> tuple[set, set]:
    """(tokens kept upper-case in a shouted reply, common abbreviations never given back to the word path)"""
    rs = rows("acronym_caps")
    return {r["token"] for r in rs if r["keep_caps"] == "1"}, {r["token"] for r in rs if r["common_abbr"] == "1"}


@cache
def month_names() -> dict[str, list[str]]:
    """lang ('en', 'en_abbr', 'hi', 'ta': one column per language) -> 13-element list, index = month number (index 0 empty)"""
    rs = rows("month_names")
    out = {k: [""] * 13 for k in (rs[0] if rs else {}) if k != "month"}
    for r in rs:
        for k, by_month in out.items():
            by_month[int(r["month"])] = r[k]
    return out


@cache
def month_surfaces() -> tuple[dict, dict]:
    """(every written month word -> number, English-only words -> number)"""
    rs = rows("month_surfaces")
    return {r["surface"]: int(r["month"]) for r in rs}, {r["surface"]: int(r["month"]) for r in rs if r["english"] == "1"}


@cache
def weekdays() -> tuple[dict, dict, dict]:
    """(day -> {lang: spoken name} (one column per language), short written form -> day, every written form -> day)"""
    rs = rows("weekdays")
    short = {s: int(r["day"]) for r in rs for s in r["short"].split("|")}
    langs = [k for k in (rs[0] if rs else {}) if k not in ("day", "short", "full")]
    return {int(r["day"]): {k: r[k] for k in langs} for r in rs}, short, {**short, **{f: int(r["day"]) for r in rs for f in r["full"].split("|") if f}}


@cache
def glued_suffixes() -> dict[str, set]:
    """kind -> suffixes (ta_roman: romanised Tamil endings, hi_roman: Hindi postpositions)"""
    out: dict[str, set] = {}
    for r in rows("glued_suffixes"):
        out.setdefault(r["kind"], set()).add(r["suffix"])
    return out


@cache
def roman_overrides() -> dict[str, list[str]]:
    return {r["devanagari"]: r["spellings"].split("|") for r in rows("roman_overrides")}


@cache
def roman_colliders() -> set[str]:
    return {r["word"] for r in rows("roman_colliders")}
