"""Written cues: the words in a written reply that tell the parsers and the router what a span is.

Every language lists its spellings under the keys of ``CUES`` in ``languages/<name>/words.py`` (``WRITTEN``); this module
joins them, in registry order (en, hi, ta), with the language-neutral parts (symbols, digit shapes) into the patterns the
code uses. Entries are regex fragments: escape a literal dot (``rs\\.``).

A new language adds its spellings to each key that applies; nothing else in the parsers changes. Several keys overlap
(six currency lists, two clock-word lists): each is used by one rule, and the rules were tuned separately, so they are kept
apart here rather than merged (merging them changes what parses; listed as follow-up work in docs/components/regex_new_language.md).
"""
from __future__ import annotations

from functools import cache

# key -> (where it is used, what goes in it)
CUES = {
    "ordinal_suffix": ("tags/ordinal SUFFIX", "endings written after digits for an ordinal: 3rd, 10वां, 3வது"),
    "range_joiner": ("parse.RANGE_WORD", "a word between the two ends of a range: to, se, से, முதல்"),
    "range_joiner_glued": ("parse.RANGE_WORD", "a joiner glued to the first end, tried before the dashes: 7-லிருந்து"),
    "range_close": ("parse.RANGE_CLOSE", "a word closing a time range, dropped before parsing: tak, तक, வரை"),
    "currency_head": ("parse.CURRENCY_HEAD", "a currency mark written before an amount: rs, रु, ரூ"),
    "currency_tail": ("parse.CURRENCY_TAIL", "a currency word written after an amount: rupees, रुपये, ரூபாய்"),
    "currency_cue": ("route.reader_kinds", "a currency word that makes a CARDINAL / MEASURE span an amount"),
    "currency_written": ("tags/money.mark_bare", "any trace of a written currency: a scale word without one is a bare quantity"),
    "currency_word": ("tags/money.is_currency_word", "whole words that are a currency the reply wrote itself"),
    "currency_stem": ("tags/money.is_currency_word", "native currency words matched as stems, with case endings: रुपयों"),
    "money_cue": ("tags/range.MONEY_CUE", "words that make a RANGE an amount range: rs, lakh, रुपए, லட்சம்"),
    "paise_word": ("tags/money.parse_pre", "the minor unit written alone: 50 paise, 50 पैसे"),
    "percent_cue": ("tags/range.PERCENT_CUE, route", "words that make a span a percentage: percent, प्रतिशत, சதவீத"),
    "percent_range_joiner": ("tags/measure.parse_pct_more", "joiners of a percentage range: 10 se 15%"),
    "per_word": ("tags/measure, tags/money", "'per' between a value and its unit: per, प्रति (the slash is shared)"),
    "per_annum": ("tags/measure.parse_pct_more", "per annum after a percentage: p.a., सालाना"),
    "approx_word": ("tags/money.parse_pre", "approximately before an amount, dropped: approx, around"),
    "clock_word": ("route._TIME_WORD, tags/range.TIME_CUE", "the word after an hour: baje, बजे, o'clock, மணி, மணிக்கு"),
    "clock_mark": ("tags/clock._PERIOD_CUE", "a clock word that shows the first end of a time range has its own time"),
    "night_word": ("tags/clock._core", "night: '1 baje raat' is 1 am, not 1 pm"),
    "date_noun": ("route._DATE_WORD", "the noun 'date' after a day number, joined to the date: 5 तारीख, 8ஆம் தேதி"),
    "year_before": ("tags/dates.parse_pre", "a word before a bare year: सन 1999, year 2019"),
    "year_after": ("tags/dates.parse_pre", "a word after a bare year: 1947 ई., 2019 ஆம் ஆண்டு"),
    "fy_word": ("tags/dates.parse_pre", "financial year before 2024-25: FY, वित्त वर्ष"),
    "fraction_word_alone": ("route._HAS_DIGIT", "fraction words that make a span worth reading without a digit: dedh, ढाई"),
    "follows_number": ("tags/plain.FOLLOW", "a word that continues an untagged number: lakh, %, pm, baje, a month"),
    "untagged_fact_cue": ("tags/plain.guess_kind", "words near untagged digits that show money or a time"),
    "untagged_time_cue": ("tags/plain.guess_kind", "words that keep a d.dd number from being a plain decimal (a time)"),
    "gold_word": ("route._id_like", "jewellery words after 22K: the K is carats"),
    "version_word": ("tags/identifier.version", "the word 'version' already written before v1.2"),
}


def words(key: str) -> list[str]:
    """Every language's entries for ``key``, in registry order."""
    from frontend.common.reading.languages import LANGUAGES
    assert key in CUES, key
    return [w for L in LANGUAGES.values() for w in L.words.written.get(key, ())]


@cache
def alt(key: str) -> str:
    """The entries for ``key`` as one regex alternation (no group): 'to|se|से|தொடங்கி|முதல்'."""
    return "|".join(words(key))


@cache
def word_set(key: str) -> frozenset:
    return frozenset(words(key))
