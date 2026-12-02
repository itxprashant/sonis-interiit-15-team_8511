"""The interface every language of the regex renderer fills in.

A language is one folder of the rulebook (``frontend/common/reading/rules/<code>/``), which ``languages/__init__.py`` turns
into one ``Language`` object with these parts:

- ``words``   the spoken function words the shared code puts between readings (range "to", minus, per annum ...), from
              ``language.star``, and the written cue words the parsers and the router recognise, from ``cue(...)`` lines;
- ``read``    one reader per thing a fact can be (an amount, a time, a date ...): spec -> spoken words, from ``reader(...)``;
- ``context`` changes that need the words around a fact (gender agreement, case endings): Python hooks from ``hook(...)``.

Number words (cardinals, ordinals, decimals, years) are a Python module, ``frontend/common/reading/verbalisers/<name>.py``,
named by ``numerals(...)`` and reached as ``Language.numbers``. ``docs/components/regex_new_language.md`` walks through filling all of
this in for a new language, class by class; ``rules/README.md`` is the format.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import ModuleType

# Readers every language declares. ``languages/__init__`` checks this list when a language is registered, so a language
# with a missing reader fails at import, not in the middle of a reply. Spec fields: ``readings.py`` docstring.
READERS = (
    # numbers
    "number",               # {"type": "num", "n": 7 | 2.5}: a cardinal or a decimal
    "ordinal",              # {"n": 3, "ord": True}: third
    "ordinal_before_noun",  # n -> the ordinal as it stands before a noun (Hindi oblique दूसरे शनिवार)
    "fraction",             # (whole, numerator, denominator) -> ½, 2 1/2, 3/4
    "by",                   # {"n": 24, "by": 7} 24x7 · {"ratio": True} 3:1 · 4.5/5
    "per_unit",             # unit word -> the phrase after a quantity: "per day", "प्रति दिन", "ஒரு நாளுக்கு"
    "percent",              # {"type": "pct", "v": 7.25}
    # money
    "amount",               # {"type": "amount", "v", "scale", "paise" | "sub", "cur", "bare"}
    "amount_per",           # a price per unit (₹500/kg): (spec, spec without extended keys) -> words
    # time and dates
    "clock",                # (hour 1-12, minute) -> a clock time with no part of the day
    "time",                 # {"type": "time", "h", "m", "ap", "hrs"}
    "date",                 # {"type": "date", "d", "mo", "y"}: a full date
    "date_month_year",      # {"d": None, "mo", "y"}: a card expiry, "Nov 2026"
    "date_day_range",       # {"d", "to_d", "mo", "y"}: 10-12 Nov
    "date_special",         # years, financial years, decades, a day with no month, ordinal day + date noun
    # codes and names
    "identifier",           # {"type": "id", "s"}: a code said character by character
    "upi",                  # {"type": "upi", "s"}: e-mail, UPI handle, web address
    "name",                 # {"type": "name", "key"}
    # scores and exceptions
    "score_join",           # (relation, words so far, next number's words) -> words; relation in SCORE_RELATIONS
    "override",             # spec -> words or None: this language's exceptions to the shared composition
)

# How two numbers of a SCORE span relate (``tags/score.py`` decides which, from the written separator).
SCORE_RELATIONS = ("ratio", "by", "for", "out_of", "times", "x_by")


@dataclass(frozen=True)
class Words:
    """Spoken words the shared code needs from a language. Every field is said by the TTS as written here."""
    decimal_point: str                  # 2.5 -> two POINT five
    range_to: str                       # 3-5 -> three TO five
    range_close: str                    # word closing a time range (से ... तक); "" when the language has none
    minus: str                          # -5
    plus: str                           # 65+
    and_: str                           # 2nd AND 4th Saturday
    percent: str                        # 7%
    per_annum_pct: str                  # 8% p.a.
    per_annum_amount: str               # ₹12 LPA
    currency_major: str                 # the home currency (rupees), said after an amount
    currency_minor: str                 # its minor unit (paise)
    currency_tails: tuple[str, ...]     # spellings of the home currency a range says once, at its end
    currency_on_each_end: bool          # True: a range written with the currency on both ends says it twice
    one_before_unit: str | None         # the word for "one" before a unit when it is not the cardinal (ஒரு கிலோ); None
    standalone_symbols: dict[str, str]  # a symbol standing alone between words: "/" -> "or"
    # written forms the parsers and the router read (lists are joined into the shared patterns in registry order)
    written: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class Language:
    code: str                           # "hi": the label suffix (B-MONEY.hi), the span tag (<hi>), the table column name
    name: str
    script: tuple[int, int] | None      # Unicode block of the native script; None for a Latin-script language
    digit_zero: int | None = None       # code point of the native digit zero (०, ௦); native digits are folded to ASCII before parsing
    numbers: ModuleType = None          # verbalisers/<name>.py: cardinal, ordinal, quantity, digits, point_digits
    words: Words = None
    read: object = None                 # the language's readers by name (rulebook.readers), every name in READERS
    context: object | None = None       # the language's hooks by name (rulebook.hooks), see CONTEXT_HOOKS
    # pair policies: decisions about a reply in this language's pair (<code>-en)
    untagged_fact_lang: str = "en"      # reading language of a number the tagger missed (plain.route_untagged)
    translit_before_routing: bool = False   # romanised words of the language are written in its script before routing
    other_native_as_english: bool = False   # a fact labelled with another Indic language is read in English instead
    reads_codes: bool = False           # codes (*123#) are read with this language's digit words, not English ones
    glues_case_endings: bool = False    # case endings are glued onto the word before (Tamil): a unit with one is left alone
    keeps_written_currency: bool = False    # a currency word written in this script is said back as written
    full_stop: str = "."                # the sentence-final mark after a word of this language

    @property
    def script_class(self) -> str:
        """Regex character class of the native script: '[ऀ-ॿ]'."""
        lo, hi = self.script
        return f"[{chr(lo)}-{chr(hi)}]"

    def owns(self, ch: str) -> bool:
        return self.script is not None and self.script[0] <= ord(ch) <= self.script[1]


# Hooks a language may declare (``hook(name, "module:function")``); a language without one simply has no such step.
CONTEXT_HOOKS = (
    "fact_in_context",      # (spec, text, written, tokens, token indices) -> text: agreement / case with the next words
    "split_amounts",        # (tokens, span token indices, lo, hi) -> True when a run holds two amounts (router)
    "after_time",           # (tokens, idx, sub, kind, rlang, out_tok, out_lab, parses): a case ending on a clock word
    "after_routing",        # (tokens, labels, parses) -> None: joins across spans after routing (Tamil date noun)
    "tidy",                 # (tagged text) -> text: morphology on the rendered string (Tamil sandhi)
)
