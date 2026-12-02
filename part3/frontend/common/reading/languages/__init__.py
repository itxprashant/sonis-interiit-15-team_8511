"""The languages the regex renderer reads in, as the engine sees them: one ``base.Language`` per language of the rulebook
(``frontend/common/reading/rules/<code>/``).

    from frontend.common.reading import languages
    L = languages.get("hi")            # the Hindi Language
    L.read.amount(spec)                # spec -> Hindi words (rules/hi/MONEY.star, reader "amount")
    L.words.range_to                   # "से" (rules/hi/language.star)
    L.numbers.cardinal(42)             # the numerals module the rules name (verbalisers/hindi.py)

Adding a language: ``docs/components/regex_new_language.md``. Languages are listed in ``rules/index.star``; the checks at the bottom of
this file make a language with a missing reader, an unknown cue key or a missing symbol word fail at import.

Registry order matters in one place: written cues are joined into the shared parse patterns in this order (``cues.py``),
and alternatives in a regex are tried left to right.
"""
from __future__ import annotations

import re

from frontend.common.reading.languages.base import (
    CONTEXT_HOOKS,
    READERS,
    SCORE_RELATIONS,
    Language,
    Words,
)
from frontend.common.reading.rulebook import rulebook

_POLICIES = ("untagged_fact_lang", "translit_before_routing", "other_native_as_english", "reads_codes", "glues_case_endings",
             "keeps_written_currency", "full_stop")


def _build(code: str) -> Language:
    rb = rulebook()
    data = rb.languages[code]
    words = dict(data["words"])
    words["currency_tails"] = tuple(words["currency_tails"])
    return Language(code=code, name=data.get("name", code), script=tuple(data["script"]) if data.get("script") else None,
                    digit_zero=data.get("digit_zero"), numbers=rb.numerals(code),
                    words=Words(**words, written=rb.cues(code)), read=rb.readers(code), context=rb.hooks(code),
                    **{k: data[k] for k in _POLICIES if k in data})


_ALL = tuple(_build(code) for code in rulebook().order)
LANGUAGES: dict[str, Language] = {L.code: L for L in _ALL}
CODES = tuple(LANGUAGES)                                       # ("en", "hi", "ta")
NATIVE = tuple(L for L in _ALL if L.script is not None)        # languages with their own script, the matrix of a pair
DEFAULT_PAIR = "hi-en"                                         # the pair assumed when a caller gives none


def get(code: str) -> Language:
    """The language with this code; KeyError for a language the renderer does not have."""
    return LANGUAGES[code]


def of_pair(pair: str | None) -> Language:
    """The matrix (native) language of a pair: 'ta-en' -> Tamil; no pair -> DEFAULT_PAIR's."""
    return LANGUAGES[(pair or DEFAULT_PAIR)[:2]]


def native_class() -> str:
    """One regex character class covering every native script: '[ऀ-ॿ஀-௿]'."""
    return "[" + "".join(L.script_class[1:-1] for L in NATIVE) + "]"


def script_of_char(c: str):
    """Code of the native language whose script holds ``c``, else None."""
    o = ord(c)
    for L in NATIVE:
        if L.script[0] <= o <= L.script[1]:
            return L.code
    return None


def guess_native(raw: str) -> str:
    """Matrix language of a reply from its script, when no pair is given: the first native language (after the default
    pair's) whose script appears, else the default pair's."""
    default = DEFAULT_PAIR[:2]
    for L in NATIVE:
        if L.code != default and re.search(L.script_class, raw):
            return L.code
    return default


def hooks(name: str):
    """(language, function) for every language whose ``context.py`` defines ``name``, in registry order."""
    return [(L, getattr(L.context, name)) for L in _ALL if L.context is not None and hasattr(L.context, name)]


def hook(L: Language, name: str):
    """``name`` from ``L``'s context module, or None."""
    return getattr(L.context, name, None) if L.context is not None else None


# ------------------------------------------------------------------------------------------------------- import checks
def _check(L: Language):
    missing = [r for r in READERS if not callable(getattr(L.read, r, None))]
    assert not missing, f"{L.code}: read.py lacks {missing}"
    from frontend.common.reading.languages.cues import CUES
    unknown = set(L.words.written) - set(CUES)
    assert not unknown, f"{L.code}: unknown written cue keys {sorted(unknown)} (see languages/cues.py)"
    want = set(_ALL[0].words.standalone_symbols)
    assert set(L.words.standalone_symbols) == want, f"{L.code}: standalone_symbols must cover {sorted(want)}"
    if L.context is not None:
        extra = [h for h in dir(L.context) if h in CONTEXT_HOOKS and not callable(getattr(L.context, h))]
        assert not extra, f"{L.code}: context hooks must be functions: {extra}"


for _L in _ALL:
    _check(_L)

__all__ = [
    "CODES",
    "LANGUAGES",
    "NATIVE",
    "READERS",
    "SCORE_RELATIONS",
    "Language",
    "Words",
    "get",
    "guess_native",
    "hook",
    "hooks",
    "native_class",
    "of_pair",
    "script_of_char",
]
