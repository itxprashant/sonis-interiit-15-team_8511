"""The Indic scripts the frontend knows, as Unicode facts: a language's block, one class matching any of them, and the
language codes with a script. Every regex that needs "a letter of an Indian script" or "which language is this word in"
is built from here, so a new language (Kannada, Bengali ...) needs no change in the engine.

The language registry and the lookups built on it (``registry``, ``natives``, ``sentence_marks``, ``lex_rows``, ``cue``
...) read the renderer's rule book, where a language is declared. This module never imports the renderer: it reads the
book through ``provide``, which ``frontend/__init__.py`` sets (Python runs it before any ``frontend.*`` module)."""
from __future__ import annotations

SCRIPTS = {"hi": (0x0900, 0x097F), "bn": (0x0980, 0x09FF), "gu": (0x0A80, 0x0AFF), "ta": (0x0B80, 0x0BFF),
           "te": (0x0C00, 0x0C7F), "kn": (0x0C80, 0x0CFF), "ml": (0x0D00, 0x0D7F)}
ORDER = ("hi", "ta", "te", "kn", "bn", "ml", "gu")       # script_lang's order (the first three as before)


def char_class(code: str) -> str:
    lo, hi = SCRIPTS[code]
    return f"[{chr(lo)}-{chr(hi)}]"


NATIVE = {code: char_class(code) for code in ORDER}
ANY = "[" + "".join(f"{chr(SCRIPTS[c][0])}-{chr(SCRIPTS[c][1])}" for c in ORDER) + "]"   # a letter of any of them
WRITTEN_AS = {"bho": "hi"}                               # a language written in another's script (Bhojpuri: Devanagari)
CODES = ("en",) + ORDER + tuple(WRITTEN_AS)                # every language a span (and its <code> tag) can be in
CODES_RE = "|".join(CODES)


def block_of(ch: str):
    o = ord(ch)
    for code in ORDER:
        lo, hi = SCRIPTS[code]
        if lo <= o <= hi:
            return code
    return None


# ---------------------------------------------------------------------------------------------- builtins of the rule files
def script_of(text) -> str | None:
    """The language code of the first character of ``text`` that lies in a known script block (``hi``, ``ta``, ``te``,
    ``kn`` ...); ``en`` when ``text`` has Latin letters and no such character; None otherwise. Rule files call it as
    ``script_of(core)``."""
    text = text or ""
    for ch in text:
        code = block_of(ch)
        if code:
            return code
    return "en" if any(c.isascii() and c.isalpha() for c in text) else None


def is_native(text, code: str | None = None) -> bool:
    """Does ``text`` have a character of an Indian script (of the script of ``code`` when given)? Replaces regexes such as
    ``[஀-௿ऀ-ॿఀ-౿]`` in the rule files, which miss a script nobody listed."""
    return any((block_of(ch) == code) if code else block_of(ch) is not None for ch in text or "")


# ---------------------------------------------------------------------------------------------- the one language registry
class Lang:
    """One language of the rule book (``rules/index.star`` order) as the rest of the code sees it."""
    __slots__ = ("block", "code", "digit_zero", "full_stop", "name", "native", "sentence_marks", "translit")

    def __init__(self, code, L, policy):
        self.code, self.name = code, L.get("name") or code
        self.block = tuple(L["script"]) if L.get("script") else None          # (first, last) code point, None for Latin
        self.digit_zero = L.get("digit_zero")
        self.full_stop = L.get("full_stop") or "."
        self.sentence_marks = policy(code, "sentence_marks")
        self.translit = bool(policy(code, "translit"))
        self.native = self.block is not None

    def __repr__(self):
        return f"Lang({self.code})"


# ---------------------------------------------------------------------------------------------- the rule book behind the lookups
_BOOK: list = [None]                                      # [the function that returns the current rule book] (``provide``)


def provide(book) -> None:
    """Set the function every lookup below calls for the current rule book: an object with ``languages``, ``policy()``,
    ``sentence_marks()``, ``lexicons`` and ``cue()`` (the renderer's ``Engine``). Called on every lookup, never cached
    here, so a reply read inside ``engine.reading(pair)`` sees that pair's book."""
    _BOOK[0] = book


def _book():
    if _BOOK[0] is None:
        raise RuntimeError("frontend.common.scripts: no rule book provided (frontend/__init__.py provides the renderer's)")
    return _BOOK[0]()


def registry() -> dict:
    """code -> ``Lang`` for every language of the rule book in registry order. The rule files (``language(script=,
    digit_zero=, full_stop=, translit=, sentence_marks=)``) are the one place a language is declared."""
    E = _book()
    return {code: Lang(code, L, E.policy) for code, L in E.languages.items()}


DEFAULT_PAIR = "hi-en"                                    # the pair assumed when a caller gives none
_NATIVES: list = [None, ()]                              # [engine, natives()] (one engine per process; a test may build another)


def natives() -> tuple:
    """(code, (first, last) code point, digit zero) of every registry language with a script of its own, in registry order: the
    languages that can be a pair's matrix language"""
    E = _book()
    if _NATIVES[0] is not E:
        _NATIVES[:] = [E, tuple((code, lang.block, lang.digit_zero) for code, lang in registry().items() if lang.native)]
    return _NATIVES[1]


def native_of_char(c: str) -> str | None:
    """Code of the registry language whose script holds ``c``, else None."""
    o = ord(c)
    for code, (first, last), _zero in natives():
        if first <= o <= last:
            return code
    return None


def native_class() -> str:
    """A regex class matching a letter of any registry language's script."""
    return "[" + "".join(f"{chr(first)}-{chr(last)}" for _code, (first, last), _zero in natives()) + "]"


def guess_native(raw: str) -> str:
    """Matrix language of a reply from its script, when no pair is given: the first registry language (after the default pair's)
    whose script appears, else the default pair's."""
    default = DEFAULT_PAIR[:2]
    for code, (first, last), _zero in natives():
        if code != default and any(first <= ord(c) <= last for c in raw):
            return code
    return default


def of_pair(pair: str) -> str:
    """The matrix language of a pair (``hi-en`` -> ``hi``)."""
    return pair.split("-")[0]


def label_set(pair: str | None = None) -> tuple:
    """The tagger's language labels (upper case) of the registry languages; of one pair, its two languages."""
    if pair is not None:
        return tuple(c.upper() for c in pair.split("-"))
    return tuple(c.upper() for c in registry())


def sentence_marks() -> str:
    """Every mark that ends a sentence in some registry language (``Engine.sentence_marks``)."""
    return _book().sentence_marks()


def cue(name: str, word: str) -> bool:
    """Is ``word`` a row of the rule-book lexicon ``name`` (``Engine.cue``: lower-cased unless the name ends ``_cs``)?"""
    return _book().cue(name, word)


def disagreements() -> list[str]:
    """Where this module's static block table and the rule book differ (a language declared in one place only): [] when
    they agree. A language with a ``script`` in ``language()`` must have a row in ``SCRIPTS`` with the same range."""
    out = []
    for code, lang in registry().items():
        if lang.block is None:
            continue
        if SCRIPTS.get(code) != lang.block:
            out.append(f"{code}: rules say {lang.block}, scripts.SCRIPTS has {SCRIPTS.get(code)}")
    return out


def mark_class(extra: str = "", dot: bool = True) -> str:
    """The inside of a regex character class: ``extra`` plus every sentence mark of the registry languages (the full stop
    ``.`` only when ``dot``). ``mark_class("!?")`` is ``\\!?\\.।`` today; a language that declares another mark adds it here."""
    import re
    marks = [c for c in sentence_marks() if dot or c != "."]
    seen = []
    for c in list(extra) + marks:
        if c not in seen:
            seen.append(c)
    return "".join(re.escape(c) for c in seen)


def lex_rows(name: str, lang: str | None = None) -> tuple:
    """The rows (surfaces, as declared) of the rule-book lexicon ``name``; with ``lang`` only those a rule file of that
    language declares (a surface two languages declare is visible to both). Unknown name: no rows."""
    E = _book()
    rows = E.lexicons.get(name, ({}, {}))[0]
    if lang is None:
        return tuple(rows)
    by = E._by_lang.get(name, ({}, {}))[0]
    return tuple(k for k in rows if k not in by or lang in by[k])


def lex_alt(name: str, lang: str | None = None) -> str:
    """The rows of ``lex_rows`` as a regex alternation (escaped, longest first)."""
    import re
    return "|".join(re.escape(r) for r in sorted(lex_rows(name, lang), key=lambda r: (-len(r), r)))


def translit_langs() -> tuple:
    """The languages whose romanised words the transliterator converts to their script (``language(translit=True)``), in
    registry order."""
    return tuple(code for code, lang in registry().items() if lang.translit)
