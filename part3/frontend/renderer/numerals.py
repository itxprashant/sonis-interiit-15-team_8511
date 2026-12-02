"""One face over the number cores of the languages (E5): ``cardinal quantity ordinal digit digits`` and, where the core
has them, ``year`` and ``daypart``, whatever the module is called and however it stores its digit words.

    n = engine().numerals("hi")         # reads ``numerals("...")`` of rules/hi/language.star
    n.cardinal(21)                      # 'इक्कीस'
    n.digit(7)                          # 'सात'     (the word a code says for the digit 7)
    n.digits("742")                     # 'सात चार दो'
    n.plus                              # 'प्लस'     (the language's ``plus`` term)

The verbalisers (``frontend/common/reading/verbalisers/*.py``, generated cores) are read, never edited. A function the core
lacks is None, not an error: ``n.has("year")``.
"""
from __future__ import annotations

import importlib

FUNCTIONS = ("cardinal", "quantity", "ordinal", "digits", "year", "daypart", "point_digits")
DIGIT_TABLES = ("DIGIT", "NUM", "ONES")           # tamil.DIGIT, hindi.NUM / telugu.NUM / generated T["num"], english.ONES


class Numerals:
    def __init__(self, code: str, module, plus: str | None = None):
        self.code, self.module, self.plus = code, module, plus
        for name in FUNCTIONS:
            setattr(self, name, getattr(module, name, None))
        self._digits = next((getattr(module, t) for t in DIGIT_TABLES if hasattr(module, t)), None)
        if self._digits is None:
            raise ValueError(f"{code}: {module.__name__} has none of {DIGIT_TABLES}")

    def digit(self, d) -> str:
        """The word for the single digit ``d`` (0 to 9)."""
        d = int(d)
        return self._digits[d]

    def has(self, name: str) -> bool:
        return getattr(self, name, None) is not None


def for_language(E, code: str) -> Numerals:
    module = E.languages[code].get("numerals")
    if not module:
        raise KeyError(f"{code}: language.star declares no numerals(...)")
    return Numerals(code, importlib.import_module(module), E.languages[code]["terms"].get("plus"))
