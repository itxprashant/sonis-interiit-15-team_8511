"""Opt-in literal expansion for MONEY spans with already written native words.

This is a conservative candidate generator, not a semantic verifier. It copies
native words and reuses the incumbent cardinal tables. It never infers currency
or scale, converts decimals through floats, or repairs ambiguous punctuation.
Unsupported inputs return None for an explicitly evaluated fallback policy.
"""
from __future__ import annotations

import re
import unicodedata

from frontend.common.reading import languages

MOD = {code: L.numbers for code, L in languages.LANGUAGES.items()}

SOURCE_READER_VERSION = "native_money_literal_v1"
NUMBER = re.compile(r"[0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?")
GROUPED = re.compile(r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,2}(?:,[0-9]{2})*,[0-9]{3})")
SCRIPT = {L.code: L.script for L in languages.NATIVE}
POINT = {L.code: L.words.decimal_point for L in languages.NATIVE}
# Periods belong only inside decimal tokens. Even a final full stop abstains:
# accepting it could silently leave a native abbreviation unexpanded.
PUNCTUATION = frozenset(",;!?()[]{}\"'“”‘’।")


def _number(surface, lang):
    whole, dot, fractional = surface.partition(".")
    if "," in whole and not GROUPED.fullmatch(whole):
        return None
    digits = whole.replace(",", "")
    if len(digits) > 12 or (len(digits) > 1 and digits.startswith("0")) or len(fractional) > 32:
        return None
    value = MOD[lang].cardinal(int(digits))
    if dot:
        value += " " + POINT[lang] + " " + " ".join(MOD[lang].cardinal(int(c)) for c in fractional)
    return value


def read_source_numbers(row):
    """Return a literal candidate or abstain; no labels, context or examples used.

    Requires MONEY, Hindi/Tamil, at least one numeral and one native word. Every
    word must have at least two base letters in the requested script; this also
    abstains on some legitimate short words. Signs, currency symbols, Latin
    abbreviations, leading zeros and malformed grouping are outside this version.
    Source word spellings and combining marks are copied without normalization.
    """
    lang = row["lang"]
    if row["tag"] != "MONEY" or lang not in SCRIPT:
        return None
    source = row["orig"]
    if len(source) > 512:
        return None
    source = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in source)
    if re.search(r"[0-9],\s+[0-9]", source):
        return None  # e.g. 16, 842 could be a list or a broken thousands group
    low, high = SCRIPT[lang]
    parts, numbers, words, at = [], 0, 0, 0
    while at < len(source):
        char = source[at]
        if char.isspace() or char in PUNCTUATION:
            # A leftover comma next to a digit was not valid grouping.
            if char == "," and at + 1 < len(source) and source[at + 1].isdecimal():
                return None
            parts.append(char)
            at += 1
        elif char.isdecimal():
            match = NUMBER.match(source, at)
            spoken = _number(match[0], lang)
            if spoken is None:
                return None
            parts.append(" " + spoken + " ")
            numbers += 1
            at = match.end()
        elif unicodedata.category(char).startswith("L"):
            end, letters = at, 0
            while end < len(source) and unicodedata.category(source[end])[0] in "LM":
                current = source[end]
                if not low <= ord(current) <= high:
                    return None
                letters += unicodedata.category(current).startswith("L")
                end += 1
            if letters < 2:
                return None
            parts.append(source[at:end])
            words += 1
            at = end
        else:
            return None
    if not numbers or not words:
        return None
    reading = " ".join("".join(parts).split())
    return reading if len(reading.split()) <= 60 else None
