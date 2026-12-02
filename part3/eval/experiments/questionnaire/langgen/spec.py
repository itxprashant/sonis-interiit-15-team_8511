"""What the language builder knows about a language before it asks anything: Unicode facts and names, nothing about how
the language says numbers, dates or amounts (that comes from the answers).

    LANGS["kn"] -> Lang(code="kn", name="Kannada", script="Kannada", block=(0x0C80, 0x0CFF), digit_zero=0x0CE6)
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Lang:
    code: str                  # ISO 639-1
    name: str                  # the language's English name
    script: str                # the script's English name
    block: tuple               # the script's Unicode block (first, last)
    digit_zero: int            # the code point of the script's digit zero
    family: str = ""           # the top-level language family (Glottolog), for borrowing.py: metadata, never a rule

    @property
    def pair(self) -> str:
        return f"{self.code}-en"

    @property
    def pair_name(self) -> str:
        return f"{self.name}–English"

    @property
    def letters(self) -> re.Pattern:
        return re.compile(f"[{chr(self.block[0])}-{chr(self.block[1])}]")

    def share(self, text: str) -> float:
        """the share of the letters of ``text`` in the language's script"""
        letters = [c for c in text if c.isalpha() or "ऀ" <= c <= "෿"]
        if not letters:
            return 0.0
        lo, hi = self.block
        return sum(lo <= ord(c) <= hi for c in letters) / len(letters)


LANGS = {
    "hi": Lang("hi", "Hindi", "Devanagari", (0x0900, 0x097F), 0x0966, family="Indo-European"),
    "ta": Lang("ta", "Tamil", "Tamil", (0x0B80, 0x0BFF), 0x0BE6, family="Dravidian"),
    "te": Lang("te", "Telugu", "Telugu", (0x0C00, 0x0C7F), 0x0C66, family="Dravidian"),
    "kn": Lang("kn", "Kannada", "Kannada", (0x0C80, 0x0CFF), 0x0CE6, family="Dravidian"),
    "bn": Lang("bn", "Bengali", "Bengali", (0x0980, 0x09FF), 0x09E6, family="Indo-European"),
    "mr": Lang("mr", "Marathi", "Devanagari", (0x0900, 0x097F), 0x0966, family="Indo-European"),
    "ml": Lang("ml", "Malayalam", "Malayalam", (0x0D00, 0x0D7F), 0x0D66, family="Dravidian"),
    "bho": Lang("bho", "Bhojpuri", "Devanagari", (0x0900, 0x097F), 0x0966, family="Indo-European"),   # ISO 639-3 (no 639-1 code)
    "gu": Lang("gu", "Gujarati", "Gujarati", (0x0A80, 0x0AFF), 0x0AE6, family="Indo-European"),
}
