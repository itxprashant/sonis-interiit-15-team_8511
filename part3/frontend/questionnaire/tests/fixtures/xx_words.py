"""TEST FIXTURE, NOT A REAL LANGUAGE: the made-up words of the language "xx".

Every word is nonsense written in Kannada letters, made from a hash of a label (``xw("hours")``): the same label always gives the same
word, no label is a word of any real language on purpose, and ``xl`` gives the label's invented Latin chat spelling."""
from __future__ import annotations

import hashlib

CONS = "ಕಗಚಜತದನಪಬಮಯರಲವಸಹ"
VOW = ["", "ಾ", "ಿ", "ು", "ೆ", "ೊ"]
LAT_C = dict(zip(CONS, ["k", "g", "ch", "j", "t", "d", "n", "p", "b", "m", "y", "r", "l", "v", "s", "h"]))
LAT_V = dict(zip(VOW, ["a", "aa", "i", "u", "e", "o"]))


def _syl(label: str, n: int):
    h = hashlib.md5(label.encode()).digest()
    return [(CONS[h[2 * i] % len(CONS)], VOW[h[2 * i + 1] % len(VOW)]) for i in range(n)]


def xw(label: str, n: int = 3) -> str:
    """an invented word (n syllables) in Kannada letters"""
    return "".join(c + v for c, v in _syl(label, n))


def xl(label: str, n: int = 3) -> str:
    """the invented Latin chat spelling of the same label"""
    return "".join(LAT_C[c] + LAT_V[v] for c, v in _syl(label, n))
