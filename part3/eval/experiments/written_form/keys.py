"""Coarse sound keys so a recogniser's word can be matched to a target in either script (no model, CPU).

``native_key`` maps Devanagari or Tamil to a few Latin letters per sound class (aspiration, length, retroflex/dental,
nasal choice and the anusvara/virama spelling variants fold together; a final schwa or Tamil enunciative ``u`` drops).
``latin_key`` lowercases letters and folds doubles. Keys are only compared within one script: a recogniser's native
token against the target's native candidate spellings, its Latin token against the English word.
"""
from __future__ import annotations

import re
import unicodedata
from functools import cache, lru_cache

_DEV_CONS = {"क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "n", "च": "c", "छ": "c", "ज": "j", "झ": "j", "ञ": "n",
             "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ण": "n", "त": "t", "थ": "t", "द": "d", "ध": "d", "न": "n",
             "प": "p", "फ": "f", "ब": "b", "भ": "b", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "s",
             "ष": "s", "स": "s", "ह": "h", "ळ": "l",
             "क\u093c": "k", "ख\u093c": "k", "ग\u093c": "g", "ज\u093c": "j", "ड\u093c": "r", "ढ\u093c": "r",
             "फ\u093c": "f", "य\u093c": "y"}
_DEV_VOW = {"अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "r", "ए": "e", "ऐ": "e", "ओ": "o",
            "औ": "o", "ऑ": "o", "ऍ": "e"}
_DEV_SIGN = {"ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "r", "े": "e", "ै": "e", "ो": "o", "ौ": "o",
             "ॉ": "o", "ॅ": "e"}
_TA_CONS = {"க": "k", "ங": "n", "ச": "c", "ஞ": "n", "ட": "t", "ண": "n", "த": "t", "ந": "n", "ப": "p", "ம": "m",
            "ய": "y", "ர": "r", "ல": "l", "வ": "v", "ழ": "l", "ள": "l", "ற": "r", "ன": "n", "ஜ": "j", "ஷ": "s",
            "ஸ": "s", "ஹ": "h"}
_TA_VOW = {"அ": "a", "ஆ": "a", "இ": "i", "ஈ": "i", "உ": "u", "ஊ": "u", "எ": "e", "ஏ": "e", "ஐ": "e", "ஒ": "o",
           "ஓ": "o", "ஔ": "o"}
_TA_SIGN = {"ா": "a", "ி": "i", "ீ": "i", "ு": "u", "ூ": "u", "ெ": "e", "ே": "e", "ை": "e", "ொ": "o", "ோ": "o",
            "ௌ": "o"}


def _decompose_nukta(s: str) -> str:
    return unicodedata.normalize("NFC", s)


@cache
def native_key(word: str) -> str:
    """Devanagari / Tamil word -> coarse key ('पेमेंट' and 'पेमेन्ट' -> 'pement'; 'பேமென்ட்' -> 'pement')."""
    s = _decompose_nukta(word)
    out, i = [], 0
    while i < len(s):
        c = s[i]
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if c == "ஃ" and nxt == "ப":
            out.append("f"); i += 2
            if i < len(s) and s[i] in _TA_SIGN:
                out.append(_TA_SIGN[s[i]]); i += 1
            elif i < len(s) and s[i] == "்":
                i += 1
            else:
                out.append("a")
            continue
        inherent = "a"
        if c + nxt in _DEV_CONS and len(c + nxt) == 2:
            cons, i, inherent = _DEV_CONS[c + nxt], i + 2, ""
        elif c in _DEV_CONS:
            cons, i, inherent = _DEV_CONS[c], i + 1, ""        # Hindi drops most schwas: the key keeps written vowels only
        elif c in _TA_CONS:
            cons, i = _TA_CONS[c], i + 1
        else:
            cons = None
        if cons is not None:
            out.append(cons)
            if i < len(s) and s[i] in _DEV_SIGN:
                out.append(_DEV_SIGN[s[i]]); i += 1
            elif i < len(s) and s[i] in _TA_SIGN:
                out.append(_TA_SIGN[s[i]]); i += 1
            elif i < len(s) and s[i] in ("्", "்"):
                i += 1
            else:
                out.append(inherent)
            continue
        if c in _DEV_VOW:
            out.append(_DEV_VOW[c])
        elif c in _TA_VOW:
            out.append(_TA_VOW[c])
        elif c in "ंँ":
            out.append("n")
        elif c == "ः":
            out.append("h")
        i += 1
    k = re.sub(r"(.)\1+", r"\1", "".join(out))
    k = re.sub(r"(?<=.)[au]$", "", k)
    # within-word voicing folds: Tamil script does not write it, Hindi loan spellings vary
    return k.translate(str.maketrans("gdbjf", "ktpcp")) if k else k


@cache
def latin_key(word: str) -> str:
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[^a-z]", "", word.lower()))


@lru_cache(maxsize=1 << 20)
def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similar(a: str, b: str, threshold: float) -> bool:
    if not a or not b:
        return False
    if min(len(a), len(b)) <= 3:
        return a == b
    return 1 - lev(a, b) / max(len(a), len(b)) >= threshold
