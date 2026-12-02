"""Pure text predicates. No I/O, no RNG."""

from __future__ import annotations

import hashlib
import re
import unicodedata

from dataset_generation.data.harvest.const import MAX_WORDS, MIN_WORDS
from shared.preprocess import fold_native_digits

_WS = re.compile(r"\s+")
_WORD = re.compile(r"\S+")
_DIGIT = re.compile(r"\d")
_MONEY_MARK = re.compile(r"[₹$]|Rs\.?|INR|USD|EUR", re.IGNORECASE)
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}(?:\s*[AaPp][Mm])?\b")
_SLASH_DATE = re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b")
_AT = re.compile(r"@")
_PHONE = re.compile(r"\+91|\b[6-9]\d{9}\b")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_IFSC = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_UPI = re.compile(r"\b[\w.-]+@(?:ok|upi|ybl|axl|ibl)[\w]*\b", re.IGNORECASE)
_VEHICLE = re.compile(r"\b[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}\b")
_PNR = re.compile(r"\bPNR\b", re.IGNORECASE)
_FLIGHT = re.compile(r"\b[A-Z0-9]{2}\s?\d{3,4}\b")
_PIN = re.compile(r"\bPIN\b|\b\d{6}\b")

_LATIN = re.compile(r"[A-Za-z]")
_DEVA = re.compile(r"[\u0900-\u097F]")
_TAMIL = re.compile(r"[\u0B80-\u0BFF]")

_EN_FUNC = frozenset(
    ["the", "a", "an", "is", "are", "was", "were", "you", "your", "please", "account", "will", "can", "would", "should", "confirmed", "refund", "payment", "ticket", "meeting"]
)
_HI_ROMAN = frozenset(
    ["hai", "hain", "kya", "mera", "meri", "mere", "nahi", "nahin", "aap", "ka", "ke", "ki", "ho", "bhai", "yaar", "kar", "do", "raha", "rahi", "tha", "thi", "aur", "se", "mein", "main"]
)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("\u00a0", " ")


def unicode_ok(text: str) -> bool:
    """Drop replacement chars, private-use, C0 controls, noncharacters."""
    if not text or "\ufffd" in text:
        return False
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in {"Co", "Cs", "Cn"}:
            return False
        if cat == "Cc" and ch not in "\t\n\r":
            return False
        cp = ord(ch)
        if 0xFDD0 <= cp <= 0xFDEF or (cp & 0xFFFF) in {0xFFFE, 0xFFFF}:
            return False
    return True


def collapse_ws(text: str) -> str:
    return _WS.sub(" ", text.strip())


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def n_words(text: str) -> int:
    return len(words(text))


def word_count_ok(text: str) -> bool:
    n = n_words(text)
    return MIN_WORDS <= n <= MAX_WORDS


def norm_key(text: str) -> str:
    t = collapse_ws(fold_native_digits(nfc(text))).casefold()
    return t


def text_hash(text: str) -> str:
    return hashlib.sha256(norm_key(text).encode("utf-8")).hexdigest()


def script_of(text: str) -> str:
    lat = 1 if _LATIN.search(text) else 0
    de = 1 if _DEVA.search(text) else 0
    ta = 1 if _TAMIL.search(text) else 0
    if de and lat:
        return "mixed-deva-latin"
    if ta and lat:
        return "mixed-tamil-latin"
    if ta:
        return "tamil"
    if de:
        return "deva"
    return "latin"


def has_script_mix(text: str) -> bool:
    return script_of(text) in {"mixed-deva-latin", "mixed-tamil-latin"}


def has_nsw_signal(text: str) -> bool:
    t = fold_native_digits(nfc(text))
    if _DIGIT.search(t):
        return True
    if _MONEY_MARK.search(t) or _AT.search(t):
        return True
    if _CLOCK.search(t) or _SLASH_DATE.search(t):
        return True
    if has_script_mix(t):
        return True
    if latin_register(t) == "hinglish":
        return True
    if _PHONE.search(t) or _PAN.search(t) or _IFSC.search(t) or _UPI.search(t):
        return True
    if _VEHICLE.search(t) or _PNR.search(t) or _FLIGHT.search(t):
        return True
    if re.search(r"\b(?:UPI|IFSC|OTP|PNR)\b", t, re.IGNORECASE):
        return True
    return bool(_PIN.search(t) and re.search(r"\bPIN\b", t, re.IGNORECASE))


def keep_sentence(text: str) -> bool:
    t = collapse_ws(nfc(text))
    if not t or not word_count_ok(t):
        return False
    return has_nsw_signal(t)


def latin_register(text: str) -> str:
    """Split latin-only CuCom turns: en / hinglish / roman-Hindi."""
    toks = [w.strip(".,!?;:\"'()").lower() for w in words(text)]
    en = sum(1 for w in toks if w in _EN_FUNC)
    hi = sum(1 for w in toks if w in _HI_ROMAN)
    if en and hi:
        return "hinglish"
    if hi >= 2 and en == 0:
        return "roman"
    if en >= 2 and hi == 0:
        return "en"
    if hi:
        return "roman"
    return "en"


def slice_from(script: str, matrix: str, mixed: bool) -> str:
    if mixed or script.startswith("mixed-"):
        if matrix == "ta":
            return "ta-en"
        if matrix == "bho":
            return "bho"
        if matrix in {"hi", "en"}:
            return "hi-en" if matrix == "hi" or script != "latin" else "en"
        return f"{matrix}-en" if matrix != "en" else "en"
    if matrix == "bho":
        return "bho"
    if script == "latin" and matrix == "en":
        return "en"
    if script == "latin" and matrix == "hi":
        return "hi-en"
    if script == "latin" and matrix == "ta":
        return "ta-en"
    if script == "deva" and matrix == "hi":
        return "hi"
    if script == "tamil" and matrix == "ta":
        return "ta"
    return matrix


def langs_for(slice_name: str) -> tuple[str, ...]:
    if slice_name == "hi-en":
        return ("hi", "en")
    if slice_name == "ta-en":
        return ("ta", "en")
    if slice_name in {"en", "hi", "ta", "bho"}:
        return (slice_name,)
    return ()
