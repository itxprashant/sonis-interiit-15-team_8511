"""Regex coarse tagger. Deterministic, no WFST weights, not gold."""

from __future__ import annotations

import re
from re import Pattern

from dataset_generation.data.harvest.const import NSW_PRIORITY
from dataset_generation.data.harvest.text import n_words, nfc, script_of, slice_from
from shared.preprocess import fold_native_digits

# Specific patterns first. Each is (class, bucket, regex).
_RULES: tuple[tuple[str, str, Pattern[str]], ...] = (
    ("MONEY", "money", re.compile(r"(?:₹|Rs\.?|INR|USD|EUR|\$)\s*[\d,]+(?:\.\d+)?(?:\s*(?:cr|crore|lakh|k|m))?", re.IGNORECASE)),
    ("MONEY", "money", re.compile(r"\b[\d,]+(?:\.\d+)?\s*(?:rupees?|₹|Rs\.?|INR|crore|cr|lakh|paise)\b", re.IGNORECASE)),
    ("TELEPHONE", "phone", re.compile(r"\+91[\s-]?\d{5}[\s-]?\d{5}|\+91[\s-]?\d{10}|\b[6-9]\d{9}\b")),
    ("IDENTIFIER", "id", re.compile(r"\b[\w.-]+@(?:ok|upi|ybl|axl|ibl)[\w]*\b", re.IGNORECASE)),
    ("IDENTIFIER", "id", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("IDENTIFIER", "id", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    ("IDENTIFIER", "id", re.compile(r"\b[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}\b")),
    ("IDENTIFIER", "id", re.compile(r"\bPNR\s*\d{3,10}\b", re.IGNORECASE)),
    ("ELECTRONIC", "electronic", re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")),
    ("ELECTRONIC", "electronic", re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)),
    ("DATE", "date", re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")),
    ("DATE", "date", re.compile(r"\b\d{1,2}/\d{1,2}\b")),
    (
        "DATE",
        "date",
        re.compile(
            r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
            r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
            r"(?:\s+\d{2,4})?\b",
            re.IGNORECASE,
        ),
    ),
    ("TIME", "time", re.compile(r"\b\d{1,2}:\d{2}(?:\s*[AaPp][Mm])?\b")),
    ("TIME", "time", re.compile(r"\b\d{1,2}\s*[AaPp][Mm]\b")),
    ("YEAR", "year", re.compile(r"\b(?:19|20)\d{2}\b")),
    ("SCORE", "score", re.compile(r"\b\d{1,3}/\d{1,2}\b")),
    ("RANGE", "range", re.compile(r"\b(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}\b")),
    ("RANGE", "range", re.compile(r"\b\d+\s*[-–—]\s*\d+\s*(?:km|kg|hrs?|hours?|min)?\b", re.IGNORECASE)),
    ("MEASURE", "measure", re.compile(r"\b\d+(?:\.\d+)?\s*(?:km|kg|g|mg|ml|l|cm|mm|hrs?|min|°C|celsius)\b", re.IGNORECASE)),
    ("ORDINAL", "ordinal", re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)),
    ("ORDINAL", "ordinal", re.compile(r"\b\d+\s*(?:आं|वां|वीं|वें|ஆம்|ஆம்)\b")),
    ("FRACTION", "cardinal", re.compile(r"\b\d+/\d+\b")),
    ("DECIMAL", "cardinal", re.compile(r"\b\d+\.\d+\b")),
    ("DIGIT", "id", re.compile(r"\b\d{4,6}\b")),
    ("CARDINAL", "cardinal", re.compile(r"\b\d{1,3}(?:,\d{2,3})+\b|\b\d+\b")),
    ("ROMAN", "cardinal", re.compile(r"\b[IVXLCM]{2,}\b")),
    ("LETTERS", "letters", re.compile(r"\b(?:OTP|PNR|IFSC|UPI|PIN|ID|STD)\b")),
    ("ABBREVIATION", "letters", re.compile(r"\b(?:Dr|Mr|Mrs|Ms|डॉ|திரு|திருமதி)\.?\b")),
)


def _spans(text: str) -> list[dict]:
    folded = fold_native_digits(nfc(text))
    taken = [False] * (len(folded) + 1)
    out: list[dict] = []
    for cls, bucket, pat in _RULES:
        for m in pat.finditer(folded):
            a, b = m.start(), m.end()
            if a >= b:
                continue
            if any(taken[i] for i in range(a, b)):
                continue
            surface = text[a:b] if b <= len(text) else folded[a:b]
            if surface != text[a:b] and b <= len(text):
                surface = text[a:b]
            elif b > len(text):
                surface = folded[a:b]
            out.append(
                {
                    "start": a,
                    "end": min(b, len(text)),
                    "surface": text[a : min(b, len(text))] if b <= len(text) else surface,
                    "class": cls,
                    "bucket": bucket,
                }
            )
            for i in range(a, b):
                if i < len(taken):
                    taken[i] = True
    out.sort(key=lambda s: (s["start"], -(s["end"] - s["start"])))
    return out


def coarse_tag(
    text: str,
    *,
    matrix_hint: str,
    slice_hint: str | None = None,
    name_source: bool = False,
) -> dict:
    t = nfc(text)
    spans = _spans(t)
    classes = []
    seen_c: set[str] = set()
    buckets = []
    seen_b: set[str] = set()
    for sp in spans:
        if sp["class"] not in seen_c:
            classes.append(sp["class"])
            seen_c.add(sp["class"])
        if sp["bucket"] not in seen_b:
            buckets.append(sp["bucket"])
            seen_b.add(sp["bucket"])
    script = script_of(t)
    mixed = script.startswith("mixed-")
    matrix = matrix_hint
    sl = slice_hint or slice_from(script, matrix, mixed)
    if name_source and "name" not in seen_b:
        buckets.append("name")
    if not buckets:
        buckets = ["mix-only"]
    primary = next((b for b in NSW_PRIORITY if b in buckets), "mix-only")
    return {
        "slice": sl,
        "script": script,
        "matrix_lang": matrix,
        "nsw_buckets": buckets,
        "primary_nsw_bucket": primary,
        "coarse_classes": classes,
        "coarse_spans": spans,
        "n_words": n_words(t),
    }
