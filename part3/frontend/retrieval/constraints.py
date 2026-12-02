"""Conservative checks, not a universal meaning oracle.

Direct numeral and source-word readings can be verified from explicit atoms.
Time/date idioms, scale changes and unfamiliar units remain unknown rather than
being rejected just for differing from the hand-written renderer. A production
policy must abstain on unknown checks unless separately calibrated and reviewed.
"""
from __future__ import annotations

import re
import unicodedata

from frontend.common.reading.verbalisers import english, hindi, tamil

MOD = {"en": english, "hi": hindi, "ta": tamil}
CONSTRAINT_VERSION = "literal_guard_v2"


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if unicodedata.category(c)[0] in "LMN")


def digit_sequence(reading, lang):
    """Decode only fully recognized digit words; unfamiliar/grouped forms abstain.

    Punctuation separates words, never joins them. English double/triple applies
    to exactly the following digit. No substring matching or guessed synonyms.
    """
    chars = []
    for c in unicodedata.normalize("NFKC", reading).casefold():
        kind = unicodedata.category(c)[0]
        if c.isspace() or kind == "P":
            chars.append(" ")
        elif kind in "LM":
            chars.append(c)
        else:
            return None
    tokens = "".join(chars).split()
    atoms = {norm(MOD[lang].cardinal(i)): str(i) for i in range(10)}
    repeats = {"double": 2, "triple": 3} if lang == "en" else {}
    digits, i = [], 0
    while i < len(tokens):
        repeat = repeats.get(tokens[i], 1)
        if tokens[i] in repeats:
            i += 1
        if i == len(tokens) or norm(tokens[i]) not in atoms:
            return None
        digits.append(atoms[norm(tokens[i])] * repeat)
        i += 1
    return "".join(digits) if digits else None


def number_atoms(surface, lang, cardinal_only=False):
    """Literal-source atoms. No inferred scale, currency or external quantity."""
    module = MOD[lang]
    raw = "".join(str(unicodedata.digit(c)) if c.isdecimal() else c for c in surface)
    if not re.fullmatch(r"\d+(?:,\d+)*(?:\.\d+)?", raw):
        return []
    integer = raw.split(".")[0]
    if "," in integer and not re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3})", integer):
        return []  # malformed grouping could instead be a list or decimal comma
    plain = raw.replace(",", "")
    choices = []
    if "." not in plain:
        if len(plain) < 13 and not (len(plain) > 1 and plain[0] == "0"):
            n = int(plain)
            choices.append(module.cardinal(n))
            if not cardinal_only:
                choices.append(module.ordinal(n))
            if not cardinal_only and 1000 <= n <= 2099:
                y = module.year(n) if hasattr(module, "year") else module.cardinal(n)
                choices.extend(y if isinstance(y, list) else [y])
        digits = " ".join(module.cardinal(int(c)) for c in plain)
        if not cardinal_only:
            choices.append(digits)
    else:
        whole, fractional = plain.split(".")
        if len(whole) < 13:
            point = {"en": "point", "hi": "दशमलव", "ta": "புள்ளி"}[lang]
            choices.append(module.cardinal(int(whole)) + " " + point + " " + " ".join(module.cardinal(int(c)) for c in fractional))
            if len(fractional) <= 2:
                try:
                    choices.extend(module.quantity(float(plain)))
                except (ValueError, KeyError, IndexError):
                    pass
    return list(dict.fromkeys(choices))


def check_reading(row, reading):
    flags = []
    if not reading.strip():
        return {"status": "reject", "reasons": ["empty"]}
    if any(c.isnumeric() for c in reading):
        return {"status": "reject", "reasons": ["unexpanded_digits"]}
    if row["pair"] == "ta-en" and re.search("[ऀ-ॿ]", reading):
        return {"status": "reject", "reasons": ["wrong_script"]}
    if row["pair"] == "hi-en" and re.search("[஀-௿]", reading):
        return {"status": "reject", "reasons": ["wrong_script"]}
    if len(reading.split()) > 60 or "\n" in reading:
        return {"status": "reject", "reasons": ["non_span_response"]}
    surface = row["orig"]
    numbers = re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", surface)
    normalized = norm(reading)
    at = 0
    for s in numbers:
        opts = number_atoms(s, row["lang"])
        found = [(normalized.find(norm(x), at), len(norm(x))) for x in opts]
        found = [(i, n) for i, n in found if i >= at]
        if not found:
            flags.append("number_not_verified")
            break
        i, n = min(found, key=lambda x: (x[0], -x[1]))
        at = i + n
    # A leading-zero phone/code has one unambiguous, order-sensitive digit path.
    if row["tag"] == "PHONE" and re.fullmatch(r"[\d\s()+-]+", surface):
        digits = "".join(str(unicodedata.decimal(c)) for c in surface if c.isdecimal())
        decoded = digit_sequence(reading, row["lang"])
        if digits and decoded is not None:
            if decoded == digits:
                return {"status": "pass", "reasons": ["exact_ordered_digits"]}
            return {"status": "reject", "reasons": ["ordered_digits_changed"]}
        # Unrecognized grouped readings can be legitimate; do not guess a value.
        return {"status": "unknown", "reasons": ["phone_requires_grouped_reading_check"]}
    words = " ".join(re.findall(r"[^\W\d_]+", surface, flags=re.UNICODE))
    if words or re.search(r"[₹$€£%/:+-]", surface):
        flags.append("units_scales_suffixes_or_structure_need_verification")
    if not numbers:
        flags.append("no_numeric_anchor")
    literal = "".join(str(unicodedata.digit(c)) if c.isdecimal() else c for c in surface.strip())
    if not flags and len(numbers) == 1 and row["tag"] == "CARDINAL" and re.fullmatch(r"\d+(?:,\d+)*(?:\.\d+)?", literal):
        atoms = number_atoms(literal, row["lang"], cardinal_only=True)
        if normalized in {norm(x) for x in atoms}:
            return {"status": "pass", "reasons": ["source_number_atom"]}
    return {"status": "unknown", "reasons": flags or ["unverified_extra_words"]}
