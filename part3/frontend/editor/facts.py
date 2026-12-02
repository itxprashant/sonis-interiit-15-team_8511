"""Bounded executable edit plans and exact, surface-independent fact records.

No labels or sentence templates enter enumeration. Grouping/operation choices
are learned by the experiment; numerical realization reuses existing primitives.
The initial lattice supports a single numerical anchor, not arbitrary documents.
"""
from __future__ import annotations

import json
import re
import unicodedata
from fractions import Fraction

from frontend.retrieval.constraints import MOD

VERSION = "source_edit_facts_v1"
OPERATIONS = ("COPY", "QUANTITY", "DIGITS", "MONEY", "ORDINAL")
POINT = {"en": "point", "hi": "दशमलव", "ta": "புள்ளி"}
CURRENCIES = {
    "INR": ("₹", "inr", "rs", "rupees", "रुपये", "ரூபாய்"),
    "USD": ("$", "usd", "dollars", "डॉलर", "டாலர்"),
    "EUR": ("€", "eur", "euros", "यूरो", "யூரோ"),
    "GBP": ("£", "gbp", "pounds", "पाउंड", "பவுண்டு"),
}
CURRENCY_NAMES = {
    "INR": {"en": "rupees", "hi": "रुपये", "ta": "ரூபாய்"},
    "USD": {"en": "dollars", "hi": "डॉलर", "ta": "டாலர்"},
    "EUR": {"en": "euros", "hi": "यूरो", "ta": "யூரோ"},
    "GBP": {"en": "pounds", "hi": "पाउंड", "ta": "பவுண்டு"},
}
SCALES = {
    1000: ("k", "thousand", "हजार", "ஆயிரம்"),
    100000: ("lakh", "lakhs", "lac", "lacs", "लाख", "லட்சம்"),
    1000000: ("mn", "million", "मिलियन", "மில்லியன்"),
    10000000: ("cr", "crore", "crores", "करोड़", "கோடி"),
}
SCALE_NAMES = {
    1000: {"en": "thousand", "hi": "हजार", "ta": "ஆயிரம்"},
    100000: {"en": "lakh", "hi": "लाख", "ta": "லட்சம்"},
    1000000: {"en": "million", "hi": "मिलियन", "ta": "மில்லியன்"},
    10000000: {"en": "crore", "hi": "करोड़", "ta": "கோடி"},
}
ORDINAL_SUFFIXES = frozenset(("st", "nd", "rd", "th", "वाँ", "वां", "वीं", "वें", "ஆவது", "வது"))
_CURRENCY = {a: c for c, aliases in CURRENCIES.items() for a in aliases}
_SCALE = {a: n for n, aliases in SCALES.items() for a in aliases}
_NUMBER = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
_GROUPED = re.compile(r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,2}(?:,[0-9]{2})*,[0-9]{3})")


def fold_digits(text):
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


def exact_number(text):
    text = fold_digits(text)
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?", text):
        raise ValueError("unsupported number syntax")
    whole, _dot, fraction = text.partition(".")
    if "," in whole and not _GROUPED.fullmatch(whole):
        raise ValueError("invalid digit grouping")
    if len(whole.replace(",", "")) > 12 or len(fraction) > 32:
        raise ValueError("number exceeds exact renderer bounds")
    return Fraction(text.replace(",", ""))


def fact(kind, value, *, currency=None):
    if kind == "identifier":
        if not isinstance(value, str) or not re.fullmatch(r"[0-9]+", value):
            raise ValueError("identifier requires an exact digit string")
        return {"kind": kind, "digits": value}
    q = Fraction(value)
    record = {"kind": kind, "numerator": q.numerator, "denominator": q.denominator}
    if kind == "money":
        if currency not in CURRENCIES:
            raise ValueError("explicit supported currency required")
        record["currency"] = currency
    elif currency is not None:
        raise ValueError("currency is only defined for money")
    if kind not in ("money", "quantity", "ordinal"):
        raise ValueError("unknown fact kind")
    return record


def key(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atoms(text):
    if not text or len(text) > 2048:
        raise ValueError("nonempty bounded source required")
    output, at = [], 0
    while at < len(text):
        c = text[at]
        if c.isspace():
            at += 1
            continue
        match = _NUMBER.match(text, at)
        if match:
            end, kind = match.end(), "number"
        elif unicodedata.category(c)[0] in "LM":
            end, kind = at+1, "word"
            while end < len(text) and unicodedata.category(text[end])[0] in "LM":
                end += 1
        else:
            end, kind = at+1, "punctuation"
        output.append({"start": at, "end": end, "text": text[at:end], "kind": kind})
        at = end
    return output


def _parsed(group):
    nums = [r for r in group if r["kind"] == "number"]
    if len(nums) != 1:
        return []
    number = nums[0]["text"]
    try:
        value = exact_number(number)
    except ValueError:
        return []
    words = [r["text"].casefold() for r in group if r["kind"] != "number"]
    if not words:
        result = [("QUANTITY", fact("quantity", value), 1, None)]
        folded = fold_digits(number)
        if re.fullmatch(r"[0-9]+", folded):
            result.append(("DIGITS", fact("identifier", folded), 1, None))
        return result
    if (len(group) == 2 and group[0]["kind"] == "number" and words[0] in ORDINAL_SUFFIXES
            and value.denominator == 1):
        return [("ORDINAL", fact("ordinal", value), 1, None)]
    scales = [_SCALE[w] for w in words if w in _SCALE]
    currencies = [_CURRENCY[w] for w in words if w in _CURRENCY]
    if len(scales) > 1 or len(currencies) > 1 or len(scales)+len(currencies) != len(words):
        return []
    # Scales follow the coefficient; a currency can precede/follow the amount.
    n_at = next(i for i, r in enumerate(group) if r["kind"] == "number")
    if any(i < n_at and r["text"].casefold() in _SCALE for i, r in enumerate(group)):
        return []
    scale = scales[0] if scales else 1
    if currencies:
        cur = currencies[0]
        return [("MONEY", fact("money", value*scale, currency=cur), scale, cur)]
    return [("QUANTITY", fact("quantity", value*scale), scale, None)]


def plans(text, lang):
    """Enumerate groups/operations using source only, never target facts/types."""
    if lang not in MOD:
        raise ValueError("unsupported reading language")
    tokens = atoms(text)
    numerals = [i for i, r in enumerate(tokens) if r["kind"] == "number"]
    if len(numerals) != 1:
        raise ValueError("initial editor supports exactly one numerical anchor")
    anchor = numerals[0]
    number = tokens[anchor]
    if anchor and tokens[anchor-1]["text"] in ("+", "-", "−", "/", ":"):
        raise ValueError("signed and compound numeric syntax is outside this editor version")
    if anchor+1 < len(tokens) and tokens[anchor+1]["text"] in ("/", ":"):
        raise ValueError("compound numeric syntax is outside this editor version")
    for neighbor in tokens[max(0, anchor-1):anchor]+tokens[anchor+1:anchor+2]:
        attached = neighbor["end"] == number["start"] or neighbor["start"] == number["end"]
        word = neighbor["text"].casefold()
        if attached and neighbor["kind"] == "word" and word not in _CURRENCY and word not in _SCALE and word not in ORDINAL_SUFFIXES:
            raise ValueError("unrecognized attached code/unit/suffix is outside this editor version")
    result = [{"operation": "COPY", "start": 0, "end": 0, "group": [0, 0], "fact": None}]
    for a in range(max(0, anchor-2), anchor+1):
        for b in range(anchor+1, min(len(tokens), anchor+3)+1):
            group = tokens[a:b]
            for op, record, scale, currency in _parsed(group):
                result.append({"operation": op, "start": group[0]["start"], "end": group[-1]["end"],
                                   "group": [a-anchor, b-anchor], "fact": record,
                                   "number": tokens[anchor]["text"], "scale": scale, "currency": currency})
    return result


def _say_number(number, lang):
    exact_number(number)  # Validate before calling the inherited cardinal tables.
    whole, dot, fractional = fold_digits(number).replace(",", "").partition(".")
    result = MOD[lang].cardinal(int(whole))
    if dot:
        result += " "+POINT[lang]+" "+" ".join(MOD[lang].cardinal(int(c)) for c in fractional)
    return result


def realize(text, lang, plan, *, style="literal"):
    """Execute only a legal source-bound plan; preserve untouched text exactly."""
    if plan not in plans(text, lang):
        raise ValueError("edit is not a legal plan for this exact source")
    if style not in ("literal", "expanded"):
        raise ValueError("unsupported realization style")
    op = plan["operation"]
    if op == "COPY":
        return text
    if op == "DIGITS":
        spoken = " ".join(MOD[lang].cardinal(int(c)) for c in plan["fact"]["digits"])
    elif op == "ORDINAL":
        spoken = MOD[lang].ordinal(plan["fact"]["numerator"])
    else:
        value = Fraction(plan["fact"]["numerator"], plan["fact"]["denominator"])
        if style == "expanded" and value.denominator == 1 and value < 10**12:
            spoken = MOD[lang].cardinal(value.numerator)
        else:
            spoken = _say_number(plan["number"], lang)
            if plan["scale"] != 1:
                spoken += " "+SCALE_NAMES[plan["scale"]][lang]
        if op == "MONEY":
            spoken += " "+CURRENCY_NAMES[plan["currency"]][lang]
    return text[:plan["start"]]+spoken+text[plan["end"]:]


def transform_record(record, relation):
    """Known effect of a constructed mutation, applicable to wrong plans too."""
    if record is None:
        return None
    kind = relation["kind"]
    if kind == "value":
        if record["kind"] == "identifier":
            # Decimal money probes have no digit-only alternative.
            return dict(record, digits=relation["after_digits"])
        q = Fraction(record["numerator"], record["denominator"])*Fraction(relation["ratio"])
        return fact(record["kind"], q, currency=record.get("currency"))
    if kind == "leading_zero":
        return dict(record, digits="0"+record["digits"]) if record["kind"] == "identifier" else dict(record)
    if kind == "context":
        if record["kind"] == "identifier":
            return fact("quantity", int(record["digits"]))
        if record["kind"] == "quantity":
            return fact("identifier", relation["digits"])
        return dict(record)
    raise ValueError("unsupported mechanical relation")


def transform_operation(operation, relation):
    if relation["kind"] == "context":
        return {"QUANTITY": "DIGITS", "DIGITS": "QUANTITY"}.get(operation, operation)
    return operation


def projection_ids(left, right, relation, *, operations=False):
    """Align probability masses on facts/edits; never on rendered strings."""
    def signature(p, transformed):
        if operations:
            op = transform_operation(p["operation"], relation) if transformed else p["operation"]
            return key([op, p["group"]])
        return key(transform_record(p["fact"], relation) if transformed else p["fact"])
    a, b = [signature(p, True) for p in left], [signature(p, False) for p in right]
    categories = sorted(set(a+b))
    index = {v: i for i, v in enumerate(categories)}
    return [index[v] for v in a], [index[v] for v in b], len(categories)
