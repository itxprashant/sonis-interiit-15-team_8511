"""Question formats (the prompts) and the answer parser.

Instance questions ask about one written form; the answer is a meaning (fact fields) and the spoken words.

    I0  bare           the written form only
    I1  context        + the reply it appears in, the form marked «»
    I2  guided         + what a good answer keeps (every value; numbers as words; the reading language's script)
    I3  guided+shots   + three worked examples from the OTHER family (format only, no content of this family)
    P   probe          a designed, language-neutral written form with no context (same wording as I2 otherwise)
    I4  written-only   I1 + read only what the written form shows (no part of the day, am/pm or detail it does not
                       show; for money, the currency is said), standard spelling, the reading language's script
    I5  seeded         I4 + four approved answers of the SAME family and language (simulating native-approved seed
                       answers fed back into later questions; drawn from other replies)

Rule questions (R) ask for a template for one case of a family (``rules.py``).
"""
from __future__ import annotations

import json
import re

PAIR_NAME = {"hi-en": "Hindi–English (Hinglish)", "ta-en": "Tamil–English (Tanglish)", "te-en": "Telugu–English (Tenglish)"}
SCRIPT = {"hi": "Hindi, written in Devanagari script", "ta": "Tamil, written in Tamil script",
          "en": "English, written in Latin letters", "te": "Telugu, written in Telugu script"}
SCHEMA = {
    "time": '{"kind": "time" | "date" | "duration" | "other", "hour": <int as written or null>, '
            '"minute": <int or null>, "period": "am" | "pm" | null, "spoken": "<the words>"}',
    "amount": '{"kind": "money" | "other", "value": "<the number as written, digits only, e.g. 2.5 or 120000>", '
              '"scale": "none" | "thousand" | "lakh" | "crore" | "million" | "billion", '
              '"currency": "<ISO code such as INR or USD, or none>", "spoken": "<the words>"}',
}
GUIDE = ("A good answer says it the way a native bilingual speaker would say it aloud in this reply. Write every number as "
         "words, never digits or symbols. Keep every value: the hour and minutes (and morning/evening if the text says "
         "it), or the amount, its scale (thousand, lakh, crore ...) and its currency.")
SHOTS = {
    # examples of the OTHER family, so a time question sees money examples and vice versa (format only)
    "time": [("₹2,500", "hi", ('{"kind": "money", "value": "2500", "scale": "none", "currency": "INR", '
              '"spoken": "दो हज़ार पाँच सौ रुपये"}')),
             ("Rs 3 lakh", "en", ('{"kind": "money", "value": "3", "scale": "lakh", "currency": "INR", '
              '"spoken": "three lakh rupees"}')),
             ("₹450", "ta", ('{"kind": "money", "value": "450", "scale": "none", "currency": "INR", '
              '"spoken": "நானூற்று ஐம்பது ரூபாய்"}'))],
    "amount": [("7:15", "hi", '{"kind": "time", "hour": 7, "minute": 15, "period": null, "spoken": "सवा सात बजे"}'),
               ("10 am", "en", '{"kind": "time", "hour": 10, "minute": 0, "period": "am", "spoken": "ten a m"}'),
               ("6 மணிக்கு", "ta", ('{"kind": "time", "hour": 6, "minute": 0, "period": null, '
                '"spoken": "ஆறு மணிக்கு"}'))],
}
WHAT = {"time": "a time or date", "amount": "an amount of money"}
WRITTEN_ONLY = {
    "time": ("Read only what the written form shows: do not add a part of the day (morning, evening ...), am/pm, or any "
             "other detail that is not written in it, even if the reply suggests it."),
    "amount": ("Read only what the written form shows, but always say the currency (the reply is about money; say "
               "rupees if no other currency is written)."),
}
SPELL = ("Use the standard spelling of every word in {script}; write every number as words, never digits or symbols. "
         "Keep every written value.")


def mark(text: str, surface: str) -> str:
    i = text.find(surface)
    return text if i < 0 else text[:i] + "«" + surface + "»" + text[i + len(surface):]


def instance(fmt: str, family: str, pair: str, lang: str, surface: str, text: str | None = None, seeds=None) -> str:
    lines = [f"You are helping build the speech front end of a {PAIR_NAME[pair]} voice agent."]
    if fmt in ("I1", "I2", "I3", "I4", "I5") and text:
        lines += [f"An agent reply contains the written form «{surface}»:", "", mark(text, surface), ""]
        lines.append(f"In this reply, «{surface}» is {WHAT[family]}. How is it said aloud?")
    else:
        lines.append(f"A reply contains the written form «{surface}», which is {WHAT[family]}. How is it said aloud?")
    lines.append(f"Give the spoken words in {SCRIPT[lang]}.")
    if fmt in ("I2", "I3", "P"):
        lines.append(GUIDE)
    if fmt in ("I4", "I5"):
        lines.append(WRITTEN_ONLY[family])
        lines.append(SPELL.format(script=SCRIPT[lang].split(", written in ")[1]))
    if fmt == "I5" and seeds:
        lines.append("Approved answers for other replies:")
        for sv, sa in seeds:
            lines.append(f"  «{sv}» -> {sa}")
    if fmt == "I3":
        lines.append("Examples of the answer format (for a different kind of written form):")
        for s, l, a in SHOTS[family]:
            lines.append(f"  «{s}» in {SCRIPT[l].split(',')[0]} -> {a}")
    lines.append("Answer with one JSON object only, no other text:")
    lines.append(SCHEMA[family])
    return "\n".join(lines)


_JSON = re.compile(r"\{.*\}", re.DOTALL)


def parse(raw: str):
    """The first JSON object in a model's answer -> dict, or None."""
    if not raw:
        return None
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    m = _JSON.search(raw)
    if not m:
        return None
    s = m.group()
    for cut in range(len(s), 0, -1):
        if s[cut - 1] != "}":
            continue
        try:
            obj = json.loads(s[:cut])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def meaning(family: str, obj: dict):
    """Answer object -> (kind, meaning dict for core.normalise_fact, spoken)."""
    if not isinstance(obj, dict):
        return None, None, None
    kind = str(obj.get("kind") or "").lower()
    spoken = obj.get("spoken")
    spoken = spoken if isinstance(spoken, str) else None
    if family == "time":
        return kind, {"h": obj.get("hour"), "m": obj.get("minute") or 0, "ap": obj.get("period")}, spoken
    sc = obj.get("scale")
    return kind, {"v": obj.get("value"), "scale": None if sc in (None, "none") else sc,
                  "cur": None if obj.get("currency") in (None, "none") else obj.get("currency")}, spoken
