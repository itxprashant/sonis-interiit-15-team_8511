"""Rule questions (format R): one question per case of a family; the answer is a template with placeholders, plus
exceptions. The question's condition becomes the case's condition, so the question-to-rule map is the question itself.

    records(pair, lang) -> prompt records;  cases(family, lang, answers) -> case list for Pack.cases

Placeholders map to number atoms: {hour} card(h12), {next_hour} card(nh), {minute} card(m), {hour24} card(h),
{number} qty(v) (idiomatic: ढाई for 2.5), {decimal} dec(v), {amount} card(full).
"""
from __future__ import annotations

import re

from eval.experiments.questionnaire.prompts import PAIR_NAME, SCRIPT, parse
from frontend.questionnaire.spoken import words

PLACEHOLDER = {"hour": ("atom", "card", "h12"), "next_hour": ("atom", "card", "nh"), "minute": ("atom", "card", "m"),
               "hour24": ("atom", "card", "h"), "number": ("atom", "qty", "v"), "decimal": ("atom", "dec", "v"),
               "amount": ("atom", "card", "full")}
# id, family, condition (core predicate), what it covers, placeholders offered
QUESTIONS = [
    ("time.hour", "time", "m==0 & ap none", "a whole hour with no am/pm, written like 4:00 or 7:00", ["hour"]),
    ("time.half", "time", "m==30 & ap none", "half past an hour, written like 4:30 or 9:30", ["hour", "next_hour"]),
    ("time.qpast", "time", "m==15 & ap none", "a quarter past, written like 6:15", ["hour", "next_hour", "minute"]),
    ("time.qto", "time", "m==45 & ap none", "a quarter to, written like 8:45", ["hour", "next_hour", "minute"]),
    ("time.min", "time", "m not in q0 & ap none", "any other minutes, written like 4:20 or 10:05", ["hour", "minute"]),
    ("time.am", "time", "ap==am & m==0", "a whole hour in the morning written with am, like 9 am", ["hour"]),
    ("time.am_min", "time", "ap==am & m not in q0", "a morning time with minutes and am, like 9:20 am", ["hour", "minute"]),
    ("time.pm", "time", "ap==pm & m==0", "a whole hour after noon written with pm, like 5 pm", ["hour"]),
    ("time.pm_min", "time", "ap==pm & m not in q0", "an afternoon or evening time with minutes and pm, like 5:20 pm",
     ["hour", "minute"]),
    ("time.24", "time", "h>12", "a 24-hour clock time, like 16:30 or 21:00", ["hour", "hour24", "minute"]),
    ("amount.rupees", "amount", "scale==None & cur==INR & v int", "rupees written in digits, like ₹500 or ₹1,20,000",
     ["amount"]),
    ("amount.paise", "amount", "scale==None & cur==INR & v frac", "rupees with paise, like ₹99.50", ["decimal"]),
    ("amount.lakh", "amount", "scale==lakh & cur==INR", "an amount in lakh, like ₹2.5 lakh or ₹75 lakh",
     ["number", "decimal", "amount"]),
    ("amount.crore", "amount", "scale==crore & cur==INR", "an amount in crore, like ₹1.5 crore or ₹3 crore",
     ["number", "decimal", "amount"]),
    ("amount.k", "amount", "scale==thousand & cur==INR", "thousands written with k, like ₹10k", ["number", "amount"]),
    ("amount.dollar", "amount", "cur==USD & scale==None", "dollars, like $120", ["amount"]),
]
HOURS_NOTE = ("If the words change with the hour (for example a different word for afternoon, evening and night), give "
              "one template per group of hours.")


def prompt(q, pair, lang):
    qid, fam, _cond, what, ph = q
    lines = [f"You are helping build the speech front end of a {PAIR_NAME[pair]} voice agent.",
             f"How does a native bilingual speaker say {what} aloud, in {SCRIPT[lang]}?",
             "Answer with a template: the spoken words, with these placeholders where a number goes: "
             + ", ".join("{" + p + "}" for p in ph) + " (" + "; ".join(_ph_help(p) for p in ph) + ").",
             ("Write every other word in full (no digits). If some values are said differently from the template, "
             "list them as exceptions with their exact spoken words.")]
    if fam == "time" and "pm" in qid or qid in ("time.am", "time.am_min"):
        lines.append(HOURS_NOTE)
    lines.append('Answer with one JSON object only: {"templates": [{"hours": [<12-hour hours it applies to, or [] for '
                 'all>], "template": "..."}], "exceptions": {"<written form>": "<spoken words>"}}')
    return "\n".join(lines)


def _ph_help(p):
    return {"hour": "{hour} = the hour in words", "next_hour": "{next_hour} = the next hour in words",
            "minute": "{minute} = the minutes in words", "hour24": "{hour24} = the 24-hour number in words",
            "number": "{number} = the number before the scale word, said the natural way (e.g. two and a half)",
            "decimal": "{decimal} = the number with its decimal point read out",
            "amount": "{amount} = the whole amount in words"}[p]


def records():
    out = []
    for pair, native in (("hi-en", "hi"), ("ta-en", "ta")):
        for lang in (native, "en"):
            for q in QUESTIONS:
                out.append({"set": "rule", "fmt": "R", "family": q[1], "pair": pair, "lang": lang, "item": f"{pair}.{q[0]}.{lang}",
                                "surface": q[3], "key": f"rule|R|{pair}.{q[0]}.{lang}", "n": 1, "temperature": 0.0,
                                "prompt": prompt(q, pair, lang)})
    return out


def template_items(t: str, allowed):
    """'साढ़े {hour} बजे' -> [("lit", "साढ़े"), atom, ("lit", "बजे")] or None when it uses a placeholder not offered or
    keeps a digit."""
    if re.search(r"\d", t):
        return None
    items = []
    for part in re.split(r"(\{[a-z_0-9]+\})", t):
        if part.startswith("{"):
            name = part[1:-1]
            if name not in allowed:
                return None
            items.append(PLACEHOLDER[name])
        else:
            items += [("lit", w) for w in words(part)]
    return tuple(items) if any(i[0] == "atom" for i in items) else None


def cases(family, lang, pair, answers_by_item):
    """Case list from rule answers: exceptions first (as literal cases), then templates in question order; an hour
    group becomes an extra condition on h12."""
    out, extra = [], {}
    for q in QUESTIONS:
        qid, fam, cond, _what, ph = q
        if fam != family:
            continue
        obj = parse(answers_by_item.get(f"{pair}.{qid}.{lang}") or "")
        if not obj:
            continue
        for w, sp in (obj.get("exceptions") or {}).items() if isinstance(obj.get("exceptions"), dict) else []:
            if isinstance(sp, str) and sp.strip():
                extra.setdefault(qid, []).append((w, sp))
        for t in obj.get("templates") or []:
            if not isinstance(t, dict) or not isinstance(t.get("template"), str):
                continue
            items = template_items(t["template"], ph)
            if items is None:
                continue
            hours = [h for h in (t.get("hours") or []) if isinstance(h, int) and 1 <= h <= 12]
            name = cond if not hours else f"{cond} @h12 in {','.join(map(str, sorted(hours)))}"
            out.append((name, items, [f"rule:{pair}.{qid}.{lang}"], None))
    return out, extra


