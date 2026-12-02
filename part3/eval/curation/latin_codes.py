"""Codes with Latin letters and native digits: `Section 498A`, `C22`, `seat 23C`, `Form 26AS`, `Block D-1` in a hi-en / ta-en reply.

A speaker of Hindi or Tamil keeps the letters and the label word of a code in English ("Section", "C", "A S") and says the digits in
their own language ("Section चार सौ अट्ठानवे A", "C बाईस", "seat இரண்டு மூன்று C"). Appendix B of the evaluation rules (docs/reference/Evaluation.md,
the IDs row) accepts "letters as English letter names; digits one at a time or in natural groups of two, in either language", and
"a reading may use either language of the pair, or mix them the way a speaker would". The gold listed only all-English
("Section four hundred ninety eight A") and all-native ("सेक्शन चार सौ अट्ठानवे ए") readings, so the mixed form scored as lost.

Rule (one, general): for an ID or LETTERS span (a fact or an "other") of a hi-en / ta-en row whose surface holds a Latin letter and a
digit, every reading written entirely in Latin script gets siblings in which each run of English number words (one run per digit run
of the surface) is replaced by the digits said in the reply's language: digit by digit, in groups of two (from the left or from the
right) or as a cardinal (up to 9,999 in Hindi, 999 in Tamil). The English run only marks where the digits sit; the form is not
copied from it, so a code the annotators list digit by digit only in the native script ("सेक्शन चार नौ आठ ए") still gets "Section चार नौ आठ A".
The letters and label words stay exactly as the Latin reading wrote them. A reading that is not purely Latin, or that has no
number-word run per digit run (`first AC`), gets no sibling. `forbidden` is authoritative: a sibling that says a forbidden
reading (or is one) is not added. Only `readings` grows, by appending; row text, facts, `preferred`, `forbidden` and the spoken
`normalised` are untouched. Idempotent.

Applied by eval/curation/clean.py (RULES, the clean set) and, for dev-R, by eval/generator/devr_freeze.py (`load`) and
`python -m eval.curation.latin_codes devr` (rewrites eval/data/devr/final.jsonl in place; the freeze itself needs the cluster run).
The 100-row hand-written slice (eval/handwritten/build.py) is not touched.
"""
from __future__ import annotations

import json
import re
import sys

from eval.scoring.text import appears_in
from shared import jsonl
from shared.paths import EVAL_DATA, FRONTEND_DATA

with open(FRONTEND_DATA / "numerals.json", encoding="utf-8") as handle:
    N = json.load(handle)
LATIN_LETTER, DIGITS = re.compile(r"[A-Za-z]"), re.compile(r"[0-9]+")
KINDS = ("ID", "LETTERS")
EN = [w for w in N["en_int"][:20]]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
NUMBER_WORDS = set(EN) | set(TENS[2:]) | {"hundred", "thousand"}
ZERO = {"en": "zero", "hi": N["HI_NUM"][0], "ta": "பூஜ்ஜியம்"}


def _en2(n):
    return N["en_int"][n]


def _cardinal(d, lang):
    """the number written `d` as one number, or None (leading zero, too big, a language the table does not cover)"""
    n = int(d)
    if d != str(n) or n == 0: return None
    if lang == "en":
        if n >= 10000: return None
        parts = ([f"{_en2(n // 1000)} thousand"] if n >= 1000 else []) + ([f"{_en2(n % 1000 // 100)} hundred"] if n % 1000 >= 100 else [])
        return " ".join(parts + ([_en2(n % 100)] if n % 100 else []))
    if lang == "hi":
        if n >= 10000: return None
        parts = ([f"{N['HI_NUM'][n // 1000]} हज़ार"] if n >= 1000 else []) + ([f"{N['HI_NUM'][n % 1000 // 100]} सौ"] if n % 1000 >= 100 else [])
        return " ".join(parts + ([N["HI_NUM"][n % 100]] if n % 100 else []))
    if n >= 1000: return None                                          # ta: the thousands take sandhi forms the table does not hold
    h, r = n // 100, n % 100
    if not h: return N["ta_lt100"][r]
    return N["_TA_HUNDREDS"][h] if not r else f"{N['_TA_HUNDREDS_C'][h]} {N['ta_lt100'][r]}"


def _digit(c, lang):
    return ZERO[lang] if c == "0" else (N["en_int"] if lang == "en" else N["HI_NUM"] if lang == "hi" else N["_TA_0_19"])[int(c)]


def _group(d, lang, size_first):
    """groups of two from the left (odd tail single) or from the right (odd head single)"""
    cut = [d[i:i + 2] for i in range(0, len(d), 2)] if size_first == "L" else \
        ([d[:1]] if len(d) % 2 else []) + [d[i:i + 2] for i in range(len(d) % 2, len(d), 2)]
    out = []
    for g in cut:
        if len(g) == 1 or g[0] == "0": out.append(" ".join(_digit(c, lang) for c in g))
        else: out.append(_two(g, lang))
    return " ".join(out)


def _two(g, lang):
    n = int(g)
    return N["en_int"][n] if lang == "en" else N["HI_NUM"][n] if lang == "hi" else N["ta_lt100"][n]


def forms(d, lang):
    """name -> the digit string `d` said that way in `lang` (None if it has no such reading)"""
    return {"digits": " ".join(_digit(c, lang) for c in d), "pairsL": _group(d, lang, "L"), "pairsR": _group(d, lang, "R"),
            "cardinal": _cardinal(d, lang)}


def _runs(words):
    """[(start, end)] of the maximal runs of English number words"""
    out, i = [], 0
    while i < len(words):
        if words[i].lower() in NUMBER_WORDS:
            j = i
            while j < len(words) and words[j].lower() in NUMBER_WORDS: j += 1
            out.append((i, j)); i = j
        else: i += 1
    return out


def siblings(reading, digit_runs, lang):
    """the readings with every English number run (the slot of one digit run of the surface) said in `lang`'s digits, in each form
    (digit by digit, groups of two, cardinal; the same set for every run), [] if the reading does not qualify"""
    words = reading.split()
    if not all(w.isascii() for w in words): return []
    runs = _runs(words)
    if len(runs) != len(digit_runs): return []
    per_run = [[v for v in forms(d, lang).values() if v] for d in digit_runs]
    outs = [[]]
    for alts in per_run:
        outs = [o + [a] for o in outs for a in dict.fromkeys(alts)]
    res = []
    for o in outs:
        w, k = [], 0
        for n, tok in enumerate(words):
            if k < len(runs) and runs[k][0] <= n < runs[k][1]:
                if n == runs[k][0]: w.append(o[k])
                if n == runs[k][1] - 1: k += 1
                continue
            w.append(tok)
        res.append(" ".join(w))
    return res


def in_scope(span, role, pair):
    kind = span.get("cls") if role == "fact" else span.get("kind")
    s = span.get("surface", "")
    return pair in ("hi-en", "ta-en") and kind in KINDS and bool(LATIN_LETTER.search(s)) and bool(DIGITS.search(s))


def add_readings(span, pair):
    """append the mixed readings to the span (in place); the number of readings added"""
    lang = pair[:2]
    digit_runs = DIGITS.findall(span["surface"])
    have = list(span.get("readings", []))
    added = []
    for r in have:
        for s in siblings(r, digit_runs, lang):
            if s in have or s in added or s in span.get("forbidden", []): continue
            if any(f and appears_in(f, s) for f in span.get("forbidden", [])): continue
            added.append(s)
    if added: span["readings"] = have + added
    return len(added)


def latin_codes(row):
    """add the mixed readings to the row's ID / LETTERS spans (in place); True if anything changed"""
    n = 0
    for role, key in (("fact", "facts"), ("other", "others")):
        for s in row.get(key) or []:
            if in_scope(s, role, row["pair"]): n += add_readings(s, row["pair"])
    return bool(n)


MS_READINGS = {"hi-en": ["Miz", "मिज़"], "ta-en": ["Miz", "மிஸ்"]}


def ms_title(row):
    """Ms. / Ms: the renderer says "Miz" (मिज़ in a Hindi stretch), the title's own sound, not "Miss": accept it next to the
    readings the gold already lists (Member A, 30 Nov). True if anything changed."""
    n = 0
    for s in row.get("others") or []:
        if (s.get("kind") or s.get("cls")) in ("ABBREVIATION", "TITLE", "SHORT") and s.get("surface", "").rstrip(".") == "Ms":
            add = [r for r in MS_READINGS.get(row["pair"], []) if r not in s.get("readings", []) and r not in s.get("forbidden", [])]
            if add: s["readings"] = list(s.get("readings", [])) + add; n += len(add)
    return bool(n)


SETS = ("devr", "handwritten", "hard")


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if not a or a[0] not in SETS: sys.exit(f"usage: python -m eval.curation.latin_codes {{{'|'.join(SETS)}}}")
    path = EVAL_DATA / a[0] / "final.jsonl"
    rows = jsonl.read(path)
    changed = sum(latin_codes(r) for r in rows)
    ms = sum(ms_title(r) for r in rows)
    jsonl.write(path, rows)
    print(f"{a[0]}: {changed} rows got mixed Latin-letter / native-digit readings, {ms} rows got the Ms. reading")


if __name__ == "__main__":
    main()
