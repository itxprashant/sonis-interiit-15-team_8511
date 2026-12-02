"""Deterministic fixes for the clusters the 1k training audit found (outputs/final_v7/audit1k, 28 Nov; docs/LOGBOOK.md).

Applied by reconcile.py to every kept row, after sets.lang_fixes:
  F1 the reading lang of a number span by the strong cues of RULES v7a (lang rules 0-2: weekday range, native script / cue word /
     se-tak joiner, AM-PM-hrs). Rule 3 (neighbour count) is NOT applied: it flipped 216 audited rows the readers accepted.
     This also undoes sets.lang_fixes C2 where a se / tak range had been forced to en (rule 1 wins over rule 2).
  F2 `No.` / `no.` right before a number -> SHORT (en).
  F3 an acronym typed in lower or mixed case (dmk, hdfc, Sbi) left PLAIN -> LETTERS (en). Words spoken as words (PIN, PAN, NEFT,
     SIM) are not in the list.
  F4 a CARDINAL / LETTERS / NAME span holding a list ("1, 2", "WWE, WCW", "<name>, <name>") -> one span per item.
"""
from __future__ import annotations

import re

from dataset_generation.data.final_v7.lang_rule import rule_lang
from shared import tags_v7 as T

NO_DOT = re.compile(r"^(no|No|NO)\.$")
DIGIT = re.compile(r"^[^\w]*\d")
ACRONYMS = {"sbi", "hdfc", "icici", "kyc", "atm", "emi", "otp", "gst", "tds", "rtgs", "imps", "upi", "cvv", "irctc", "lic", "epf",
            "sms", "ivr", "ecg", "mri", "opd", "icu", "cbc", "dob", "noc", "rto", "bsnl", "puc", "dmk", "admk", "aiadmk", "bjp", "csk",
            "rcb", "kkr", "ipl", "bcci", "upsc", "ssc", "cbse", "neet", "jee", "ias", "ips", "mla", "mp", "cm", "pm", "dm", "sdm"}
ACRONYMS -= {"pm", "mp", "cm", "dm", "neet"}            # pm = time; neet is said as a word; mp / cm / dm are units or ambiguous
LISTY = {"CARDINAL", "LETTERS", "NAME"}


def _strip(t):
    return re.sub(r"^[^\w]+|[^\w]+$", "", t)


def _rebuild(row, spans):
    spans.sort(key=lambda s: s["i"])
    tags = ["PLAIN"] * len(row["tokens"])
    for s in spans:
        for k in range(s["i"], s["j"]): tags[k] = s["leaf"]
    row["spans"], row["tags"] = spans, tags


def apply(row, cnt):
    """row (reconcile output) -> the same row, fixed in place; cnt counts each fix"""
    toks, langs = row["tokens"], list(row["langs"])
    nat = "hi" if row["pair"] == "hi-en" else "ta"
    spans = [dict(s) for s in row["spans"]]
    covered = {k for s in spans for k in range(s["i"], s["j"])}
    # F4 lists first (so F1 decides each item on its own)
    out = []
    for s in spans:
        cut = [k for k in range(s["i"], s["j"] - 1) if toks[k].endswith(",")] if s["leaf"] in LISTY else []
        if not cut: out.append(s); continue
        a = s["i"]
        for k in cut + [s["j"] - 1]:
            if re.search(r"\w", " ".join(toks[a:k + 1])): out.append(dict(s, i=a, j=k + 1))
            a = k + 1
        cnt["F4_list_split"] += 1
    spans = out
    # F2 No. + number, F3 lower-case acronyms
    for k, t in enumerate(toks):
        if k in covered: continue
        if NO_DOT.match(t) and k + 1 < len(toks) and DIGIT.match(toks[k + 1]):
            spans.append({"i": k, "j": k + 1, "leaf": "SHORT", "s": "SHORT.default"}); langs[k] = "en"; cnt["F2_no_dot"] += 1
        elif (w := _strip(t)) and w.lower() in ACRONYMS and not w.isupper() and re.fullmatch(r"[A-Za-z]+", w):
            spans.append({"i": k, "j": k + 1, "leaf": "LETTERS", "s": "LETTERS.default"}); langs[k] = "en"; cnt["F3_acronym"] += 1
    _rebuild(row, spans)
    # F1 number-span lang by the strong cues
    sp = [(s["i"], s["j"], s["leaf"]) for s in row["spans"]]
    for n, (i, j, leaf) in enumerate(sp):
        want, why = rule_lang(toks, langs, sp, n, row["pair"])
        if want and not why.startswith("3") and langs[i] != want:
            for k in range(i, j): langs[k] = want
            cnt[f"F1_lang_{why.split(' ')[0]}_{'native' if want == nat else 'en'}"] += 1
    row["langs"] = langs
    T.check_row(row)
    return row
