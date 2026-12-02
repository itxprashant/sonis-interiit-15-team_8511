"""Label schemes of the sprint tagger (no torch: tested locally). See train.py for what each scheme means."""
from __future__ import annotations

import re

V16 = ["NAME", "TITLE", "SHORT", "LETTERS", "MONEY", "MEASURE", "DATETIME", "RANGE", "SCORE", "CARDINAL", "ORDINAL", "FRACTION",
       "PHONE", "EMAIL", "ID"]                                    # + PLAIN
TO14 = {"TITLE": "ABBREVIATION", "SHORT": "ABBREVIATION", "SCORE": "CARDINAL"}
FAMILY = {**{c: "NUM" for c in ("MONEY", "MEASURE", "DATETIME", "RANGE", "SCORE", "CARDINAL", "ORDINAL", "FRACTION")},
          **{c: "CODE" for c in ("PHONE", "EMAIL", "ID", "LETTERS")}, "TITLE": "ABBR", "SHORT": "ABBR", "NAME": "NAME"}
LANGS = ["hi", "en", "ta"]
JOINERS = {"se", "to", "tak", "से", "तक", "முதல்", "-", "–", "—", "and", "aur", "और", "till", "until", "upto"}


# --------------------------------------------------------------------------------------------- tags <-> label sequences
def fine_of(tag):
    """a v3e / v5a tag -> v16 (v3e ABBREVIATION is a title by its definition)"""
    return {"ABBREVIATION": "TITLE"}.get(tag, tag)


def runs(tags, langs):
    """[(start, end, tag, lang)] maximal runs of non-PLAIN tokens with the same tag and lang"""
    out, i, n = [], 0, len(tags)
    while i < n:
        if tags[i] == "PLAIN": i += 1; continue
        j = i + 1
        while j < n and tags[j] == tags[i] and langs[j] == langs[i]: j += 1
        out.append((i, j, tags[i], langs[i])); i = j
    return out


def range_kind(words):
    s = " ".join(words).lower()
    if re.search(r"₹|rs\.?|rupe|रुपय|ரூ|lakh|crore|लाख|லட்ச|\$|inr|usd", s): return "MONEY"
    if re.search(r"\d[:.]\d\d|\bam\b|\bpm\b|baje|बजे|மணி|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|[ஜபமஏசூஅநடி][^\s]*\s*\d|\d{4}", s): return "DATETIME"
    if re.search(r"%|percent|kg|km|ml|gb|mb|din|days?|hours?|ghante|minutes?|mahine|months?|saal|years?|weeks?|दिन|घंटे|நாள்|மணி நேர", s): return "MEASURE"
    return "CARDINAL"


def to_scheme(words, tags, langs, scheme):
    """fine tags -> per-token CRF label strings (+ per-token sub-class for 'two')"""
    tags = [fine_of(t) for t in tags]
    if scheme == "v14": tags = [TO14.get(t, t) for t in tags]
    if scheme == "comp":
        tags = list(tags)
        for s, e, t, l in runs(tags, langs):
            if t != "RANGE": continue
            k = range_kind(words[s:e])
            for i in range(s, e): tags[i] = "JOIN" if (words[i].lower().strip(".,") in JOINERS and s < i < e - 1) else k
    sub = list(tags)
    if scheme == "two": tags = [FAMILY.get(t, t) for t in tags]
    lab = [None] * len(tags)
    for i, (t, l) in enumerate(zip(tags, langs)):
        if t == "PLAIN": lab[i] = l.upper(); continue
        cont = i > 0 and tags[i - 1] == t and langs[i - 1] == l and sub[i - 1] == sub[i]   # a new fine class opens a span
        lab[i] = f"{'I' if cont else 'B'}-{t}.{l}"
    return lab, sub


def label_set(scheme):
    cls = {"v14": sorted({TO14.get(c, c) for c in V16}), "v16": V16, "comp": V16 + ["JOIN"],
           "two": sorted(set(FAMILY.values()))}[scheme]
    return [l.upper() for l in LANGS] + [f"{p}-{c}.{l}" for c in cls for l in LANGS for p in "BI"]


def decode_to_v16(words, labs, sub_logits=None, scheme="v16"):
    """predicted CRF labels -> (v16 tag, lang) per token"""
    n = len(labs); tags, langs = ["PLAIN"] * n, ["en"] * n
    spans = []
    for k, l in enumerate(labs):
        if "-" not in l: langs[k] = l.lower(); continue
        bi, rest = l.split("-", 1); c, lg = rest.rsplit(".", 1); langs[k] = lg
        if bi == "B" or not spans or spans[-1][1] != k or spans[-1][2] != c or spans[-1][3] != lg: spans.append([k, k + 1, c, lg])
        else: spans[-1][1] = k + 1
    for s, e, c, lg in spans:
        if scheme == "two":
            members = [m for m in V16 if FAMILY[m] == c]
            c = max(members, key=lambda m: sum(float(sub_logits[k][V16.index(m)]) for k in range(s, e)))
        for k in range(s, e): tags[k] = c
    if scheme == "comp":                                           # KIND (JOIN KIND)+ -> RANGE; a stray JOIN -> PLAIN
        k = 0
        while k < n:
            if tags[k] in ("MONEY", "DATETIME", "MEASURE", "CARDINAL"):
                j = k
                while j < n and tags[j] == tags[k]: j += 1
                m, joined = j, False
                while m < n and tags[m] == "JOIN" and m + 1 < n and tags[m + 1] in ("MONEY", "DATETIME", "MEASURE", "CARDINAL"):
                    m += 1; kk = tags[m]
                    while m < n and tags[m] == kk: m += 1
                    joined = True
                if joined:
                    for x in range(k, m): tags[x] = "RANGE"; langs[x] = langs[k]
                k = max(m, j)
            else: k += 1
        tags = ["PLAIN" if t == "JOIN" else t for t in tags]
        for s, e, t, l in runs(tags, langs):                       # a run with a digit-dash-digit token (not an ISO date) is a RANGE
            if t in ("MONEY", "MEASURE", "CARDINAL", "DATETIME") and any(re.search(r"\d\s*[-–]\s*[₹$]?\d", w) and not re.search(r"\d{4}-\d\d-\d\d|\d{1,2}-\d{1,2}-\d{2,4}", w)
                                                             for w in words[s:e]):
                for k in range(s, e): tags[k] = "RANGE"
    return tags, langs


def renderer_labels(tags, langs, emit):
    """(v16 tag, lang) per token -> B-/I-<CLASS>.<lang> / HI EN TA, the format of tagger.muril"""
    if emit == "v14": tags = [TO14.get(t, t) for t in tags]
    out = []
    for i, (t, l) in enumerate(zip(tags, langs)):
        if t == "PLAIN": out.append(l.upper()); continue
        cont = i > 0 and tags[i - 1] == t and langs[i - 1] == l
        out.append(f"{'I' if cont else 'B'}-{t}.{l}")
    return out


