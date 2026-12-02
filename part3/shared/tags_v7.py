"""Schema v7 (final tagger run, 2026-11-28; docs/plans/final_tagger_run.md §1, conventions docs/plans/final_tagger_conventions.md).

Stdlib only (loaded by the Gemma / Qwen labelling clients on the cluster).

A fact span has a PARENT (NUM / CODE / ABBR / NAME), a leaf (the v16 class of prompt v5a) and, for five leaves, a context value
chosen by an independent subhead. Gold and training labels are written `PARENT.LEAF[.VALUE]`, BIO-prefixed per token:

    O  B-NUM.MONEY  I-NUM.MONEY  B-NUM.ORDINAL.fem  B-CODE.ID.as_number  B-ABBR.SHORT  B-NAME

(`default` is not written; NAME has no leaf part). Every token also has a reading language. On disk it stays absolute (hi / ta / en);
the tagger works with the relative form (`native` / `en`) computed from the row's language pair (the pair is known at run time:
the PS samples Part 3 replies per pair).

On disk a row keeps `tags` (v16 leaf per token, PLAIN outside spans), `langs`, and `spans` [{i, j, leaf, s}] where `s` is
`LEAF.value`, `LEAF.*` (value unknown: partial label over the allowed values) or `LEAF.a|b` (partial over a and b).
`spans` is the source of truth for span edges: two adjacent facts of the same leaf stay two spans (convention B26).
"""
from __future__ import annotations

import re

PARENTS = ["NUM", "CODE", "ABBR", "NAME"]
LEAVES = ["NAME", "TITLE", "SHORT", "LETTERS", "MONEY", "MEASURE", "DATETIME", "RANGE", "SCORE", "CARDINAL", "ORDINAL", "FRACTION",
          "PHONE", "EMAIL", "ID"]
PARENT = {**{c: "NUM" for c in ("MONEY", "MEASURE", "DATETIME", "RANGE", "SCORE", "CARDINAL", "ORDINAL", "FRACTION")},
          **{c: "CODE" for c in ("PHONE", "EMAIL", "ID", "LETTERS")}, "TITLE": "ABBR", "SHORT": "ABBR", "NAME": "NAME"}
FAMILY_LEAVES = {p: [l for l in LEAVES if PARENT[l] == p] for p in PARENTS}
TO14 = {"TITLE": "ABBREVIATION", "SHORT": "ABBREVIATION", "SCORE": "CARDINAL"}
REL_LANGS = ["native", "en"]

# leaf -> (subhead name, values); values[0] == "default" = the renderer's rule from the written shape
SUBHEADS: dict[str, tuple[str, list[str]]] = {
    "ORDINAL": ("form", ["default", "fem", "obl", "date"]),
    "SCORE": ("relation", ["default", "for", "out_of", "by", "ratio", "versus"]),
    "ID": ("form", ["default", "as_number", "address"]),
    "EMAIL": ("owner", ["default", "person"]),
    "MEASURE": ("glued", ["default", "metre", "minute", "km", "karat", "litre"]),
}

# The definitions pasted into the labelling prompt (value pass). Each states the same gate as allowed() below.
DEFINE: dict[str, dict[str, str]] = {
    "ORDINAL": {
        "default": "read as a plain ordinal (Hindi masculine direct form, English or Tamil ordinal): '10th floor se', '3rd number', "
                   "'1st prize', every Tamil or English ordinal that is not a date.",
        "fem": "an ordinal READ IN HINDI whose noun is FEMININE: the sentence agrees with it (aapki, hamari, thi, gayi, hogi) or the noun "
               "is feminine (kisht, kist, baar, tareekh, class, manzil, EMI, rank, kaksha). 'aapki 4th kist', '2nd baar', '5th class mein'. "
               "Not when the writer wrote a masculine Devanagari ordinal (5वां).",
        "obl": "an ordinal READ IN HINDI, masculine, in the OBLIQUE case: followed by a postposition or a masculine noun + postposition "
               "('10th floor par', '3rd din se', '2nd round mein', '5th ke baad'): read चौथे / दसवें, not चौथा / दसवां.",
        "date": "an ordinal that is a DAY OF THE MONTH, read as a date: '20th ko', '5th tak', '1st March', '3ஆம் தேதி'. "
                "(Hindi or Tamil reading only. When it is a date the whole span is usually DATETIME; use this only when it stays ORDINAL.)",
    },
    "SCORE": {
        "default": "a score the written shape already reads right: a dose 1-0-1, or anything unsure.",
        "for": "runs FOR wickets or a result read 'X for Y' / 'X par Y': cricket '187/4', '265/8'.",
        "out_of": "marks or a rating OUT OF a maximum: '8/10', '56/100', '4.5/5', '9/10 marks'.",
        "by": "two readings said 'X by Y' (or 'X over Y'): blood pressure 130/85, a screen size or a format written with x or /.",
        "ratio": "a ratio said 'X is to Y' / 'X ratio Y': '16:9', '3:1 ratio', '1:2 mix'.",
        "versus": "a match result or tally between two sides said 'X versus Y' / 'X - Y': '2-1 se jeete', '3:2 se haar', 'India 2 - 1 Brazil'.",
    },
    "ID": {
        "default": "a code read digit by digit or letter by letter: OTP, PIN, PNR, account, card, Aadhaar, coupon, vehicle, flight, any long code.",
        "as_number": "a short label number whose digits are said as ONE number, usually with its head word or letter: a seat, token, coach, "
                     "gate, flat, model or bus number. 'coach B2', 'seat 23A', 'model X200', 'Section 498A'. The digit run is 1-3 digits; "
                     "not a code with 4+ digits in a row, not a flight or vehicle code (SG-990, MH370), not a version (12.0.3).",
        "address": "a house, plot or door number written with a slash, read 'X by Y': '122/79', 'H.No. 4/12', 'plot 158/95'.",
    },
    "EMAIL": {
        "default": "a handle or address whose local part is a role or a generic word (support@, billing@, care@, noreply@, info@) or "
                   "has no letters.",
        "person": "a handle or address whose local part is (part of) a PERSON's name: 'sneha.iyer@okaxis', 'rahul123@ybl', 'priya_k@gmail.com'.",
    },
    "MEASURE": {
        "default": "any measure that is not a number + ONE unit letter m / k / l, or where that letter is clear from itself (kg, km, ml, ghante).",
        "metre": "number + m (glued or spaced) that means METRES: '25m walk', '100 m race', '2m door'.",
        "minute": "number + m that means MINUTES: '25m mein pahunch', '10m wait', '5 m lagenge'.",
        "km": "number + k that means KILOMETRES: '5k run', '10k marathon', '21k half marathon'.",
        "karat": "number + k that means KARAT (gold purity): '22k gold', '18k ring'.",
        "litre": "number + L/l that means LITRES of a liquid: '2L bottle', '1 l doodh', '5L oil'. (2.5 L for a loan is lakh = MONEY, not MEASURE.)",
    },
}

_ONE_LETTER = re.compile(r"^(?:\d+(?:[.,]\d+)?|\d+\s?\d*/\d+)\s*([mMkKlL])\.?$")


def _strip(w):
    return w.strip(".,;:!?()'\"“”‘’")


def _glued_letter(words):
    """the unit letter of `25m`, `25 m`, `2.5L`, `5 k` (number + ONE letter m / k / l), else None"""
    t = " ".join(_strip(w) for w in words).strip()
    t = re.sub(r"[-–](?=[^\d])", "", t)                      # 25-m -> 25m
    m = _ONE_LETTER.match(t)
    return m.group(1).lower() if m else None


def as_number_ok(words):
    """`ID.as_number` shape (= shared.tags_v6.as_number_ok, kept in step with the renderer consumer)"""
    text = " ".join(words)
    if not re.search(r"[A-Za-z]", text) or not re.search(r"(?<!\d)[1-9]\d{0,2}(?!\d)", text): return False
    for w in words:
        w = w.strip(".,;:!?()'\"")
        if re.search(r"\d{4}", w) or re.search(r"[A-Za-z0-9]-[A-Za-z0-9]", w) or re.search(r"[A-Z]{2,}\d", w) or re.search(r"\d[./:,]\d", w): return False
    return True


def _masc_devanagari(words):
    return bool(re.search(r"\d\s*-?\s*(वां|वाँ|वा)\b", " ".join(words))) or any(_strip(w).endswith(("वां", "वाँ")) for w in words)


def allowed(leaf, words, lang):
    """the values of `leaf`'s subhead legal for this surface (words of the span) and absolute reading lang (hi / ta / en).
    [] for a leaf without a subhead. `default` is always legal."""
    if leaf not in SUBHEADS: return []
    vals = ["default"]
    text = " ".join(words)
    if leaf == "ORDINAL":
        if lang == "hi":
            vals += ["date"] + ([] if _masc_devanagari(words) else ["fem", "obl"])
        elif lang == "ta":
            vals += ["date"]
    elif leaf == "SCORE":
        low = text.lower()
        if re.search(r"\d\s*/\s*\d", text): vals += ["for", "out_of", "by"]
        if re.search(r"\d\s*:\s*\d", text): vals += ["ratio", "versus", "by"]
        if (re.search(r"\d\s*[-–]\s*\d", text) and not re.search(r"\d\s*[-–]\s*\d+\s*[-–]\s*\d", text)) \
                or re.search(r"\b(vs|versus)\b", low): vals += ["versus"]           # a dose 1-0-1 is not a tally
        if re.search(r"\d\s*[x×]\s*\d", low): vals += ["by"]
    elif leaf == "ID":
        if as_number_ok(words): vals.append("as_number")
        if re.search(r"\d\s*/\s*\d", text): vals.append("address")
    elif leaf == "EMAIL":
        local = text.split("@", 1)[0] if "@" in text else ""
        if re.search(r"[A-Za-z]{2,}", local): vals.append("person")
    elif leaf == "MEASURE":
        vals += {"m": ["metre", "minute"], "k": ["km", "karat"], "l": ["litre"]}.get(_glued_letter(words), [])
    return list(dict.fromkeys(vals))


# ------------------------------------------------------------------------------------------------------------ label strings
def label(leaf, value=None, bio="B"):
    """('ORDINAL', 'fem', 'B') -> 'B-NUM.ORDINAL.fem'; NAME -> 'B-NAME'; PLAIN -> 'O'"""
    if leaf in (None, "PLAIN"): return "O"
    core = "NAME" if leaf == "NAME" else f"{PARENT[leaf]}.{leaf}"
    if value and value not in ("default", "*") and "|" not in value: core += f".{value}"
    return f"{bio}-{core}"


def parse_label(lab):
    """'B-NUM.ORDINAL.fem' -> ('B', 'NUM', 'ORDINAL', 'fem'); 'O' -> ('O', None, 'PLAIN', None); value None = default"""
    if lab == "O": return "O", None, "PLAIN", None
    bio, core = lab.split("-", 1)
    parts = core.split(".")
    if parts[0] == "NAME": return bio, "NAME", "NAME", None
    parent, leaf, value = parts[0], parts[1], (parts[2] if len(parts) > 2 else None)
    assert PARENT[leaf] == parent, lab
    return bio, parent, leaf, value


def value_of(s):
    """span `s` field -> the value ('fem'), 'default', '*' (unknown) or 'a|b' (partial)"""
    if not s or "." not in s: return "*"
    return s.split(".", 1)[1]


def targets(leaf, s, words, lang):
    """allowed training values for a span: a single value, or several (partial label). Illegal values fall back to default."""
    legal = allowed(leaf, words, lang)
    if not legal: return []
    v = value_of(s)
    if v == "*": return legal
    vs = [x for x in v.split("|") if x in legal]
    return vs or ["default"]


def row_spans(row):
    """[(i, j, leaf, lang, s)] of a row: from `spans` when present (B26: adjacent spans stay apart), else maximal runs of tags + langs"""
    tags, langs = row["tags"], row["langs"]
    if row.get("spans") is not None:
        return [(s["i"], s["j"], s["leaf"], langs[s["i"]], s.get("s") or f"{s['leaf']}.*") for s in sorted(row["spans"], key=lambda s: s["i"])]
    out, i, n = [], 0, len(tags)
    while i < n:
        if tags[i] == "PLAIN": i += 1; continue
        j = i + 1
        while j < n and tags[j] == tags[i] and langs[j] == langs[i]: j += 1
        out.append((i, j, tags[i], langs[i], f"{tags[i]}.*")); i = j
    return out


def row_labels(row, with_value=True):
    """per-token v7 label strings of a row (a partial / unknown value is written as default)"""
    out = ["O"] * len(row["tokens"])
    for i, j, leaf, _lang, s in row_spans(row):
        v = value_of(s) if with_value else None
        for k in range(i, j): out[k] = label(leaf, v, "B" if k == i else "I")
    return out


def spans_from_labels(labels, langs=None):
    """per-token v7 labels -> [(i, j, leaf, value or 'default')]; a B or a change of class/value/lang opens a new span"""
    spans = []
    for k, lab in enumerate(labels):
        bio, _p, leaf, value = parse_label(lab)
        if bio == "O": continue
        v = value or "default"
        if (bio == "B" or not spans or spans[-1][1] != k or spans[-1][2] != leaf or spans[-1][3] != v
                or (langs is not None and langs[k] != langs[spans[-1][0]])):
            spans.append([k, k + 1, leaf, v])
        else:
            spans[-1][1] = k + 1
    return [tuple(s) for s in spans]


def check_row(row):
    """raise if tags / langs / spans disagree (every span token carries the span's leaf and one lang; tokens outside spans are PLAIN)"""
    n = len(row["tokens"])
    assert len(row["tags"]) == n and len(row["langs"]) == n, row.get("id")
    cover = ["PLAIN"] * n
    last = 0
    for i, j, leaf, _lang, s in row_spans(row):
        assert 0 <= i < j <= n and i >= last, (row.get("id"), i, j)
        assert leaf in PARENT, (row.get("id"), leaf)
        assert s.split(".", 1)[0] == leaf, (row.get("id"), s)
        assert len({row["langs"][k] for k in range(i, j)}) == 1, (row.get("id"), "mixed lang in span", i, j)
        for k in range(i, j): cover[k] = leaf
        last = j
    assert cover == list(row["tags"]), (row.get("id"), "tags and spans disagree")


# ---------------------------------------------------------------------------------------------------------------- language
def native_of(pair):
    """'hi-en' -> 'hi'; 'ta-en' -> 'ta'; 'bn-en' -> 'bn'"""
    a, b = pair.split("-")
    return a if b == "en" else b


def relative(lang, pair):
    return "en" if lang == "en" else "native"


def absolute(rel, pair):
    return "en" if rel == "en" else native_of(pair)


def to_v16(lab):
    return parse_label(lab)[2]


def to_v14(lab):
    leaf = to_v16(lab)
    return TO14.get(leaf, leaf)
