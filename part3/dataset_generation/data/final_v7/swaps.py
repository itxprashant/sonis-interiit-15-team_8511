"""Deterministic value swaps over existing training rows (plan docs/plans/endterm_tagger_renderer_fixes.md, Stage 2 "Value swaps").

  python -m dataset_generation.data.final_v7.swaps IN.jsonl OUT_DIR [--per-family 3000] [--heldout PATH]

The text is an existing row; only the value of one fact span changes, by code, so the label is exact by construction. Families
(one output file each, plus stats.md): count, id_contrast, mixed_fraction, dot_clock, decimal_contrast (endterm C1) and, for the C2 mix,
unicode_fraction, superscript_unit, unit_variety, mixed_contrast (`--families new`; caps in NEW_CAPS). New ids
`swap:<family>:<orig id>:<k>`, source "swap", file "swaps". Rows containing a held-out word (tagger/tests/regress/heldout_vocab.json,
any string in it), claude rows and eval rows are never used. Each swapped span must still be read by the renderer (gates.render_fails;
a failing span that overlaps the swapped one drops the row). RNG: rng_for("final_v7_swaps", family), seed 4.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import re
import time
from pathlib import Path

from shared.paths import ROOT
from shared.rng import rng_for

HELDOUT = ROOT / "tagger" / "tests" / "regress" / "heldout_vocab.json"
FAMILIES = ["count", "id_contrast", "mixed_fraction", "dot_clock", "decimal_contrast"]
NEW_FAMILIES = ["unicode_fraction", "superscript_unit", "unit_variety", "mixed_contrast"]
NEW_CAPS = {"unicode_fraction": 3000, "superscript_unit": 600, "unit_variety": 3000, "mixed_contrast": 1200}
REPEAT = {"superscript_unit": 4, "unit_variety": 2}                 # variants per candidate (ids `...:k`) for families with few candidates

COUNT_NOUNS = {w.lower() for w in ["लोग", "लोगों", "लोगन", "जाना", "people", "persons", "person", "members", "students", "users", "customers", "votes", "units", "pieces", "items", "बच्चे", "छात्र", "मरीज", "मेंबर्स", "सदस्य", "ग्राहक", "यूज़र्स", "लोगो", "पीस", "यूनिट्स", "பேர்", "மக்கள்", "நபர்கள்", "மாணவர்கள்", "உறுப்பினர்கள்", "வாடிக்கையாளர்கள்", "பயனர்கள்", "seats", "candidates", "employees", "patients", "devices", "tickets", "passengers", "visitors"]}
TOTAL_CUES = {w.lower() for w in ["कुल", "total", "மொத்தம்", "totally"]}
ID_CUES = {w.lower() for w in ["order", "OTP", "PIN", "code", "ID", "ref", "reference", "booking", "ticket", "PNR", "txn", "transaction", "no", "no.", "नंबर", "नम्बर", "ऑर्डर", "आर्डर", "कोड", "ஆர்டர்", "எண்", "குறியீடு", "number", "invoice", "token", "case", "complaint", "request", "tracking", "awb"]}
TIME_CUES = {w.lower() for w in ["बजे", "baje", "bje", "am", "pm", "a.m.", "p.m.", "सुबह", "शाम", "रात", "दोपहर", "morning", "evening", "night", "afternoon", "மணி", "மணிக்கு", "காலை", "மாலை", "இரவு", "மதியம்", "o'clock", "oclock"]}
UNIT_CUES = {w.lower() for w in ["rs", "rs.", "rupees", "rupee", "रुपये", "रुपए", "ரூபாய்", "₹", "$", "%", "percent", "प्रतिशत", "சதவீதம்", "rating", "ratings", "stars", "star", "रेटिंग", "ஸ்டார்", "kg", "km", "m", "cm", "mm", "gm", "g", "ml", "l", "litre", "litres", "liter", "किलो", "किमी", "मीटर", "लीटर", "கிலோ", "லிட்டர்", "மீட்டர்", "hours", "hour", "ghante", "घंटे", "மணிநேரம்"]}

_PUNCT = ".,;:!?()[]\"'।"


def norm(tok):
    """a token as a lookup word: lower case, edge punctuation and a hyphen-glued Tamil / English suffix removed"""
    t = tok.strip(_PUNCT).lower()
    return t.split("-")[0] if "-" in t and not t.startswith("-") else t


# ---------------------------------------------------------------------------------------------------------------- row editing

def replace_span(row, k, new_tokens, new_lang=None):
    """Replace the tokens of span `k` (index into row["spans"]) by `new_tokens`; shifts every later span, keeps tags / langs / spans
    the same length. The span covers all new tokens. Returns a new row."""
    r = copy.deepcopy(row)
    sp = r["spans"][k]
    i, j = sp["i"], sp["j"]
    lang = new_lang or r["langs"][i]
    d = len(new_tokens) - (j - i)
    r["tokens"][i:j] = list(new_tokens)
    r["langs"][i:j] = [lang] * len(new_tokens)
    r["tags"][i:j] = [sp["leaf"]] * len(new_tokens)
    for o in r["spans"]:
        if o is sp: o["j"] = i + len(new_tokens)
        elif o["i"] >= j: o["i"] += d; o["j"] += d
    return r


def insert_before(row, k, tok, lang=None):
    """Insert token `tok` at the start of span `k` and make it part of that span (a mixed fraction's whole part)."""
    r = copy.deepcopy(row)
    sp = r["spans"][k]
    i = sp["i"]
    r["tokens"].insert(i, tok)
    r["langs"].insert(i, lang or r["langs"][i])
    r["tags"].insert(i, sp["leaf"])
    for o in r["spans"]:
        if o is sp: o["j"] += 1
        elif o["i"] > i: o["i"] += 1; o["j"] += 1
    return r


def set_token(row, k, pos, new):
    r = copy.deepcopy(row)
    r["tokens"][pos] = new
    return r


def consistent(row):
    n = len(row["tokens"])
    if not (len(row["tags"]) == len(row["langs"]) == n): return False
    prev = 0
    for s in sorted(row["spans"], key=lambda s: s["i"]):
        if not (prev <= s["i"] < s["j"] <= n): return False
        if any(row["tags"][x] != s["leaf"] for x in range(s["i"], s["j"])): return False
        prev = s["j"]
    return True


# ---------------------------------------------------------------------------------------------------------------- number formats

def fmt_int(v, like, rng):
    """v as plain digits, or with commas when `like` had commas (below 100,000 the Indian and Western groupings coincide)"""
    return f"{v:,}" if "," in like else str(v)


def big_number(rng):
    return rng.randint(1000, 99999)


# ---------------------------------------------------------------------------------------------------------------- families
# each family: candidates(row) -> [(span index, payload)] ; apply(row, k, payload, rng) -> (new row, swapped span (i, j) in new row)

INT = re.compile(r"\d{1,3}(?:,\d{2,3})*|\d+")


def _single(row, sp): return sp["j"] - sp["i"] == 1


def c_count(row):
    out = []
    T = row["tokens"]
    for k, sp in enumerate(row["spans"]):
        if sp["leaf"] != "CARDINAL" or not _single(row, sp): continue
        t = T[sp["i"]]
        if not INT.fullmatch(t): continue
        nxt = norm(T[sp["j"]]) if sp["j"] < len(T) else ""
        prv = norm(T[sp["i"] - 1]) if sp["i"] else ""
        if nxt in COUNT_NOUNS or prv in TOTAL_CUES: out.append((k, None))
    return out


def a_count(row, k, _p, rng):
    sp = row["spans"][k]
    t = row["tokens"][sp["i"]]
    r = set_token(row, k, sp["i"], fmt_int(big_number(rng), t, rng))
    return r, (sp["i"], sp["j"])


def c_id(row):
    out = []
    T = row["tokens"]
    for k, sp in enumerate(row["spans"]):
        if sp["leaf"] != "ID" or not _single(row, sp) or not sp["i"]: continue
        if re.fullmatch(r"\d{3,12}", T[sp["i"]]) and norm(T[sp["i"] - 1]) in ID_CUES: out.append((k, None))
    return out


def a_id(row, k, _p, rng):
    sp = row["spans"][k]
    r = set_token(row, k, sp["i"], str(rng.randint(1000, 99999)))
    r["spans"][k]["s"] = "ID.default"
    return r, (sp["i"], sp["j"])


FRAC = re.compile(r"(\d{1,2})/(\d{1,2})")


def _proper(m): return 0 < int(m.group(1)) < int(m.group(2)) <= 12


def c_mixed(row):
    out = []
    T = row["tokens"]
    for k, sp in enumerate(row["spans"]):
        m = FRAC.fullmatch(T[sp["i"]])
        if not m or not _proper(m): continue
        if sp["leaf"] == "FRACTION" and _single(row, sp): out.append((k, "fraction"))
        elif sp["leaf"] == "MEASURE" and sp["j"] - sp["i"] >= 2: out.append((k, "measure"))
    return out


def a_mixed(row, k, _p, rng):
    _sp = row["spans"][k]
    r = insert_before(row, k, str(rng.randint(1, 9)))
    return r, (r["spans"][k]["i"], r["spans"][k]["j"])


CLOCK = re.compile(r"(\d{1,2}):(\d{2})(am|pm|AM|PM|a\.m\.|p\.m\.)?([^\d:]*)")


def c_clock(row):
    out = []
    T = row["tokens"]
    for k, sp in enumerate(row["spans"]):
        if sp["leaf"] != "DATETIME": continue
        pos = [p for p in range(sp["i"], sp["j"]) if re.fullmatch(r"\d{1,2}:[0-5]\d(?:am|pm|AM|PM)?(?:-.*)?", T[p])]
        if len(pos) != 1: continue
        ctx = [norm(T[p]) for p in range(max(0, sp["i"] - 1), min(len(T), sp["j"] + 1)) if p != pos[0]]
        glued = re.fullmatch(r"\d{1,2}:\d{2}(am|pm)", T[pos[0]].lower().split("-")[0])
        if glued or any(c in TIME_CUES for c in ctx): out.append((k, pos[0]))
    return out


def a_clock(row, k, pos, _rng):
    r = set_token(row, k, pos, row["tokens"][pos].replace(":", ".", 1))
    sp = r["spans"][k]
    return r, (sp["i"], sp["j"])


DEC = re.compile(r"(\d{1,2})\.(\d{2})(?!\d)(.*)")


def c_decimal(row):
    out = []
    T = row["tokens"]
    for k, sp in enumerate(row["spans"]):
        if sp["leaf"] not in ("CARDINAL", "MEASURE", "MONEY"): continue
        pos = [p for p in range(sp["i"], sp["j"]) if DEC.fullmatch(T[p]) and not T[p].startswith("0")]
        if len(pos) != 1: continue
        m = DEC.fullmatch(T[pos[0]])
        suffix = m.group(3).lower().strip("-")
        ctx = [norm(T[p]) for p in (sp["i"] - 1, sp["j"]) if 0 <= p < len(T)] + [norm(T[p]) for p in range(sp["i"], sp["j"]) if p != pos[0]]
        if sp["j"] - sp["i"] > 1 or any(c in UNIT_CUES for c in ctx) or suffix in UNIT_CUES: out.append((k, pos[0]))
    return out


def a_decimal(row, k, pos, rng):
    m = DEC.fullmatch(row["tokens"][pos])
    old = (int(m.group(1)), int(m.group(2)))
    for _ in range(20):
        new = (rng.randint(1, 12), rng.randint(0, 59))
        if new != old: break
    r = set_token(row, k, pos, f"{new[0]}.{new[1]:02d}{m.group(3)}")
    sp = r["spans"][k]
    return r, (sp["i"], sp["j"])


FAMILY = {"count": (c_count, a_count), "id_contrast": (c_id, a_id), "mixed_fraction": (c_mixed, a_mixed),
          "dot_clock": (c_clock, a_clock), "decimal_contrast": (c_decimal, a_decimal)}


# ---------------------------------------------------------------------------------------------------------------- C2 families
# Unicode fractions, superscript units, unit variety, mixed-number contrast (docs/plans/endterm_tagger_renderer_fixes.md, C2).
# Values come from code tables below; the carrier text is the existing row.

UNICODE_FRACS = [("½", 1, 2), ("⅓", 1, 3), ("⅔", 2, 3), ("¼", 1, 4), ("¾", 3, 4), ("⅕", 1, 5), ("⅖", 2, 5), ("⅗", 3, 5), ("⅘", 4, 5),
                 ("⅙", 1, 6), ("⅚", 5, 6), ("⅛", 1, 8), ("⅜", 3, 8), ("⅝", 5, 8), ("⅞", 7, 8)]
UNI_CHARS = "".join(c for c, _n, _d in UNICODE_FRACS)
UNI_RE = re.compile(rf"(\d{{0,2}})([{UNI_CHARS}])")
FRAC_SLASH = "⁄"


def _row_script(row):
    """latin | devanagari | tamil: the script most of the row's letter tokens are written in"""
    from .gazetteer import script_of
    c = collections.Counter(script_of(t) for t in row["tokens"])
    c.pop(None, None)
    return c.most_common(1)[0][0] if c else "latin"


def _fraction_surface(rng):
    """-> (kind, whole or None, numerator, denominator, token(s)) one Unicode-family surface, all 15 fractions equally likely"""
    ch, n, d = rng.choice([f for f in UNICODE_FRACS if not bad_symbol(f[0])])
    r = rng.random()
    if r < 0.50: return [ch]
    if r < 0.68: return [f"{rng.randint(1, 9)}{ch}"]                       # glued mixed: 2½
    if r < 0.78: return [str(rng.randint(1, 9)), ch]                       # spaced mixed: 2 ½
    if r < 0.90: return [f"{n}{FRAC_SLASH}{d}"]                            # fraction slash: 1⁄2
    return [str(rng.randint(1, 9)), f"{n}{FRAC_SLASH}{d}"]                 # 2 1⁄2


def _is_frac_token(t):
    core = t.strip(_PUNCT)
    return bool(UNI_RE.fullmatch(core)) or bool(re.fullmatch(r"\d{1,2}/\d{1,2}", core) and _proper(re.fullmatch(r"(\d{1,2})/(\d{1,2})", core)))


def c_unicode_fraction(row):
    out = []
    T = row["tokens"]
    for k, sp in enumerate(row["spans"]):
        if sp["leaf"] == "FRACTION" and _single(row, sp) and _is_frac_token(T[sp["i"]]): out.append((k, "fraction"))
        elif sp["leaf"] == "MEASURE" and sp["j"] - sp["i"] >= 2 and _is_frac_token(T[sp["i"]]): out.append((k, "measure"))
    return out


def _tail_of(tok):
    """trailing punctuation / glued suffix of a fraction token (`½-ல`, `1/2,`) so it survives the swap"""
    m = re.fullmatch(rf"[\d/{UNI_CHARS}{FRAC_SLASH}]+(.*)", tok)
    return m.group(1) if m else ""


def a_unicode_fraction(row, k, kind, rng):
    sp = row["spans"][k]
    old = row["tokens"][sp["i"]]
    tail = _tail_of(old)
    surf = _fraction_surface(rng)
    if kind == "fraction":
        new = replace_span(row, k, surf[:-1] + [surf[-1] + tail])
    else:
        rest = row["tokens"][sp["i"] + 1:sp["j"]]
        first_tail = tail if tail and not rest else ""
        new = replace_span(row, k, surf[:-1] + [surf[-1] + first_tail] + rest)
        if tail and rest:                                                    # a suffix glued to the old amount token cannot move: drop the row
            raise ValueError("glued")
    sp2 = new["spans"][k]
    return new, (sp2["i"], sp2["j"])


# ---- superscript units
SUP = {"ft": "ft²", "m": "m²", "cm": "cm²", "km": "km²", "mm": "mm²", "yd": "yd²", "in": "in²"}
SQ_UNITS = {"sqft": "ft²", "sq.ft": "ft²", "sq.ft.": "ft²", "sft": "ft²", "sq": None, "sqm": "m²", "sqkm": "km²", "m2": "m²", "ft2": "ft²", "km2": "km²", "cm2": "cm²",
            "m3": "m³", "cm3": "cm³"}
_SQ_PAIR = {"ft": "ft²", "feet": "ft²", "foot": "ft²", "m": "m²", "mtr": "m²", "meter": "m²", "meters": "m²", "metre": "m²", "metres": "m²", "km": "km²",
            "kilometer": "km²", "cm": "cm²", "yard": "yd²", "yards": "yd²"}


def _sq_unit(tokens):
    """tokens of a MEASURE span (number first) -> (index of the first unit token, token count of the unit, superscript form) or None"""
    for p in range(1, len(tokens)):
        w = norm(tokens[p])
        if w in ("sq", "square") and p + 1 < len(tokens) and norm(tokens[p + 1]) in _SQ_PAIR: return p, 2, _SQ_PAIR[norm(tokens[p + 1])]
        if SQ_UNITS.get(w): return p, 1, SQ_UNITS[w]
    m = re.fullmatch(r"(\d[\d,.]*)(sqft|sq\.?ft|sqm|m2|ft2|km2|cm2|sft|m3)(.*)", tokens[0].lower())
    return (0, 0, SQ_UNITS.get(m.group(2).replace("sq.ft", "sqft"))) if m else None


def c_superscript(row):
    out = []
    T = row["tokens"]
    for k, sp in enumerate(row["spans"]):
        if sp["leaf"] != "MEASURE": continue
        if _sq_unit(T[sp["i"]:sp["j"]]): out.append((k, None))
    return out


def a_superscript(row, k, _p, rng):
    sp = row["spans"][k]
    toks = row["tokens"][sp["i"]:sp["j"]]
    p, w, sup = _sq_unit(toks)
    if bad_symbol(sup): raise ValueError("held-out symbol")
    tail = ""
    last = toks[-1]
    m = re.fullmatch(r"(.*?)([-.,;:!?।'’].*)?", last)
    if w and p + w == len(toks) and m and m.group(2) and not m.group(2).startswith("."): tail = m.group(2)
    if w == 0:                                                              # glued: 1200sqft
        num = re.match(r"\d[\d,.]*", toks[0]).group(0)
        new_toks = [f"{num}{sup}"] if rng.random() < 0.5 else [num, sup]
    else:
        new_toks = toks[:p] + [sup] + toks[p + w:]
        if rng.random() < 0.35 and p == 1 and re.fullmatch(r"\d[\d,.]*", toks[0]): new_toks = [toks[0] + sup] + toks[p + w:]
    new_toks[-1] = new_toks[-1] + tail
    new = replace_span(row, k, new_toks)
    sp2 = new["spans"][k]
    return new, (sp2["i"], sp2["j"])


# ---- unit variety
_UNIT_SKIP = {"percent", "degree", "celsius", "fahrenheit", "hourc", "age", "yearold", "annum", "night", "workday", "workhour", "over", "iu", "bhk", "unit"}
_FRACTIONABLE = {"kg", "gram", "litre", "ml", "meter", "km", "cm", "inch", "feet", "acre", "ton", "quintal", "mile", "yard", "tbsp", "tsp", "cup", "spoon", "bowl",
                 "glass", "plate", "packet", "bottle", "pound", "ounce", "hectare", "mg"}
NATURAL_SHARE = 0.65                       # share of draws from the units that take a fraction (q flag + kitchen + weights / lengths / volumes)
_unit_cache = {}


def unit_table(heldout=None):
    """script -> (whole table, natural subset), each [(key, [surface tokens])], from frontend/data/measure_units.tsv (whole table minus chain / spelled / percent-like keys,
    multi-word units up to 2 tokens, no slash forms, held-out units excluded)"""
    from shared.paths import FRONTEND_DATA

    from .gazetteer import script_of
    key = id(heldout)
    if key in _unit_cache: return _unit_cache[key]
    out = {"latin": {}, "devanagari": {}, "tamil": {}}
    natural = set()
    for line in (FRONTEND_DATA / "measure_units.tsv").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"): continue
        f = line.split("\t")
        if len(f) < 2 or f[0] in _UNIT_SKIP: continue
        flags = f[8] if len(f) > 8 else ""
        if "c" in flags or "s" in flags: continue
        if "q" in flags or f[0] in _FRACTIONABLE: natural.add(f[0])
        for surf in f[1].split(","):
            surf = surf.strip().lstrip("~=").rstrip("!")
            words = surf.split()
            sc = script_of(surf)
            if not surf or not 1 <= len(words) <= 2 or sc is None or "/" in surf or any(ch.isdigit() for ch in surf) or "°" in surf: continue
            if sc == "latin" and (len(surf) < 2 or surf != surf.lower() and not surf.isupper()) and surf not in ("km", "kg"): continue
            if heldout and any(norm(w) in heldout for w in words): continue
            out[sc].setdefault(f[0], []).append(words)
    res = {sc: (sorted(d.items()), sorted((k, w) for k, w in d.items() if k in natural)) for sc, d in out.items()}
    _unit_cache[key] = res
    return res


_HELD = {"words": None, "symbols": []}


def bad_symbol(text):
    """True when `text` holds a held-out symbol (substring match, case sensitive)"""
    return any(sym in text for sym in _HELD["symbols"])


def _amount_len(tokens):
    """number of leading tokens of a MEASURE span that make the amount (a/b, w a/b, w uni, uni); 0 when the span does not start with a fraction"""
    if not _is_frac_token(tokens[0]) and not re.fullmatch(r"\d{1,2}", tokens[0]): return 0
    if _is_frac_token(tokens[0]): return 1
    return 2 if len(tokens) >= 3 and _is_frac_token(tokens[1]) else 0


def c_unit_variety(row):
    out = []
    T = row["tokens"]
    for k, sp in enumerate(row["spans"]):
        if sp["leaf"] != "MEASURE": continue
        toks = T[sp["i"]:sp["j"]]
        a = _amount_len(toks)
        if a and 1 <= len(toks) - a <= 2: out.append((k, a))
    return out


def a_unit_variety(row, k, a, rng):
    from .gazetteer import script_of
    from .name_swaps import split_token
    sp = row["spans"][k]
    toks = row["tokens"][sp["i"]:sp["j"]]
    amount, unit = toks[:a], toks[a:]
    _lead, _core, tail = split_token(unit[-1])
    whole, natural = unit_table(_HELD["words"])[script_of(" ".join(unit)) or "latin"]
    table = natural if natural and rng.random() < NATURAL_SHARE else whole
    if not table: raise ValueError("no units")
    _key, surfaces = rng.choice(table)
    new_unit = list(rng.choice(surfaces))
    if a == 1 and re.fullmatch(r"\d{1,2}/\d{1,2}", amount[0]) and rng.random() < 0.5:
        amount = [str(rng.randint(1, 9)), amount[0]]                          # a mixed amount too
    new_unit[-1] = new_unit[-1] + tail
    new = replace_span(row, k, amount + new_unit)
    sp2 = new["spans"][k]
    return new, (sp2["i"], sp2["j"])


# ---- mixed contrast: rows where a whole number and a fraction must NOT merge
AND_WORD = {"latin": {"hi-en": ("aur", "hi"), "ta-en": ("matrum", "ta")}, "devanagari": {"hi-en": ("और", "hi"), "ta-en": ("மற்றும்", "ta")},
            "tamil": {"hi-en": ("और", "hi"), "ta-en": ("மற்றும்", "ta")}}
DATE_CUES = {"latin": {"hi-en": [("tareekh", "hi"), ("date", "en")], "ta-en": [("thethi", "ta"), ("date", "en")]},
             "devanagari": {"hi-en": [("तारीख", "hi")], "ta-en": [("தேதி", "ta")]}, "tamil": {"hi-en": [("तारीख", "hi")], "ta-en": [("தேதி", "ta")]}}
MARK_CUES = {"latin": {"hi-en": [("marks", "en"), ("score", "en"), ("rating", "en")], "ta-en": [("marks", "en"), ("score", "en"), ("rating", "en")]},
             "devanagari": {"hi-en": [("अंक", "hi")], "ta-en": [("மதிப்பெண்", "ta")]}, "tamil": {"hi-en": [("अंक", "hi")], "ta-en": [("மதிப்பெண்", "ta")]}}


def insert_tokens(row, pos, tokens, langs, spans):
    """insert `tokens` (with `langs`) at index `pos`; `spans` = [(rel_i, rel_j, leaf, s)] new spans (relative to pos). Later spans shift."""
    r = copy.deepcopy(row)
    n = len(tokens)
    r["tokens"][pos:pos] = tokens
    r["langs"][pos:pos] = langs
    r["tags"][pos:pos] = ["PLAIN"] * n
    for o in r["spans"]:
        if o["i"] >= pos: o["i"] += n; o["j"] += n
    for i, j, leaf, s in spans:
        for x in range(pos + i, pos + j): r["tags"][x] = leaf
        r["spans"].append({"i": pos + i, "j": pos + j, "leaf": leaf, "s": s})
    r["spans"].sort(key=lambda o: (o["i"], o["j"]))
    return r


FOLLOW_OK = {"ko", "tak", "se", "ke", "ki", "ka", "par", "pe", "mein", "ne", "को", "तक", "से", "के", "की", "का", "पर", "में", "ने", "ku", "kku", "la", "varai", "varaikum",
             "வரை", "முதல்", "க்கு", "ல", "hai", "hain", "है", "हैं", "ஆ", "இருக்கு"}


def _date_follow_ok(T, p):
    """a fraction at p can become a date / score only where a postposition, a copula or the sentence end follows (a noun like `share` cannot)"""
    if p + 1 >= len(T): return True
    t = T[p + 1]
    return norm(t) in FOLLOW_OK or not any(ch.isalnum() for ch in t)


def c_mixed_contrast(row):
    out = []
    T = row["tokens"]
    for k, sp in enumerate(row["spans"]):
        if sp["leaf"] != "FRACTION" or not _single(row, sp): continue
        m = FRAC.fullmatch(T[sp["i"]])
        if m and _proper(m): out.append((k, (m.group(1), m.group(2), _date_follow_ok(T, sp["i"]))))
    return out


def a_mixed_contrast(row, k, nd, rng):
    """the fraction stays a FRACTION after a separate whole number (list `3,` / `3 aur`), or becomes a date / a score by a cue word"""
    i = row["spans"][k]["i"]
    pair, sc, lang = row["pair"], _row_script(row), row["langs"][i]
    a, b = int(nd[0]), int(nd[1])
    kind = rng.choice(["list", "and", "date", "score"] if nd[2] else ["list", "and"])
    if kind == "list":
        new = insert_tokens(row, i, [f"{rng.randint(1, 9)},"], [lang], [(0, 1, "CARDINAL", "CARDINAL.default")])
        target = "FRACTION"
    elif kind == "and":
        w, wl = AND_WORD[sc][pair]
        new = insert_tokens(row, i, [str(rng.randint(1, 9)), w], [lang, wl], [(0, 1, "CARDINAL", "CARDINAL.default")])
        target = "FRACTION"
    else:
        date = kind == "date"
        cue, cl = rng.choice((DATE_CUES if date else MARK_CUES)[sc][pair])
        leaf, s = ("DATETIME", "DATETIME.default") if date else ("SCORE", "SCORE.out_of")
        r = replace_span(row, k, [f"{a}/{b}" if not date or b <= 12 else f"{rng.randint(1, 28)}/{rng.randint(1, 12)}"])
        r["tags"][i] = leaf
        r["spans"][k].update(leaf=leaf, s=s)
        new = insert_tokens(r, i, [cue], [cl], [])
        target = leaf
    sp2 = next(x for x in new["spans"] if x["leaf"] == target and x["i"] >= i)
    return new, (sp2["i"], sp2["j"])


FAMILY.update({"unicode_fraction": (c_unicode_fraction, a_unicode_fraction), "superscript_unit": (c_superscript, a_superscript),
               "unit_variety": (c_unit_variety, a_unit_variety), "mixed_contrast": (c_mixed_contrast, a_mixed_contrast)})


# ---- unit symbols (1 Dec): the warm retrains read `12 m³`, `36.6 ℃` as FRACTION (after 3,000 Unicode-fraction swaps and almost no
# unit symbols). A measure's unit word becomes its symbol form; the label stays MEASURE. The held-out symbols (m³ ℃ ℉ km² mm³) are
# never written (bad_symbol), so the suite's held-out rows still test the generalisation.
_TEMP = {"degree", "degrees", "deg", "डिग्री", "டிகிரி", "degree-celsius", "°", "°c"}
_SYM_OF = {"m": ["m²"], "metre": ["m²"], "meter": ["m²"], "metres": ["m²"], "meters": ["m²"], "mtr": ["m²"], "मीटर": ["m²"], "மீட்டர்": ["m²"],
           "cm": ["cm²", "cm³"], "ft": ["ft²", "ft³"], "feet": ["ft²", "ft³"], "foot": ["ft²"], "inch": ["in²"], "inches": ["in²"], "sqft": ["ft²"],
           "kmph": ["km/h"], "kmh": ["km/h"], "km/hr": ["km/h"], "mcg": ["µg"], "microgram": ["µg"], "micrograms": ["µg"], "cc": ["cm³"]}
_TEMP_TAIL = {"celsius", "c", "centigrade", "सेल्सियस", "செல்சியஸ்", "fahrenheit", "f"}


def _unit_at(tokens):
    """tokens of a MEASURE span, number first -> (index of the unit token, token count it takes, [symbol forms]) or None"""
    for p in range(1, len(tokens)):
        w = norm(tokens[p])
        if w in _TEMP:
            nxt = norm(tokens[p + 1]) if p + 1 < len(tokens) else ""
            far = nxt in ("fahrenheit", "f")
            return p, 2 if nxt in _TEMP_TAIL else 1, ["°F"] if far else ["°C", "°C", "°"]
        if w in _SYM_OF: return p, 1, _SYM_OF[w]
    return None


def c_unit_symbol(row):
    T = row["tokens"]
    return [(k, None) for k, sp in enumerate(row["spans"]) if sp["leaf"] == "MEASURE" and sp["j"] - sp["i"] >= 2
            and re.fullmatch(r"\d[\d,.]*", T[sp["i"]].strip(_PUNCT)) and _unit_at(T[sp["i"]:sp["j"]])]


def a_unit_symbol(row, k, _p, rng):
    sp = row["spans"][k]
    toks = row["tokens"][sp["i"]:sp["j"]]
    p, w, forms = _unit_at(toks)
    if p != 1 or p + w != len(toks): raise ValueError("unit not right after the number, or not last")   # 280 newton metre: no
    sym = rng.choice(forms)
    if bad_symbol(sym): raise ValueError("held-out symbol")
    if sym == "m²" and rng.random() < 0.65: raise ValueError("thin m²")       # metre rows dominate (a distance read as an area): keep a third
    last = toks[-1]
    m = re.fullmatch(r"(.*?)([-.,;:!?।'’)\]}\"”].*)?", last)
    tail = (m.group(2) or "") if m else ""
    num = toks[0]
    glued = sym.startswith("°") or rng.random() < 0.4
    new_toks = ([num + sym] if glued else [num, sym]) if p == 1 else toks[:p] + [sym]
    new_toks[-1] = new_toks[-1] + tail
    new = replace_span(row, k, new_toks)
    sp2 = new["spans"][k]
    return new, (sp2["i"], sp2["j"])


FAMILY["unit_symbol"] = (c_unit_symbol, a_unit_symbol)
NEW_CAPS["unit_symbol"] = 3000
REPEAT["unit_symbol"] = 3


# ---- unit shapes (1 Dec, after "40 x 30 x 20 cm." was left unread): every tagger since V2 splits these. Labels stay exact: the whole
# measure is one MEASURE span; several ₹ amounts are separate MONEY spans with `+` plain.
_LEN = {"cm", "mm", "m", "metre", "meter", "metres", "meters", "ft", "feet", "inch", "inches"}       # sizes; km is a distance
_TIMES_UNITS = {"mg", "ml", "g", "gm", "kg", "litre", "liter", "l", "ltr", "gb", "mb"}
_CAPS = {"cm", "mm", "kg", "km", "ml", "gb", "mb", "mp", "kw", "kwh", "hz", "mah", "gm", "ltr"}
_ELEC = ["V", "W", "A", "mAh", "Hz", "kW", "MP", "V", "W"]
_NUMTOK = re.compile(r"^\d+(?:\.\d+)?$")


def _num_unit(row, k):
    sp = row["spans"][k]; T = row["tokens"]
    if sp["leaf"] != "MEASURE" or sp["j"] - sp["i"] != 2 or not _NUMTOK.match(T[sp["i"]].strip(_PUNCT)): return None
    return norm(T[sp["i"] + 1])


def _tail(tok):
    m = re.fullmatch(r"(.*?)([-.,;:!?।'’)\]}\"”].*)?", tok)
    return (m.group(2) or "") if m else ""


def c_dims(row):
    return [(k, None) for k in range(len(row["spans"])) if _num_unit(row, k) in _LEN]


def a_dims(row, k, _p, rng):
    sp = row["spans"][k]; n1, u = row["tokens"][sp["i"]], row["tokens"][sp["i"] + 1]
    nums = [n1.strip(_PUNCT)] + [str(rng.randint(2, 200)) for _ in range(rng.choice([1, 2, 2]))]
    sep = rng.choice(["x", "x", "x", "X", "×"])
    toks = [sep.join(nums)] if rng.random() < 0.3 else [t for n in nums for t in (n, sep)][:-1]
    new = replace_span(row, k, toks + [u]); sp2 = new["spans"][k]
    return new, (sp2["i"], sp2["j"])


def c_times(row):
    return [(k, None) for k in range(len(row["spans"])) if _num_unit(row, k) in _TIMES_UNITS]


def a_times(row, k, _p, rng):
    sp = row["spans"][k]; n, u = row["tokens"][sp["i"]], row["tokens"][sp["i"] + 1]
    toks = [str(rng.randint(2, 6)), rng.choice(["x", "x", "×"]), n, u]
    new = replace_span(row, k, toks); sp2 = new["spans"][k]
    return new, (sp2["i"], sp2["j"])


def c_unit_caps(row):
    return [(k, None) for k in range(len(row["spans"])) if _num_unit(row, k) in _CAPS]


def a_unit_caps(row, k, _p, rng):
    sp = row["spans"][k]; n, u = row["tokens"][sp["i"]], row["tokens"][sp["i"] + 1]
    t = _tail(u); core = u[:len(u) - len(t)] if t else u
    toks = [n.strip(_PUNCT) + core.upper() + t] if rng.random() < 0.3 else [n, core.upper() + t]
    new = replace_span(row, k, toks); sp2 = new["spans"][k]
    return new, (sp2["i"], sp2["j"])


def c_elec(row):
    return [(k, None) for k in range(len(row["spans"])) if _num_unit(row, k) is not None]


def a_elec(row, k, _p, rng):
    sp = row["spans"][k]; n, u = row["tokens"][sp["i"]], row["tokens"][sp["i"] + 1]
    e = rng.choice(_ELEC); t = _tail(u)
    toks = [n.strip(_PUNCT) + e + t] if rng.random() < 0.25 else [n, e + t]
    new = replace_span(row, k, toks); sp2 = new["spans"][k]
    return new, (sp2["i"], sp2["j"])


_RUP = re.compile(r"^(₹|Rs\.?|INR)?([\d,]+)$")


def c_money_multi(row):
    T = row["tokens"]
    return [(k, None) for k, sp in enumerate(row["spans"]) if sp["leaf"] == "MONEY" and sp["j"] - sp["i"] == 1 and re.match(r"^₹[\d,]+$", T[sp["i"]])]


def a_money_multi(row, k, _p, rng):
    """₹2,499 -> ₹2,499 (₹1,999 + ₹500 or ₹1,200 + ₹216: one MONEY span per amount, `+` plain in the span's language"""
    sp = row["spans"][k]; i = sp["i"]; lang = row["langs"][i]
    a = rng.randint(100, 9000); b = rng.randint(20, 900)
    paren = True                                                        # bare side-by-side amounts are not how replies write it
    first = row["tokens"][i]
    new_t = [first, ("(" if paren else "") + f"₹{a:,}", "+", f"₹{b:,}" + (")" if paren else "")]
    r = copy.deepcopy(row)
    r["tokens"][i:i + 1] = new_t; r["langs"][i:i + 1] = [lang] * 4; r["tags"][i:i + 1] = ["MONEY", "MONEY", "PLAIN", "MONEY"]
    d = 3; out = []
    for o in r["spans"]:
        if o["i"] == i and o["j"] == i + 1:
            out += [dict(o, i=i, j=i + 1), dict(o, i=i + 1, j=i + 2), dict(o, i=i + 3, j=i + 4)]
        elif o["i"] > i: out.append(dict(o, i=o["i"] + d, j=o["j"] + d))
        else: out.append(o)
    r["spans"] = out
    return r, (i, i + 4)


FAMILY.update({"dims": (c_dims, a_dims), "times": (c_times, a_times), "unit_caps": (c_unit_caps, a_unit_caps), "elec": (c_elec, a_elec),
               "money_multi": (c_money_multi, a_money_multi)})
NEW_CAPS.update({"dims": 2500, "times": 1500, "unit_caps": 1500, "elec": 1500, "money_multi": 1500})
REPEAT.update({"dims": 2, "unit_caps": 2})


# ---------------------------------------------------------------------------------------------------------------- filters

def load_heldout_symbols(path):
    """the held-out `symbols` strings (math signs, odd fractions, units with exponents): never generated, matched as substrings of a token"""
    p = Path(path) if path else None
    if not p or not p.exists(): return []
    with open(p, encoding="utf-8") as _fh2:
        d = json.load(_fh2)
    return sorted({x for x in d.get("symbols", []) if isinstance(x, str) and x})


def load_heldout(path):
    """every string in the JSON file (nested), lower-cased, split into words -> set"""
    p = Path(path) if path else None
    if not p or not p.exists(): return None
    words = set()

    def walk(x):
        if isinstance(x, str): words.update(norm(w) for w in x.split())
        elif isinstance(x, dict):
            for v in x.values(): walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x: walk(v)
    with open(p, encoding="utf-8") as _fh1:
        walk(json.load(_fh1))
    words.discard("")
    return words


def usable(row):
    rid, src = str(row.get("id", "")), str(row.get("source", ""))
    return not (rid.startswith("claude_synth") or "claude" in src.lower() or "claude" in str(row.get("file", "")).lower()
                or src == "swap" or row.get("split") not in (None, "train"))


def gate_ok(row, span):
    """no renderer-failed span overlaps the swapped span (None if the renderer is unavailable)"""
    from .gates import render_fails
    return not any(i < span[1] and span[0] < j for i, j, _ in render_fails(row))


def run(rows, out_dir, per_family=3000, heldout=None, gate=True, log=print, families=None, caps=None, symbols=None):
    """families: names to run (default the C1 five); caps: {family: cap} overriding per_family (NEW_CAPS for the C2 families)"""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    _HELD["words"] = heldout
    _HELD["symbols"] = list(symbols or [])
    pool = [r for r in rows if usable(r)]
    pool.sort(key=lambda r: r["id"])
    stats = {}
    families = families or FAMILIES
    caps = {**{f: per_family for f in families}, **{f: NEW_CAPS[f] for f in families if f in NEW_CAPS and f not in FAMILIES}, **(caps or {})}
    for fam in families:
        t0 = time.time()
        cand_fn, apply_fn = FAMILY[fam]
        cands = []
        for r in pool:
            for k, payload in cand_fn(r):
                for v in range(REPEAT.get(fam, 1)): cands.append((r, k, payload, v))
        n_cand = len(cands)
        rng = rng_for("final_v7_swaps", fam)
        rng.shuffle(cands)
        cap = caps[fam]
        c = collections.Counter(candidates=n_cand)
        outrows, examples, seen = [], [], set()
        for r, k, payload, v in cands:
            if len(outrows) >= cap: break
            try: new, span = apply_fn(r, k, payload, rng)
            except ValueError: c["skipped"] += 1; continue
            new.update(id=f"swap:{fam}:{r['id']}:{v}", source="swap", file="swaps")
            new.pop("recon", None)
            if new["tokens"] == r["tokens"] or tuple(new["tokens"]) in seen: c["same_text"] += 1; continue
            seen.add(tuple(new["tokens"]))
            if not consistent(new): c["inconsistent"] += 1; continue
            if heldout and any(norm(t) in heldout for t in new["tokens"]): c["heldout"] += 1; continue
            if _HELD["symbols"] and bad_symbol(" ".join(new["tokens"])): c["heldout"] += 1; continue
            if gate:
                try:
                    if not gate_ok(new, span): c["gate_fail"] += 1; continue
                except Exception: c["gate_error"] += 1; continue  # noqa: BLE001 - a failing item is recorded, the run goes on
            outrows.append(new)
            if len(examples) < 5: examples.append((r, new, span))
        if fam == "count" and "id_contrast" in caps: caps["id_contrast"] = min(per_family, len(outrows))
        with open(out_dir / f"{fam}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(o, ensure_ascii=False, sort_keys=True) + "\n" for o in sorted(outrows, key=lambda o: o["id"]))
        c["written"] = len(outrows)
        stats[fam] = (c, examples, time.time() - t0)
        log(f"{fam}: {dict(c)} ({time.time() - t0:.0f}s)")
    return stats


def write_stats(stats, out_dir, heldout_used):
    L = ["# final_v7 value swaps", "", f"held-out vocabulary applied: {'yes' if heldout_used else 'no (file missing)'}", "",
         "| family | candidates | written | gate_fail | heldout dropped |", "|---|---|---|---|---|"]
    for fam, (c, _e, _t) in stats.items():
        L.append(f"| {fam} | {c['candidates']} | {c['written']} | {c['gate_fail'] + c['gate_error']} | {c['heldout']} |")
    for fam, (_c, ex, _t) in stats.items():
        L += ["", f"## {fam}", ""]
        for old, new, (i, j) in ex:
            L.append(f"- `{new['id']}`: `{' '.join(old['tokens'])}` -> `{' '.join(new['tokens'])}` "
                     f"(span {i}:{j} {' '.join(new['tokens'][i:j])} = {new['tags'][i]})")
    (Path(out_dir) / "stats.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--per-family", type=int, default=3000)
    ap.add_argument("--heldout", type=Path, default=HELDOUT)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--families", default="old", help="old (C1: count, id_contrast, mixed_fraction, dot_clock, decimal_contrast) | new (C2: unicode_fraction, "
                    "superscript_unit, unit_variety, mixed_contrast) | all | a,b,c")
    ap.add_argument("--caps", default="", help="family=N,family=N overriding the caps (new families default to NEW_CAPS)")
    a = ap.parse_args(argv)
    with open(a.inp, encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh if l.strip()]
    held = load_heldout(a.heldout)
    if held is None: print(f"held-out file {a.heldout} not found: skipping the held-out filter")
    fams = {"old": FAMILIES, "new": NEW_FAMILIES, "all": FAMILIES + NEW_FAMILIES}.get(a.families) or a.families.split(",")
    caps = {k: int(v) for k, v in (x.split("=") for x in a.caps.split(",") if x)}
    stats = run(rows, a.out_dir, a.per_family, held, gate=not a.no_gate, families=fams, caps=caps, symbols=load_heldout_symbols(a.heldout))
    write_stats(stats, a.out_dir, held is not None)


if __name__ == "__main__":
    main()
