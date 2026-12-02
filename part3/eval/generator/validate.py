"""Code checks on Gemma's output. Two kinds of result:

  errors  hard problems: the answer is sent back once with a FIX turn; if still wrong the row is marked failed
  flags   soft problems: the row goes to the human pass; nothing is changed automatically

fill        WRITE: put the brief's surfaces into the reply's placeholders, and check them
check_gold  NORMALISE: spans, classes, readings, the spoken rewrite
base_kind   map a v1 "other" kind onto the tagger's 14 classes
"""
import itertools
import re

from eval.scoring.text import (
    BANNED_IN_SPOKEN,
    CURRENCY,
    NEEDS_SPAN,
    ROMAN_HI,
    ROMAN_TA,
    appears_in,
    has,
    norm,
)

from .const import FACT_CLASSES, MAX_WORDS, OTHER_KINDS

PH = re.compile(r"\{([FXAN]\d+)\}")


def fill(brief, reply):
    """-> (filled text, errors)"""
    errors, keys = [], {f["key"]: f["surface"] for f in brief["facts"]}
    keys.update({x["key"]: x["surface"] for x in brief["extras"]})
    keys.update({a["key"]: a["abbr"] for a in brief["abbrs"]})
    keys.update({f"N{i + 1}": ((n["title"] + " ") if n.get("title") else "") + n["shown"] for i, n in enumerate(brief["names"])})
    reply = reply.strip().strip('"').splitlines()[0].strip() if reply.strip() else ""
    found = PH.findall(reply)
    for k in keys:
        c = found.count(k)
        if c != 1: errors.append(f"placeholder {{{k}}} must appear exactly once (found {c} times)")
    for k in set(found) - set(keys): errors.append(f"unknown placeholder {{{k}}}: remove it")
    bare = PH.sub(" ", reply)
    stray = [m.group(0) for m in re.finditer(r"\S*(?:(?<![A-Za-z])[\d०-९]+(?![A-Za-z])|[₹$@%])\S*", bare)]   # SpO2, 5G are fine
    if stray: errors.append(f"remove {stray[:6]}: numbers, '₹', '$', '@' and '%' may appear ONLY through the placeholders")
    if "{" in bare or "}" in bare: errors.append("stray braces: write placeholders exactly as {F1}")
    if brief["pair"] == "hi-en" and has("devanagari", bare): errors.append("hi-en Hindi must be in Latin letters, no Devanagari")
    if brief["pair"] == "ta-en" and not has("tamil", bare): errors.append("ta-en Tamil words must be in Tamil script")
    for m in PH.finditer(reply):                               # unit word repeated next to a placeholder ("{F1} baje")
        sur = keys.get(m.group(1), "").lower().split()
        after, before = reply[m.end():].lower().split()[:1], reply[:m.start()].lower().split()[-1:]
        if sur and ((after and after[0].strip(".,") == sur[-1]) or (before and before[0].strip(".,") == sur[0] and len(sur) > 1)):
            errors.append(f'"{sur[-1] if after else sur[0]}" is repeated next to {{{m.group(1)}}}, which already contains it')
        glued = re.match(r"-?([\u0b80-\u0bff]+)", reply[m.end():])           # Tamil suffix glued after the placeholder
        if sur and glued and sur[-1].endswith(glued.group(1)):
            errors.append(f'{{{m.group(1)}}} already ends in "{glued.group(1)}": do not add it again')
    text = PH.sub(lambda m: keys.get(m.group(1), m.group(0)), reply)
    if len(text.split()) > MAX_WORDS: errors.append(f"the reply has {len(text.split())} words after filling; the limit is {MAX_WORDS}")
    return text, errors


# ----------------------------------------------------------------------------------------------------------- NORMALISE
def _covered(text, surfaces):
    cov = [False] * len(text)
    for s in surfaces:
        if not s: continue
        for m in re.finditer(re.escape(s), text):
            for i in range(m.start(), m.end()): cov[i] = True
    return cov


_ORDINAL_WORD = re.compile(r"\b(first|second|third|\w+th)\b|(वाँ|वीं|वें|वां)$|(ஆம்|ஆவது|வது)$", re.IGNORECASE)


def base_kind(o):
    """v1 "other" kind -> one of OTHER_KINDS (the tagger's 14-class set). Readings never change, only the label."""
    k, s, pref = o.get("kind"), o.get("surface", ""), o.get("preferred", "")
    letters, digits = bool(re.search(r"[A-Za-z\u0900-\u097f\u0b80-\u0bff]", s)), bool(re.search(r"[0-9०-९]", s))
    if k in OTHER_KINDS:
        if k == "ORDINAL" and re.fullmatch(r"\d+\.", s.strip()): return "CARDINAL"        # list markers "1." are read "one"
        return k
    if k == "ABBREV": return "ABBREVIATION"
    if k in ("CODE", "VERSION"): return "LETTERS" if letters and not digits and re.fullmatch(r"[A-Z]+", s.strip(".")) else "ID"
    if k == "PRODUCT":                                          # S24PLUS, OKB-153, ஜி5, 777-200 -> ID; Dolo 650, ITR 1 -> CARDINAL
        glued = any(re.search(r"[^\W\d_]", w) and re.search(r"\d", w) for w in s.split()) or re.search(r"\d-\d", s)
        return "ID" if glued or not digits else "CARDINAL"
    if k in ("SYMBOL", "SCORE"):
        if re.search(r"%|percent|प्रतिशत|फ़ीसदी|சதவீத", s, re.IGNORECASE): return "MEASURE"
        return "CARDINAL" if digits else "PLAIN"
    if k == "ROMAN": return "ORDINAL" if _ORDINAL_WORD.search(pref.strip()) else "CARDINAL"
    return k


def check_gold(row, ans):
    """row: {pair, text, slice, brief?}; ans: parsed NORMALISE JSON. -> (errors, flags)"""
    errors, flags, text = [], [], row["text"]
    for key in ("facts", "others", "names", "normalised"):
        if key not in ans: errors.append(f'missing key "{key}"')
    if errors: return errors, flags
    spans = [("fact", s) for s in ans["facts"]] + [("other", s) for s in ans["others"]]
    for kind, s in spans:
        sur = s.get("surface", "")
        if not sur or sur not in text: errors.append(f'{kind} surface "{sur}" is not copied exactly from the reply'); continue
        if kind == "fact" and s.get("cls") not in FACT_CLASSES: errors.append(f'fact "{sur}": cls must be one of {"|".join(FACT_CLASSES)}')
        if kind == "other" and s.get("kind") not in OTHER_KINDS: errors.append(f'other "{sur}": kind must be one of {"|".join(OTHER_KINDS)}')
        rd = s.get("readings") or []
        need = (2 if s.get("cls") in ("ID", "PHONE") else 3 if s.get("cls") == "EMAIL" else 4) if kind == "fact" else 1   # IDs: code adds the singles
        if len(rd) < need: errors.append(f'{kind} "{sur}": too few readings ({len(rd)}; at least {need})')
        if kind == "fact" and s.get("cls") != "EMAIL":
            native = "devanagari" if row["pair"] == "hi-en" else "tamil"
            if not any(not has("devanagari", r) and not has("tamil", r) for r in rd): errors.append(f'fact "{sur}": add an all-English reading in Latin letters')
            if not any(has(native, r) for r in rd): errors.append(f'fact "{sur}": add a reading in {"Devanagari" if native == "devanagari" else "Tamil script"}')
        if kind == "other" and re.fullmatch(r"[A-Za-z]+", sur) and not sur.isupper() and norm(s.get("preferred", "")) == norm(sur):
            errors.append(f'"{sur}" is an ordinary word a voice can already read: remove it from "others"')
        if kind == "other" and CURRENCY.match(sur.strip()) and \
                any(re.search(r"\d", text[max(0, m.start() - 3):m.end() + 3]) for m in re.finditer(re.escape(sur), text)):
            errors.append(f'"{sur}" is a currency mark: it belongs inside its MONEY fact span, not in "others"')
        if norm(s.get("preferred", "")) not in {norm(r) for r in rd}: errors.append(f'{kind} "{sur}": preferred is not one of its readings')
        if norm(s.get("preferred", "")) and not appears_in(s["preferred"], ans["normalised"]):
            errors.append(f'{kind} "{sur}": its preferred reading does not appear in "normalised"')
        bad = [r for r in rd if BANNED_IN_SPOKEN.search(r)]
        if bad: errors.append(f'{kind} "{sur}": readings must be words, no digits or symbols: {bad[:3]}')
    for n in ans["names"]:
        if n.get("surface") and n["surface"] not in text: errors.append(f'name surface "{n["surface"]}" is not copied exactly from the reply')
    cov = _covered(text, [s.get("surface", "") for _, s in spans] + [n.get("surface", "") for n in ans["names"]])
    for m in re.finditer(r"\S+", text):
        tok = m.group(0)
        if NEEDS_SPAN.search(tok) and not any(cov[i] for i in range(m.start(), m.end()) if NEEDS_SPAN.match(text[i])):
            errors.append(f'"{tok}" contains a digit or symbol but is in no fact or other span')
    foreign = re.findall(r"[\u0980-\u0b7f\u0c00-\u0dff]", ans["normalised"])        # Bengali..Oriya, Telugu..Sinhala
    if foreign: errors.append(f'"normalised" contains characters of another Indic script ({"".join(sorted(set(foreign)))[:10]}): use only Latin, Devanagari or Tamil')
    fact_ranges = [(m.start(), m.end()) for s in ans["facts"] if s.get("surface") for m in re.finditer(re.escape(s["surface"]), text)]
    for s in ans["others"]:
        occ = [(m.start(), m.end()) for m in re.finditer(re.escape(s.get("surface", "") or "\0"), text)]
        if occ and all(any(a <= st and en <= b for a, b in fact_ranges) for st, en in occ):
            errors.append(f'other "{s["surface"]}" lies inside a fact span: remove it from "others"')
    nw, tw = norm(ans["normalised"]).split(), norm(text).split()
    inside = {a for _, s in spans for p in [norm(s.get("preferred", "")).split()] for a, b in itertools.pairwise(p) if a == b}
    twice = {a for a, b in itertools.pairwise(nw) if a == b and len(a) > 1} - {a for a, b in itertools.pairwise(tw) if a == b} - inside
    if twice: errors.append(f'"normalised" repeats {sorted(twice)[:3]} twice in a row; a word already in the reply must not be added again by a reading')
    roman = [w for w in re.findall(r"[A-Za-z]+", ans["normalised"]) if w.lower() in (ROMAN_HI if row["pair"] == "hi-en" else ROMAN_TA)]
    if len(roman) >= 2:
        errors.append(f'"normalised" keeps {"Hindi" if row["pair"] == "hi-en" else "Tamil"} words in Latin letters {roman[:4]}: write every '
                      f'{"Hindi word in Devanagari" if row["pair"] == "hi-en" else "Tamil word in Tamil script"}; only English words stay in Latin letters')
    left = BANNED_IN_SPOKEN.findall(ans["normalised"])
    if left: errors.append(f'"normalised" still contains {sorted(set(left))}: write them as words')
    b = row.get("brief")
    if b:                                                       # generated rows: every planted item must be annotated
        fact_text = " ".join(s["surface"] for s in ans["facts"] if s.get("surface"))
        all_text = " ".join(s.get("surface", "") for _, s in spans)
        for f in b["facts"]:
            if f["surface"] not in fact_text and not any(s.get("surface", "") in f["surface"] and s.get("surface") for s in ans["facts"]):
                errors.append(f'the {f["kind"].replace("_", " ")} "{f["surface"]}" must be a fact')
        for x in b["extras"]:                                    # balance slice: a planted span must get its planned class
            if x.get("cls") and not any(s.get("surface", "").strip(".,") == x["surface"] and s.get("kind") == x["cls"] for s in ans["others"]):
                errors.append(f'"{x["surface"]}" must be listed in "others" on its own, with surface exactly "{x["surface"]}" and kind {x["cls"]}')
        for a in b["abbrs"]:
            if a["abbr"].rstrip(".") not in all_text: errors.append(f'the abbreviation "{a["abbr"]}" must be listed in "others"')
            else:
                exp = {norm(e) for e in a["exp"]}
                got = [s for _, s in spans if a["abbr"].rstrip(".") in s.get("surface", "")]
                if got and not any(norm(r) in exp or any(e in norm(r) for e in exp) for r in got[0].get("readings", [])):
                    flags.append(f"abbr_expansion_differs:{a['abbr']}")
    if not ans["facts"]: flags.append("no_official_fact")
    if row["pair"] == "hi-en" and has("tamil", ans["normalised"]):
        tamil_words = re.findall(r"[\u0b80-\u0bff]+", ans["normalised"])[:3]
        errors.append(f'"normalised" of a hi-en reply contains Tamil words {tamil_words}: write them in Devanagari or English')
    if row["pair"] == "ta-en" and has("devanagari", ans["normalised"]):
        hindi_words = re.findall(r"[\u0900-\u097f]+", ans["normalised"])[:3]
        errors.append(f'"normalised" of a ta-en reply contains Hindi words {hindi_words}: '
                      'write them in Tamil script (thousand = ஆயிரம் / ஆயிரத்து, 2025 = இரண்டாயிரத்து இருபத்தைந்து) or English')
    for _, s in spans:                                          # the same leak inside readings
        other = "devanagari" if row["pair"] == "ta-en" else "tamil"
        if any(has(other, r) for r in s.get("readings") or []):
            errors.append(f'"{s.get("surface")}": a reading mixes in {"Hindi (Devanagari)" if other == "devanagari" else "Tamil"} script; use only {"Tamil" if other == "devanagari" else "Devanagari"} or English words')
    return errors, flags
