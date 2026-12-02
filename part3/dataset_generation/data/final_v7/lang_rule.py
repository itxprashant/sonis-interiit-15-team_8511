"""The reading-language rules for number facts (RULES v7a "lang", CONVENTIONS C2/C3), as code.

  Used by fixes.py (training rows) and by eval/curation/lang_rule.py (the gold check CLI).

A number fact (MONEY RANGE SCORE MEASURE DATETIME CARDINAL ORDINAL FRACTION) is read in:
  0. en for a weekday range (Mon-Fri, Sat-Sun).
  1. NATIVE when a span token holds Devanagari / Tamil script (4:30க்கு, 3 லட்சம்), or a native cue word sits inside the span or right
     after it (baje, rupaye, din ...), or the joiner of a RANGE is se / tak. C2 exception: a native suffix glued to an English clock
     cue (`7 PM-க்கு`) does not make it native.
  2. en when AM / PM / hrs sits inside the span or right after it.
  3. else the 2 nearest PLAIN tokens on each side (tokens of other spans and tokens without letters skipped): more native -> native,
     more en -> en, a tie -> the first such token after the span (none after: the nearest before; none at all: native).
"""
from __future__ import annotations

import re

NUMBER = {"MONEY", "RANGE", "SCORE", "MEASURE", "DATETIME", "CARDINAL", "ORDINAL", "FRACTION"}
CUES = {"baje", "bje", "mani", "manikku", "rupaye", "rubai", "latcham", "kodi", "aayiram", "din", "mahine", "saal", "ghante", "log",
        "baar", "naal", "nimisham", "peru", "varusham"}
NATIVE = re.compile(r"[ऀ-ॿ஀-௿]")
LETTER = re.compile(r"[A-Za-zऀ-ॿ஀-௿]")
CLOCK = re.compile(r"(?i)^[\d:.]*(am|pm|a\.m\.?|p\.m\.?|hrs?)$")
WEEKDAY = re.compile(r"(?i)^(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)(day)?$")


def _word(t):
    return re.sub(r"^[^\wऀ-ॿ஀-௿]+|[^\wऀ-ॿ஀-௿]+$", "", t).lower()


def _latin_head(t):
    """'7pm-க்கு' -> '7pm' (the Latin part before a glued native suffix), else the word"""
    m = re.match(r"^([^ऀ-ॿ஀-௿]*?)-?[ऀ-ॿ஀-௿]", t)
    return _word(m.group(1)) if m else _word(t)


def rule_lang(tokens, langs, spans, n, pair):
    """spans: [(i, j, leaf)] of the row; langs: per-token langs (outside spans used); n: the index of the span to decide
    -> (lang, why) or (None, '') for a non-number fact"""
    nat = "hi" if pair == "hi-en" else "ta"
    i, j, leaf = spans[n]
    if leaf not in NUMBER: return None, ""
    words = [_word(t) for t in tokens[i:j]]
    nxt = _word(tokens[j]) if j < len(tokens) else ""
    if leaf == "RANGE" and all(WEEKDAY.match(w) or not LETTER.search(w) or w in ("to", "se") for w in re.split(r"[-–]", " ".join(words).replace(" ", "-")) if w) \
            and any(WEEKDAY.match(w) for w in re.split(r"[-–\s]", " ".join(words))):
        return "en", "0 weekday range"
    clockish = [CLOCK.match(_latin_head(t)) is not None for t in tokens[i:j]]
    for k, t in enumerate(tokens[i:j]):
        if NATIVE.search(t) and not clockish[k]: return nat, "1 native script"
    if any(w in CUES for w in words + [nxt]): return nat, "1 native cue word"
    if leaf == "RANGE" and any(w in ("se", "tak", "से", "तक") for w in words[1:-1] or words): return nat, "1 se/tak joiner"
    if any(clockish) or CLOCK.match(nxt or "-"): return "en", "2 clock cue"
    if j < len(tokens) and NATIVE.search(tokens[j]) and CLOCK.match(_latin_head(tokens[j]) or "-"): return "en", "2 clock cue"
    covered = {k for a, b, _ in spans for k in range(a, b)}

    def plain(k): return k not in covered and LETTER.search(tokens[k]) is not None
    before = [k for k in range(i - 1, -1, -1) if plain(k)][:2]
    after = [k for k in range(j, len(tokens)) if plain(k)][:2]
    ls = [("en" if langs[k] == "en" else nat) for k in before + after]
    cn, ce = ls.count(nat), ls.count("en")
    if cn != ce: return (nat if cn > ce else "en"), f"3 neighbours {cn}/{ce}"
    first = after[0] if after else (before[0] if before else None)
    if first is None: return nat, "3 no neighbours"
    return ("en" if langs[first] == "en" else nat), f"3 tie -> {'after' if after else 'before'}"


def check_rows(rows):
    """rows: overlay rows {tokens, langs, spans [{i, j, leaf}], pair, id} -> [(id, i, j, leaf, text, got, want, why)]"""
    out = []
    for r in rows:
        sp = [(s["i"], s["j"], s["leaf"]) for s in r["spans"]]
        for n, (i, j, leaf) in enumerate(sp):
            want, why = rule_lang(r["tokens"], r["langs"], sp, n, r["pair"])
            if want and r["langs"][i] != want:
                out.append((r["id"], i, j, leaf, " ".join(r["tokens"][i:j]), r["langs"][i], want, why))
    return out
