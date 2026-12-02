"""Numbers in the reply's own language: the spoken gold (`preferred` and `normalised`) says every number in Hindi
(hi-en) or Tamil (ta-en) where the span already lists such a reading. Since the 29 Nov renderer merges (langgen, D14) the
pipeline reads phone and ID digits, amounts, dates and times in the native language; the gold said phones and IDs
(and some amounts, times, measures) in English.

Scope: MONEY, DATETIME and RANGE facts; ID and PHONE facts with a digit in the surface; the "other" spans that hold a
number (CARDINAL, ORDINAL, FRACTION, MEASURE, ID with a digit in the surface). Letters, abbreviations, emails and plain words keep their reading. Only `preferred` changes and
the same words in `normalised`; `readings` and `forbidden` (what the scorer accepts) are untouched. A span whose preferred
reading is already native, or that lists no native reading, is left alone. Idempotent.

Choice among the native readings: never one whose first or last word doubles its neighbour in `normalised`; then the one
that keeps the old preferred reading's currency word, time-of-day word and percent word, and adds none the nearby text
already says (so "five hundred" does not become "पाँच सौ रुपये" next to an existing "rupees"); then the most native (share
of words in the native script); then the annotators' order. A switch that would drop another span's preferred reading from
`normalised` (overlapping spans such as `5 ml` and `ml`) is not made.

Applied by eval/curation/clean.py (RULES, the clean set) and eval/handwritten/build.py `expand` (the handwritten and hard
sets).
"""
from __future__ import annotations

import re

from eval.scoring.text import appears_in

NATIVE = {"hi-en": re.compile(r"[ऀ-ॿ]"), "ta-en": re.compile(r"[஀-௿]")}
LATIN_EDGE = re.compile(r"[A-Za-z0-9]")
NUMBER_OTHERS = {"CARDINAL", "ORDINAL", "FRACTION", "MEASURE", "ID"}
DIGIT = re.compile(r"[0-9०-९௦-௯½¼¾⅓⅔⅛]")
FEATURES = {
    "currency": re.compile(r"\b(rupees?|rs|paise|dollars?|euros?|cents?|pounds?|dirhams?|yen)\b|रुप|रूप|पैसे|डॉलर|डालर|यूरो|सेंट|पाउंड|दिरहम"
                           r"|ரூபா|ரூபாய|பைசா|டாலர|டொலர|யூரோ|சென்ட|பவுண்ட", re.IGNORECASE),
    "period": re.compile(r"\b(a m|p m|am|pm|morning|evening|night|afternoon|noon|midnight)\b|सुबह|शाम|रात|दोपहर|तड़के|सवेरे"
                         r"|காலை|மாலை|இரவு|மதியம்|ராத்திரி|நள்ளிரவு|அதிகாலை|சாயங்காலம்|நண்பகல்", re.IGNORECASE),
    "percent": re.compile(r"\bpercent\b|प्रतिशत|परसेंट|फ़ीसदी|फीसदी|சதவீத|சதவிகித|பர்சென்ட", re.IGNORECASE),
}


def _native(s, pair):
    return bool(NATIVE[pair].search(s))


def _share(s, pair):
    words = s.split()
    return sum(bool(NATIVE[pair].search(w)) for w in words) / max(len(words), 1)


def _features(s):
    return {k for k, rx in FEATURES.items() if rx.search(s)}


def _bare(w):
    return re.sub(r"^[^\w]+|[^\w]+$", "", w)


def in_scope(span, role):
    """amounts, dates, times and ranges (also when written as words: `do baje`, `dedh lakh`); IDs, phones and number others
    only with a digit (a UPI handle `kiran.bisht@okaxis` is not a number)"""
    if role == "fact" and span.get("cls") in ("MONEY", "DATETIME", "RANGE"): return True
    kinds = ("ID", "PHONE") if role == "fact" else NUMBER_OTHERS
    return (span.get("cls") if role == "fact" else span.get("kind")) in kinds and bool(DIGIT.search(span.get("surface", "")))


def choose(span, pair, before="", after=""):
    """the native readings to prefer, best first ([] if none). `before` / `after`: the spoken text around the old reading."""
    old = span.get("preferred", "")
    if not old or _native(old, pair): return []
    banned = set(span.get("forbidden", []))
    cands = [(i, r) for i, r in enumerate(span.get("readings", [])) if _native(r, pair) and r not in banned]
    want, near = _features(old), _features(" ".join(before.split()[-3:] + after.split()[:3]))
    prev = _bare(before.split()[-1]) if before.split() else ""
    nxt = _bare(after.split()[0]) if after.split() and after[:1] != "-" else ""

    def cost(c):
        words = c[1].split()
        doubled = int(bool(prev) and _bare(words[0]) == prev) + int(bool(nxt) and _bare(words[-1]) == nxt)
        have = _features(c[1])
        return (doubled, len(want - have), len((have - want) & near), -_share(c[1], pair), c[0])
    return [c[1] for c in sorted(cands, key=cost) if cost(c)[0] == 0]      # a doubled word is never taken (check_gold)


def _find(text, phrase, start):
    """index of `phrase` in `text` at or after `start`, not inside a longer Latin word or number; -1 if none"""
    i = text.find(phrase, start)
    while i >= 0:
        before = text[i - 1] if i else ""
        after = text[i + len(phrase)] if i + len(phrase) < len(text) else ""
        if not LATIN_EDGE.match(before) and not LATIN_EDGE.match(after): return i
        i = text.find(phrase, i + 1)
    return -1


def native_numbers(row):
    """switch the row's number spans to their native reading (in place); True if anything changed"""
    pair, text = row["pair"], row["text"]
    spans = [("fact", s) for s in row.get("facts") or []] + [("other", s) for s in row.get("others") or []]
    seen = {}

    def position(s):                                  # the k-th span with the same surface sits at its k-th occurrence
        k = seen.get(s["surface"], 0); seen[s["surface"]] = k + 1
        at = -1
        for _ in range(k + 1):
            at = text.find(s["surface"], at + 1)
            if at < 0: return len(text)
        return at

    spans = sorted(((position(s), role, s) for role, s in spans), key=lambda x: x[0])
    norm, cursor, changed = row.get("normalised") or "", 0, False
    said = [s for _, _, s in spans if s.get("preferred") and appears_in(s["preferred"], norm)]
    for _, role, s in spans:
        old = s.get("preferred", "")
        at = _find(norm, old, cursor) if old else -1
        if not (in_scope(s, role) and old and not _native(old, pair)):
            if at >= 0: cursor = at + len(old)
            continue
        if at < 0: at = _find(norm, old, 0)
        if at < 0: continue                           # the spoken text does not hold the old reading: leave the span
        for new in choose(s, pair, norm[:at], norm[at + len(old):]):
            trial = norm[:at] + new + norm[at + len(old):]
            s["preferred"] = new                      # every other span's preferred reading must still be said
            if all(appears_in(t["preferred"], trial) for t in said):
                norm, cursor, changed = trial, at + len(new), True
                break
            s["preferred"] = old
        else:
            cursor = at + len(old)
    if changed: row["normalised"] = norm
    return changed
