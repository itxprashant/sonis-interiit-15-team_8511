"""Does a reading say the gold value? Code-side checks used by the eval-set build (run.py check stage).

  heard_matches     Gemma's transcription of one reading ("time 04:30 pm") vs the gold value
  parts_match       its step-by-step transcription (RECHECK) vs the gold value; code joins and does the arithmetic
  policy_violation  clear-cut Appendix B / §4.5 rule breaks in a reading
  expand_id         the mechanical single-character readings of an ID / phone (code adds them; Gemma gives groupings)
  money_value       rupee value of a MONEY value dict (scale applied once)
"""
import re

from eval.scoring.text import has, norm

SCALE = {None: 1, "thousand": 1e3, "lakh": 1e5, "crore": 1e7, "million": 1e6, "billion": 1e9}
SCALE_ALIAS = {"k": "thousand", "lac": "lakh", "lacs": "lakh", "lakhs": "lakh", "l": "lakh", "cr": "crore", "crores": "crore",
               "mn": "million", "bn": "billion", "हज़ार": "thousand", "हजार": "thousand", "लाख": "lakh", "करोड़": "crore",
               "करोड": "crore", "ஆயிரம்": "thousand", "லட்சம்": "lakh", "லட்ச": "lakh", "கோடி": "crore"}   # the tagger copies native scale words


def scale_of(v):
    s = (v.get("scale") or None) if isinstance(v, dict) else None
    s = s.lower().rstrip(".") if isinstance(s, str) else s
    return SCALE_ALIAS.get(s, s)


def _num(s):
    try: return float(str(s).replace(",", ""))
    except Exception: return None  # noqa: BLE001 - any failure maps to the fallback value


HEARD_SCALE = {"thousand": 1e3, "k": 1e3, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "crore": 1e7, "crores": 1e7,
               "cr": 1e7, "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9}
SPOKEN_SEPARATORS = re.compile(r"BY|SLASH|DASH|HYPHEN|STROKE")


def _date_ok(v, h):
    """None if Gemma left a needed part blank (cannot compare), else whether the heard date matches (DD/MM or MM/DD)"""
    m = re.search(r"date\s+(\S+?)/(\S+?)/(\S+)", h)
    if not m: return False
    d, mo, y = (_num(x) for x in m.groups())
    gd, gm, gy = v.get("day"), v.get("month"), v.get("year")
    if gy is not None and gy < 100: gy += 2000
    if (gd and d is None) or (gm and mo is None): return None
    if gd and gm and {(d, mo), (mo, d)}.isdisjoint({(gd, gm)}): return False
    if not gd and gm and gm not in (d, mo): return False
    if gy: return y is not None and (y == gy or y + 2000 == gy)
    return True


def _time_ok(v, h):
    m = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm|\?)?", h)                 # "9" in "9 to 6" = 9:00
    if not m: return False
    hh, mm, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3) or "?"
    gh, gm, gp = v.get("hour"), v.get("minute") or 0, v.get("period")
    if gh is None: return None
    if hh > 12: hh, ap = hh - 12, "pm"
    if gh > 12: gh, gp = gh - 12, "pm"
    if gh == 0: gh, gp = 12, "am"
    return hh % 12 == gh % 12 and mm == gm and (ap == "?" or gp is None or ap == gp)


def heard_matches(fact, heard):
    """Gemma's transcription of one reading vs the gold value. -> True / False / None (cannot compare)"""
    v, c, h = fact.get("value") or {}, fact.get("cls"), (heard or "").strip()
    h = re.sub(r"^(money|amount|datetime|phone|id|email)\s*:?\s+", "", h, flags=re.IGNORECASE)
    try:
        if c == "MONEY":
            m = re.match(r"^(-?[\d.,]+)\s*([a-z]+)?\s*([A-Za-z]{3})?$", h.replace("₹", "").strip(), re.IGNORECASE)
            amt = _num(v.get("amount"))
            if not m or amt is None: return None
            word, cur = (m.group(2) or "").lower(), m.group(3)
            if word and word.upper() in ("INR", "USD", "AED", "EUR", "GBP", "JPY") and not cur: word, cur = "", word
            if word and word not in HEARD_SCALE: return None
            got = _num(m.group(1)) * HEARD_SCALE.get(word, 1)
            golds = {amt, amt * SCALE.get(scale_of(v), 1)}                     # amount as written, or with its scale applied
            heard_cur, gold_cur = (cur or "INR").upper(), (v.get("currency") or "INR").upper()
            cur_ok = heard_cur == gold_cur or heard_cur == "INR"      # INR = the default when the reading names no currency
            return cur_ok and any(abs(got - g) <= 1e-6 * max(1, abs(g)) for g in golds)
        if c == "DATETIME":
            kind, res = v.get("kind"), []
            if kind in ("date", "datetime"): res.append(_date_ok(v, h))
            if kind in ("time", "datetime"): res.append(_time_ok(v, h))
            if kind == "year":                                                # "year 16" for 2016 (fiscal years: 2015-16)
                m = re.search(r"(\d{2,4})", h); y = int(m.group(1)) if m else None; gy = v.get("year") or 0
                res.append(y is not None and (y == gy or (y < 100 and y == gy % 100)))
            if False in res: return False
            return None if None in res or not res else True
        if c in ("PHONE", "ID"):
            h = re.sub(r"\s+(INR|rupees?)$", "", h, flags=re.IGNORECASE)                 # Gemma tags a number-read ID as money
            gold = re.sub(r"[^A-Z0-9*]", "", str(v.get("chars", "")).upper()).replace("*", "X")
            got = h.upper().replace("STAR", "X").replace("*", "X")
            if not SPOKEN_SEPARATORS.search(gold): got = SPOKEN_SEPARATORS.sub("", got)
            return re.sub(r"[^A-Z0-9X]", "", got) == gold
        if c == "EMAIL":                                                       # "kavya 64 at the rate ibl" = kavya64@ibl
            h = re.sub(r"\s+at(\s+the\s+rate)?\s+", "@", h.lower()); h = re.sub(r"\s+dot\s+", ".", h)
            return re.sub(r"\s", "", h) == re.sub(r"\s", "", str(v.get("chars", "")).lower())
        if c == "RANGE":
            parts = re.split(r"\s+to\s+", h, maxsplit=1)
            if len(parts) != 2 or not isinstance(v.get("from"), dict) or not isinstance(v.get("to"), dict): return None
            res = []
            for side, sub in zip(parts, (v["from"], v["to"])):
                if sub.get("kind") == "date" and not sub.get("month") and not sub.get("year"):
                    d = re.search(r"\d+", side)                               # "9th to 12th", "24 to 27 date": days only
                    res.append(None if not sub.get("day") else bool(d) and int(d.group()) == sub["day"]); continue
                sc = "MONEY" if "amount" in sub else "DATETIME" if "kind" in sub else "ID" if "chars" in sub else None
                if sc == "MONEY" and not sub.get("currency"): sub = dict(sub, currency=(v["to"].get("currency") or "INR"))
                res.append(heard_matches({"cls": sc, "value": sub}, side) if sc else None)
            return False if False in res else (None if None in res else True)
    except Exception:  # noqa: BLE001 - any failure maps to the fallback value
        return None
    return None


EN_NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "half", "quarter", "point"}
INDIAN_COMMAS = re.compile(r"\d,\d\d,\d{3}")


def policy_violation(fact, reading):
    """clear-cut Appendix B / §4.5 rule breaks, checked mechanically -> reason or None"""
    r, sur, c = " " + norm(reading) + " ", fact.get("surface", ""), fact.get("cls")
    if re.search(r" (rupee sign|dollar sign|ending in|ending with) ", r): return "symbol read, or 'ending in'"
    if c in ("MONEY", "DATETIME", "RANGE") and re.search(r" (colon|slash|dash|hyphen|point zero zero) ", r):
        return "punctuation read aloud"
    if re.search(r" (hrs|inr|rs) ", r): return "abbreviation read literally"
    if " only " in r and "only" not in sur.lower(): return "'only' added"
    # one amount = one number = one language (dates are day / month / year parts and may each switch: Appendix B)
    if c == "MONEY" and (has("devanagari", reading) or has("tamil", reading)) and \
            any(w in EN_NUMBER_WORDS for w in norm(reading).split()):
        return "number words mixed across languages"
    if c == "MONEY":                                            # an amount is read as a number, not digit by digit
        run = best = 0
        for w in norm(reading).split():
            run = run + 1 if w in DIGIT_WORDS else 0; best = max(best, run)
        if best >= 3: return "amount read digit by digit"
        if (INDIAN_COMMAS.search(sur) or re.search(r"lakh|lac|crore|cr\b|லட்சம்|கோடி|लाख|करोड़", sur, re.IGNORECASE)) and \
                (re.search(r" (million|billion) ", r) or
                 (re.search(r" hundred( \S+){0,3} thousand ", r) and not re.search(r"lakh|lac|crore|லட்ச|கோடி|लाख|करोड़", r))):
            return "scale changed from lakh/crore"
    return None


def money_value(v):
    """rupee value of a MONEY value dict; tolerates an amount that already has its scale applied (100000 + "lakh")"""
    amt, sc = _num(v.get("amount")), SCALE.get(scale_of(v), 1)
    if amt is None: return None
    return amt if sc > 1 and amt >= sc else amt * sc


# Single-character readings of an ID are mechanical under the policy, so code adds them; Gemma supplies the groupings.
# These tables are our own policy data (Appendix B), not the system renderer.
DIGITS = {"en": ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"],
          "hi": ["शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ"],
          "ta": ["பூஜ்ஜியம்", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது"]}
DIGIT_WORDS = {w for ws in DIGITS.values() for w in ws} | {"oh", "शून्य", "पांच", "பூஜ்யம்"}
REPEAT = {"en": {2: "double", 3: "triple"}, "hi": {2: "डबल", 3: "ट्रिपल"}, "ta": {2: "டபுள்", 3: "ட்ரிபிள்"}}


def expand_id(chars, pair):
    """single-digit readings of an ID / phone in English and the pair's native language, plain and with double/triple"""
    native = "hi" if pair == "hi-en" else "ta"
    toks = [ch for ch in str(chars).upper() if ch.isalnum() or ch in "+*"]
    if not toks or len(toks) > 24: return []
    out = []
    for lang in ("en", native):
        def word(ch, lang=lang):
            if ch.isdigit(): return DIGITS[lang][int(ch)]
            return {"+": "plus", "*": "star"}.get(ch, ch)                     # letters: English letter names
        plain = [word(c) for c in toks]; out.append(" ".join(plain))
        if "*" in toks: out.append(" ".join("X" if c == "*" else word(c) for c in toks))      # masked: "X X X X" too
        grouped, i = [], 0
        while i < len(toks):                                                 # runs of 2 or 3 equal digits -> double / triple
            j = i
            while j + 1 < len(toks) and toks[j + 1] == toks[i] and toks[i].isdigit() and j - i < 2: j += 1
            n = j - i + 1
            grouped += [REPEAT[lang][n], word(toks[i])] if n > 1 else [word(toks[i])]; i = j + 1
        if grouped != plain: out.append(" ".join(grouped))
    return out



def parts_match(fact, parts):
    """step-by-step transcription (RECHECK) vs the gold value; code does the joining and the arithmetic"""
    v, c = fact.get("value") or {}, fact.get("cls")
    try:
        if c in ("ID", "PHONE"):
            got = "".join(str(p) for p in parts).upper().replace("STAR", "X").replace("*", "X")
            gold = str(v.get("chars", "")).upper().replace("*", "X")
            return re.sub(r"[^A-Z0-9X]", "", got) == re.sub(r"[^A-Z0-9X]", "", gold)
        if c == "MONEY":
            total, cur = 0.0, "INR"
            for p in parts:
                p = str(p).strip()
                if re.fullmatch(r"[A-Za-z]{3}", p): cur = p.upper(); continue
                m = re.fullmatch(r"([\d.,]+)\s*(paise|[a-z]+)?", p, re.IGNORECASE)
                if not m: return None
                n, w = _num(m.group(1)), (m.group(2) or "").lower()
                if w == "paise": total += n / 100
                elif w and SCALE_ALIAS.get(w, w) not in SCALE: return None
                else: total += n * SCALE.get(SCALE_ALIAS.get(w, w) or None, 1)
            gold = money_value(v)
            return gold is not None and cur == (v.get("currency") or "INR").upper() and abs(total - gold) <= 1e-6 * max(1, gold)
    except Exception:  # noqa: BLE001 - any failure maps to the fallback value
        return None
    return None
