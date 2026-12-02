"""Code checks of one spoken reading against the gold value (dev-R gate G4b, DEVR_PLAN.md).

Gemma's two looks at a reading (run.py check) miss the errors a native listener hears at once: a fraction word that
disagrees with the minutes or the decimal ("साढ़े बारह" for 12:15, "ஏழரை" for 7:50, "साढ़े तीन लाख" for 3.25 lakh) and
a day off by one ("सत्ताईस फरवरी" for Feb 28th). This module reads the number words of a reading in English, Hindi and
Tamil and says when the reading names a different value. It never says a reading is right; no verdict = no evidence.

  reading_problem(fact, reading)   "fraction:..." / "day:..." / "hour:..." or None
  settle(fact)                     after the check stage: restore readings the value matcher dropped wrongly, drop the
                                   readings code shows wrong, and make sure the preferred reading is one that survived
"""
import json
import re

from shared.paths import FRONTEND_DATA

from .values import heard_matches, money_value

_NUM = json.loads((FRONTEND_DATA / "numerals.json").read_text(encoding="utf-8"))

EN = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"])}
EN_TENS = {w: 10 * i for i, w in enumerate(["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]) if w != "_"}
EN_ORD = {w: i for i, w in enumerate(["zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth"])}
EN_ORD.update({"nineth": 9, "twentieth": 20, "thirtieth": 30})
EN_ALL = {**EN, **EN_TENS, **EN_ORD, "oh": 0}
EN_ALL.update({w: i for i, w in enumerate(["ज़ीरो", "वन", "टू", "थ्री", "फोर", "फाइव", "सिक्स", "सेवन", "एट", "नाइन"])})   # English digits in Devanagari
EN_ALL.update({"जीरो": 0, "फ़ोर": 4, "फाईव": 5, "नाईन": 9})
LETTER_O = {"o", "ओ", "ஓ"}

HI = {w: i for i, w in enumerate(_NUM["hi_int"][:100])}
HI.update({"पांच": 5, "छः": 6, "छ": 6, "इकतीस": 31, "अठाइस": 28, "अठाईस": 28, "उन्तीस": 29, "अठ्ठाईस": 28, "अट्ठाइस": 28, "सत्ताइस": 27, "तेइस": 23,
           "बाइस": 22, "अड़तीस": 38, "चवालीस": 44, "तैतालीस": 43, "तिरेपन": 53, "शुन्य": 0})

_HI_ALT = {31: "इकत्तीस", 33: "तेंतीस", 34: "चौतीस", 35: "पैतीस", 37: "सैतीस", 39: "उन्तालीस", 42: "बियालीस", 43: "तेंतालीस",
           44: "चौवालीस", 45: "पैतालीस", 46: "छियालिस", 47: "सैतालीस", 49: "उनन्चास", 54: "चव्वन", 57: "सतावन", 58: "अठावन",
           64: "चौसठ", 67: "सरसठ", 76: "छियत्तर छियात्तर छिहत्तर", 77: "सत्तहत्तर", 78: "अट्ठहत्तर", 79: "उनासी उन्यासी", 82: "बियासी",
           87: "सतासी सत्तासी", 88: "अठासी अट्ठासी", 89: "नव्वासी नवासी", 93: "तिरानबे", 95: "पंचानवे", 98: "अठानवे", 99: "निन्यानबे",
           54.1: "चौवन", 64.1: "चौंसठ"}
for _n, _ws in _HI_ALT.items():
    for _w in _ws.split(): HI.setdefault(_w, int(_n))

TA = {w: i for i, w in enumerate(_NUM["ta_lt100"]) if w}
TA.update({"பூஜ்ஜியம்": 0, "பூஜ்யம்": 0, "ஒண்ணு": 1, "ஒரு": 1, "ரெண்டு": 2, "நாலு": 4, "அஞ்சு": 5, "பதினொண்ணு": 11,
           "பன்னெண்டு": 12, "பதிமூன்று": 13, "பதினஞ்சு": 15, "மூணு": 3, "ஒன்னு": 1, "சைபர்": 0})
TA_TENS = {}
for _t, _stems in {20: ("இருபத்",), 30: ("முப்பத்",), 40: ("நாற்பத்",), 50: ("ஐம்பத்",), 60: ("அறுபத்",), 70: ("எழுபத்",),
                   80: ("எண்பத்",), 90: ("தொண்ணூற்",)}.items():
    for _s in _stems:
        _c = "ற" if _t == 90 else "த"
        TA_TENS[_s + _c + "ி"] = TA_TENS[_s + _c + "ு"] = _t              # "இருபத்தி நான்கு", "தொண்ணூற்று எட்டு"
TA_HALF = {w[:-1] + "ரை": n + 0.5 for w, n in TA.items() if w.endswith("ு") and 0 < n < 100}   # ஏழு -> ஏழரை
TA_EMPH = {w[:-1] + "ே": n for w, n in TA.items() if w.endswith("ு") and 0 < n < 100}         # ஏழு -> ஏழே (ஏழே கால்)
TA_SUFFIX = ("க்கு", "கு", "ஆம்")
GLIDE = {"ொ": "ஒ", "ெ": "எ", "ே": "ஏ", "ை": "ஐ", "ா": "ஆ", "ி": "இ"}

SCALE_WORD = {"सौ": 100, "hundred": 100, "நூறு": 100, "हज़ार": 1e3, "हजार": 1e3, "thousand": 1e3, "ஆயிரம்": 1e3,
              "लाख": 1e5, "lakh": 1e5, "lac": 1e5, "லட்சம்": 1e5, "லட்ச": 1e5, "करोड़": 1e7, "करोड": 1e7, "crore": 1e7,
              "கோடி": 1e7}
HI_PRE = {"सवा": 0.25, "sava": 0.25, "sawa": 0.25, "साढ़े": 0.5, "साढे": 0.5, "saade": 0.5, "sade": 0.5, "sadhe": 0.5,
          "saadhe": 0.5, "पौने": -0.25, "paune": -0.25, "pone": -0.25}
WHOLE = {"डेढ़": 1.5, "डेढ": 1.5, "dedh": 1.5, "ढाई": 2.5, "dhai": 2.5, "dhaai": 2.5}
YEARISH = {"हज़ार", "हजार", "thousand", "ஆயிரத்து", "ஆயிரம்", "सौ", "hundred"}


def _ta(tok):
    """value of one Tamil number token, with a glued tens prefix or case / ordinal suffix; None if it is not one"""
    if tok.endswith("ொரு") and len(tok) > 4: tok = tok[:-3] + "ொன்று"         # எண்பத்தொரு (ஆயிரம்) = 81
    cands = [tok] + [tok[: -len(s)] for s in TA_SUFFIX if tok.endswith(s)] + ([tok[:-3] + "ு"] if tok.endswith("ாம்") else [])
    for t in cands:
        if t in TA: return TA[t]
        if t in TA_HALF: return TA_HALF[t]
        for p, tens in TA_TENS.items():
            if not t.startswith(p): continue
            rest = t[len(p):]
            if rest[:1] == "ய" and rest[1:2] in GLIDE: rest = GLIDE[rest[1:2]] + rest[2:]   # இருபத்தியொன்று
            u = _ta(rest) if rest and rest != t else None
            if u is not None and 0 < u < 10: return tens + u
    return None


def _hi(tok):
    if tok in HI: return HI[tok]
    m = re.match(r"^(.+?)(वीं|वां|वाँ|वें)$", tok)                             # अट्ठाईसवीं
    return HI.get(m.group(1)) if m else None


def numbers(reading):
    """[(value, i, j)]: the numbers a reading says, token span i..j-1 (tens + unit joined; scale words not applied)"""
    toks = [t for t in re.split(r"[\s,.\-]+", reading.lower()) if t]
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t in EN_TENS and i + 1 < len(toks) and 0 < EN_ALL.get(toks[i + 1], 0) < 10:
            out.append((EN_TENS[t] + EN_ALL[toks[i + 1]], i, i + 2)); i += 2; continue
        if t in TA_TENS and i + 1 < len(toks) and (u := _ta(toks[i + 1])) is not None and 0 < u < 10:
            out.append((TA_TENS[t] + u, i, i + 2)); i += 2; continue
        v = EN_ALL.get(t)
        v = v if v is not None else _hi(t)
        v = v if v is not None else _ta(t)
        if v is not None: out.append((v, i, i + 1))
        i += 1
    return toks, out


def implied_fraction(reading):
    """the value a reading's fraction word implies ("साढ़े तीन लाख" = 350000, "ஏழரை" = 7.5, "quarter to ten" = 9.75), or
    None when it has no fraction word; "?" when it has one but code cannot place it"""
    toks, nums = numbers(reading)
    at = {i: (v, j) for v, i, j in nums}
    def scaled(f, j): return f * SCALE_WORD[toks[j]] if j < len(toks) and toks[j] in SCALE_WORD else f
    for k, t in enumerate(toks):
        if t in HI_PRE:
            if k + 1 in at: v, j = at[k + 1]; return scaled(v + HI_PRE[t], j)
            return "?"
        if t in WHOLE: return scaled(WHOLE[t], k + 1)
        if t in TA_HALF or any(t.startswith(h) and t[len(h):] in ("", *TA_SUFFIX) for h in TA_HALF):
            return scaled(_ta(t), k + 1) if _ta(t) is not None else "?"
        if t in ("கால்", "முக்கால்", "அரை") and k > 0:
            prev = TA_EMPH.get(toks[k - 1]) if toks[k - 1] in TA_EMPH else _ta(toks[k - 1])
            if prev is None: continue                                   # "அரை மணி நேரம்" = half an hour
            return scaled(prev + {"கால்": 0.25, "முக்கால்": 0.75, "அரை": 0.5}[t], k + 1)
        if t == "half" and k + 1 < len(toks) and toks[k + 1] in ("past", "to"):              # 'half to six' = 5:30, never 5:45
            return at[k + 2][0] + (0.5 if toks[k + 1] == "past" else -0.5) if k + 2 in at else "?"
        if t == "quarter" and k + 1 < len(toks) and toks[k + 1] in ("past", "to"):
            if k + 2 not in at: return "?"
            return at[k + 2][0] + (0.25 if toks[k + 1] == "past" else -0.25)
        if t == "and" and toks[k + 1: k + 3] in (["a", "half"], ["a", "quarter"]):
            prev = [(v, i) for v, i, j in nums if j == k]
            if not prev: return "?"
            return scaled(prev[0][0] + (0.5 if toks[k + 2] == "half" else 0.25), k + 3)
    return None


TA_HUNDRED = {}
for _i, (_a, _b) in enumerate(zip(_NUM["_TA_HUNDREDS"], _NUM["_TA_HUNDREDS_C"])):
    if _i: TA_HUNDRED.update({_a: 100 * _i, _b: 100 * _i, _b[:-1] + "ி": 100 * _i})            # நூறு நூற்று நூற்றி
TA_HUNDRED.update({"ஐநூறு": 500, "ஐநூற்று": 500, "ஐநூற்றி": 500})
TA_THOUSAND = {"மூவாயிரம்": 3, "மூவாயிரத்து": 3, "ஓராயிரம்": 1, "ஐயாயிரம்": 5, "ஐயாயிரத்து": 5, "பதின்மூவாயிரம்": 13, "பதின்மூவாயிரத்து": 13,
               "பதிமூவாயிரம்": 13, "பதிமூவாயிரத்து": 13}
TA_HUNDRED.update({"முன்னூறு": 300, "முன்னூற்று": 300, "முன்னூற்றி": 300, "நானூத்தி": 400, "நானூத்து": 400})
MULT = {"सौ": 100, "hundred": 100, "நூறு": 100, "हज़ार": 1e3, "हजार": 1e3, "thousand": 1e3, "ஆயிரம்": 1e3, "ஆயிரத்து": 1e3,
        "लाख": 1e5, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "லட்சம்": 1e5, "லட்சத்து": 1e5, "லட்ச": 1e5,
        "இலட்சம்": 1e5, "நூற்று": 100, "நூற்றி": 100, "करोड़": 1e7, "करोड": 1e7, "crore": 1e7, "crores": 1e7, "கோடி": 1e7, "கோடியே": 1e7, "million": 1e6}
POINT = {"point", "दशमलव", "पॉइंट", "प्वाइंट", "புள்ளி", "பாயிண்ட்"}
CURRENCY = {"rupees", "rupee", "rupaye", "रुपये", "रुपए", "रूपये", "रुपया", "रुपीज़", "रुपीज", "ரூபாய்", "ரூபாய்க்கு", "rs", "inr", "indian", "इंडियन", "dollars", "dollar", "डॉलर", "डॉलर्स", "டாலர்", "டாலர்கள்", "pounds", "pound", "पाउंड", "पाउंड्स", "பவுண்ட்", "பவுண்டுகள்", "euros", "euro", "यूरो", "யூரோ", "யூரோக்கள்", "dirhams", "dirham", "दिरहम", "திர்ஹாம்", "aed", "sgd", "usd", "gbp", "eur", "singapore", "सिंगापुर", "சிங்கப்பூர்"}
SUB = {"paise", "पैसे", "पैसा", "பைசா", "cents", "सेंट", "सेंट्स", "சென்ட்", "சென்ட்கள்"}
LETTER = {"ए", "बी", "सी", "डी", "ई", "एफ", "जी", "एच", "आई", "जे", "के", "एल", "एम", "एन", "ओ", "पी", "क्यू", "आर", "एस", "टी", "यू", "वी", "डब्ल्यू", "एक्स", "वाई", "ज़ेड", "जेड", "ज़ी", "ஏ", "பி", "சி", "டி", "ஈ", "எஃப்", "ஜி", "ஹெச்", "எச்", "ஐ", "ஜே", "கே", "எல்", "எம்", "என்", "ஓ", "கியூ", "ஆர்", "எஸ்", "யூ", "யு", "வி", "டபுள்யு", "டபிள்யூ", "டபுள்யூ", "எக்ஸ்", "ஒய்", "வை", "இசட்", "ஜெட்", "ஜீ", "star", "स्टार", "ஸ்டார்", "x"}
REPEAT = {"double": 2, "triple": 3, "डबल": 2, "ट्रिपल": 3, "டபுள்": 2, "டிரிபிள்": 3, "ட்ரிபிள்": 3}
FILLER = {"and", "और", "only", "का", "ka", "plus", "प्लस", "பிளஸ்", "by", "slash", "dash", "hyphen", "बाई", "ஸ்லாஷ்", "டேஷ்", "at",
          "the", "rate", "dot", "डॉट", "டாட்", "से", "hash", "हैश", "ஹாஷ்", "स्लैश", "बाय", "डैश", "debit", "डेबिट", "டெபிட்"}


def _glued_thousand(t):
    """Tamil 'இருபத்தையாயிரத்து' = 25 thousand; -> multiplier of the thousand, or None"""
    if t in TA_THOUSAND: return TA_THOUSAND[t]
    for end in ("ாயிரத்து", "ாயிரம்", "ாயிரத்தி"):
        if not t.endswith(end): continue
        x = t[: -len(end)]
        if x.endswith("ைய"): return _ta(x[:-1] + "ந்து")                     # இருபத்தையாயிரம், ஐயாயிரம்
        if x.endswith("ோர"): return _ta(x[:-2] + "ொன்று")                     # எழுபத்தோராயிரம், பதினோராயிரம்
        if x + "ு" in TA_TENS: return TA_TENS[x + "ு"]                         # முப்பத்தாயிரத்து = 30 thousand
        return _ta(x + "ு")                                                   # பன்னிரண்டாயிரம், இருபதாயிரம்
    return None


def _token(t):
    """(kind, value): num / mult / pre (सवा साढ़े पौने) / whole (डेढ़ ढाई) / point / cur / sub / rep / fill / letter / unknown"""
    if t in MULT: return "mult", MULT[t]
    if t in HI_PRE: return "pre", HI_PRE[t]
    if t in WHOLE: return "whole", WHOLE[t]
    if t in POINT: return "point", None
    if t in CURRENCY: return "cur", None
    if t in SUB: return "sub", None
    if t in REPEAT: return "rep", REPEAT[t]
    if t in FILLER: return "fill", None
    if t in LETTER: return "letter", None
    if t in TA_HUNDRED: return "num", TA_HUNDRED[t]
    v = EN_ALL.get(t)
    if v is None: v = _hi(t)
    if v is None: v = _ta(t)
    if v is not None: return "num", v
    if (g := _glued_thousand(t)) is not None: return "kth", g
    if t.startswith(tuple(TA_TENS)) and (g := _glued_thousand(t[len(next(p for p in TA_TENS if t.startswith(p))):])) and g < 10:
        return "kth", next(v for p, v in TA_TENS.items() if t.startswith(p)) + g
    if len(t) <= 2 or re.fullmatch(r"[a-z]", t): return "letter", None
    return "unknown", t


def _toks(reading):
    return [t for t in re.split(r"[\s,;:()\-/]+", reading.lower().replace("and a half", "and_half").replace("and a quarter", "and_quarter")) if t]


AND = {"and", "और", "மற்றும்"}


def _atoms(toks):
    """[(kind, value)] with tens + unit joined ('seventy six', 'இருபத்தி நான்கு', 'எழுபத்தி ஒன்றாயிரத்து'); None if a token is unknown"""
    out, k = [], 0
    while k < len(toks):
        t = toks[k]; nxt = toks[k + 1] if k + 1 < len(toks) else None
        if t in ("and_half", "and_quarter"): out.append(("frac", 0.5 if t == "and_half" else 0.25)); k += 1; continue
        if t in TA_TENS or t in EN_TENS:
            tens = TA_TENS.get(t) or EN_TENS[t]
            nk, nv = _token(nxt) if nxt else (None, None)
            if nk in ("num", "kth") and isinstance(nv, int) and 0 < nv < 10:
                out.append((nk, tens + nv)); k += 2; continue
            out.append(("num", tens)); k += 1; continue
        kind, v = _token(t)
        if kind == "unknown": return None
        out.append((kind, v)); k += 1
    return out


def _amount(toks):
    atoms = _atoms(toks)
    if atoms is None: return None
    total = cur = 0.0; pre = None; grp = []; k = 0
    while k < len(atoms):
        kind, v = atoms[k]; k += 1
        if kind == "num":
            if pre is not None: v += pre; pre = None
            if grp == [cur] and 1 <= cur <= 9 and isinstance(v, int) and 10 <= v <= 99:
                cur = cur * 100 + v; grp = [cur]; continue                        # 'six ninety nine' = 699
            if grp == [cur] and not total and 10 <= cur <= 99 and isinstance(v, int) and 10 <= v <= 99:
                cur = cur * 100 + v; grp = [cur]; continue                        # 'nineteen ninety eight' = 1998
            cur += v; grp.append(v)
        elif kind == "frac": cur += v
        elif kind == "pre": pre = v
        elif kind == "whole": cur += v; grp.append(v)
        elif kind == "point":
            dec = []
            while k < len(atoms) and atoms[k][0] == "num": dec.append(atoms[k][1]); k += 1
            if not dec: return None
            cur = float(f"{int(cur)}." + "".join(str(int(d)) for d in dec))      # 'point forty five' = .45
        elif kind == "kth": total += v * 1e3; grp = []
        elif kind == "mult":
            if not cur and k >= 2 and atoms[k - 2][0] in ("kth", "mult"): return None   # 'இருபத்தாயிரத்து ஆயிரம்': a scale on nothing
            if v == 100: cur = (cur or 1) * 100; grp = []
            else: total += (cur or 1) * v; cur = 0.0; grp = []
        elif kind in ("cur", "fill"): continue
        else: return None                                                         # letters, double / triple, 'paise'
    return total + cur


def amount_of(reading):
    """value a money / count reading says, or None when a token is not understood. Indian scales, सवा/साढ़े/पौने, डेढ़/ढाई,
    -ரை, 'and a half', 'point', 'six ninety nine', paise after the last currency word or 'and'."""
    toks = _toks(reading)
    subs = [i for i, t in enumerate(toks) if t in SUB]
    if not subs: return _amount(toks)
    k = subs[0]
    if any(_token(t)[0] != "fill" for t in toks[k + 1:]): return None
    cut = max([i for i, t in enumerate(toks[:k]) if t in CURRENCY or t in AND] or [-1])
    rupees = _amount(toks[:cut]) if cut > 0 else 0.0
    paise = _amount(toks[cut + 1: k])
    return None if rupees is None or paise is None else rupees + paise / 100


def digits_of(reading, has_o=False):
    """the digit strings a code / phone reading can mean ('double nine' = 99, 'सोलह तैंतालीस' = 1643, 'eighteen hundred'
    = 1800, 'एक सौ पचास' = 150 or 10050), letters skipped; None when a token is not understood or not a digit word"""
    toks = ["zero" if t in LETTER_O and not has_o else t for t in _toks(reading)]
    atoms = _atoms(toks)
    if atoms is None: return None
    outs, rep, k = {""}, 1, 0
    while k < len(atoms):
        kind, v = atoms[k]; k += 1
        if kind == "rep": rep = v; continue
        if kind in ("letter", "fill"): continue
        if kind != "num" or (isinstance(v, float) and v % 1): return None
        alts = [str(int(v)) * rep]; rep = 1
        if k < len(atoms) and atoms[k] == ("mult", 100):
            k += 1; alts = [str(int(v) * 100)]
            if k < len(atoms) and atoms[k][0] == "num" and isinstance(atoms[k][1], int) and atoms[k][1] < 100:
                alts = [str(int(v) * 100 + atoms[k][1]),                               # absorbed: 'one hundred fifty'
                        alts[0] + str(atoms[k][1])]; k += 1                            # not: 'eighteen hundred, five'
        outs = {o + a for o in outs for a in alts}
        if len(outs) > 64: return None
    return outs


def reading_problem(fact, reading):
    """why code says this reading names a different value than the gold, or None"""
    v, c = fact.get("value") or {}, fact.get("cls")
    if not isinstance(v, dict): return None
    f = implied_fraction(reading)
    if c == "DATETIME" and v.get("kind") in ("time", "datetime") and v.get("hour") is not None:
        target = (v["hour"] % 12) + (v.get("minute") or 0) / 60
        if isinstance(f, float) and abs((f % 12) - target) > 1e-6: return f"fraction:{f:g} for {v['hour']}:{(v.get('minute') or 0):02d}"
        if f is None and v["hour"] and not re.search(r"\bto\b|बजने|பத்து நிமிடம் முன்", reading):
            toks, nums = numbers(reading)
            said = {n for n, _, _ in nums}
            h = v["hour"]
            if said and not said & {h, h % 12, h % 12 or 12, h - 12}: return f"hour:{sorted(said)} for {h}"
            if not said and _script(reading) != "latn": return f"hour:none for {h}"   # 'காலாறு மணி', 'ஒன்றை மணி'
            if not said and re.search(r"\b(baje|bajkar|minute|paanch|ghante)\b", reading): return "romanised_hindi"
    if c == "DATETIME" and v.get("kind") == "year" and re.fullmatch(r"\d{4}", str(fact.get("surface", "")).strip()) \
            and isinstance(v.get("year"), int):
        t = _toks(reading)
        yv = lambda w: EN.get(w, EN_TENS.get(w, HI.get(w)))
        if len(t) == 3 and t[1] in ("oh", "zero", "ओ") and None not in (yv(t[0]), yv(t[2])):
            got = 100 * yv(t[0]) + yv(t[2])                                                   # 'nineteen oh six' = 1906
        else: got = _prefix_amount(reading)
        if got is not None and got != v["year"]: return f"year:{got:g} for {v['year']}"
    if c == "RANGE" and isinstance(v.get("from"), dict) and v["from"].get("kind") == "time" \
            and re.search(r"\bhours\b|घंटे|மணி நேர", reading):
        return "range:clock_read_as_duration"                                   # '8-10 மணி' is a clock window, not 'eight to ten hours'
    if c == "MONEY":
        gold = money_value(v)
        if gold is not None:
            if isinstance(f, float) and abs(f - gold) > 1e-6 * max(1, gold): return f"fraction:{f:g} for {gold:g}"
            got = amount_of(reading)
            if got is not None and abs(got - gold) > 1e-6 * max(1, gold): return f"amount:{got:g} for {gold:g}"
    if c in ("ID", "PHONE"):
        gold = re.sub(r"\D", "", str(v.get("chars", "")))
        if gold:
            got = digits_of(reading, has_o="O" in str(v.get("chars", "")).upper())
            if got is None and {t for t in _toks(reading) if MULT.get(t, 0) >= 1000}:                         # an ID read as a number
                n = amount_of(reading); got = None if n is None or n % 1 else {str(int(n))}
            if got is not None and gold not in got: return f"digits:{'|'.join(sorted(got))[:40]} for {gold}"
    if c == "DATETIME" and v.get("kind") in ("date", "datetime") and v.get("day"):
        toks, nums = numbers(reading)
        starts, ends = {i for _, i, _ in nums}, {j for _, _, j in nums}
        days = {n for n, i, j in nums if 1 <= n <= 31 and not (j < len(toks) and toks[j] in YEARISH)
                and not (i > 0 and toks[i - 1] in YEARISH) and j not in starts and i not in ends}   # not inside a year
        ok = {v["day"]} | ({v["month"]} if v.get("month") and v["month"] <= 12 else set())
        if days and not days & ok: return f"day:{sorted(days)} for {v['day']}"
    return None


def reading_confirms(fact, reading):
    """True when code reads the whole reading and it says exactly the gold amount / digits"""
    v, c = fact.get("value") or {}, fact.get("cls")
    if c == "MONEY" and money_value(v) is not None:
        got = amount_of(reading); gold = money_value(v)
        return got is not None and abs(got - gold) <= 1e-6 * max(1, gold)
    if c in ("ID", "PHONE"):
        gold = re.sub(r"\D", "", str(v.get("chars", "")))
        got = digits_of(reading, has_o="O" in str(v.get("chars", "")).upper())
        if got is None and {t for t in _toks(reading) if MULT.get(t, 0) >= 1000}:
            n = amount_of(reading); got = None if n is None or n % 1 else {str(int(n))}
        return bool(gold) and got is not None and gold in got
    return False


COUNT_MEANINGS = ("count_big", "count4", "k_count")


def _prefix_amount(reading, k_thousand=False):
    """amount of the longest leading run code can read ('3 thousand steps' -> 3000); None if no prefix reads.
    k_thousand: a lone 'k' is a thousand (the surface was '21k' meaning a count, not a 21k run)"""
    t = re.sub(r"(?<=\s)(k|K|के|கே)(?=\s|$)", "thousand", reading.strip()) if k_thousand else reading.strip()
    t = t.split()
    while t:
        if (a := amount_of(" ".join(t))) is not None: return a
        t = t[:-1]
    return None


def settle_count(span, n, k_thousand=False, unread_goes=True):
    """A count (plain integer surface, CARDINAL span or a planted count) or the number in front of a measure: readings
    code reads to another number go, digit-by-digit ones included; for a count, so do readings whose first word is not
    a number at all (unread_goes). Mutates span like settle(); -> flags."""
    readings = list(span.get("readings") or []); dropped = list(span.get("dropped") or [])
    for r in list(readings):
        got = _prefix_amount(r, k_thousand)
        if got is None and unread_goes and _toks(r) and _token(_toks(r)[0])[0] == "unknown":
            readings.remove(r); dropped.append({"reading": r, "why": f"count:unread for {n}"})
        elif got is not None and got != n:
            readings.remove(r); dropped.append({"reading": r, "why": f"count:{got:g} for {n}"})
    flags = []
    if span.get("preferred") not in readings:
        same = [r for r in readings if _script(r) == _script(span.get("preferred") or "")]
        span["preferred"] = (same or readings or [None])[0]
        flags.append(f"preferred_replaced:{span['surface']}" if span["preferred"] else f"no_reading_left:{span['surface']}")
    span["readings"], span["dropped"] = readings, dropped
    return flags


EN_DEN = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "fourth": 4, "fourths": 4, "quarter": 4, "quarters": 4, "fifth": 5,
          "fifths": 5, "sixth": 6, "sixths": 6, "eighth": 8, "eighths": 8, "tenth": 10, "tenths": 10}
WORD_FRAC = {"half": (1, 2), "आधा": (1, 2), "आधी": (1, 2), "அரை": (1, 2), "கால்": (1, 4), "முக்கால்": (3, 4),
             "पाव": (1, 4), "चौथाई": (1, 4), "तिहाई": (1, 3), "ஒன்றரை": (3, 2), "डेढ़": (3, 2)}
HI_DEN = {"चौथाई": 4, "तिहाई": 3}


def fraction_of(reading):
    """(numerator, denominator) a fraction reading says, or None when code cannot read it. 'three by eight', 'three eighths',
    'a quarter', 'तीन बटा आठ', 'बारह में से छह', 'तीन चौथाई', 'எட்டில் மூன்று' (of eight, three), 'கால்' / 'முக்கால்'."""
    t = [w for w in _toks(reading) if w not in ("a", "an", "one-", "பங்கு", "பாகம்", "भाग", "हिस्सा")]
    if not t: return None
    val = lambda w: EN.get(w, HI.get(w, _ta(w)))
    if len(t) == 1 and t[0] in WORD_FRAC: return WORD_FRAC[t[0]]
    if len(t) == 2 and t[1] in WORD_FRAC and val(t[0]) == 1 and t[1] in ("half",): return (1, 2)
    if len(t) == 3 and t[1] in ("by", "over", "बटा", "upon", "बाय", "பை", "ஓவர்") and None not in (val(t[0]), val(t[2])):
        return (val(t[0]), val(t[2]))
    if len(t) == 4 and t[1:3] == ["में", "से"] and None not in (val(t[0]), val(t[3])): return (val(t[3]), val(t[0]))
    if len(t) == 3 and t[0:2] == ["out", "of"]: return None
    if len(t) == 4 and t[1:3] == ["out", "of"] and None not in (val(t[0]), val(t[3])): return (val(t[0]), val(t[3]))
    if len(t) == 2 and t[1] in EN_DEN and val(t[0]) is not None: return (val(t[0]), EN_DEN[t[1]])
    if len(t) == 1 and t[0] in EN_DEN: return (1, EN_DEN[t[0]])
    if len(t) == 2 and t[1] in HI_DEN and val(t[0]) is not None: return (val(t[0]), HI_DEN[t[1]])
    if len(t) == 2 and t[0].endswith("ில்") and (d := _ta(t[0][:-3] + "ு")) is not None and val(t[1]) is not None:
        return (val(t[1]), d)                                                    # மூன்றில் இரண்டு = 2/3
    return None


def settle_fraction(span):
    """'5/8': a reading code reads to another fraction goes ('மூன்றில் எட்டு' = 8/3, 'ஒன்றரை' = 3/2)"""
    m = re.fullmatch(r"(\d+)\s*/\s*(\d+)", span["surface"].strip())
    if not m: return []
    gold = int(m.group(1)) / int(m.group(2)); keep = []
    for r in span.get("readings") or []:
        f = fraction_of(r)
        if f is not None and f[1] and abs(f[0] / f[1] - gold) > 1e-9:
            span.setdefault("dropped", []).append({"reading": r, "why": f"fraction:{f[0]}/{f[1]}"})
        elif f is None and _script(r) == "taml":                                 # Tamil has few fraction forms, all read above
            span.setdefault("dropped", []).append({"reading": r, "why": "fraction:unread_tamil"})
        else: keep.append(r)
    span["readings"] = keep; flags = []
    if span.get("preferred") not in keep:
        same = [r for r in keep if _script(r) == _script(span.get("preferred") or "")]
        span["preferred"] = (same or keep or [None])[0]
        flags.append(f"preferred_replaced:{span['surface']}" if span["preferred"] else f"no_reading_left:{span['surface']}")
    return flags


CLOCKISH = re.compile(r"\bpoint\b|दशमलव|पॉइंट|புள்ளி|बजकर|बजे|\bbaje\b|o ?clock|\b[ap] ?m\b|காலை|மாலை")


def settle_duration(span):
    """'3:45 hours' is a duration: a reading that says it as a decimal or a clock time goes"""
    readings = [r for r in span.get("readings") or [] if not CLOCKISH.search(r)]
    span["dropped"] = list(span.get("dropped") or []) + [{"reading": r, "why": "duration:clock_or_decimal"}
                                                          for r in span.get("readings") or [] if r not in readings]
    flags = []
    if span.get("preferred") not in readings:
        span["preferred"] = (readings or [None])[0]
        flags.append(f"preferred_replaced:{span['surface']}" if span["preferred"] else f"no_reading_left:{span['surface']}")
    span["readings"] = readings
    return flags


def count_of(surface):
    m = re.fullmatch(r"([\d,]+)\s*([kK])?", surface.strip())
    return None if not m else int(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)


MISSPELT = re.compile(r"\b(?:\w+tth|oneth|twoth|threeth|fiveth|nineth|twelveth)\b"      # 'eightth to ninth'
                      r"|ाा|ीी|ूू"                                                     # doubled Devanagari vowel sign: अठाानवे
                      r"|தையிர"                                                          # முப்பத்தையிரத்து for முப்பத்தைந்தாயிரத்து
                      r"|[઀-૿ঀ-৿਀-੿଀-୿ఀ-౿ಀ-೿ഀ-ൿ]"                                       # another Indic script inside the reading
                      r"|(?<![ऀ-ॿ])(?:तीसरेवें|पचावन|पिचहत्तर|पिचानवे|छियासत्तर|तैतालीस|ते)(?![ऀ-ॿ])"   # rare-word review (rare_tokens.md)
                      r"|(?<![஀-௿])(?:இருபத்த|முப்பத்த|நாற்பத்த|ஐம்பத்த|அறுபத்த|எழுபத்த|எண்பத்த|தொண்ணூட்டு|எண்பு|மும்முறு"
                      r"|லிட்ரு|குயிட்டல்[஀-௿]*|பத்தொன்பதின்)(?![஀-௿])|(?<![஀-௿])இரு ஆயிர")
SLASH_ABBR = {"w/o": ("without", "wife of", "विदाउट", "वाइफ ऑफ", "पत्नी", "விதவுட்", "மனைவி"),
              "c/o": ("care of", "केयर ऑफ", "கேர் ஆஃப்"), "s/o": ("son of", "सन ऑफ", "पुत्र", "சன் ஆஃப்", "மகன்"),
              "d/o": ("daughter of", "डॉटर ऑफ", "पुत्री", "டாட்டர் ஆஃப்", "மகள்"), "a/c": ("account", "अकाउंट", "அக்கவுண்ட்")}


def _keep_only(span, bad):
    """drop the readings bad(r) names (-> why or None); repair preferred like settle(). -> flags"""
    flags, keep = [], []
    for r in span.get("readings") or []:
        if (why := bad(r)): span.setdefault("dropped", []).append({"reading": r, "why": why})
        else: keep.append(r)
    if len(keep) == len(span.get("readings") or []): return flags
    span["readings"] = keep
    if span.get("preferred") not in keep:
        same = [r for r in keep if _script(r) == _script(span.get("preferred") or "")]
        span["preferred"] = (same or keep or [None])[0]
        flags.append(f"preferred_replaced:{span['surface']}" if keep else f"no_reading_left:{span['surface']}")
    return flags


def stray_span(span):
    """a span with no digit that reads as itself ('match-க்கு', 'senior manager'): nothing to normalise, not a span"""
    su = span["surface"].strip()
    return not re.search(r"\d", su) and (span.get("preferred") or "").strip().lower() == su.lower() \
        and (span.get("cls") or span.get("kind")) != "LETTERS" and not su.isupper()


def settle_row(row):
    """settle() on every fact, then the count check: a planted count read as an ID becomes a CARDINAL span
    (moved from facts to others), and every CARDINAL span with a plain integer surface is held to its value."""
    flags = [f for s in row.get("facts") or [] if s.get("readings") for f in settle(s)]
    counts = {p["surface"].strip() for p in row.get("planted") or [] if p.get("meaning") in COUNT_MEANINGS}
    for s in list(row.get("facts") or []):
        if s.get("cls") == "ID" and s["surface"].strip() in counts:
            row["facts"].remove(s)
            row.setdefault("others", []).append({"kind": "CARDINAL", "surface": s["surface"], "preferred": s.get("preferred"),
                                                     "readings": s.get("readings"), "dropped": s.get("dropped") or [],
                                                     "note": "planted count, tagged ID by Gemma", "forbidden": s.get("forbidden") or []})
            flags.append(f"count_not_id:{s['surface']}")
    for s in row.get("others") or []:
        planted = s["surface"].strip() in counts
        if s.get("kind") in ("CARDINAL", "ID", "MEASURE") and (planted or s.get("kind") == "CARDINAL") \
                and (n := count_of(s["surface"])) is not None:
            if s.get("kind") == "ID": s["kind"] = "CARDINAL"; flags.append(f"count_not_id:{s['surface']}")
            flags += settle_count(s, n, k_thousand=bool(re.search(r"\d\s*[kK]$", s["surface"].strip())))
        elif s.get("kind") == "FRACTION":
            flags += settle_fraction(s)
        elif re.fullmatch(r"\d+\*", s["surface"].strip()):                        # '43*' is 'not out', never 'star'
            keep = [r for r in s.get("readings") or [] if not re.search(r"\bstar\b|स्टार|ஸ்டார்", r, re.IGNORECASE)]
            s["dropped"] = list(s.get("dropped") or []) + [{"reading": r, "why": "not_out:star"} for r in s["readings"] if r not in keep]
            s["readings"] = keep
            if s.get("preferred") not in keep:
                s["preferred"] = (keep or [None])[0]
                flags.append(f"preferred_replaced:{s['surface']}" if keep else f"no_reading_left:{s['surface']}")
        elif s.get("kind") == "MEASURE" and re.match(r"\d{1,2}:\d\d\b", s["surface"].strip()):
            flags += settle_duration(s)
        elif s.get("kind") == "MEASURE" and (m := re.match(r"(\d[\d,]*(?:\.\d+)?)\s*[^\d\s,./:-]", s["surface"].strip())):
            flags += settle_count(s, float(m.group(1).replace(",", "")), unread_goes=False)     # '47 kg': the number in front is held
    for key in ("facts", "others"):
        for s in list(row.get(key) or []):
            if stray_span(s): row[key].remove(s); flags.append(f"stray_span:{s['surface']}"); continue
            flags += _keep_only(s, lambda r: "spelling" if MISSPELT.search(r) else None)
            if (ok := SLASH_ABBR.get(s["surface"].strip().lower().rstrip("."))):
                flags += _keep_only(s, lambda r: None if r.strip().lower() in ok else f"abbr:not {ok[0]}")
    return flags


def _script(s):
    return "deva" if re.search(r"[ऀ-ॿ]", s) else "taml" if re.search(r"[஀-௿]", s) else "latn"


def settle(fact):
    """-> list of flags. Mutates fact: readings, dropped, preferred (None when no reading survives)."""
    flags, dropped = [], list(fact.get("dropped") or [])
    readings = list(fact.get("readings") or [])
    if fact.get("cls") == "ID" and not re.search(r"\d", str((fact.get("value") or {}).get("chars", ""))): return []   # "Er.": no value
    back = [d for d in dropped if d.get("why") == "value" and d.get("heard") is not None and (heard_matches(fact, d["heard"]) is not False or reading_confirms(fact, d["reading"]))]
    for d in back:
        dropped.remove(d)
        if d["reading"] not in readings: readings.append(d["reading"])
    if back: flags.append(f"restored:{fact['surface']}:{len(back)}")
    for r in list(readings):
        why = reading_problem(fact, r)
        if why: readings.remove(r); dropped.append({"reading": r, "why": why})
    wrong = {d["reading"] for d in dropped if d.get("why") == "value" or str(d.get("why", "")).split(":")[0] in ("fraction", "day", "hour")}
    readings = [r for r in readings if r not in wrong]
    pref = fact.get("preferred")
    if pref not in readings:
        same = [r for r in readings if _script(r) == _script(pref or "")]
        fact["preferred"] = (same or readings or [None])[0]
        flags.append(f"preferred_replaced:{fact['surface']}" if fact["preferred"] else f"no_reading_left:{fact['surface']}")
    elif readings and readings[0] != pref:
        readings.remove(pref); readings.insert(0, pref)
    fact["readings"], fact["dropped"] = readings, dropped
    return flags
