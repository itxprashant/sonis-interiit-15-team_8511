# %% [markdown]
# ## Scoring (shared by the text-level and the audio-level benchmark)
# **Value-level fact check.** Text (a system's output, or a Whisper transcript) is parsed back into values, whatever
# form it uses: Hindi number words, English number words, English words written in Devanagari or Tamil script, Tamil
# number words, or digits. A fact counts only if its exact value comes back: every digit of an ID in order, hour and
# minute of a time (12- or 24-hour), day and month of a date, the rupee value of an amount.
#
# Fixes over the first run's scorer, found by checking every miss by hand: digit ordinals (`20th March`), spelling
# variants Whisper uses (`पांच सो`, `लाक`, `नवेंबर`, `साड़े`), digits glued to letters (`OTAB482913`), digits split by
# hyphens or commas (`9-279938562`, `1,2,3,4`), and fuzzy matching of number/month words *inside numeric runs only*.

# %%
import itertools
import re

import numpy as np
from rapidfuzz import fuzz

from frontend.common.reading import romaniser, spoken_text, tables, tokens
from frontend.common.reading.verbalisers import english as EN
from frontend.common.reading.verbalisers import hindi as HI
from frontend.common.reading.verbalisers import tamil as TA

# The reading library's tables and readers, under the names this scorer uses (it is a plain module; eval/scoring/p3.py is
# the namespace view older scripts load).
_months = tables.month_names()
HI_MONTH, EN_MONTH, EN_MON_ABBR, TA_MONTH = _months["hi"], _months["en"], _months["en_abbr"], _months["ta"]
HI_NUM, EN_ONES, EN_TENS, EN_ORD_ONES = HI.NUM, EN.ONES, EN.TENS, EN.ORD_ONES
SCALE_VAL = {k: v[3] for k, v in tables.scale_readings().items()}
TA_HOUR, TA_ARAI, TA_HOUR_ALT, TA_ARAI_ALT = TA.HOUR, TA.HALF_HOUR, TA.HOUR_ALT, TA.HALF_HOUR_ALT
_TA_DOUBLE, _TA_HUNDREDS_C, _ta_thousands, ta_int = TA.DOUBLE, TA.HUNDREDS_C, TA.thousands, TA.cardinal
en_ord, _hi_ord = EN.ordinal, HI.ordinal
norm_words, _cls, romanise = spoken_text.norm_words, tokens.script_of, romaniser.romanise


try:
    from indic_transliteration import sanscript as _sanscript
except Exception:  # noqa: BLE001 - the failure is recorded and the run goes on
    _sanscript = None


def sound_key(text):
    """Rough sound-alike Latin key: Devanagari and Tamil are romanised, spellings that sound alike are merged."""
    words = []
    for w in norm_words(text):
        if any(_cls(c) == "hi" for c in w): w = romanise(w)
        elif any(_cls(c) == "ta" for c in w) and _sanscript is not None:
            w = _sanscript.transliterate(w, _sanscript.TAMIL, _sanscript.ITRANS).lower()
        words.append(w)
    s = " ".join(words).lower()
    for a, b in [("aa", "a"), ("ee", "i"), ("ii", "i"), ("oo", "u"), ("uu", "u"), ("ou", "u"), ("au", "o"), ("ai", "e"),
                 ("w", "v"), ("z", "j"), ("q", "k"), ("ph", "f"), ("chh", "ch"), ("sh", "s"), ("th", "t"), ("dh", "d"),
                 ("bh", "b"), ("gh", "g"), ("kh", "k"), ("y", "i"), ("c", "k"), ("~n", "n"), ("^", "")]:
        s = s.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", s)


_DEV_EN = {
    0: ["ज़ीरो", "जीरो", "ज़िरो", "जेरो", "जेरू", "ज़ेरो"], 1: ["वन"], 2: ["टू"], 3: ["थ्री", "थ्रि", "त्री"],
    4: ["फोर", "फ़ोर", "फॉर"], 5: ["फाइव", "फ़ाइव", "फाईव", "फिव"], 6: ["सिक्स"], 7: ["सेवन", "सेवेन"],
    8: ["एट", "एइट", "ऐट", "एड"], 9: ["नाइन", "नाईन"], 10: ["टेन"], 11: ["इलेवन"], 12: ["ट्वेल्व", "ट्वेल्भ"],
    13: ["थर्टीन"], 14: ["फोर्टीन", "फ़ोर्टीन"], 15: ["फिफ्टीन", "फ़िफ़्टीन"], 16: ["सिक्सटीन"],
    17: ["सेवनटीन", "सेवेंटीन"], 18: ["एटीन", "ऐटीन"], 19: ["नाइनटीन"], 20: ["ट्वेंटी", "ट्वेन्टी"], 30: ["थर्टी"],
    40: ["फोर्टी", "फ़ोर्टी", "फॉर्टी"], 50: ["फिफ्टी", "फ़िफ़्टी"], 60: ["सिक्सटी"], 70: ["सेवेंटी", "सेवनटी"],
    80: ["एटी", "ऐटी"], 90: ["नाइंटी", "नाइनटी"]}
_DEV_EN_ORD = {1: ["फर्स्ट"], 2: ["सेकंड", "सेकेंड"], 3: ["थर्ड"], 4: ["फोर्थ"], 5: ["फिफ्थ"], 6: ["सिक्स्थ"],
               7: ["सेवंथ", "सेवेंथ"], 8: ["एथ", "एट्थ"], 9: ["नाइंथ"], 10: ["टेंथ"], 12: ["ट्वेल्थ"], 20: ["ट्वेंटीथ"],
               30: ["थर्टीथ"]}
_TA_NUM = {0: ["பூஜ்ஜியம்", "ஜீரோ", "சைபர்"], 1: ["ஒன்று", "ஒண்ணு", "ஒன்", "ஒரு"], 2: ["இரண்டு", "ரெண்டு", "டூ"],
           3: ["மூன்று", "மூணு", "த்ரீ"], 4: ["நான்கு", "நாலு", "ஃபோர்", "போர்"], 5: ["ஐந்து", "அஞ்சு", "ஃபைவ்", "பைவ்"],
           6: ["ஆறு", "சிக்ஸ்"], 7: ["ஏழு", "செவன்"], 8: ["எட்டு", "எய்ட்"], 9: ["ஒன்பது", "நைன்"], 10: ["பத்து", "டென்"],
           20: ["இருபது", "ட்வென்டி"], 30: ["முப்பது", "தர்ட்டி"], 40: ["நாற்பது", "ஃபார்ட்டி"], 50: ["ஐம்பது", "ஃபிஃப்டி"],
           60: ["அறுபது"], 70: ["எழுபது"], 80: ["எண்பது"], 90: ["தொண்ணூறு"]}
_WORD = {}
def _put(w, tok):
    k = " ".join(norm_words(w))
    if k: _WORD[k] = tok
for n in range(100): _put(HI_NUM[n], ("N", n))
for n in range(20): _put(EN_ONES[n], ("N", n))
for t in range(2, 10): _put(EN_TENS[t], ("N", 10 * t))
for n in range(1, 32):
    w = en_ord(n)
    if " " not in w: _put(w, ("N", n))
for n in (20, 30): _put(EN_ORD_ONES[EN_TENS[n // 10]], ("N", n))
for table in (_DEV_EN, _DEV_EN_ORD, _TA_NUM):
    for k, ws in table.items():
        for w in ws: _put(w, ("N", k))
for ws, tok in [(["करोड़", "करोड", "crore", "crores", "cr", "क्रोर", "क्रॉर", "क्रोड़", "கோடி", "க்ரோர்"], ("S", 10**7)),
                (["लाख", "lakh", "lakhs", "lac", "लैख", "लाक", "लॅक", "லட்சம்", "லாக்", "லகரம்"], ("S", 10**5)),
                (["हज़ार", "हजार", "thousand", "थाउजेंड", "थाउज़ेंड", "थाउसेंड", "थाउजंड", "ஆயிரம்", "தௌசண்ட்"], ("S", 1000)),
                (["सौ", "सो", "hundred", "हंड्रेड", "हन्ड्रेड", "हंड्रड", "நூறு", "ஹண்ட்ரட்"], ("S", 100)),
                (["point", "पॉइंट", "पोइंट", "प्वाइंट", "दशमलव", "பாயிண்ட்"], ("P", None)),
                (["डेढ़", "डेढ", "ढेड़"], ("Q", 1.5)), (["ढाई", "ढ़ाई"], ("Q", 2.5)), (["साढ़े", "साढे", "साड़े", "साडे"], ("X", 0.5)),
                (["सवा"], ("X", 0.25)), (["पौने", "पोने"], ("X", -0.25)), (["half", "हाफ"], ("H", 0.5)),
                (["quarter", "क्वार्टर"], ("H", 0.25)), (["प्रतिशत", "परसेंट", "percent", "%", "சதவீதம்", "பர்சென்ட்"], ("PCT", None)),
                (["बजे", "baje", "बज़े", "बजें"], ("BAJE", None)), (["बजकर", "बचकर"], ("BAJKAR", None)),
                (["oclock", "o'clock", "क्लॉक", "क्लोक", "மணி"], ("BAJE", None)), (["past", "पास्ट"], ("PAST", None)),
                (["to"], ("TO", None))]:
    for w in ws: _put(w, tok)
_put("टू", ("N", 2)); _put("oh", ("N", 0))
for w in ("पर्सेंट", "पर्सेन्ट", "परसेन्ट", "பெர்சென்ட்", "பெர்சன்ட்"): _put(w, ("PCT", None))     # percent, native spellings
# Hindi ordinal dates (बीसवीं अक्टूबर, पहली नवंबर): used ONLY right before a month name (पहले/दूसरी are everyday words)
_HI_ORD = {w: n for n, ws in {1: ["पहली", "पहले", "पहला"], 2: ["दूसरी", "दूसरे", "दूसरा"], 3: ["तीसरी", "तीसरे", "तीसरा"],
                              4: ["चौथी", "चौथे", "चौथा"], 6: ["छठी", "छठे", "छठा"]}.items() for w in ws}
_HI_ORD.update({HI_NUM[n] + suf: n for n in (5, *range(7, 32)) for suf in ("वीं", "वें", "वाँ", "वां", "वी")})
_MONTH_WORDS = sorted({w for i in range(1, 13) for w in (HI_MONTH[i], EN_MONTH[i], EN_MON_ABBR[i], TA_MONTH[i])} |
                      {"नवेंबर", "नवम्बर", "नोवेंबर", "दिसम्बर", "दिसेंबर", "डिसेंबर", "ऑगस्ट", "सेप्टेंबर", "सितम्बर", "अक्तूबर", "ऑक्टोबर"}, key=len, reverse=True)
_HI_ORD_RE = re.compile(r"(?<!\S)(" + "|".join(sorted(map(re.escape, _HI_ORD), key=len, reverse=True)) + r")(?=\s+(?:"
                        + "|".join(map(re.escape, _MONTH_WORDS)) + r"))", re.IGNORECASE)
for i in range(1, 13):
    for w in (HI_MONTH[i], EN_MONTH[i], EN_MON_ABBR[i], TA_MONTH[i]): _put(w, ("M", i))
for w, i in [("नवेंबर", 11), ("नवम्बर", 11), ("नोवेंबर", 11), ("दिसम्बर", 12), ("दिसेंबर", 12), ("डिसेंबर", 12), ("जैनुरी", 1),
             ("जनुअरी", 1), ("जुन", 6), ("जुलाय", 7), ("अगस", 8), ("ऑगस्ट", 8), ("सेप्टेंबर", 9), ("सितम्बर", 9),
             ("अक्तूबर", 10), ("ऑक्टोबर", 10), ("फरवरी", 2), ("फ़ेब्रुअरी", 2), ("अप्रेल", 4), ("मार्च", 3), ("sept", 9)]:
    _put(w, ("M", i))
_FUZZY = [(sound_key(k), v) for k, v in _WORD.items() if v[0] in ("N", "S", "M") and len(sound_key(k)) >= 3]
_IN_RUN_ALIAS = {"थी": ("N", 3), "ट्री": ("N", 3), "फ़ॉर": ("N", 4), "सिक": ("N", 6), "नौं": ("N", 9)}
_GLUED_HUNDRED = re.compile("(" + "|".join(sorted(HI_NUM[1:20], key=len, reverse=True)) + ")(सो|सौ)")


# am/pm spelled out in Devanagari or Tamil letters (sarvam text, native-script ASR); not "ए एम आई" (EMI)
_AP_NATIVE = re.compile(r"(?<![^\s,.।])(पी|ए|ऐ|பி|ஏ)\s?\.?\s?(?:एम|எம்)\.?(?:க்கு|ுக்கு|ல)?(?![^\s,.।])(?!\s*(?:आई|ஐ))")
# Tamil compound number words (பன்னிரண்டாயிரத்து நானூற்று ஐம்பது = 12450): every word is an additive chunk or a
# lakh/crore multiplier, generated from the renderer's own ta_int so the two always agree.
_TA_ADD, _TA_MUL = {}, {"லட்சம்": 10**5, "லட்சத்து": 10**5, "இலட்சம்": 10**5, "கோடி": 10**7, "கோடியே": 10**7}
for _n in list(range(1, 1000)) + [t * 1000 for t in range(1, 100)] + [t * 1000 + 1 for t in range(1, 100)]:
    for _w in ta_int(_n).split():
        if _w in _TA_MUL: continue
        _v = _n if len(ta_int(_n).split()) == 1 else None
        if _v is not None: _TA_ADD.setdefault(_w, _v)
for _n in range(1, 100):                                     # combining forms: ...ஆயிரத்து, ...நூற்று
    _TA_ADD.setdefault(_ta_thousands(_n, True), _n * 1000)
for _h in range(1, 10):
    _TA_ADD.setdefault(_TA_HUNDREDS_C[_h], _h * 100)
for _w, _v in list(_TA_ADD.items()):                        # sandhi-doubled variants: ஆயிரத்துத், நூற்றுப்
    if _w.endswith(("த்து", "ற்று")):
        for _d in _TA_DOUBLE.values(): _TA_ADD.setdefault(_w + _d, _v)
for _w, _v in list(_TA_MUL.items()):                        # லட்சத்துத், லட்சத்துப் ...
    if _w.endswith("த்து"):
        for _d in _TA_DOUBLE.values(): _TA_MUL.setdefault(_w + _d, _v)
for _w, _v in ((t + "தொரு", n + 1) for t, n in (("இருபத்", 20), ("முப்பத்", 30), ("நாற்பத்", 40), ("ஐம்பத்", 50), ("அறுபத்", 60),
                                                 ("எழுபத்", 70), ("எண்பத்", 80), ("தொண்ணூற்", 90))):
    _TA_ADD.setdefault(_w, _v)                  # இருபத்தொரு ஆயிரம் / முப்பத்தொரு (formal 21, 31, ...)
for _w, _v in (("பதிமூன்று", 13), ("பதின்மூன்று", 13), ("பதினெட்டு", 18)):         # the gold's own spellings, not only the renderer's
    _TA_ADD.setdefault(_w, _v)
for _w, _v in (("ஒன்றாயிரம்", 1000), ("ஒன்றாயிரத்து", 1000), ("மூன்றாயிரம்", 3000), ("மூன்றாயிரத்து", 3000), ("நான்காயிரம்", 4000), ("நான்காயிரத்து", 4000),
               ("நாலாயிரம்", 4000), ("நாலாயிரத்து", 4000), ("ஐயாயிரம்", 5000), ("ஐயாயிரத்து", 5000)):   # the renderer never writes these
    _TA_ADD.setdefault(_w, _v)                  # (it says மூவாயிரம்): the scorer's lexicon must not be limited to the system's
for _w, _v in (("ரெண்டு", 2), ("ஒன்னு", 1), ("மூணு", 3), ("நாலு", 4), ("அஞ்சு", 5), ("பூஜ்ஜியம்", 0), ("பூஜ்யம்", 0)):
    _TA_ADD.setdefault(_w, _v)
for _w, _v in (("இருபத்து", 20), ("முப்பத்து", 30), ("நாற்பத்து", 40), ("ஐம்பத்து", 50), ("அறுபத்து", 60),
               ("எழுபத்து", 70), ("எண்பத்து", 80), ("தொண்ணூற்று", 90)):    # spaced tens (ASR): ஐம்பத்து நான்கு
    _TA_ADD.setdefault(_w, _v)


def _low_place(x):
    """place value of the lowest non-zero digit: 20 -> 10, 400 -> 100, 12000 -> 1000, 25 -> 1"""
    x, p = int(x), 1
    while x and x % 10 == 0: x //= 10; p *= 10
    return p


_TA_SPACED_MUL = {"ஆயிரம்": 1000, "ஆயிரத்து": 1000, "நூறு": 100, "நூற்று": 100}


_TA_HOUR_W = {w: h for h, w in enumerate(TA_HOUR) if w}
_TA_ARAI_W = {w: h for h, w in enumerate(TA_ARAI) if w}
_TA_HOUR_W.update({w: h for h, w in TA_HOUR_ALT.items()}); _TA_ARAI_W.update({w: h for h, w in TA_ARAI_ALT.items()})


def _ta_clock_to_digits(text):
    """ஆறரை மணி -> 6:30 மணி, பதினொரு மணி -> 11 மணி, இரண்டரை லட்சம் -> 2.5 லட்சம்."""
    def arai(m):
        w, nxt = m.group(1), m.group(2)
        return f"{_TA_ARAI_W[w]}:30 {nxt}" if nxt.startswith("மணி") else f"{_TA_ARAI_W[w]}.5 {nxt}"
    # (?<![஀-௿]): whole words only, so இருபத்துநான்கு மணி (24 hours) is not read as இருபத்து + 4 o'clock
    if _TA_ARAI_W:
        text = re.sub(r"(?<![஀-௿])(" + "|".join(sorted(map(re.escape, _TA_ARAI_W), key=len, reverse=True)) + r")\s+(\S+)",
                      arai, text)
    def hour(m):                                  # not the units of a spaced number: இருபத்து நான்கு மணி நேரம் = 24 hours
        prev = m.string[:m.start()].split()
        if prev and _TA_ADD.get(prev[-1].strip(",.")) in (20, 30, 40, 50, 60, 70, 80, 90): return m.group(0)
        return f"{_TA_HOUR_W[m.group(1)]} "
    if _TA_HOUR_W:
        text = re.sub(r"(?<![஀-௿])(" + "|".join(sorted(map(re.escape, _TA_HOUR_W), key=len, reverse=True)) + r")\s+(?=மணி)",
                      hour, text)
    return text


def _ta_numbers_to_digits(text):
    """Additive Tamil number words -> digits. லட்சம்/கோடி become 'lakh'/'crore' for the shared parser, so decimals
    (1.25 லட்சம்) and sums (இரண்டு லட்சத்து ஐம்பதாயிரம்) are handled once, in one place."""
    text = _ta_clock_to_digits(text)
    text = text.replace("புள்ளி", " point ")
    words, out, i = text.split(), [], 0
    def val(w): return _TA_ADD.get(w.strip(",.।"))
    def scale(w): return _TA_MUL.get(w.strip(",.।"))
    while i < len(words):
        w = words[i].strip(",.।")
        if scale(w):
            out.append(("crore" if scale(w) == 10**7 else "lakh") + words[i][len(w):] if words[i].startswith(w) else "lakh"); i += 1; continue
        if w == "ஒரு" and i + 1 < len(words) and (scale(words[i + 1]) or words[i + 1].strip(",.") in _TA_SPACED_MUL):
            out.append("1"); i += 1; continue
        if val(w) is None:
            out.append(words[i]); i += 1; continue
        if val(w) == 0:                                   # zero is always a number of its own (decimals: புள்ளி பூஜ்யம் ஐந்து)
            out.append("0" + (words[i][-1] if words[i][-1:] in ",.।" else "")); i += 1; continue
        cur, last, j = 0, 0, i
        while j < len(words):
            wj = words[j].strip(",.।")
            vj = val(wj)
            if last in (20, 30, 40, 50, 60, 70, 80, 90) and words[j - 1].endswith(("த்து", "ற்று")) and vj \
                    and 1000 <= vj < 10000:                       # joining form only: இருபது இரண்டாயிரத்து = 20, 2000
                cur += last * 999 + vj; last = last * 1000 + vj   # spaced (ASR): இருபத்தி நான்காயிரம் = 24000
            elif wj in _TA_SPACED_MUL and last and last < _TA_SPACED_MUL[wj]:       # spaced: நான்கு ஆயிரம் ஐந்து நூறு
                cur += last * (_TA_SPACED_MUL[wj] - 1); last = last * _TA_SPACED_MUL[wj]
            elif val(wj) not in (None, 0) and (cur == 0 or (last and val(wj) < _low_place(last))):
                cur += val(wj); last = val(wj)                 # joins only into a lower place: 20+5, 400+50, 12000+450
            else: break
            j += 1
            if words[j - 1][-1:] in ",.।": break
        out.append(str(cur) + (words[j - 1][-1] if words[j - 1][-1:] in ",.।" else ""))
        i = j
    return " ".join(out)


# Tamil-script words the parser above does not know, mapped to words it does (eval v2 run v1, hand-checked misses):
# - English number words written in Tamil script by native-script ASR: செவன் ஃபோர்ட்டி, இலவன், ஹன்ட்ரட், ருபீஸ்
# - spelling variants: இருபத்தி -> இருபத்து, பன்னிரெண்டு -> பன்னிரண்டு, முன்னூற்று -> முந்நூற்று, ஐநூறு -> ஐந்நூறு
# - glued case suffixes: பதினைந்துக்குள், மணிக்கு, பதினான்கை (final உ drops before a vowel), ஏஎம்க்கு
# Matching is on a rough sound skeleton (Tamil script merges voicing: ட = t/d, ப = p/b), only for all-Tamil tokens.
_TA_SKEL_C = {"க": "k", "ங": "n", "ச": "s", "ஞ": "n", "ட": "t", "ண": "n", "த": "t", "ந": "n", "ப": "p", "ம": "m",
              "ய": "y", "ர": "r", "ல": "l", "வ": "v", "ழ": "l", "ள": "l", "ற": "r", "ன": "n", "ஜ": "s", "ஷ": "s",
              "ஸ": "s", "ஹ": "h"}
_TA_SKEL_V = {"அ": "a", "ஆ": "a", "இ": "i", "ஈ": "i", "உ": "u", "ஊ": "u", "எ": "e", "ஏ": "e", "ஐ": "ai", "ஒ": "o",
              "ஓ": "o", "ஔ": "au"}
_TA_SKEL_M = {"ா": "a", "ி": "i", "ீ": "i", "ு": "u", "ூ": "u", "ெ": "e", "ே": "e", "ை": "ai", "ொ": "o", "ோ": "o",
              "ௌ": "au"}


def _skel_fold(s):
    s = s.replace("ai", "e").replace("au", "o").replace("y", "")
    return re.sub(r"(.)\1+", r"\1", s)


def _ta_skel(w):
    """Tamil-script word -> rough Latin sound skeleton: ஃபோர்ட்டி -> forti, இலவன் -> ilavan."""
    out, i = [], 0
    while i < len(w):
        ch = w[i]
        if ch == "ஃ" and w[i + 1:i + 2] == "ப":
            out.append("f"); i += 2
        elif ch in _TA_SKEL_C:
            out.append(_TA_SKEL_C[ch]); i += 1
        elif ch in _TA_SKEL_V:
            out.append(_TA_SKEL_V[ch]); i += 1; continue
        else:
            i += 1; continue
        if w[i:i + 1] == "்": i += 1
        elif w[i:i + 1] in _TA_SKEL_M: out.append(_TA_SKEL_M[w[i]]); i += 1
        else: out.append("a")
    return _skel_fold("".join(out))


# English word -> how it sounds in the same skeleton space (several spellings where ASR output varies)
_EN_SOUNDS = {
    "zero": ["siro", "sero"], "one": ["van", "on"], "two": ["tu"], "three": ["tri"], "four": ["for"], "five": ["fev"],
    "six": ["siks"], "seven": ["sevan"], "eight": ["et", "eit"], "nine": ["nen"], "ten": ["ten"],
    "eleven": ["ilevan", "ilavan", "elevan", "levan"], "twelve": ["tvelv", "tuvelv"], "thirteen": ["tertin"],
    "fourteen": ["fortin"], "fifteen": ["fiftin"], "sixteen": ["sikstin"], "seventeen": ["sevantin"],
    "eighteen": ["etin"], "nineteen": ["nentin"], "twenty": ["tventi", "tuventi"], "thirty": ["terti", "tarti"],
    "forty": ["forti", "farti"], "fifty": ["fifti"], "sixty": ["siksti"], "seventy": ["sevanti"],
    "eighty": ["eti", "eiti"], "ninety": ["nenti"], "hundred": ["hantrat"], "thousand": ["tavsant", "tausant"],
    "first": ["farst"], "second": ["sekant"], "third": ["tart", "tert"], "fourth": ["fort"], "fifth": ["fift"],
    "sixth": ["sikst"], "seventh": ["sevant"], "eighth": ["ett"], "ninth": ["nent"], "tenth": ["tent"],
    "eleventh": ["ilevant"], "twelfth": ["tvelt", "tuvelt"], "thirteenth": ["tertint"], "fourteenth": ["fortint"],
    "fifteenth": ["fiftint"], "sixteenth": ["sikstint"], "seventeenth": ["sevantint"], "eighteenth": ["etint"],
    "nineteenth": ["nentint"], "twentieth": ["tventit"], "thirtieth": ["tertit"], "rupees": ["rupis"],
    "lakh": ["lak", "lek"], "crore": ["kror"], "point": ["point"], "percent": ["parsent", "persent", "parsant"]}
_EN_SKEL = [(_skel_fold(s), en) for en, ss in _EN_SOUNDS.items() for s in ss]
_TA_NOT_EN = {"டு", "தென்"}                                       # "to", "then": too common to read as two / ten
_TA_AP_GLUED = re.compile(r"^(?:ஏ|பி)\.?எம்$")                    # ஏஎம் / பிஎம் (am/pm handled by _AP_NATIVE)
_TA_VARIANTS = [("பன்னிரெண்", "பன்னிரண்"), ("ரெண்டா", "ரண்டா"), ("முன்னூ", "முந்நூ"), ("ஐநூ", "ஐந்நூ"),
                ("த்திரெண்", "த்திரண்"), ("இருந்நூ", "இருநூ")]
_TA_VARIANT_END = [("த்தி", "த்து"), ("ற்றி", "ற்று"), ("ன்னு", "ன்று")]
_TA_SUFFIX = sorted(["க்குள்ளே", "குள்ளே", "முக்கு", "க்குள்ள", "க்குள்", "க்கும்", "க்குத்", "க்குப்", "ுக்குப்", "க்கு", "குள்ள", "ுக்குள்ள", "ுக்கு", "உக்கு", "லிருந்து",
                     "ிலிருந்து", "ல்", "ல", "இல்", "ில்", "ஐ", "ை", "ஆம்", "ாம்", "ம்", "உம்", "ும்", "வது", "ஆவது",
                     "ாவது", "ஆக", "ாக", "ஆ", "ா", "ஆல்", "ால்", "ால", "ோட", "ஓட", "ன்", "ின்"], key=len, reverse=True)
_TA_VOWEL_SUFFIX = ("ை", "ாம்", "ும்", "ாவது", "ாக", "ா", "ால்", "ால", "ோட", "ில்", "ின்", "ிலிருந்து")


def _ta_en_word(w):
    """English number word a Tamil-script token sounds like, or None. Same first sound and a close skeleton."""
    if w in _TA_NOT_EN: return None
    k = _ta_skel(w)
    if len(k) < 2: return None
    best, word = 0, None
    for sk, en in _EN_SKEL:
        if sk[0] != k[0] or abs(len(sk) - len(k)) > 2: continue
        r = fuzz.ratio(k, sk)
        if r > best: best, word = r, en
    return word if best >= (100 if len(k) <= 3 else 86) else None


def _ta_known(w):
    """w, or its standard spelling, if the number parser knows it."""
    if w in _WORD or w in _TA_ADD or w in _TA_MUL or w == "மணி" or _TA_AP_GLUED.match(w): return w
    v = w
    for a, b in _TA_VARIANTS: v = v.replace(a, b)
    for a, b in _TA_VARIANT_END: v = re.sub(a + "$", b, v)
    if v.startswith("ரண்ட"): v = "இ" + v                         # colloquial ரெண்டாயிரத்து = இரண்டாயிரத்து
    return v if v != w and (v in _WORD or v in _TA_ADD or v in _TA_MUL) else None


def _ta_glued_en(w):
    """two English number words run together by the ASR (ஃபோர்ட்டிஃபைவ் = forty five), else None"""
    for k in range(len(w) - 3, 2, -1):                          # longest first part: forty five, not fourth five
        a, b = _ta_en_word(w[:k]), _ta_en_word(w[k:])
        if a and b and len(_ta_skel(w[:k])) >= 3 and len(_ta_skel(w[k:])) >= 3: return f"{a} {b}"
    return None


def _ta_fix_word(tok):
    w = tok.strip(",.?!:;()")
    if not re.fullmatch("[஀-௿]+", w) or w in _WORD or w in _TA_ADD or w in _TA_MUL: return tok
    hit = _ta_known(w) or _ta_en_word(w) or _ta_glued_en(w)
    for s in ([] if hit else _TA_SUFFIX):                         # glued case suffix: drop it, restore final உ
        if w.endswith(s) and len(w) > len(s) + 1:
            for stem in [w[:-len(s)]] + ([w[:-len(s)] + "ு"] if s in _TA_VOWEL_SUFFIX else []):
                hit = _ta_known(stem) or _ta_en_word(stem)
                if hit: break
        if hit: break
    return tok.replace(w, hit, 1) if hit else tok                 # keep punctuation: a comma ends a number run


def _ta_fix_words(text):
    return " ".join(_ta_fix_word(t) for t in text.split())


def _ta_ordinals(text):
    """இரண்டாம் -> இரண்டு, இருபத்தெட்டாம் -> இருபத்தெட்டு (ordinal day -> cardinal), only where that is a number word"""
    def one(m):
        c = m.group(1) + "ு"
        return c if c in _TA_ADD else m.group(0)
    return re.sub(r"([஀-௿]+?)ாம்(?![஀-௿])", one, text)


def _asr_prep(text):
    t = text.replace("₹", " ").replace("%", " percent ")
    if _TA_ADD and re.search("[஀-௿]", t): t = _ta_ordinals(t)
    if _TA_ADD and re.search("[஀-௿]", t):
        t = _ta_fix_words(t)
        t = _ta_numbers_to_digits(t)
        t = re.sub(r"\b(\d{1,2})\s*மணி\s*(\d{1,2})\s*நிமிட\S*", lambda m: f"{m.group(1)}:{int(m.group(2)):02d}", t)
    t = re.sub(r"(\d+)\s?(st|nd|rd|th)\b", r"\1", t, flags=re.IGNORECASE)
    t = re.sub(r"\b([ap])\s?\.?\s?m\b\.?", r" \1m ", t, flags=re.IGNORECASE)
    t = _AP_NATIVE.sub(lambda m: " pm " if m.group(1) in ("पी", "பி") else " am ", t)     # पी एम / ऐ एम / பி எம்
    t = re.sub(r"\bo\s?'?\s?clock\b", " baje ", t, flags=re.IGNORECASE)
    t = re.sub(r"ओ\s?क्लॉक|ओ\s?क्लोक", " baje ", t)
    t = re.sub(r"ஓ\s?க(?:ி|்)?ளா(?:க்|க்கு)?", " baje ", t)                     # ஓ க்ளாக் / ஓ கிளாக் (o'clock)
    t = re.sub(r"\bfor\b(?=\s*\d)", "4", t, flags=re.IGNORECASE)
    t = re.sub(r"(?<=\d)[,\-](?=\d)", "", t)
    t = re.sub(r"(\d)\.(\d)", r"\1 point \2", t)
    t = _GLUED_HUNDRED.sub(r"\1 \2", t)
    t = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", t)
    return t


def _dev_glued(w):
    """two Devanagari-script English number words run together (फोरथर्टी = four thirty), else None"""
    if not re.fullmatch("[ऀ-ॿ]{5,}", w): return None
    for k in range(2, len(w) - 1):
        a, b = _WORD.get(w[:k]), _WORD.get(w[k:])
        if a and b and a[0] in ("N", "O") and b[0] in ("N", "O") and len(w[:k]) >= 3 and len(w[k:]) >= 3: return [a, b]
    return None


def _asr_tokens(text):
    out = []
    for w in norm_words(_asr_prep(text)):
        if w.isdigit(): out.append(("D", w))
        elif w not in _WORD and _dev_glued(w): out.extend(_dev_glued(w))
        else: out.append(_WORD.get(w, ("W", w)))
    # fuzzy number/month words, only next to other numeric tokens (avoids साथ "with" -> सात "seven" elsewhere)
    numeric = lambda k: k in ("N", "D", "S", "M", "P", "Q", "X", "BAJE", "BAJKAR")
    for i, (k, w) in enumerate(out):
        if k != "W": continue
        nb = [out[j][0] for j in (i - 1, i + 1) if 0 <= j < len(out)]
        if not any(numeric(x) for x in nb): continue
        if w in _IN_RUN_ALIAS: out[i] = _IN_RUN_ALIAS[w]; continue
        key = sound_key(w); best, tok = 0, None
        if len(key) < 3: continue
        for fk, v in _FUZZY:
            if abs(len(fk) - len(key)) > 2: continue
            r = fuzz.ratio(key, fk)
            if r > best: best, tok = r, v
        if best >= 86: out[i] = tok
    return out


def _numbers(toks):
    """Parse runs of number tokens into values, Indian system. Returns (start, end, value) per run."""
    vals, i = [], 0
    while i < len(toks):
        lone = toks[i][0] == "S" and toks[i][1] in (100, 1000) and (i + 1 >= len(toks) or toks[i + 1][0] not in ("N", "D", "Q", "X"))
        if toks[i][0] not in ("N", "D", "Q", "X") and not lone: i += 1; continue   # a lone "सौ रुपये" is 100; never before a number
                                                                                    # (the fuzzy matcher reads "card नौ" as crore 9)
        j, total, cur, frac = i, 0.0, None, 0.0
        while j < len(toks):
            k, v = toks[j]
            if k == "D":
                if cur is not None: break
                cur = int(v)
            elif k == "N":
                if cur is None: cur = v
                elif 20 <= cur < 100 and cur % 10 == 0 and v < 10: cur += v   # twenty five; not 5000 ஒரு (= 5000, "a")
                else: break
            elif k == "Q":
                if cur is not None: break
                cur = v
            elif k == "X":
                if cur is not None or frac: break
                frac = v
            elif k == "P":
                if cur is None or j + 1 >= len(toks) or toks[j + 1][0] not in ("N", "D"): break
                digits, j = "", j + 1
                while j < len(toks) and toks[j][0] in ("N", "D") and (toks[j][0] == "D" or toks[j][1] < 10):
                    digits += str(toks[j][1]); j += 1
                cur = float(f"{int(cur)}.{digits}"); continue
            elif k == "S":
                if v >= 10**5 and 0 < total < v:             # "paanch sau crore", "do sau pachas crore": all said so far is the multiplier
                    total = (total + (cur if cur is not None else 0) + frac) * v
                else: total += ((cur if cur is not None else 1) + frac) * v
                cur, frac = None, 0.0
            else: break
            j += 1
        if cur is not None: total += cur + frac
        if j > i: vals.append((i, j, total))
        i = j if j > i else i + 1
    return vals


_REPEAT = {"double": 2, "डबल": 2, "டபுள்": 2, "triple": 3, "ट्रिपल": 3, "டிரிப்பிள்": 3}


def _digit_string(toks):
    s, prev_tens, prev = "", False, (None, None)
    for k, v in toks:
        if k == "W" and v in _REPEAT: prev = (k, v); continue
        if prev[0] == "W" and prev[1] in _REPEAT and k in ("D", "N") and (k == "D" or v < 10):
            s += str(v) * _REPEAT[prev[1]]; prev_tens = False; prev = (k, v); continue      # "double five" = 55
        if k == "S" and v == 100 and prev[0] == "N" and isinstance(prev[1], int) and 10 <= prev[1] <= 99:
            s += "00"; prev_tens = False; prev = (k, v); continue                            # "eighteen hundred" = 1800
        prev = (k, v)
        if k == "D": s += v; prev_tens = False
        elif k == "N" and isinstance(v, int):
            if prev_tens and v < 10: s = s[:-1] + str(v)
            else: s += str(v)
            prev_tens = v >= 20 and v % 10 == 0
        else:
            if k == "S": s += "|"                              # "eight thousand eight hundred forty one" is 8|8|41, not the ID 8841
            prev_tens = False
    return s


_FR_SAID = {0.5: r"\bhalf\b|आधा|आधी|आधे|அரை", 0.25: r"quarter|पाव|चौथाई|\bகால்", 0.75: r"three quarters?|पौन|முக்கால்",
            1.5: r"one and a half|डेढ़|डेढ|ஒன்றரை", 2.5: r"two and a half|ढाई|இரண்டரை"}


def _endpoint_said(e, runs, i):
    """is number run i a range endpoint? Only the value counts: units, months, a shared scale ("5 se 10 lakh") and the language are wording."""
    v, t = runs[i][2], e["type"]
    if t == "amount":
        want = e["v"] * (SCALE_VAL[e["scale"]] if e.get("scale") else 1)
        return abs(v - want) < 0.5 or abs(v - e.get("raw", want)) < 1e-6 or \
            (e.get("first") and any(abs(v * k - want) < 0.5 for k in (1e3, 1e5, 1e7)))   # "do se teen lakh": 2 said without its scale
    if t == "num": return abs(v - e["n"]) < 1e-6
    if t == "date": return abs(v - e["d"]) < 1e-6
    if t == "year": return abs(v - e["y"]) < 1e-6 or abs(v - e["y"] % 100) < 1e-6
    if t == "time":
        h, m = e["h"], e.get("m") or 0
        if m and v == h * 100 + m: return True
        if v not in {h, h % 12 or 12, h + 12 if h < 12 else h}: return False
        return not m or (i + 1 < len(runs) and runs[i + 1][0] == runs[i][1] and runs[i + 1][2] == m)
    return False


def fact_said(f, text):
    t = f["type"]
    if t == "range":                                         # {"type": "range", "a": endpoint, "b": endpoint}: both said, a before b
        runs = _numbers(_asr_tokens(text))
        return any(_endpoint_said(f["a"], runs, i) and any(_endpoint_said(f["b"], runs, j) for j in range(i + 1, len(runs)))
                   for i in range(len(runs)))
    if t == "num" and f.get("fr"):                              # 1/2, 3/4, 1½: a fraction word, or 'a by b'
        w, a, b = f["fr"]
        if f["n"] in _FR_SAID and re.search(_FR_SAID[f["n"]], text, re.IGNORECASE): return True
        if a == 1 and b in (2, 4) and w and re.search(r"साढ़े|साढे|सवा|and a (?:half|quarter)|அரை|ரை\b", text) \
                and any(abs(v - w) < 1e-6 for _, _, v in _numbers(_asr_tokens(text))): return True
        vals = [v for _, _, v in _numbers(_asr_tokens(re.sub(r"ில்(?=\s|$)", "ு", text)))]   # Tamil மூன்றில் இரண்டு
        return any(abs(x - a) < 1e-6 and abs(y - b) < 1e-6 for x, y in itertools.pairwise(vals)) or \
            any(abs(x - b) < 1e-6 and abs(y - a) < 1e-6 for x, y in itertools.pairwise(vals))
    if t == "num" and f.get("by"):
        vals = [v for _, _, v in _numbers(_asr_tokens(text))]
        return any(abs(x - f["n"]) < 1e-6 and abs(y - f["by"]) < 1e-6 for x, y in itertools.pairwise(vals)) or \
            (abs(f["n"] * 100 + f["by"] - 2407) < 1e-6 and 2407 in vals)
    if "to" in f and t in ("amount", "pct", "num"):
        key = "n" if t == "num" else "v"
        a = {k: v for k, v in f.items() if k != "to"}
        b = dict(a, **{key: f["to"]})
        vals = [v for _, _, v in _numbers(_asr_tokens(text))]
        a_raw = float(a[key])                                     # the first end may be said without unit/scale
        a_ok = fact_said(a, text) or any(abs(v - a_raw) < 1e-6 for v in vals) or \
            (t == "amount" and a.get("scale") and any(abs(v - a_raw * SCALE_VAL[a["scale"]]) < 0.5 for v in vals))
        return bool(a_ok) and fact_said(b, text)
    if t == "num" and float(f["n"]) < 0:
        neg = re.search(r"(?i)\bminus\b|माइनस|ऋण|மைனஸ்|मायनस|negative", text)
        return bool(neg) and fact_said(dict(f, n=-f["n"]), text)
    if t == "time" and "to_h" in f:
        a = {k: v for k, v in f.items() if not k.startswith("to_")}
        b = {"type": "time", "h": f["to_h"], "m": f.get("to_m", 0)}
        return fact_said(a, text) and fact_said(b, text)
    if t == "date" and "to_d" in f:
        toks = _asr_tokens(text)
        mo_ok = any(k == "M" and v == f["mo"] for k, v in toks)
        vals = [v for _, _, v in _numbers(toks)]
        return mo_ok and any(abs(v - f["d"]) < 1e-6 for v in vals) and any(abs(v - f["to_d"]) < 1e-6 for v in vals)
    if t == "date" and f.get("d") is None:
        toks = _asr_tokens(text)
        mo_ok = any(k == "M" and v == f["mo"] for k, v in toks) or bool(re.search(rf"\b0?{f['mo']}\s*[/.-]", text))
        y = f.get("y")
        y_ok = (not y) or str(y) in text or str(y % 100) in text or any(abs(v - y) < 1e-6 for _, _, v in _numbers(toks)) \
            or any(abs(v - y % 100) < 1e-6 for _, _, v in _numbers(toks))
        return mo_ok and y_ok
    if t == "num" and f.get("ord"):
        f = {k: v for k, v in f.items() if k != "ord"}
        for w, n in (("पहला", 1), ("पहली", 1), ("दूसरा", 2), ("दूसरी", 2), ("तीसरा", 3), ("तीसरी", 3), ("चौथा", 4), ("चौथी", 4),
                     ("छठा", 6), ("छठी", 6), ("முதலாவது", 1)):
            text = text.replace(w, str(n))
        text = re.sub(r"(?<=[ऀ-ॿ])(?:वां|वाँ|वीं|वें|वा)(?=\s|$|[,.।])", "", text)
        text = re.sub(r"(?<=[஀-௿])(?:ாவது|ஆவது|வது)", "ு", text)
        if fact_said(f, text): return True
        return any(re.search(rf"\b{re.escape(w)}\b", text, re.IGNORECASE) for w in (en_ord(int(f["n"])), _hi_ord(f["n"])))
    if "per" in f:
        f = {k: v for k, v in f.items() if k != "per"}
    toks = _asr_tokens(text)
    if t == "amount":
        want = f["v"] * (SCALE_VAL[f["scale"]] if f["scale"] else 1)
        return any(abs(v - want) < 0.5 for _, _, v in _numbers(toks))
    if t == "num":
        return any(abs(v - f["n"]) < 1e-6 for _, _, v in _numbers(toks))
    if t == "pct" and abs(f["v"] - 0.5) < 1e-9 and re.search(r"(?i)(?:\bhalf\b|आधा|आधी|அரை)\s*(?:a\s+)?(?:percent|per cent|प्रतिशत|परसेंट|சதவீதம்)", text):
        return True                                      # 0.5% read as 'half percent' / 'आधा प्रतिशत'
    if t == "pct":
        return any(abs(v - f["v"]) < 1e-6 and e < len(toks) and toks[e][0] == "PCT" for s, e, v in _numbers(toks))
    if t == "id":
        d = re.sub(r"\D", "", f["s"])
        return (not d) or d in _digit_string(toks)
    if t == "upi":
        user = f["s"].split("@")[0]; digits = re.sub(r"\D", "", user)
        name = re.sub(r"[^a-z]", "", user.split(".")[0].lower())
        if "@" not in f["s"]:                                    # URL: its first real word (not http / www)
            words = [w for w in re.findall(r"[a-z]+", f["s"].lower()) if w not in ("http", "https", "www")]
            name = words[0] if words else ""
        key = sound_key(text).replace(" ", "")
        return (not digits or digits in _digit_string(toks)) and (not name or sound_key(name)[:4] in key)
    if t == "time":
        h, m = f["h"], f["m"]
        h12 = h % 12 or 12                                       # 0 and 24 are twelve ("पौने एक" = 00:45)
        hs = {h, h12, h + 12 if h < 12 else h}
        for hh in hs:
            if re.search(rf"\b{hh}\s*[:.]\s*{m:02d}\b", text) or (m == 0 and re.search(rf"\b{hh}\s*(?:baje|बजे|am|pm|a\.m|p\.m|மணி|hrs)", text, re.IGNORECASE)):
                return True
        runs = _numbers(toks)
        for ri, (_s, e, v) in enumerate(runs):
            if v in (h * 100 + m, h12 * 100 + m) and v >= 100: return True        # "sixteen hundred", "1630"
            if v not in hs: continue
            nxt = toks[e] if e < len(toks) else (None, None)
            if m == 0 and (nxt[0] == "BAJE" or (nxt[0] == "W" and str(nxt[1]) in ("am", "pm", "hrs", "hours", "एएम", "पीएम"))):
                return True
            if nxt[0] == "BAJKAR":
                mm = [x for _, _, x in _numbers(toks[e + 1:e + 4])][:1]
                if mm and mm[0] == m: return True
            if ri + 1 < len(runs) and runs[ri + 1][0] == e:
                v2 = runs[ri + 1][2]
                if m and v2 == m: return True
                if v2 == 0 and m < 10 and ri + 2 < len(runs) and runs[ri + 2][0] == runs[ri + 1][1] and runs[ri + 2][2] == m:
                    return True                                                    # "seventeen oh five"
        for i, (k, v) in enumerate(toks):
            nxt = toks[i + 1] if i + 1 < len(toks) else (None, None); nn = toks[i + 2] if i + 2 < len(toks) else (None, None)
            if k == "X" and nxt[0] in ("N", "D"):
                hv = nxt[1] if nxt[0] == "N" else int(nxt[1])
                if (v == 0.5 and (hv, 30) == (h12, m)) or (v == 0.25 and (hv, 15) == (h12, m)) or \
                   (v == -0.25 and ((hv - 2) % 12 + 1, 45) == (h12, m)): return True
            if k == "Q" and ((v == 1.5 and (h12, m) == (1, 30)) or (v == 2.5 and (h12, m) == (2, 30))): return True
            if k == "H" and nxt[0] == "PAST" and nn[0] in ("N", "D"):
                hv = nn[1] if nn[0] == "N" else int(nn[1])
                if (hv, int(60 * v)) == (h12, m): return True
            if k == "H" and v == 0.25 and nxt[0] == "TO" and nn[0] in ("N", "D"):
                hv = nn[1] if nn[0] == "N" else int(nn[1])
                if ((hv - 2) % 12 + 1, 45) == (h12, m): return True
        return False
    if t == "date":
        d, mo = f["d"], f["mo"]
        if _HI_ORD_RE.search(text):
            text = _HI_ORD_RE.sub(lambda m: str(_HI_ORD[m.group(1)]), text); toks = _asr_tokens(text)
        if re.search(rf"\b0?{d}\s*[/.-]\s*0?{mo}\b", text): return True
        for i, (k, v) in enumerate(toks):
            if k == "M" and v == mo:
                for j in (i - 1, i + 1, i + 2):
                    if 0 <= j < len(toks):
                        kj, vj = toks[j]
                        if (kj == "N" and vj == d) or (kj == "D" and int(vj) == d): return True
                nums = _numbers(toks[max(0, i - 3):i])
                if nums and nums[-1][2] == d: return True
        return False
    return False


def name_said(native, latin, text, thr=80):
    keys = [sound_key(native)] + ([sound_key(latin)] if latin else [])
    hk = sound_key(text)
    return any(k and fuzz.partial_ratio(k, hk) >= thr for k in keys)


def cer(ref, hyp):
    r, h = sound_key(ref).replace(" ", ""), sound_key(hyp).replace(" ", "")
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return 100 * d[len(h)] / max(1, len(r))


def reply_score(facts, names):
    """Official-style facts-and-names score for one reply: the share of its facts and names that are right."""
    xs = list(facts) + list(names)
    return float(np.mean(xs)) if xs else float("nan")
