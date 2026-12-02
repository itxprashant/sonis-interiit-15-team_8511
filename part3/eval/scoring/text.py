"""Script-aware text helpers shared by the eval-set checks, the cleaner and the benchmarks.

norm / appears_in compare text the way the rules say: script, spelling, spacing and punctuation do not matter; a Tamil or Hindi
suffix may fuse onto the last word). The constants say what a TTS cannot read and which romanised words are Hindi/Tamil.
"""
import re
import unicodedata

NEEDS_SPAN = re.compile(r"[0-9०-९₹$€£@%#*°~×]")                 # a character a TTS cannot read as written
ROMAN_HI = {"hai", "hain", "ka", "ke", "ki", "ko", "se", "mein", "pe", "aap", "aapka", "aapke", "aapki", "karein", "kare", "karo", "kar", "nahi", "nhi", "tha", "thi", "ho", "hoga", "hogi", "raha", "rahi", "gaya", "gayi", "diya", "liye", "liya", "bhi", "aur", "ya", "toh", "abhi", "kal", "yeh", "ye", "woh", "wo", "kya", "kyunki", "agar", "jab", "tak", "hua", "hue", "lijiye", "dijiye", "kijiye", "jaiye", "wala", "wali", "bata", "bataiye"}     # no "to", "me", "the": English words too
ROMAN_TA = {"da", "la", "ku", "ah", "nu", "irukku", "iruku", "illa", "illai", "enna", "pannunga", "panna", "vechi", "vandhu", "varuthu", "sollunga", "ungalukku", "unga", "ungal", "naan", "naanga", "ellam", "romba", "konjam", "seri", "sari", "appo", "ippo", "inniku", "nalaikku"}
CURRENCY = re.compile(r"^(₹|rs\.?|inr|rupees?|rupaye|रु\.?|रुपये|ரூ\.?|ரூபாய்)$", re.IGNORECASE)
BANNED_IN_SPOKEN = re.compile(r"[0-9०-९₹$€£@%#*/:°~×+]")


def norm(s):
    """listener-style comparison: NFC, lowercase, punctuation stripped, spaces collapsed"""
    s = unicodedata.normalize("NFC", s).lower()
    # keep letters, combining marks (Indic vowel signs, virama, nukta) and digits; everything else is a separator.
    # A plain [^\w\s] would split Tamil/Devanagari words at every vowel sign.
    s = "".join(ch if unicodedata.category(ch)[0] in "LMN" else " " for ch in s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------------------------------------------------
# Spelling folds for appears_in. Each one maps spellings of the SAME words onto one form, on both sides of a comparison, so
# it can only equate readings a listener hears as identical. None changes a value; eval/tests/test_text.py holds the
# negative controls (பத்து ஒன்பது is not பத்தொன்பது, இருபது ஐந்து is not இருபத்தைந்து, "six" is not "sixty").
# A convention (UPI handle spelled out, "se" for "to", a missing "வரை") is NOT a spelling: it belongs in the accepted
# readings (eval/curation/clean.py), not here.
CONVENTIONS = False     # True (REVIEWED=1 only, an upper bound): also drops the rupee word inside a range and takes its month names as a bag.
                        # Those are judgements found on one renderer's misses, beyond the PS text (eval/experiments/scorer_audit).
PS_RULES = True         # Appendix B rules that are general, not item-specific, and on by default (2026-11-12): letters / words of a UPI handle
                        # ("ok s b i" = "o k s b i", "bank" said as a word), spacing in "a m" = "am", and in a RANGE the connector and clock
                        # word in either language (to / se / से / முதல் / வரை / baje / மணி; टू = "to"), units across languages. A reading may
                        # "use either language of the pair, or mix them the way a speaker does". The numbers, their order, the currency
                        # and the month order stay the fact. Turn off to reproduce the scores before 2026-11-12.
_HI_VARIANTS = {w: group[0] for group in (                   # standard alternative spellings of one Hindi numeral
    ("चवालीस", "चौवालीस", "चौंवालीस"), ("चौंतीस", "चौतीस"), ("चौंसठ", "चौसठ"), ("पैंतालीस", "पैतालीस", "पैंतालिस"),
    ("पैंसठ", "पैसठ"), ("तैंतीस", "तेंतीस", "तैतीस"), ("तैंतालीस", "तेंतालीस", "तैतालीस"), ("सैंतालीस", "सैतालीस"),
    ("उनचास", "उन्चास", "उनंचास"), ("अड़तालीस", "अठतालीस"), ("छियालीस", "छयालीस"), ("इकतालीस", "इकतालिस"),
    ("बयालीस", "बियालीस"), ("चौवन", "चौअन"), ("उनसठ", "उन्सठ"), ("उनासी", "उन्यासी")) for w in group[1:]}
_TA_VARIANTS = {                                              # spelling / colloquial variants of one Tamil numeral
    "ருபாய்": "ரூபாய்",
    "ஐநூறு": "ஐந்நூறு", "ஐநூற்று": "ஐந்நூற்று", "ஐயாயிரம்": "ஐந்தாயிரம்", "ஐயாயிரத்து": "ஐந்தாயிரத்து",
    "நாலாயிரம்": "நான்காயிரம்", "நாலாயிரத்து": "நான்காயிரத்து", "நாலரை": "நான்கரை", "நாலு": "நான்கு",
    "பதிமூன்று": "பதின்மூன்று", "பூஜ்யம்": "பூஜ்ஜியம்", "ரெண்டு": "இரண்டு", "மூணு": "மூன்று", "அஞ்சு": "ஐந்து",
    "ஒண்ணு": "ஒன்று", "ஒன்னு": "ஒன்று", "முன்னூற்று": "முந்நூற்று", "முன்னூறு": "முந்நூறு", "ரூபா": "ரூபாய்",
    "ப்ளஸ்": "பிளஸ்", "ப்ளஸ": "பிளஸ்"}
# bound numeral forms: they never stand alone, always join the next number word (இருபத்து + நான்கு, நூற்று + பதினைந்து)
_TA_BOUND = re.compile(r"(?:ருபத்|றுபத்|ழுபத்|ப்பத்|ற்பத்|ம்பத்|ண்பத்|தொண்ணூற்|ஆயிரத்|நூற்|ாயிரத்)(?:து|தி|று|றி)$")   # tails: the stem's first vowel
                                                                                       # turns into a sign once joined (இ + ருபத்து)
_TA_VOWEL_SIGN = {"ஆ": "ா", "இ": "ி", "ஈ": "ீ", "உ": "ு", "ஊ": "ூ", "எ": "ெ", "ஏ": "ே", "ஐ": "ை", "ஒ": "ொ", "ஓ": "ோ", "அ": ""}
_TA_GLIDE = re.compile(r"(?<=[துறு])[பதகச]்$")                 # sandhi consonant after a joining form: நூற்றுப் பதினைந்து
_TA_NUMBER_WORD = re.compile(r"^(?:ஒ|இ|மூ|நா|ஐ|ஆ|ஏ|எ|ப|நூ|ஆயிர)")   # starts like a number word (guard for the joins)


_BANK = {"sbi": [["s", "b", "i"]], "axis": [["axis"], ["a", "x", "i", "s"]], "icici": [["i", "c", "i", "c", "i"]],
         "hdfcbank": [["h", "d", "f", "c", "bank"], ["h", "d", "f", "c", "b", "a", "n", "k"]],
         "paytm": [["paytm"], ["pay", "t", "m"], ["pay", "§dt", "m"]], "upi": [["u", "p", "i"]], "ybl": [["y", "b", "l"]],
         "ibl": [["i", "b", "l"]], "axl": [["a", "x", "l"]], "apl": [["a", "p", "l"]]}
# Run-together handles (okhdfcbank, oksbi, upi as one word) are NOT folded into these: a TTS cannot say them (decided 2026-11-06).
_HANDLES = {}                                                # spoken variant (tuple of words) -> the handle it spells
for _h, _vs in _BANK.items():
    for _v in _vs: _HANDLES[tuple(_v)] = _h
    if _h not in ("upi", "ybl", "ibl", "axl", "apl", "paytm"):                    # ok + bank: "ok axis" = "o k axis"
        for _v in _vs:
            for _ok in (["ok"], ["o", "k"]): _HANDLES[tuple(_ok + _v)] = "ok" + _h
_HANDLE_LENS = sorted({len(k) for k in _HANDLES}, reverse=True)


def _fold_handles(words):
    """UPI handles are spelled, run together or half and half ("ok s b i", "oksbi", "o k s b i"): one handle, one token"""
    out, i = [], 0
    while i < len(words):
        for n in _HANDLE_LENS:
            if tuple(words[i:i + n]) in _HANDLES and (i > 0 and words[i - 1] == "at"):         # only right after "at"
                out.append(_HANDLES[tuple(words[i:i + n])]); i += n; break
        else:
            out.append(_HANDLES[(words[i],)] if (words[i],) in _HANDLES and i > 0 and words[i - 1] == "at" else words[i])
            i += 1
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Script. The rules: "Script, spelling, spacing and punctuation do not matter" for a written answer, and Appendix C lets English
# words "be written as they sound in the reply's Indian script". So an English word in Devanagari or Tamil letters IS that word:
# एक्स = x, फाइव = five, டாட் = dot. Only sound-alikes are listed, never translations, so the fold cannot change a value. A few
# sound the same as a Hindi word (के = k, जी = g): the listener cannot tell them apart either, and both sides of a comparison fold.
def _spoken(table):
    return {(w.replace("\u093c", "").replace("\u0901", "\u0902")): en for en, ws in table.items() for w in ws.split()}


_LETTERS_HI = dict(zip("abcdefghijklmnopqrstuvwxyz", ["ए|ऐ", "बी", "सी|सि", "डी", "ई", "एफ", "जी", "एच|एच्", "आई", "जे", "के", "एल", "एम", "एन", "ओ", "पी", "क्यू|क्यु", "आर", "एस", "टी", "यू", "वी", "डब्ल्यू|डब्लू|डबल्यू", "एक्स", "वाई|वाय", "जेड|ज़ी"]))
_LETTERS_TA = dict(zip("abcdefghijklmnopqrstuvwxyz", ["ஏ|எ", "பி|பீ", "சி|சீ", "டி|டீ", "ஈ|இ", "எஃப்|எப்", "ஜி|ஜீ", "ஹெச்|எச்", "ஐ", "ஜே", "கே", "எல்", "எம்", "என்", "ஓ", "பி|பீ", "க்யூ|கியூ", "ஆர்", "எஸ்", "டி|டீ", "யூ", "வி|வீ", "டபிள்யூ|டபிள்யு|டபுள்யூ", "எக்ஸ்", "ஒய்|வை", "இசட்|செட்"]))
_ENGLISH_HI = {"zero": "ज़ीरो", "one": "वन", "two": "टू", "three": "थ्री", "four": "फोर फ़ोर", "five": "फाइव फ़ाइव", "six": "सिक्स", "seven": "सेवन", "nine": "नाइन",
               "ten": "टेन", "eleven": "इलेवन", "twelve": "ट्वेल्व", "thirteen": "थर्टीन", "fourteen": "फोर्टीन", "fifteen": "फिफ्टीन", "sixteen": "सिक्सटीन",
               "seventeen": "सेवेंटीन सेवनटीन", "eighteen": "एटीन", "nineteen": "नाइनटीन", "twenty": "ट्वेंटी", "thirty": "थर्टी", "forty": "फोर्टी", "fifty": "फिफ्टी",
               "sixty": "सिक्सटी", "seventy": "सेवेंटी सेवनटी", "eighty": "एटी", "ninety": "नाइंटी", "hundred": "हंड्रेड हन्ड्रेड", "thousand": "थाउजेंड थाउजैंड थाउज़ेंड",
               "lakh": "लाख", "crore": "करोड़", "lakhs": "लाखों", "crores": "करोड़ों", "dot": "डॉट डोट डाट", "point": "पॉइंट प्वाइंट पॉइन्ट", "rate": "रेट", "the": "द", "double": "डबल", "triple": "ट्रिपल",
               "slash": "स्लैश", "hash": "हैश", "star": "स्टार", "dash": "डैश", "hyphen": "हाइफन", "underscore": "अंडरस्कोर", "rupees": "रुपये रुपए रुपया रुपयों रुपीज़ रूपये रूपए",
               "rupee": "रुपी", "percent": "परसेंट पर्सेंट", "january": "जनवरी", "february": "फरवरी फ़रवरी", "march": "मार्च", "april": "अप्रैल", "may": "मई", "june": "जून", "july": "जुलाई",
               "august": "अगस्त", "september": "सितंबर सितम्बर", "october": "अक्टूबर अक्तूबर", "november": "नवंबर नवम्बर", "december": "दिसंबर दिसम्बर"}
_ENGLISH_TA = {"zero": "ஜீரோ ஸீரோ", "one": "ஒன்", "two": "டூ", "three": "த்ரீ", "four": "ஃபோர் போர்", "five": "ஃபைவ் பைவ்", "six": "சிக்ஸ்", "seven": "செவன்", "eight": "எய்ட் எயிட்", "nine": "நைன்",
               "ten": "டென்", "eleven": "லெவன் இலெவன்", "twelve": "ட்வெல்வ்", "hundred": "ஹண்ட்ரட் ஹன்ட்ரட்", "thousand": "தௌசண்ட் தவுசண்ட்", "dot": "டாட் டோட்", "point": "பாயிண்ட்",
               "at": "அட் ஆட்", "the": "த", "rate": "ரேட்", "double": "டபுள்", "triple": "ட்ரிபிள்", "slash": "ஸ்லாஷ்", "hash": "ஹாஷ்", "star": "ஸ்டார்", "dash": "டேஷ்", "underscore": "அண்டர்ஸ்கோர்",
               "january": "ஜனவரி", "february": "பிப்ரவரி", "march": "மார்ச்", "april": "ஏப்ரல்", "may": "மே", "june": "ஜூன்", "july": "ஜூலை சூலை", "august": "ஆகஸ்ட் ஆகத்து",
               "september": "செப்டம்பர்", "october": "அக்டோபர்", "november": "நவம்பர்", "december": "டிசம்பர்"}
_SPOKEN_EN = {**_spoken({k: v.replace("|", " ") for k, v in _LETTERS_HI.items()}), **_spoken({k: v.replace("|", " ") for k, v in _LETTERS_TA.items()}),
              **_spoken(_ENGLISH_HI), **_spoken(_ENGLISH_TA)}
# More spellings of those words, read off every output and transcript of the v5 run. A word that only sounds close (कर, तीन, तो) is not one.
_SPOKEN_EN.update(_spoken({"zero": "झीरो", "seven": "सेवेन", "eight": "एइट", "eleven": "एलेवन", "crore": "क्रोर", "lakh": "लैख", "rupees": "रुपीस रूपीस", "dollars": "डॉलर डॉलर्स",
                           "october": "ऑक्टोबर", "november": "नोवेम्बर नोवेंबर", "december": "डिसेंबर डिसेम्बर", "gmail": "जीमेल ஜிமெயில் ஜீமெயில்", "com": "कॉम காம்", "paytm": "पेटीएम",
                           "slash": "ஸ்லேஷ்", "monday": "मंडे மண்டே", "tuesday": "ट्यूज़डे ட்யூஸ்டே", "wednesday": "वेडनेसडे வெட்னஸ்டே", "thursday": "थर्सडे தர்ஸ்டே",
                           "friday": "फ्राइडे ஃப்ரைடே", "saturday": "सैटरडे சாட்டர்டே", "sunday": "संडे சண்டே",
                           "thirteen": "தேர்ட்டீன்", "fourteen": "ஃபோர்டீன்", "fifteen": "ஃபிஃப்டீன்", "sixteen": "சிக்ஸ்டீன்", "seventeen": "செவன்டீன்",
                           "eighteen": "எய்ட்டீன்", "nineteen": "நைன்டீன்", "twenty": "ட்வென்டி", "thirty": "தேர்ட்டி", "forty": "ஃபோர்ட்டி",
                           "fifty": "ஃபிஃப்டி", "sixty": "சிக்ஸ்டி", "seventy": "செவன்டி", "eighty": "எய்ட்டி", "ninety": "நைன்ட்டி"}))
_SPOKEN_EN.update({"lac": "lakh", "lacs": "lakh"})
# The same again, read off the baseline's misses: it writes English in Devanagari more than our renderer does
_SPOKEN_EN.update(_spoken({"december": "दिसेम्बर दिसेंबर", "february": "फेब्रुअरी फेब्रुवरी", "september": "सेप्टेंबर सेप्टेम्बर", "rupees": "rupaye rupay rupaiya",
                           "at": "अट", "hyphen": "हाइफ़न हायफन", "six": "सीक्स", "eighty": "एट्टी", "ninety": "नाइन्टी नाइनटी", "nineteen": "नाइन्टीन"}))
# and English in Tamil script, which our renderer leaves in Latin
_SPOKEN_EN.update(_spoken({"december": "दसंबर", "twenty": "ட்வெண்டி ட்வெண்ட்டி டுவெண்டி டுவென்டி டுவெண்ட்டி", "thirty": "திர்டி தர்ட்டி थிர்டி", "forty": "ஃபோர்டி ஃபார்ட்டி போர்டி ஃபார்டி",
                           "fifty": "ஃபிப்டி", "eight": "எய்த்", "one": "வன்", "thousand": "தவுசண்ட் தௌசண்ட்", "hundred": "ஹண்ட்ரெட் ஹன்ட்ரெட் ஹண்ட्रட்",
                           "rupees": "rupee रुपी ருபீஸ் ரூபீஸ்", "seven": "செவென் सेவेन सेவேன் सेவென் सेवென் सेवன் सेவன் सेवென்", "nine": "नைன் नैன்",
                           "five": "फைவ फைவ் फाइव्", "six": "सिக்ஸ் சिக்ஸ் சिक्स छे", "four": "फோர்", "zero": "சீரோ जीரோ झீரோ झீரो", "three": "திரீ थ்ரீ",
                           "eighty": "எய்டி", "seventy": "செவென்டி", "twelve": "டுவெல்வ்",
                           "u": "யு யூ யू", "z": "ஜெட்", "n": "एன्", "m": "एம்", "w": "डப्ल्यू", "ok": "ओके ஓகே ஓके", "at": "अट् एட்", "slash": "स्लैஷ்"}))
# One Indian spelling, two English words: Tamil writes B and P, D and T with one letter, and टू / டூ is "to" as well as "two". It is whichever the other side says
# and जी is G as well as Z once the nukta is gone (ज़ी)
_EITHER = {"பி": "§bp", "பீ": "§bp", "டி": "§dt", "டீ": "§dt", "टू": "§to", "டூ": "§to", "டு": "§to", "टூ": "§to", "जी": "§gz"}
_EITHER_OF = {"§bp": ("b", "p"), "§dt": ("d", "t"), "§to": ("to", "two", "#2"), "§gz": ("g", "z")}
# Digits: "digits one at a time ... in either language", and a reading may "mix them the way a speaker does". Inside PHONE / ID / EMAIL a digit
# word is that digit in any language, so "चार दो zero" is 420. Only those classes: in an amount एक and "one" are part of a larger number.
_DIGITS = {w: f"#{d}" for d, ws in enumerate(("zero शून्य பூஜ்யம் பூஜ்ஜியம்", "one एक ஒன்று", "two दो இரண்டு", "three तीन மூன்று", "four चार நான்கு", "five पांच ஐந்து",
                                              "six छह छः छ ஆறு", "seven सात ஏழு", "eight आठ எட்டு", "nine नौ ஒன்பது")) for w in ws.split()}
# The name in an address, in any script: "script does not matter", and no table can list every name. Consonants only, in the classes Tamil can write (it has
# one letter for k and g, t and d, p and b), so meena = मीना = மீனா. Addresses only: a number word must never be compared this way.
_SOUND_OF = str.maketrans({**dict(zip("कखगघचछजझटठडढणतथदधनपफबभमरलवशषसं", "kkkkssssttttnttttnppppmrlwsssn")),
                           **dict(zip("கசடதபமனணநரறலளழவஜஷஸ", "ksttpmnnnrrlllwsss")),
                           **dict(zip("cgdbfvzjqx", "kktppwsskk"))})
_TENS = dict(zip(["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"], "23456789"))
_TEENS = {w: f"1{d}" for d, w in enumerate(["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"])}
_NOT_A_NAME = frozenset(["at", "dot", "underscore", "hyphen", "dash"]) | set(_TENS) | set(_TEENS)


def _sound(w):
    """a word of an address as its consonants; letters, digit marks and the spoken symbols stay as they are"""
    if w in _NOT_A_NAME or w[0] in "#§" or len(w) < 3: return w
    s = re.sub(r"[^kstnpmrlw]", "", w.translate(_SOUND_OF))
    return "~" + re.sub(r"(.)\1+", r"\1", s) if len(s) > 1 else w


# Letters an Indian script writes as one word; the sound is the same letter names. A Latin run-together (upi, oksbi) stays apart: a TTS cannot say it (decided 2026-11-06)
_JOINED = {"यूपीआई": "upi", "युपीआई": "upi", "யுபிஐ": "upi", "யூபிஐ": "upi", "एसबीआई": "sbi", "எஸ்பிஐ": "sbi"}


_UNSOUND = {"~pnk": "bank", "~ks": "axis", "~ptm": "paytm", "पे": "pay", "பே": "pay"}      # handle words back from their sound form, for _fold_handles


def _read_symbols(words, digits):
    """Appendix B on IDs. "Every character must be read": a spoken hyphen inside a number is a reading, not a mistake. "@" is "at" or "at the rate".
    "Digits one at a time or in natural groups of two": thirty six is 3 6, so groups and single digits compare, and "eight thousand" still does not"""
    out, i = [], 0
    while i < len(words):
        w, nxt = words[i], words[i + 1:i + 2]
        i += 1
        if digits == "id" and w in ("dash", "hyphen"): continue
        if w in _TEENS: out += [f"#{d}" for d in _TEENS[w]]
        elif w in _TENS:
            unit = nxt and nxt[0][0] == "#" and nxt[0] != "#0"
            out += [f"#{_TENS[w]}", nxt[0] if unit else "#0"]
            i += bool(unit)
        else:
            out.append(w)
            if w == "at" and words[i:i + 2] == ["the", _sound("rate")]: i += 3 if words[i + 2:i + 3] == ["of"] else 2
    return out


_SHOUTED = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,6}(?![A-Za-z0-9])")   # spacing: ABC and A B C are the same letters


# A Tamil case ending on a digit word or a spoken English word (ஜீரோவில் = zero + il). Longest first; the word before it must be a known one, so a plain Tamil word stays
_TA_CASE = re.compile(r"(?:க்குச்|க்குள்ள|க்கு|வுக்கு|வில்|யில்|விலே|ல்|ல|வோட|ஓட|ட|வ|ன்னு)$")


# A Tamil digit word with a case ending fused on (ஒன்றுல, ஒன்றுக்கு, ஒன்றில், ஐந்தை, பூஜ்யத்துக்கு): the reply says a code the Tamil way
# (... இரண்டு ஒன்றுக்கு call பண்ணுங்க). The stem before the sandhi vowel, then one ending of a closed list (so ஆறுதல் is not 6).
_TA_DIGIT_BASE = {"ஒன்ற": "ஒன்று", "இரண்ட": "இரண்டு", "மூன்ற": "மூன்று", "நான்க": "நான்கு", "ஐந்த": "ஐந்து", "ஆற": "ஆறு",
                  "ஏழ": "ஏழு", "எட்ட": "எட்டு", "ஒன்பத": "ஒன்பது", "பூஜ்ஜிய": "பூஜ்ஜியம்", "பூஜ்ய": "பூஜ்யம்"}
_TA_DIGIT_CASE = re.compile(r"(?:ு(?:க்கு(?:ள்ள|ள்)?|க்கான|ல்ல|ல|டன்|ன்னு|னு)|ி(?:ல்|ல|லே|லிருந்து|ற்கு)|ை|ோட|ோடு"
                            r"|த்து(?:க்கு(?:ள்ள|ள்)?|க்கான|ல|டன்|ன்னு|னு)|த்தி(?:ல்|ல|லிருந்து|ற்கு)|த்தை|த்தோட|த்தோடு)")
# (-ிற்கு / -த்திற்கு: the formal dative, ஒன்றிற்கு, பூஜ்ஜியத்திற்கு, beside the spoken -க்கு / -த்துக்கு)


def _uncased(w):
    if w.isascii() or not "\u0b80" <= w[0] <= "\u0bff" or w in _SPOKEN_EN or w in _EITHER: return w
    for base, word in _TA_DIGIT_BASE.items():
        if w.startswith(base) and _TA_DIGIT_CASE.fullmatch(w[len(base):]): return word
    m = _TA_CASE.search(w)
    stem = w[:m.start()] if m else ""
    for c in (stem, stem + "்"):
        if c in _SPOKEN_EN or c in _EITHER: return c
    return w


def spell_capitals(s):
    return _SHOUTED.sub(lambda m: " ".join(m.group()), s)


_AB_ABLATIVE = re.compile(r"(?:[ிு]|்)?லிருந்து$")
_RANGE_DROP = frozenset(["to", "तो", "तों", "se", "tak", "from", "till", "until", "through", "ke", "beech", "बीच", "से", "तक", "முதல்", "வரை", "வரைக்கும்", "டூ", "லிருந்து", "bajhe", "baje", "बजे", "பஜே", "மணி", "மணிக்கு", "clock", "o"])
_RANGE_UNITS = {u: c for c, us in {
    "§day": "din day days दिन நாள் நாட்கள் நாட்களில்", "§hour": "hour hours hrs hr ghante ghanta घंटे घंटा நேரம்",
    "§min": "minute minutes min mins मिनट நிமிடம் நிமிஷம்", "§month": "month months mahine mahina महीने महीना மாதம் மாதங்கள்",
    "§kg": "kg kilo kilos kilogram kilograms किलो किलोग्राम केजी கிலோ கிலோகிராம்", "§km": "km kilometer kilometers kilometre किलोमीटर கிலோமீட்டர்",
    "§rupee": "rupees rupee rupaye rs रुपये रुपए रुपया ரூபாய்"}.items() for u in us.split()}


def _range_unit(x):
    """a unit word mapped across languages; a Tamil suffix may be fused onto a Latin one (daysக்கு)"""
    if x in _RANGE_UNITS: return _RANGE_UNITS[x]
    for n in range(len(x) - 1, 2, -1):
        if x[:n] in _RANGE_UNITS and x[:n].isascii() and not x[n].isascii(): return _RANGE_UNITS[x[:n]]
    return x


_MONTHS = {w: i for i, ws in enumerate((
    "jan january जनवरी ஜனவரி", "feb february फरवरी फ़रवरी பிப்ரவரி", "mar march मार्च மார்ச்", "apr april अप्रैल ஏப்ரல்", "may मई மே",
    "jun june जून ஜூன்", "jul july जुलाई ஜூலை சூலை", "aug august अगस्त ஆகஸ்ட் ஆகத்து", "sep sept september सितंबर सितम्बर செப்டம்பர்",
    "oct october अक्टूबर अक्तूबर அக்டோபர்", "nov november नवंबर नवम्बर நவம்பர்", "dec december दिसंबर दिसम्बर டிசம்பர்"), 1) for w in ws.split()}


def _range_loose(words):
    """RANGE facts: the connectors (to / se / से / முதல் / வரை / லிருந்து), the clock word and the rupee word are wording; the numbers,
    their order, the unit and any other currency are the fact. Units are mapped across languages (din = days = दिन = நாட்கள்).
    Month names are a bag: 'ஆகஸ்ட் ஒன்பது முதல் பத்தொன்பது' and 'ஒன்பது to ஆகஸ்ட் பத்தொன்பது' are the same range. Returns
    (words, months). Limits: a reading with no currency word cannot tell "rupees" from "dollars" that follows it, and one with no unit
    word (a bare "5 to 7") matches any unit after it; both are containment, as in appears_in."""
    kept = [u for u in (_range_unit(x) for x in words if x not in _RANGE_DROP) if u != "§rupee"]
    return [x for x in kept if x not in _MONTHS], {_MONTHS[x] for x in kept if x in _MONTHS}


def _range_ps(words):
    """RANGE facts under PS_RULES: connectors and clock words dropped, units mapped across languages; the rupee word and month order kept"""
    return [_range_unit(x) for x in words if x not in _RANGE_DROP]


def _ta_join(a, b):
    """bound form + next number word the way Tamil writes it: இருபத்து + ஒன்று = இருபத்தொன்று, இருபத்து + நான்கு = இருபத்துநான்கு"""
    if b[0] in _TA_VOWEL_SIGN and a.endswith(("த்து", "ற்று")):
        return a[:-1] + _TA_VOWEL_SIGN[b[0]] + b[1:]
    return a + b


def fold_words(words, digits=False):
    """the spelling-fold of a word list: Hindi nukta / chandrabindu / numeral spellings, English words in Indian script, Tamil sandhi
    glide, numeral variants, bound-form joins and the -லிருந்து ending. ``digits``: a digit word is that digit in any language ("id" for PHONE and ID,
    "email" for an address)"""
    out = []
    for i, w in enumerate(words):
        w = w.replace("\u200c", "").replace("\u200d", "").replace("\u093c", "").replace("\u0901", "\u0902")
        w = _HI_VARIANTS.get(w, w)
        if digits: w = _uncased(w)
        w = _EITHER.get(w) or _SPOKEN_EN.get(w, w)
        if w == "एट":                                                  # Hindi writes "eight" and "at" alike: "at" in an address and before "the rate"
            w = "at" if digits == "email" or (i + 1 < len(words) and words[i + 1] in ("द", "the")) else "eight"
        if w == "ऐट": w = "at"
        if digits: w = _DIGITS.get(w, w)
        if w in _EITHER_OF and digits and w == "§to": w = "#2"           # inside a code it can only be the digit
        if digits == "email" and w in _JOINED: out.extend(_JOINED[w]); continue
        if digits == "email": w = _sound(w)
        w = _TA_GLIDE.sub("", w) if len(w) > 4 else w
        w = _TA_VARIANTS.get(w, w)
        if _TA_BOUND.search(w): w = w[:-2] + ("று" if w.endswith(("றி", "று")) else "து")   # இருபத்தி -> இருபத்து
        m = _AB_ABLATIVE.search(w) if w.endswith("லிருந்து") and w != "லிருந்து" else None
        if m:                                                      # ஐந்துலிருந்து = ஐந்திலிருந்து = ஐந்து லிருந்து; ரூபாய்லிருந்து = ரூபாயிலிருந்து
            stem = w[:m.start()]
            if m.group(0)[0] in "ிு": stem += "்" if stem.endswith("ய") else "ு"
            elif m.group(0)[0] == "்": stem += "்"
            w = stem; out.append(w); out.append("லிருந்து"); continue
        if out and _TA_BOUND.search(out[-1]) and _TA_NUMBER_WORD.match(w): out[-1] = _ta_join(out[-1], w); continue
        out.append(w)
    if digits: out = _read_symbols(out, digits)
    if not (CONVENTIONS or PS_RULES): return out
    out = _fold_handles([_UNSOUND.get(w, w) for w in out])
    merged, i = [], 0                                              # a m = am, p m = pm
    while i < len(out):
        if i + 1 < len(out) and out[i] in ("a", "p") and out[i + 1] == "m": merged.append(out[i] + "m"); i += 2
        else: merged.append(out[i]); i += 1
    return merged


_MODIFIER = frozenset(["साढे", "सवा", "पौने", "पोने", "डेढ", "ढाई", "आधा"])                     # change the number that follows: साढ़े पाँच = 5:30
_HI_NUMERAL = frozenset(["एक", "दो", "तीन", "चार", "पांच", "छह", "छः", "सात", "आठ", "नौ", "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस", "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस", "तीस", "चालीस", "पचास", "साठ", "सत्तर", "अस्सी", "नब्बे", "सौ"])    # only a numeral is changed, not a unit (डेढ़ किलो)
_HI_ORDINAL = ("वां", "वीं", "वें", "वा", "वी", "वे")                                      # तीस + वां = तीसवां (30th)


def _devanagari_suffix(rest):
    """what may fuse onto a Hindi word: vowel signs / anusvara (हज़ारों, रुपयों) or an ordinal ending (तीसवां); never a letter that starts
    another word (दो is not दोपहर)"""
    return rest in _HI_ORDINAL or (len(rest) <= 3 and all("\u0900" <= c <= "\u0903" or "\u093e" <= c <= "\u094d" for c in rest))


def _same(a, b):
    """one word on both sides, or a Tamil letter that stands for either of two English ones"""
    return a == b or (a in _EITHER_OF and b in _EITHER_OF[a]) or (b in _EITHER_OF and a in _EITHER_OF[b])


def appears_in(phrase, text, loose=False, digits=False):
    """``_appears`` on the words as written, then with capitals spelled out on both sides (ABC = A B C, but RAM may still be the word ram)"""
    if _appears(phrase, text, loose, digits): return True
    return bool(_SHOUTED.search(phrase) or _SHOUTED.search(text)) and _appears(spell_capitals(phrase), spell_capitals(text), loose, digits)


def _appears(phrase, text, loose=False, digits=False):
    """phrase occurs in text as a word sequence, compared after fold_words (spelling variants of the same words are one).
    The last word may take a suffix: Tamil case endings fuse onto it (முக்கால் + உக்கும் -> முக்காலுக்கும்) so a Tamil last word only has to
    START the matching text word (virama dropped); a Hindi one may add vowel signs or an ordinal ending (हज़ारों, तीसवां), a Latin one a
    plural or an Indic suffix (daysக்கு). So "six" is not "sixty" and दो is not दोपहर. A Hindi numeral must not follow साढ़े / सवा / पौने /
    डेढ़ (पाँच बजे inside साढ़े पाँच बजे); a unit may (डेढ़ gigabytes, where डेढ़ belongs to the fraction span before it). It is still a CONTAINMENT test: "ninety nine rupees" is found inside "five hundred ninety nine
    rupees". The value channel (p3 fact_said, the "facts, value" column) parses the whole number and does not have that blind spot."""
    pw, tw = norm(phrase).split(), norm(text).split()
    if loose and (CONVENTIONS or PS_RULES):                  # टू / டூ in a range is "to", not "two"
        pw, tw = (["to" if x in ("टू", "டூ", "டோ") else x for x in ws] for ws in (pw, tw))
    p, t = fold_words(pw, digits), fold_words(tw, digits)
    pm = tm = set()
    if loose and CONVENTIONS: (p, pm), (t, tm) = _range_loose(p), _range_loose(t)   # RANGE facts only (see _range_loose)
    elif loose and PS_RULES: p, t = _range_ps(p), _range_ps(t)
    if not pm <= tm: return False
    if not p: return True
    last = p[-1]
    stem = last.rstrip("\u0bcd\u094d")                       # Tamil / Devanagari virama
    latin, deva = last.isascii(), any("\u0900" <= c <= "\u097f" for c in last)
    for i in range(len(t) - len(p) + 1):
        if not all(_same(a, b) for a, b in zip(t[i:i + len(p) - 1], p[:-1])): continue
        w = t[i + len(p) - 1]
        if _same(w, last): ok = True
        elif latin: ok = w == last or w == last + "s" or (w.startswith(last) and not w[len(last)].isascii())
        elif deva: ok = w == last or (w.startswith(last) and _devanagari_suffix(w[len(last):]))
        else: ok = w.startswith(stem) or (last.endswith("ம்") and len(last) > 3 and w.startswith(last[:-2] + "த்")) \
                or (last.endswith("ு") and len(last) > 2 and w.startswith(last[:-1]) and w[len(last) - 1:len(last)] in ("ை", "ோ", "ி", "ா"))
            # sandhi before a case ending: நிமிடம் -> நிமிடத்துக்கு; the short u drops before a vowel: மூன்று -> மூன்றை, ஐந்து -> ஐந்தோட
        if ok and not (i and t[i - 1] in _MODIFIER and p[0] in _HI_NUMERAL): return True
    return False


_MONTH_NAMES = frozenset(["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"])
_ORDINALS = {w: en for en, ws in {
    "one": "first फर्स्ट", "two": "second सेकंड सेकेंड", "three": "third थर्ड", "four": "fourth फोर्थ", "five": "fifth फिफ्थ", "six": "sixth सिक्स्थ",
    "seven": "seventh सेवेंथ", "eight": "eighth एट्थ", "nine": "ninth नाइंथ", "ten": "tenth टेंथ", "eleven": "eleventh इलेवंथ", "twelve": "twelfth ट्वेल्थ",
    "thirteen": "thirteenth थर्टींथ", "fourteen": "fourteenth फोर्टींथ", "fifteen": "fifteenth फिफ्टींथ",
    "sixteen": "sixteenth सिक्सटीनथ सिक्स्टीन्थ सिक्सटींथ", "seventeen": "seventeenth सेवेंटींथ", "eighteen": "eighteenth एटींथ",
    "nineteen": "nineteenth नाइनटींथ", "twenty": "twentieth ट्वेंटिएथ", "thirty": "thirtieth थर्टिएथ"}.items() for w in ws.split()}
_ORDINALS.update({w: en for en, ws in {
    "one": "ஃபர்ஸ்ட்", "two": "செகண்ட்", "three": "தேர்ட்", "four": "ஃபோர்த்", "five": "ஃபிஃப்த்", "six": "சிக்ஸ்த்", "seven": "செவென்த் செவன்த்", "eight": "எய்த்த்",
    "nine": "நைன்த்", "ten": "டென்த்", "twelve": "டுவெல்த் ட்வெல்த் ट्वेल्व्थ ट्வெல்த்", "fourteen": "फोर्टीन्थ्", "fifteen": "ஃபிஃப்டீன்த்", "sixteen": "சிக்ஸ்டீன்த் சிக்ஸ்டீன்த் सिक्सटीन्थ",
    "seventeen": "செவன்டீன்த்"}.items() for w in ws.split()})
_ORDINALS.update({"पहली": "एक", "पहले": "एक", "दूसरी": "दो", "दूसरे": "दो", "तीसरी": "तीन", "तीसरे": "तीन", "चौथी": "चार", "चौथे": "चार", "छठी": "छह", "छठे": "छह"})
_HI_ORDINAL_DAY = re.compile(r"^(.+?)(?:वीं|वें|वां)$")               # सत्रहवीं = सत्रह: only beside a month, and only a Hindi numeral stem


def cardinal_days(text):
    """Appendix B: "with the day as an ordinal or a cardinal number". An English ordinal beside a month becomes the cardinal; elsewhere (सेकंड, second) it stays a word"""
    ws = norm(text).split()
    month = lambda w: _SPOKEN_EN.get(w, w) in _MONTH_NAMES
    def day(w):
        m = _HI_ORDINAL_DAY.match(w)
        return _ORDINALS.get(w) or (m.group(1) if m and m.group(1) in _HI_NUMERAL else w)
    out = [day(w) if any(month(x) for x in ws[i + 1:i + 3] + ws[max(i - 2, 0):i]) else w for i, w in enumerate(ws)]
    return " ".join(out) if out != ws else text


_CURRENCY = frozenset(["rupees", "rupee", "रुपये", "रुपए", "रूपये", "ரூபாய்", "ரூபாய"])


def currency_moved(reading):
    """Appendix B: "The currency word before or after the number". The same reading with the word at the other end, or None"""
    ws = reading.split()
    if len(ws) > 1 and ws[-1] in _CURRENCY: return " ".join(ws[-1:] + ws[:-1])
    if len(ws) > 1 and ws[0] in _CURRENCY: return " ".join(ws[1:] + ws[:1])
    return None


def contained(sub, full, loose=False, digits=False):
    """a forbidden reading that appears INSIDE an accepted one (same matching rule as appears_in) is not a violation:
    बाईस inside बाईसवां, 'six month' inside 'six months', 'five thousand' inside 'five thousand rupees'"""
    return appears_in(sub, full, loose, digits) or bool(norm(sub)) and norm(sub) in norm(full)     # the second is the pre-audit test, kept so no exemption is lost


def strict(span, text):
    """The strict text verdict for one span -> (an accepted reading is said, a forbidden reading is said outside an accepted one).
    The bench's ``Judge.strict`` (``eval/runner/score.py``) and ``eval/handwritten/attack.py`` call it."""
    loose = span.get("cls") == "RANGE"                        # a range is its two ends and the unit; the connector is wording
    digits = {"PHONE": "id", "ID": "id", "EMAIL": "email"}.get(span.get("cls"), False)   # Appendix B: digits "in either language", mixed as a speaker does
    date = span.get("cls") == "DATETIME"
    readings = span.get("readings", [])
    if span.get("cls") == "MONEY":
        readings = readings + [m for r in readings if (m := currency_moved(r))]
    said = [r for r in readings if appears_in(r, text, loose, digits)
            or date and appears_in(cardinal_days(r), cardinal_days(text), loose, digits)]
    spoken = text.split("\n\n")[0] if said else text          # a note after the reply quotes the raw address: the reply itself said it right
    bad = [r for r in span.get("forbidden", []) if r and appears_in(r, spoken, loose, digits)
           and not any(contained(r, a, loose, digits) for a in said)]
    return bool(said), bool(bad)


def has(script, s):
    lo, hi = {"tamil": ("஀", "௿"), "devanagari": ("ऀ", "ॿ")}[script]
    return any(lo <= ch <= hi for ch in s)


def malayalam_to_tamil(s):
    """Gemma sometimes writes a Tamil word in Malayalam letters (നാലു for நாலு). The two Unicode blocks are parallel
    (both from ISCII), so map each Malayalam character to the Tamil one at the same offset when that code point exists."""
    out = []
    for ch in s:
        o = ord(ch)
        if 0x0D00 <= o <= 0x0D7F:
            t = chr(o - 0x0180)
            out.append(t if unicodedata.name(t, "") else ch)
        else: out.append(ch)
    return "".join(out)
