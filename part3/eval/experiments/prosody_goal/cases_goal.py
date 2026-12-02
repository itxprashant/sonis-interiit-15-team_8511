"""Fresh replies for the prosody_goal run: v16 (round set), v17 (sealed confirmation set), v18 (long unmarked runs).

    python -m eval.experiments.prosody_goal.cases_goal ta_v21        # writes cases_ta_v21.jsonl next to this file

Same schema and the same helpers as the prosody study's ``cases_author`` (the rows load with ``prosody_research.cases``
once the file is copied or its ``HERE`` is pointed here; ``load`` below reads this directory). Replies are written for
this run, before any of their audio; no fact value, digit string or reply text of the study's v1-v15 comes back
(``test_cases_goal.py`` checks that). Tamil and Hindi say the same things with the same numbers, as in the study's sets.

A reply is written once, here, as a text plus a short fact list (surface forms); the accepted readings are generated:
money, dates and codes are read by the frontend's own renderer on the bare surface (then checked in the full reply by
the study's ``test_cases``), clock times and spans from the frontend's numeral tables, plus English readings. Authored
by a model, not reviewed by a native Tamil or Hindi speaker.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from frontend.common.reading.rule_labels import rule_labels
from frontend.handoff import build

from eval.experiments.prosody_research import cases_author as A
from eval.experiments.prosody_research.cases_author import (
    HI_WORDS,
    clock,
    code,
    date,
    hindi_words,
    money,
    span,
)
from frontend.common.numerals import tables

HERE = Path(__file__).parent
PAIRS = {"ta": "ta-en", "hi": "hi-en"}

# Hindi words of the new replies (Latin -> Devanagari); a plain word that is in neither this table nor the study's
# becomes English in the handoff, so ``freeze`` refuses any word it would read as English that is not in EN_EXTRA or
# was not English in an earlier frozen set.
HI_NEW: dict[str, str] = {}
EN_EXTRA: set[str] = set()


def path_of(name: str) -> Path:
    return HERE / f"cases_{name}.jsonl"


def load(name: str) -> tuple[dict, ...]:
    return tuple(json.loads(l) for l in path_of(name).read_text(encoding="utf-8").splitlines() if l.strip())


# ---------------------------------------------------------------------------------------------------------- rows
# A reply: (id, kind, control_of, text, facts). Facts are tuples:
#   ("M", "₹2,330") / ("M", "₹5.8 lakh")      money        ("D", "11/06/2027")         date
#   ("T", "7:40", "am")                         clock        ("R", "4 se 9")             span
#   ("ID", "SE 61 4729")                        code         ("PH", "90812 55347")       phone-like number
# A message: ("together", id, [reply ids]) -> kind medium.
def R(i, kind, of, text, *facts):
    return (i, kind, of, text, list(facts))


def MSG(i, ids):
    return ("together", i, list(ids))


_EN1 = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_EN10 = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
        11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth", 16: "sixteenth", 17: "seventeenth",
        18: "eighteenth", 19: "nineteenth", 20: "twentieth", 30: "thirtieth"}
_MONTH = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def en(n: int) -> str:
    if n < 20: return _EN1[n]
    if n < 100: return _EN10[n // 10] + (" " + _EN1[n % 10] if n % 10 else "")
    if n < 1000: return _EN1[n // 100] + " hundred" + (" " + en(n % 100) if n % 100 else "")
    if n < 100000: return en(n // 1000) + " thousand" + (" " + en(n % 1000) if n % 1000 else "")
    return en(n // 100000) + " lakh" + (" " + en(n % 100000) if n % 100000 else "")


def en_ord(n: int) -> str:
    return _ORD[n] if n in _ORD else _EN10[n // 10] + " " + _ORD[n % 10]


def en_year(y: int) -> str:
    return f"{en(y // 100)} {en(y % 100)}" if y % 100 > 9 else en(y)


def en_digits(s: str) -> str:
    return " ".join(c if c.isalpha() else _EN1[int(c)] for c in s)


def _render(text, pair, fix=None):
    """(words, labels, native, plain handoff text) the way ``cases_author.freeze`` builds a row."""
    words = text.split()
    labels = rule_labels(words, pair)
    for key, lab in (fix or {}).items():
        hits = [i for i, w in enumerate(words) if w == key]
        if len(hits) != 1:
            raise ValueError(f"fix word {key!r} matches {len(hits)} words in {text!r}")
        labels[hits[0]] = lab
    native = None
    if pair == "hi-en":
        labels, native = hindi_words(words, labels)
    return words, labels, native, build(text, labels, pair, native).text("current")


def _strip(w):
    return w.strip(",;:.!?()\"")


def _code_fix(text, surface, lang):
    """Word-keyed ID labels for the words of a code (the study's ``_ID``); the keys are the words as written in the text."""
    parts, words = surface.split(), text.split()
    for at in range(len(words) - len(parts) + 1):
        if [_strip(w) for w in words[at:at + len(parts)]] == parts:
            return {w: ("B-ID." if n == 0 else "I-ID.") + lang for n, w in enumerate(words[at:at + len(parts)])}
    raise ValueError(f"code {surface!r} not in {text!r}")


def _fact(f, text, lang):
    pair, T = PAIRS[lang], tables()
    kind, surface = f[0], f[1]
    if surface not in text:
        raise ValueError(f"fact {surface!r} not in {text!r}")
    if kind == "M":
        num = re.search(r"\d[\d,]*(?:\.\d+)?", surface).group().replace(",", "")
        scale = "lakh" if "lakh" in surface else "crore" if "crore" in surface else None
        said = _render(surface, pair)[3]
        if scale is None:
            n = int(num)
            reads = [said, en(n) + " rupees"]
            if 1100 <= n <= 9999 and n % 1000 >= 100:
                reads.append(f"{en(n // 100)} hundred{' ' + en(n % 100) if n % 100 else ''} rupees")
        else:
            reads = [said, f"{' point '.join(en_digits(p) if i else en(int(p)) for i, p in enumerate(num.split('.')))} {scale} rupees"]
        return money(surface, num, reads, scale=scale)
    if kind == "D":
        d, m, y = (int(x) for x in surface.split("/"))
        reads = [_render(surface, pair)[3], f"{en_ord(d)} {_MONTH[m - 1]} {en_year(y)}", f"{_MONTH[m - 1]} {en_ord(d)} {en_year(y)}"]
        return date(surface, d, m, y, reads)
    if kind == "T":
        h, m = (int(x) for x in surface.split(":"))
        if lang == "ta":
            f_ = T["ta_lt100"]; reads = [f"{f_(h)} மணி {f_(m)} நிமிடம்", f"{f_(h)} மணி {f_(m)}", f"{f_(h)} {f_(m)}"]
            adj = {1: "ஒரு", 11: "பதினொரு"}.get(h)                     # "ஒரு மணி", "பதினொரு மணி": the adjective form before மணி
            if adj:
                reads += [f"{adj} மணி {f_(m)} நிமிடம்", f"{adj} மணி {f_(m)}"]
        else:
            f_ = T["hi_int"]; reads = [f"{f_(h)} बजकर {f_(m)} मिनट", f"{f_(h)} {f_(m)}"]
            if m in (15, 30, 45):                                       # सवा पाँच, साढ़े पाँच, पौने छह
                reads.append({15: f"सवा {f_(h)}", 30: f"साढ़े {f_(h)}", 45: f"पौने {f_(h % 12 + 1)}"}[m])
        reads.append(f"{en(h)} {en(m)}")
        return clock(surface, h, m, f[2], reads)
    if kind == "R":
        lo, hi = (int(x) for x in re.findall(r"\d+", surface))
        reads = ([f"{T['ta_lt100'](lo)} முதல் {T['ta_lt100'](hi)}"] if lang == "ta" else [f"{T['hi_int'](lo)} से {T['hi_int'](hi)}"])
        return span(surface, lo, hi, reads + [f"{en(lo)} to {en(hi)}"])
    if kind in ("ID", "PH"):
        chars = surface.replace(" ", "")
        fix = _code_fix(surface, surface, lang) if kind == "ID" else None
        said = _render(surface, pair, fix)[3] if kind == "ID" else _render(surface, pair)[3]
        reads = [en_digits(chars)]
        if said not in reads:
            reads.append(said)
        return code(surface, chars, reads, cls="ID" if kind == "ID" else "PHONE")
    raise ValueError(kind)


def _final(text):
    t = text.rstrip()
    return "question" if t.endswith("?") else "exclamation" if t.endswith("!") else "statement"


def freeze(name):
    """Write ``cases_<lang>_<v>.jsonl`` for ``name`` (e.g. ``ta_v21``); returns (path, rows)."""
    rows = build_rows(name)
    path = path_of(name)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return path, rows


def build_rows(name):
    """The rows of ``name`` as ``freeze`` writes them (nothing is written)."""
    lang = name.split("_")[0]
    pair, spec = PAIRS[lang], SPECS[name]
    own, rows, unlisted = {}, [], set()
    for row in spec:
        if row[0] == "together":
            _, cid, ids = row
            fix, text, facts, kind, of = {}, " ".join(own[i]["text"] for i in ids), [], "medium", None
            for i in ids:
                fix.update(own[i]["fix"])
            note, final = " + ".join(ids) + " as one message", own[ids[-1]]["final"]
        else:
            cid, kind, of, text, ftuples = row
            fix = {}
            for f in ftuples:
                if f[0] == "ID":
                    fix.update(_code_fix(text, f[1], lang))
            facts, note, final = [_fact(f, text, lang) for f in ftuples], "", _final(text)
        own[cid] = {"text": text, "fix": fix, "final": final}
        words, labels, native, expected = _render(text, pair, fix)
        if pair == "hi-en":
            for w, lab, nat in zip(words, labels, native):
                core = "".join(c for c in w.lower() if c.isalpha())
                if lab == "EN" and nat is None and core and core not in EN_EXTRA and core not in _known_english():
                    unlisted.add(core)
        rows.append({"id": cid, "pair": pair, "kind": kind, "control_of": of, "text": text, "labels": labels, "word_native": native,
                         "expected": expected, "facts": facts, "final": final, "note": note})
    if unlisted:
        raise ValueError(f"would read as English; add each to HI_NEW (Hindi) or EN_EXTRA (English): {sorted(unlisted)}")
    return rows


_KNOWN: set[str] = set()


def _known_english() -> set[str]:
    """Words that were English (no native form) in the study's frozen Hindi sets."""
    if not _KNOWN:
        for p in sorted(A.HERE.glob("cases_hi_v*.jsonl")):
            for l in p.read_text(encoding="utf-8").splitlines():
                r = json.loads(l)
                for w, lab, nat in zip(r["text"].split(), r["labels"], r["word_native"]):
                    if nat is None and lab == "EN":
                        _KNOWN.add("".join(c for c in w.lower() if c.isalpha()))
    return _KNOWN


SPECS: dict[str, list] = {}
SETS: dict[str, tuple[str, list]] = {}      # name -> (pair, spec), the same registry shape as cases_author.SETS


def register(name, spec):
    SPECS[name] = spec
    SETS[name] = (PAIRS[name.split("_")[0]], spec)


# ======================================================================== v21: tuning-free round set (30 per language)
# Sixteen replies with facts, six punctuation-matched controls, eight messages of two replies each (every reply with
# facts in exactly one message): the make-up of the study's v15, slot by slot (slot 14 is a phone-like number where
# v15 had a six-digit code).
TA_V21 = [
    R("tq01", "fact", None, "உங்கள் நாய் Bruno-வின் vaccination package ₹2,330, vet visit 11/06/2027 அன்று, காலை உணவுக்கு முன்; பழைய vaccine card-ஐ மறக்காமல் எடுத்து வாருங்கள்.",
      ("M", "₹2,330"), ("D", "11/06/2027")),
    R("tq02", "fact", None, "Passport verification-க்காக police officer நாளை காலை 7:40 மணிக்கு உங்கள் வீட்டுக்கு வருவார்; அவர் வரும்போது, original Aadhaar-ஐயும் address proof-ஐயும் தயாராக வைத்திருங்கள்.",
      ("T", "7:40", "am")),
    R("tq03", "fact", None, "உங்கள் LPG subsidy ₹262, 08/05/2027 அன்று உங்கள் bank account-ல் சேரும்; அன்று மதியம், SMS மூலம் தகவல் வரும்.",
      ("M", "₹262"), ("D", "08/05/2027")),
    R("tq04", "fact", None, "ஜன்னல் curtain-களைத் தைத்து rod-ல் மாட்டிக் கொடுக்க ₹3,740 ஆகும், tailor இரண்டு நாளில் முடித்துவிடுவார்; வேலை முடிந்ததும், bill-ஐ WhatsApp-ல் அனுப்புவார்.",
      ("M", "₹3,740")),
    R("tq05", "fact", None, "உங்கள் Aadhaar முகவரி மாற்றக் கோரிக்கை கிடைத்தது, request number 683405; புதிய முகவரி 14/08/2027 அன்று update ஆகும்.",
      ("ID", "683405"), ("D", "14/08/2027")),
    R("tq06", "fact", None, "சதுரங்க வகுப்பில் மகனுக்கு இடம் கிடைத்தது: மாலை 7:50 மணிக்கு, ஒரு மாத fees ₹3,360, chess board-ஐ academy-யே தரும்.",
      ("T", "7:50", "pm"), ("M", "₹3,360")),
    R("tq07", "fact", None, "Solar water heater பொருத்த ₹14,760 ஆகும், வேலை 4 முதல் 9 நாட்கள் நடக்கும்; அதுவரை, மாடிக்கு யாரும் செல்ல வேண்டாம்.",
      ("M", "₹14,760"), ("R", "4 முதல் 9")),
    R("tq08", "fact", None, "College hackathon-க்கு உங்கள் team பதிவானது, team code HK 38 5072; அன்று காலை, இந்த code-ஐ desk-ல் சொல்லுங்கள்.",
      ("ID", "HK 38 5072")),
    R("tq09", "fact", None, "இந்த மாத milk subscription ₹1,630, delivery charge ₹90 தனி; பணத்தை மாதத்தின் முதல் தேதிக்குள் UPI-ல் செலுத்துங்கள்.",
      ("M", "₹1,630"), ("M", "₹90")),
    R("tq10", "fact", None, "உங்கள் பேருந்து நாளை இரவு 11:25 மணிக்கு Koyambedu-வில் இருந்து புறப்படும்; boarding point-ல், பேருந்து வருவதற்கு அரை மணி நேரம் முன்பே இருங்கள்.",
      ("T", "11:25", "pm")),
    R("tq11", "fact", None, "Antivirus-க்கு ஆறு மாத plan ₹1,090, ஒரு வருட plan ₹1,880; நீங்கள் எதைத் தேர்வு செய்ய விரும்புகிறீர்கள்?",
      ("M", "₹1,090"), ("M", "₹1,880")),
    R("tq12", "fact", None, "பழைய Swift car-ன் விலை ₹5.8 lakh; அதில் ₹95,000 இப்போது, மீதி மூன்று தவணைகளில்; dealer வெள்ளிக்கிழமை car-ஐ ஒப்படைப்பார்.",
      ("M", "₹5.8 lakh"), ("M", "₹95,000")),
    R("tq13", "fact", None, "உங்கள் சொத்து வரி ₹7,260; கடைசி தேதி 26/07/2027, முன்கூட்டியே செலுத்தினால் தள்ளுபடி கிடைக்கும்.",
      ("M", "₹7,260"), ("D", "26/07/2027")),
    R("tq14", "fact", None, "தாத்தாவின் அறுவை சிகிச்சை பற்றி அறிய hospital helpline number 90812 55347; அழைக்கும்போது, patient ID-ஐ மறக்காமல் சொல்லுங்கள்.",
      ("PH", "90812 55347")),
    R("tq15", "fact", None, "உங்கள் birthday cake ₹1,490, இன்று மாலை 4:50 மணிக்கு bakery-ல் தயாராக இருக்கும்; வருவதற்கு முன், ஒருமுறை phone செய்யுங்கள்.",
      ("M", "₹1,490"), ("T", "4:50", "pm")),
    R("tq16", "fact", None, "மகளின் பள்ளி annual day 17/09/2027 அன்று, காலை 9:35 மணிக்கு; எல்லாப் பெற்றோரும் நேரத்துக்கு வர வேண்டும் என்று கேட்டுக்கொள்கிறோம்.",
      ("D", "17/09/2027"), ("T", "9:35", "am")),
    R("tq01c", "control", "tq01", "உங்கள் நாய் Bruno-வின் vaccination package முடிவாகிவிட்டது, vet visit அடுத்த வாரம், காலை உணவுக்கு முன்; பழைய vaccine card-ஐ மறக்காமல் எடுத்து வாருங்கள்."),
    R("tq05c", "control", "tq05", "உங்கள் Aadhaar முகவரி மாற்றக் கோரிக்கை கிடைத்தது, request விவரங்கள் SMS-ல் வரும்; புதிய முகவரி அடுத்த மாதம் update ஆகும்."),
    R("tq06c", "control", "tq06", "சதுரங்க வகுப்பில் மகனுக்கு இடம் கிடைத்தது: ஞாயிறு மாலை, ஒரு மாத வகுப்பு, chess board-ஐ academy-யே தரும்."),
    R("tq10c", "control", "tq10", "உங்கள் பேருந்து நாளை இரவு Koyambedu-வில் இருந்து புறப்படும்; boarding point-ல், பேருந்து வருவதற்கு முன்பே இருங்கள்."),
    R("tq12c", "control", "tq12", "பழைய Swift car-ன் விலை முடிவாகிவிட்டது; அதில் முதல் தவணை இப்போது, மீதி மூன்று தவணைகளில்; dealer வெள்ளிக்கிழமை car-ஐ ஒப்படைப்பார்."),
    R("tq16c", "control", "tq16", "மகளின் பள்ளி annual day அடுத்த மாதம், காலை நேரத்தில்; எல்லாப் பெற்றோரும் நேரத்துக்கு வர வேண்டும் என்று கேட்டுக்கொள்கிறோம்."),
]
HI_V21 = [
    R("hq01", "fact", None, "Aapke kutte Bruno ke vaccination package ka kharcha ₹2,330 hai, vet visit 11/06/2027 ko, subah naashte se pehle; purana vaccine card bhoolna mat.",
      ("M", "₹2,330"), ("D", "11/06/2027")),
    R("hq02", "fact", None, "Passport verification ke liye police officer kal subah 7:40 baje aapke ghar aayenge; unke aane par, original Aadhaar aur address proof taiyar rakhiye.",
      ("T", "7:40", "am")),
    R("hq03", "fact", None, "Aapki LPG subsidy ₹262, 08/05/2027 ko aapke bank account mein aayegi; us dopahar, SMS se jankari mil jayegi.",
      ("M", "₹262"), ("D", "08/05/2027")),
    R("hq04", "fact", None, "Khidkiyon ke parde silkar rod par lagane ka kharcha ₹3,740 hoga, tailor do din mein kaam khatam kar dega; kaam hone par, bill WhatsApp par bhej dega.",
      ("M", "₹3,740")),
    R("hq05", "fact", None, "Aapke Aadhaar ka pata badalne ki arzi mil gayi hai, request number 683405; naya pata 14/08/2027 ko update ho jayega.",
      ("ID", "683405"), ("D", "14/08/2027")),
    R("hq06", "fact", None, "Bete ko chess coaching mein jagah mil gayi: shaam 7:50 baje, ek mahine ki fee ₹3,360, chess board academy hi dega.",
      ("T", "7:50", "pm"), ("M", "₹3,360")),
    R("hq07", "fact", None, "Solar water heater lagwane mein ₹14,760 lagenge, kaam 4 se 9 din chalega; tab tak, chhat par kisi ko mat jaane dijiye.",
      ("M", "₹14,760"), ("R", "4 se 9")),
    R("hq08", "fact", None, "College ke hackathon mein aapki team darj ho gayi, team code HK 38 5072 hai; us subah, yeh code desk par bata dijiye.",
      ("ID", "HK 38 5072")),
    R("hq09", "fact", None, "Is mahine ka milk subscription ₹1,630 ka hai, delivery charge ₹90 alag; paise pehli tarikh tak UPI se bhar dijiye.",
      ("M", "₹1,630"), ("M", "₹90")),
    R("hq10", "fact", None, "Aapki bus kal raat 11:25 baje Anand Vihar se chalegi; boarding point par, bus aane se aadha ghanta pehle pahunch jaiye.",
      ("T", "11:25", "pm")),
    R("hq11", "fact", None, "Antivirus ka chhah mahine ka plan ₹1,090 ka hai, saal bhar ka plan ₹1,880 ka; aap kaun sa plan chunna chahenge?",
      ("M", "₹1,090"), ("M", "₹1,880")),
    R("hq12", "fact", None, "Purani Swift car ka daam ₹5.8 lakh hai; usmein ₹95,000 abhi, baaki teen kiston mein; dealer shukravaar ko gaadi de dega.",
      ("M", "₹5.8 lakh"), ("M", "₹95,000")),
    R("hq13", "fact", None, "Aapka sampatti kar ₹7,260 hai, aakhri tarikh 26/07/2027; jaldi bharne par chhoot milegi.",
      ("M", "₹7,260"), ("D", "26/07/2027")),
    R("hq14", "fact", None, "Dadaji ke operation ki jankari ke liye hospital helpline number 90812 55347 hai; call karte samay, patient ID zaroor bataiye.",
      ("PH", "90812 55347")),
    R("hq15", "fact", None, "Aapka birthday cake ₹1,490 ka hai, aaj shaam 4:50 baje bakery mein taiyar milega; aane se pehle, ek baar phone kar lijiye.",
      ("M", "₹1,490"), ("T", "4:50", "pm")),
    R("hq16", "fact", None, "Beti ke school ka annual day 17/09/2027 ko hai, subah 9:35 baje; kripya sabhi abhibhavak samay par aayein.",
      ("D", "17/09/2027"), ("T", "9:35", "am")),
    R("hq01c", "control", "hq01", "Aapke kutte Bruno ke vaccination package ka kharcha tay ho gaya hai, vet visit agle hafte, subah naashte se pehle; purana vaccine card bhoolna mat."),
    R("hq05c", "control", "hq05", "Aapke Aadhaar ka pata badalne ki arzi mil gayi hai, request ki jankari SMS par aayegi; naya pata agle mahine update ho jayega."),
    R("hq06c", "control", "hq06", "Bete ko chess coaching mein jagah mil gayi: ravivar shaam, ek mahine ki class, chess board academy hi dega."),
    R("hq10c", "control", "hq10", "Aapki bus kal raat Anand Vihar se chalegi; boarding point par, bus aane se pehle pahunch jaiye."),
    R("hq12c", "control", "hq12", "Purani Swift car ka daam tay ho gaya hai; usmein pehli kist abhi, baaki teen kiston mein; dealer shukravaar ko gaadi de dega."),
    R("hq16c", "control", "hq16", "Beti ke school ka annual day agle mahine hai, subah ke samay; kripya sabhi abhibhavak samay par aayein."),
]
_PAIRS21 = [("10", "14"), ("12", "08"), ("03", "16"), ("05", "13"), ("01", "07"), ("02", "11"), ("04", "09"), ("06", "15")]
TA_V21 += [MSG(f"tq_mid{n}", [f"tq{a}", f"tq{b}"]) for n, (a, b) in enumerate(_PAIRS21, 1)]
HI_V21 += [MSG(f"hq_mid{n}", [f"hq{a}", f"hq{b}"]) for n, (a, b) in enumerate(_PAIRS21, 1)]
register("ta_v21", TA_V21)
register("hi_v21", HI_V21)


# ===================================================================== v17: sealed confirmation set (30 per language)
# Same make-up and slot kinds as v16; opened once, at the end of the run. New topics, numbers and dates throughout.
TA_V17 = [
    R("tr01", "fact", None, "உங்கள் அம்மாவின் physiotherapy package ₹5,260, முதல் session 02/09/2027 அன்று, வீட்டிலேயே; therapist வரும்போது, அம்மாவின் பழைய reports-ஐக் காட்டுங்கள்.",
      ("M", "₹5,260"), ("D", "02/09/2027")),
    R("tr02", "fact", None, "நாளை காலை 10:35 மணிக்கு furniture assembly team உங்கள் வீட்டுக்கு வரும்; அவர்கள் வருவதற்கு முன், அறையில் இடத்தைக் காலி செய்து வையுங்கள்.",
      ("T", "10:35", "am")),
    R("tr03", "fact", None, "உங்கள் school bus fee-ல் மீதமான ₹6,480 திரும்பக் கிடைக்கும், பணம் 19/10/2027 அன்று account-ல் சேரும்; அன்று மாலை, mail-ல் தகவல் வரும்.",
      ("M", "₹6,480"), ("D", "19/10/2027")),
    R("tr04", "fact", None, "வீட்டு sofa set-ஐ shampoo செய்து சுத்தம் செய்ய ₹2,590 ஆகும், worker மூன்று மணி நேரத்தில் முடித்துவிடுவார்; அதன் பிறகு, sofa-வை நிழலில் காய விடுங்கள்.",
      ("M", "₹2,590")),
    R("tr05", "fact", None, "முதியோர் ஓய்வூதிய விண்ணப்பம் பதிவாகியுள்ளது, application number 927150; அலுவலர் வீட்டுக்கு 21/09/2027 அன்று சரிபார்க்க வருவார்.",
      ("ID", "927150"), ("D", "21/09/2027")),
    R("tr06", "fact", None, "Cooking workshop-ல் உங்கள் இடம் உறுதியானது: மதியம் 12:25 மணிக்கு, இரண்டு நாள் fees ₹4,170, உணவுப் பெட்டியை நீங்களே கொண்டு வர வேண்டும்.",
      ("T", "12:25", "pm"), ("M", "₹4,170")),
    R("tr07", "fact", None, "Carpet-ஐ dry clean செய்ய ₹1,860 ஆகும், வேலை 3 முதல் 7 நாட்கள் எடுக்கும்; அதுவரை, அந்த இடத்தில் வேறு விரிப்பு போடுங்கள்.",
      ("M", "₹1,860"), ("R", "3 முதல் 7")),
    R("tr08", "fact", None, "College alumni meet-க்கு உங்கள் பதிவு உறுதியானது, registration code AM 60 8317; அன்று காலை, gate-ல் இந்த code-ஐக் காட்டுங்கள்.",
      ("ID", "AM 60 8317")),
    R("tr09", "fact", None, "உங்கள் மகனின் school stationery order-ல் notebooks ₹840, geometry box ₹275; மொத்தத் தொகையை delivery-யின் போது செலுத்தலாம்.",
      ("M", "₹840"), ("M", "₹275")),
    R("tr10", "fact", None, "நாளை அதிகாலை 4:10 மணிக்கு airport cab உங்கள் வீட்டு வாசலில் வரும்; driver வந்ததும், உங்களுக்கு call செய்வார்.",
      ("T", "4:10", "am")),
    R("tr11", "fact", None, "OTT app-க்கு மாதாந்திர plan ₹199, வருடாந்திர plan ₹1,499; நீங்கள் எதைத் தேர்வு செய்ய விரும்புகிறீர்கள்?",
      ("M", "₹199"), ("M", "₹1,499")),
    R("tr12", "fact", None, "கடையின் புதுப்பிப்புப் பணிக்கு மொத்தம் ₹4.2 lakh ஆகும்; அதில் ₹70,000 முன்பணம், மீதி வேலை முடிந்ததும்; contractor அடுத்த திங்கள் வேலையைத் தொடங்குவார்.",
      ("M", "₹4.2 lakh"), ("M", "₹70,000")),
    R("tr13", "fact", None, "உங்கள் broadband bill ₹1,930, செலுத்தக் கடைசி நாள் 12/10/2027; தாமதமானால், இணைப்பு நிறுத்தப்படும்.",
      ("M", "₹1,930"), ("D", "12/10/2027")),
    R("tr14", "fact", None, "உங்கள் பகுதி electrician-இன் mobile number 81460 77235; ஏதாவது பழுது என்றால், அவரை நேரடியாக அழையுங்கள்.",
      ("PH", "81460 77235")),
    R("tr15", "fact", None, "உங்கள் காலணிகளைச் சரிசெய்ய ₹480 ஆகும், நாளை மாலை 3:50 மணிக்கு shop-ல் தயாராக இருக்கும்; எடுக்க வரும்போது, receipt-ஐக் கொண்டு வாருங்கள்.",
      ("M", "₹480"), ("T", "3:50", "pm")),
    R("tr16", "fact", None, "மகனின் college orientation 23/08/2027 அன்று, மதியம் 1:50 மணிக்கு; பெற்றோர் ஒருவர் உடன் வர வேண்டும் என்று கேட்டுக்கொள்கிறோம்.",
      ("D", "23/08/2027"), ("T", "1:50", "pm")),
    R("tr01c", "control", "tr01", "உங்கள் அம்மாவின் physiotherapy package முடிவாகிவிட்டது, முதல் session அடுத்த வாரம், வீட்டிலேயே; therapist வரும்போது, அம்மாவின் பழைய reports-ஐக் காட்டுங்கள்."),
    R("tr05c", "control", "tr05", "முதியோர் ஓய்வூதிய விண்ணப்பம் பதிவாகியுள்ளது, application விவரங்கள் SMS-ல் வரும்; அலுவலர் அடுத்த வாரம் வீட்டுக்குச் சரிபார்க்க வருவார்."),
    R("tr06c", "control", "tr06", "Cooking workshop-ல் உங்கள் இடம் உறுதியானது: ஞாயிறு மதியம், இரண்டு நாள் வகுப்பு, உணவுப் பெட்டியை நீங்களே கொண்டு வர வேண்டும்."),
    R("tr10c", "control", "tr10", "நாளை அதிகாலை airport cab உங்கள் வீட்டு வாசலில் வரும்; driver வந்ததும், உங்களுக்கு call செய்வார்."),
    R("tr12c", "control", "tr12", "கடையின் புதுப்பிப்புப் பணிக்கான செலவு முடிவாகிவிட்டது; அதில் முன்பணம் இப்போது, மீதி வேலை முடிந்ததும்; contractor அடுத்த திங்கள் வேலையைத் தொடங்குவார்."),
    R("tr16c", "control", "tr16", "மகனின் college orientation அடுத்த மாதம், மதியத்துக்குப் பிறகு; பெற்றோர் ஒருவர் உடன் வர வேண்டும் என்று கேட்டுக்கொள்கிறோம்."),
]
HI_V17 = [
    R("hr01", "fact", None, "Aapki maa ke physiotherapy package ka kharcha ₹5,260 hai, pehla session 02/09/2027 ko, ghar par hi; therapist aaye to, maa ki purani reports dikha dijiye.",
      ("M", "₹5,260"), ("D", "02/09/2027")),
    R("hr02", "fact", None, "Kal subah 10:35 baje furniture assembly team aapke ghar aayegi; unke aane se pehle, kamre mein jagah khaali kar dijiye.",
      ("T", "10:35", "am")),
    R("hr03", "fact", None, "Aapki school bus fee mein bachi ₹6,480 ki rakam laut jayegi, paise 19/10/2027 ko account mein aayenge; us shaam, mail se khabar milegi.",
      ("M", "₹6,480"), ("D", "19/10/2027")),
    R("hr04", "fact", None, "Ghar ke sofa set ki shampoo safai ka kharcha ₹2,590 hoga, worker teen ghante mein kaam kar dega; uske baad, sofa ko chhaon mein sukhne dijiye.",
      ("M", "₹2,590")),
    R("hr05", "fact", None, "Pension ki arzi darj ho gayi hai, application number 927150; adhikari 21/09/2027 ko ghar par jaanch ke liye aayenge.",
      ("ID", "927150"), ("D", "21/09/2027")),
    R("hr06", "fact", None, "Cooking workshop mein aapki jagah pakki ho gayi: dopahar 12:25 baje, do din ki fee ₹4,170, apna dabba aapko khud laana hoga.",
      ("T", "12:25", "pm"), ("M", "₹4,170")),
    R("hr07", "fact", None, "Aapke carpet ki dry clean mein ₹1,860 lagenge, kaam 3 se 7 din lega; tab tak, us jagah par koi doosra bichhauna daal dijiye.",
      ("M", "₹1,860"), ("R", "3 se 7")),
    R("hr08", "fact", None, "College ke alumni meet mein aapka registration pakka ho gaya, registration code AM 60 8317 hai; us subah, gate par yeh code dikha dijiye.",
      ("ID", "AM 60 8317")),
    R("hr09", "fact", None, "Bete ke school ke stationery order mein notebooks ₹840 ke hain, geometry box ₹275 ka; kul rakam delivery ke samay de sakte hain.",
      ("M", "₹840"), ("M", "₹275")),
    R("hr10", "fact", None, "Kal subah 4:10 baje airport cab aapke ghar ke gate par aayegi; driver pahunchte hi, aapko call karega.",
      ("T", "4:10", "am")),
    R("hr11", "fact", None, "OTT app ka monthly plan ₹199 ka hai, yearly plan ₹1,499 ka; aap kaun sa lena chahenge?",
      ("M", "₹199"), ("M", "₹1,499")),
    R("hr12", "fact", None, "Dukaan ke renovation ka kul kharcha ₹4.2 lakh hoga; usmein ₹70,000 advance, baaki kaam khatam hone par; contractor agle somvar kaam shuru karega.",
      ("M", "₹4.2 lakh"), ("M", "₹70,000")),
    R("hr13", "fact", None, "Aapka broadband bill ₹1,930 ka hai, bharne ki aakhri tarikh 12/10/2027; der hone par, connection band ho jayega.",
      ("M", "₹1,930"), ("D", "12/10/2027")),
    R("hr14", "fact", None, "Aapke ilaake ke electrician ka mobile number 81460 77235 hai; koi kharabi ho to, unhe seedhe phone kijiye.",
      ("PH", "81460 77235")),
    R("hr15", "fact", None, "Aapke jooton ki marammat ka kharcha ₹480 hai, kal shaam 3:50 baje dukaan par taiyar milenge; lene aate samay, receipt saath laiye.",
      ("M", "₹480"), ("T", "3:50", "pm")),
    R("hr16", "fact", None, "Bete ka college orientation 23/08/2027 ko hai, dopahar 1:50 baje; kripya ek abhibhavak saath aayein.",
      ("D", "23/08/2027"), ("T", "1:50", "pm")),
    R("hr01c", "control", "hr01", "Aapki maa ke physiotherapy package ka kharcha tay ho gaya hai, pehla session agle hafte, ghar par hi; therapist aaye to, maa ki purani reports dikha dijiye."),
    R("hr05c", "control", "hr05", "Pension ki arzi darj ho gayi hai, application ki jankari SMS par aayegi; adhikari agle hafte ghar par jaanch ke liye aayenge."),
    R("hr06c", "control", "hr06", "Cooking workshop mein aapki jagah pakki ho gayi: ravivar dopahar, do din ki class, apna dabba aapko khud laana hoga."),
    R("hr10c", "control", "hr10", "Kal subah airport cab aapke ghar ke gate par aayegi; driver pahunchte hi, aapko call karega."),
    R("hr12c", "control", "hr12", "Dukaan ke renovation ka kharcha tay ho gaya hai; usmein advance abhi, baaki kaam khatam hone par; contractor agle somvar kaam shuru karega."),
    R("hr16c", "control", "hr16", "Bete ka college orientation agle mahine hai, dopahar ke baad; kripya ek abhibhavak saath aayein."),
]
_PAIRS17 = [("02", "13"), ("05", "11"), ("01", "16"), ("03", "07"), ("04", "15"), ("06", "09"), ("10", "14"), ("08", "12")]
TA_V17 += [MSG(f"tr_mid{n}", [f"tr{a}", f"tr{b}"]) for n, (a, b) in enumerate(_PAIRS17, 1)]
HI_V17 += [MSG(f"hr_mid{n}", [f"hr{a}", f"hr{b}"]) for n, (a, b) in enumerate(_PAIRS17, 1)]
register("ta_v17", TA_V17)
register("hi_v17", HI_V17)

# ======================================================================= v18: long unmarked runs (20 per language)
# Every reply has at least one run of 12 or more spoken words with no mark between them (long run-on sentences, the way
# an agent's text is often written). Ten replies (01-10) hold a fact inside the run or next to it (a phone number or a
# spelled code is read with commas inside, so those sit right after the run); ten (11-20, kind medium) have no fact and
# more than twenty words. Several runs are 16 words or more.
TA_V18 = [
    R("tl01", "fact", None, "நீங்கள் கடந்த வாரம் showroom-ல் பார்த்துப் பிடித்த புதிய dining table-க்கு மீதமுள்ள ₹8,340 தொகையை delivery-க்கு முன்பே UPI மூலம் செலுத்திவிடுங்கள்.",
      ("M", "₹8,340")),
    R("tl02", "fact", None, "நீங்கள் கடந்த மாதம் புதுப்பிக்கக் கொடுத்த passport காவல்துறை சரிபார்ப்பு முடிந்ததும் 15/10/2027 அன்று தபால் மூலம் உங்கள் வீட்டுக்கு வந்து சேரும்.",
      ("D", "15/10/2027")),
    R("tl03", "fact", None, "நாளை காலை உங்கள் வீட்டுக்கு எதிரே உள்ள park-ல் நடக்கும் இலவச yoga வகுப்பு இந்த முறை 5:55 மணிக்கு ஆரம்பமாகும் என்பதால் சீக்கிரமே எழுந்து வந்துவிடுங்கள்.",
      ("T", "5:55", "am")),
    R("tl04", "fact", None, "உங்கள் புகாருக்கு இப்போது SMS-ல் வந்துள்ள reference number 354082 என்பதைப் பிறகு தேவைப்படும் என்பதால் பத்திரமாக வைத்துக்கொள்ளுங்கள்.",
      ("ID", "354082")),
    R("tl05", "fact", None, "உங்கள் order பற்றி ஏதாவது கேள்வி இருந்தால் அதைத் தெரிந்துகொள்ள நீங்கள் எங்கள் customer care எண்ணான 91270 48613 என்ற number-ஐ எந்த நேரமும் அழைக்கலாம்.",
      ("PH", "91270 48613")),
    R("tl06", "fact", None, "உங்கள் order இன்னும் seller-இன் warehouse-ல் இருந்து புறப்படவில்லை என்பதால் அது 8 முதல் 12 நாட்களுக்குள் pack செய்யப்பட்டு உங்கள் ஊரை வந்தடையும்.",
      ("R", "8 முதல் 12")),
    R("tl07", "fact", None, "நாளை மதியம் 12:50 மணிக்கு wiring-ஐப் பார்க்க உங்கள் வீட்டுக்கு வரும் electrician visit charge-ஆக ₹450 தனியாக வாங்குவார், மீதிச் செலவை வேலையைப் பார்த்த பிறகு சொல்வார்.",
      ("T", "12:50", "pm"), ("M", "₹450")),
    R("tl08", "fact", None, "பிள்ளையின் பள்ளிக் கட்டணத்துக்காக நீங்கள் கொடுத்த education loan விண்ணப்பம் ஏற்கப்பட்டுவிட்டது என்பதுடன் ₹1,20,000 தொகை 09/11/2027 அன்று பள்ளியின் account-ல் செலுத்தப்படும் என்றும் தெரிவிக்கிறோம்.",
      ("M", "₹1,20,000"), ("D", "09/11/2027")),
    R("tl09", "fact", None, "உங்கள் மகன் coding class-க்காக நேற்று இரவு பூர்த்தி செய்து அனுப்பிய registration form-க்கான confirmation code CC 94 1207, இதை வகுப்பில் காட்ட வேண்டும்.",
      ("ID", "CC 94 1207")),
    R("tl10", "fact", None, "பழைய வீட்டை விற்க நீங்கள் பேசிய broker அதை ₹48.5 lakh விலைக்கு உறுதி செய்வதற்காக இன்று மாலைக்குள் உங்களைச் சந்திக்க விரும்புகிறார்.",
      ("M", "₹48.5 lakh")),
    R("tl11", "run", None, "நீங்கள் நேற்று இரவு website-ல் பதிவு செய்த order இன்று மாலைக்குள் உங்கள் வீட்டு முகவரிக்கு delivery செய்யப்பட்டுவிடும், அதற்கான tracking link உங்கள் SMS-ல் ஏற்கனவே அனுப்பப்பட்டுள்ளது."),
    R("tl12", "run", None, "மருத்துவர் எழுதிக் கொடுத்த eye drops-ஐ தினமும் இரவு தூங்குவதற்கு முன் இரண்டு சொட்டு வீதம் இரண்டு வாரங்கள் தவறாமல் போட்டுக்கொள்ளுங்கள், கண்ணில் எரிச்சல் இருந்தால் உடனே எங்களிடம் சொல்லுங்கள்."),
    R("tl13", "run", None, "உங்கள் bank account-ன் KYC கடந்த மூன்று மாதங்களாக முடிக்கப்படாமல் உள்ளது, அது முடியாவிட்டால் account-ல் இருந்து பணம் எடுப்பது நிறுத்தப்படலாம் என்பதால் இந்த வாரமே branch-க்குச் சென்று ஆவணங்களைக் கொடுத்துவிடுங்கள்."),
    R("tl14", "run", None, "முக்கிய சாலையில் பாலம் கட்டும் வேலை நடப்பதால் உங்கள் குழந்தையின் school bus செல்லும் வழி நாளை முதல் சற்று மாறும், அதனால் குழந்தையை வழக்கத்தை விட ஒரு மணி நேரம் முன்பே gate-ல் தயாராக நிற்கச் சொல்லுங்கள்."),
    R("tl15", "run", None, "நீங்கள் கடந்த மாதம் library-ல் இருந்து எடுத்த புத்தகங்களைத் திரும்பக் கொடுப்பதற்கான கடைசி நாள் முடிந்துவிட்டது, அதனால் இந்த வாரத்துக்குள் அவற்றைக் கொடுத்துவிடுங்கள், இல்லையென்றால் சிறிய அபராதம் விதிக்கப்படலாம்."),
    R("tl16", "run", None, "உங்கள் mobile-ல் இந்த மாத ஆரம்பத்தில் நீங்கள் போட்ட data pack கிட்டத்தட்டத் தீர்ந்துவிட்டதால் நீங்கள் இப்போதே ஒரு புதிய pack போட்டுவிட்டால் பிறகு இடையில் internet நின்றுவிடாது."),
    R("tl17", "run", None, "உங்கள் அண்ணனின் திருமண அழைப்பிதழ்களை நீங்கள் அச்சகத்தில் கொடுத்திருந்தீர்கள் அல்லவா, அவை நாளை காலைக்குள் அச்சாகித் தயாராகிவிடும் என்பதால் நீங்கள் நாளை மதியத்துக்குள் அங்கே சென்று அவற்றை வாங்கிக்கொள்ளுங்கள்."),
    R("tl18", "run", None, "கடந்த மாதம் விடுப்பில் சென்றிருந்த உங்கள் gym trainer இப்போது திரும்பி வந்துவிட்டதால் காலை batch-ல் சேர நீங்கள் விரும்பினால் இப்போதே reception-ல் உங்கள் பெயரைப் பதிவு செய்துகொள்ளுங்கள்."),
    R("tl19", "run", None, "அளவு சிறியதாக இருந்ததால் நீங்கள் திருப்பி அனுப்பிய jacket எங்கள் warehouse-க்கு வந்து சேர்ந்துவிட்டதால் அதற்குப் பதிலாகப் புதிய jacket இந்த வாரத்துக்குள் உங்கள் முகவரிக்கு அனுப்பி வைக்கப்படும்."),
    R("tl20", "run", None, "உங்கள் தெருவில் நாளை காலை நிறுத்தப்படும் என்று சொல்லப்பட்டிருந்த தண்ணீர் விநியோகம் குழாய் வேலை சீக்கிரமே முடிந்துவிட்டதால் இன்று இரவே மீண்டும் தொடங்கப்படும், அதனால் தண்ணீரைச் சேமித்து வைக்கத் தேவையில்லை."),
]
HI_V18 = [
    R("hl01", "fact", None, "Aapka jo naya dining table aapne pichhle hafte showroom mein pasand kiya tha, uski baaki rakam ₹8,340 hai jo delivery se pehle UPI se bhar dijiye.",
      ("M", "₹8,340")),
    R("hl02", "fact", None, "Aapka jo passport aapne pichhle mahine renewal ke liye jama kiya tha woh police verification poori hote hi 15/10/2027 ko daak se aapke ghar pahunch jayega.",
      ("D", "15/10/2027")),
    R("hl03", "fact", None, "Kal subah ghar ke saamne wale park mein jo free yoga session hota hai woh is baar 5:55 baje shuru hoga isliye jaldi uthkar aa jaiye.",
      ("T", "5:55", "am")),
    R("hl04", "fact", None, "Aapki shikayat ka jo reference number aapko abhi SMS se mila hai woh 354082 hai, ise sambhaal kar rakhiye.",
      ("ID", "354082")),
    R("hl05", "fact", None, "Agar aapko apne order ke baare mein kuch bhi poochhna ho to customer care ke is number 91270 48613 par kabhi bhi call kar sakte hain.",
      ("PH", "91270 48613")),
    R("hl06", "fact", None, "Aapka jo order seller ke warehouse se nikalna baaki hai woh 8 se 12 din mein pack hokar aapke shehar tak pahunch jayega.",
      ("R", "8 se 12")),
    R("hl07", "fact", None, "Kal dopahar 12:50 baje jo electrician aapke ghar wiring check karne aayega woh visit charge ke roop mein ₹450 alag se lega, baaki kharcha kaam dekhkar batayega.",
      ("T", "12:50", "pm"), ("M", "₹450")),
    R("hl08", "fact", None, "Aapne bachche ki school fees ke liye education loan ki jo arzi di thi woh manzoor ho gayi hai aur ₹1,20,000 ki rakam 09/11/2027 ko school ke account mein bhej di jayegi.",
      ("M", "₹1,20,000"), ("D", "09/11/2027")),
    R("hl09", "fact", None, "Aapke bete ne jo coding class ke liye registration form kal raat bhara tha uska confirmation code CC 94 1207 hai, yeh class mein dikhana hoga.",
      ("ID", "CC 94 1207")),
    R("hl10", "fact", None, "Aapne purana ghar bechne ke liye jis broker se baat ki thi woh ₹48.5 lakh mein sauda pakka karne ke liye aaj shaam tak aapse milna chahta hai.",
      ("M", "₹48.5 lakh")),
    R("hl11", "run", None, "Aapka order jo aapne kal raat website se place kiya tha woh aaj shaam tak deliver ho jayega, tracking link SMS par bhej diya gaya hai."),
    R("hl12", "run", None, "Doctor ne jo eye drops likhi hain unhe roz raat sone se pehle do do boond do hafte tak bina naagha daaliye, aankh mein jalan ho to turant humein bata dijiye."),
    R("hl13", "run", None, "Aapke bank account ka KYC jo pichhle teen mahine se adhoora pada hai woh poora na hone par account se paise nikalna band ho sakta hai isliye is hafte branch jaakar documents jama kar dijiye."),
    R("hl14", "run", None, "Aapke bachche ki school bus ka raasta kal se thoda badal jayega kyunki main road par pul ka kaam chal raha hai isliye bachche ko ek ghanta pehle gate par taiyar rakhiye."),
    R("hl15", "run", None, "Aapne jo kitaabein library se pichhle mahine li thi unhe wapas karne ki aakhri tarikh nikal chuki hai isliye is hafte lautaa dijiye warna thoda jurmana lag sakta hai."),
    R("hl16", "run", None, "Aapke mobile mein jo data pack aapne is mahine ke shuru mein dalwaya tha woh lagbhag khatam hone wala hai isliye naya pack abhi dalwa lijiye to internet beech mein band nahin hoga."),
    R("hl17", "run", None, "Aapke bhai ki shaadi ka card jo aapne printing press mein diya tha woh kal subah tak chhapkar taiyar ho jayega isliye aap dopahar tak jaakar le aaiye."),
    R("hl18", "run", None, "Aapke gym ka jo trainer pichhle mahine chhutti par gaya tha woh ab wapas aa gaya hai isliye agar aap subah wale batch mein aana chahte hain to reception par apna naam likhwa dijiye."),
    R("hl19", "run", None, "Aapne jo jacket size chhota hone ki wajah se wapas bheji thi woh warehouse mein pahunch gayi hai aur nayi jacket aapke address par is hafte ke andar bhej di jayegi."),
    R("hl20", "run", None, "Aapke mohalle mein jo paani ki supply kal subah band rehne wali thi woh pipeline ka kaam jaldi khatam hone ki wajah se aaj raat se hi dobara shuru kar di jayegi."),
]
register("ta_v18", TA_V18)
register("hi_v18", HI_V18)

# Hindi words and English words first used by v21
HI_NEW.update({"abhibhavak": "अभिभावक", "bhoolna": "भूलना", "chunna": "चुनना", "dadaji": "दादाजी", "khatam": "ख़त्म",
               "khidkiyon": "खिड़कियों", "kutte": "कुत्ते", "lagwane": "लगवाने", "naashte": "नाश्ते", "sabhi": "सभी", "sampatti": "संपत्ति",
               "shukravaar": "शुक्रवार", "silkar": "सिलकर", "unke": "उनके", "zaroor": "ज़रूर"})
EN_EXTRA.update(["academy", "address", "annual", "antivirus", "bakery", "board", "bruno", "call", "charge", "chess", "desk", "hackathon", "heater", "helpline", "milk", "officer", "operation", "patient", "police", "proof", "rod", "solar", "subscription", "swift", "vaccine", "verification", "vet", "vihar", "visit", "whatsapp", "anand", "subsidy"])

# ===================================================================================== v19 and v20 (30 per language each)
# Two more round sets of the same make-up as v21 (16 + 6 + 8), each used once. Fresh topics, numbers, dates and times;
# some times have minutes that are not multiples of five (9:12, 6:12), as bus and delivery slots often do.
TA_V19 = [
    R("ts01", "fact", None, "உங்கள் வீட்டு TV-யைச் சுவரில் பொருத்தும் வேலைக்கு ₹1,670 ஆகும், technician 16/06/2027 அன்று வருவார்; அவர் வரும்போது, தேவையான bracket-ஐயும் கொண்டு வருவார்.",
      ("M", "₹1,670"), ("D", "16/06/2027")),
    R("ts02", "fact", None, "Pest control team நாளை காலை 9:12 மணிக்கு உங்கள் வீட்டுக்கு வரும்; அவர்கள் மருந்து தெளிக்கும் முன், சமையலறைப் பாத்திரங்களை மூடி வையுங்கள்.",
      ("T", "9:12", "am")),
    R("ts03", "fact", None, "உங்கள் மகனின் hostel fees ₹18,400, செலுத்த வேண்டிய கடைசி நாள் 04/07/2027; பணத்தை online-ல் செலுத்தினால், உடனே receipt கிடைக்கும்.",
      ("M", "₹18,400"), ("D", "04/07/2027")),
    R("ts04", "fact", None, "சேலையை dry clean செய்து fall வைத்துத் தர ₹730 ஆகும், கடைக்காரர் மூன்று நாளில் தருவார்; எடுக்க வரும்போது, bill-ஐ எடுத்து வாருங்கள்.",
      ("M", "₹730")),
    R("ts05", "fact", None, "உங்கள் திருமணப் பதிவு விண்ணப்பம் பெறப்பட்டது, application number 784216; சான்றிதழ் 11/05/2027 அன்று தயாராக இருக்கும்.",
      ("ID", "784216"), ("D", "11/05/2027")),
    R("ts06", "fact", None, "Keyboard வகுப்பில் மகளுக்கு இடம் கிடைத்தது: மாலை 4:20 மணிக்கு, ஒரு மாத fees ₹2,420, keyboard-ஐ வகுப்பிலேயே பயன்படுத்தலாம்.",
      ("T", "4:20", "pm"), ("M", "₹2,420")),
    R("ts07", "fact", None, "பால்கனி grill பொருத்த ₹12,730 ஆகும், வேலை 6 முதல் 8 நாட்கள் நடக்கும்; அதுவரை, பால்கனிக்குள் செல்லாதீர்கள்.",
      ("M", "₹12,730"), ("R", "6 முதல் 8")),
    R("ts08", "fact", None, "Medical conference-க்கு உங்கள் பதிவு உறுதியானது, delegate code DC 83 4615; அன்று காலை, registration desk-ல் இந்த code-ஐக் காட்டுங்கள்.",
      ("ID", "DC 83 4615")),
    R("ts09", "fact", None, "மகளின் புதிய வகுப்புக்கான பாடப் புத்தகங்கள் ₹1,070, workbook ₹265; இரண்டையும் சேர்த்து school office-லேயே பெற்றுக்கொள்ளலாம்.",
      ("M", "₹1,070"), ("M", "₹265")),
    R("ts10", "fact", None, "தண்ணீர் tanker நாளை காலை 6:12 மணிக்கு உங்கள் தெருவுக்கு வரும்; அதற்கு முன், வாளிகளை வாசலில் எடுத்து வையுங்கள்.",
      ("T", "6:12", "am")),
    R("ts11", "fact", None, "குடிநீர் can-க்கு மாத plan ₹560, மூன்று மாத plan ₹1,620; நீங்கள் எதைத் தேர்வு செய்ய விரும்புகிறீர்கள்?",
      ("M", "₹560"), ("M", "₹1,620")),
    R("ts12", "fact", None, "புதிய electric scooter-ன் விலை ₹1.4 lakh; அதில் ₹25,000 முன்பணம், மீதி பத்து மாதத் தவணைகளில்; showroom சனிக்கிழமை scooter-ஐ ஒப்படைக்கும்.",
      ("M", "₹1.4 lakh"), ("M", "₹25,000")),
    R("ts13", "fact", None, "உங்கள் credit card bill ₹14,820; கடைசி தேதி 18/06/2027, அதற்குள் செலுத்தினால் அபராதம் இருக்காது.",
      ("M", "₹14,820"), ("D", "18/06/2027")),
    R("ts14", "fact", None, "பிளம்பர் ராஜுவின் mobile number 98650 31472; குழாய் கசிந்தால், அவரை நேரடியாக அழையுங்கள்.",
      ("PH", "98650 31472")),
    R("ts15", "fact", None, "உங்கள் இனிப்பு order ₹2,130, இன்று மாலை 5:15 மணிக்கு sweet shop-ல் தயாராக இருக்கும்; எடுக்க வரும்போது, bill-ஐக் காட்டுங்கள்.",
      ("M", "₹2,130"), ("T", "5:15", "pm")),
    R("ts16", "fact", None, "மகளின் அரங்கேற்றம் 27/06/2027 அன்று, மாலை 4:40 மணிக்கு; குடும்பத்தினர் அனைவரும் முன்கூட்டியே வந்து அமருமாறு கேட்டுக்கொள்கிறோம்.",
      ("D", "27/06/2027"), ("T", "4:40", "pm")),
    R("ts01c", "control", "ts01", "உங்கள் வீட்டு TV-யைச் சுவரில் பொருத்தும் வேலைக்கான கட்டணம் முடிவாகிவிட்டது, technician அடுத்த வாரம் வருவார்; அவர் வரும்போது, தேவையான bracket-ஐயும் கொண்டு வருவார்."),
    R("ts05c", "control", "ts05", "உங்கள் திருமணப் பதிவு விண்ணப்பம் பெறப்பட்டது, application விவரம் SMS-ல் வரும்; சான்றிதழ் அடுத்த மாதம் தயாராக இருக்கும்."),
    R("ts06c", "control", "ts06", "Keyboard வகுப்பில் மகளுக்கு இடம் கிடைத்தது: சனிக்கிழமை மாலை, ஒரு மாத வகுப்பு, keyboard-ஐ வகுப்பிலேயே பயன்படுத்தலாம்."),
    R("ts10c", "control", "ts10", "தண்ணீர் tanker நாளை காலை உங்கள் தெருவுக்கு வரும்; அதற்கு முன், வாளிகளை வாசலில் எடுத்து வையுங்கள்."),
    R("ts12c", "control", "ts12", "புதிய electric scooter-ன் விலை முடிவாகிவிட்டது; அதில் முன்பணம் இப்போது, மீதி பத்து மாதத் தவணைகளில்; showroom சனிக்கிழமை scooter-ஐ ஒப்படைக்கும்."),
    R("ts16c", "control", "ts16", "மகளின் அரங்கேற்றம் அடுத்த மாதம், மாலை நேரத்தில்; குடும்பத்தினர் அனைவரும் முன்கூட்டியே வந்து அமருமாறு கேட்டுக்கொள்கிறோம்."),
]
HI_V19 = [
    R("hs01", "fact", None, "Aapke ghar ki TV ko deewar par lagane ka kharcha ₹1,670 hoga, technician 16/06/2027 ko aayega; aate samay, zaroori bracket bhi saath laayega.",
      ("M", "₹1,670"), ("D", "16/06/2027")),
    R("hs02", "fact", None, "Pest control team kal subah 9:12 baje aapke ghar aayegi; dawa chhidakne se pehle, rasoi ke bartan dhak dijiye.",
      ("T", "9:12", "am")),
    R("hs03", "fact", None, "Bete ki hostel fee ₹18,400 hai, bharne ki aakhri tarikh 04/07/2027; online bharne par, receipt turant mil jayegi.",
      ("M", "₹18,400"), ("D", "04/07/2027")),
    R("hs04", "fact", None, "Saadi ko dry clean aur fall lagane ka kharcha ₹730 hoga, dukaandaar teen din mein de dega; lene aate samay, bill saath laiye.",
      ("M", "₹730")),
    R("hs05", "fact", None, "Aapki shaadi ke registration ki arzi mil gayi hai, application number 784216; certificate 11/05/2027 ko taiyar milega.",
      ("ID", "784216"), ("D", "11/05/2027")),
    R("hs06", "fact", None, "Keyboard class mein beti ko jagah mil gayi: shaam 4:20 baje, ek mahine ki fee ₹2,420, keyboard class mein hi mil jayega.",
      ("T", "4:20", "pm"), ("M", "₹2,420")),
    R("hs07", "fact", None, "Balcony ki grill lagwane mein ₹12,730 lagenge, kaam 6 se 8 din chalega; tab tak, balcony mein mat jaiye.",
      ("M", "₹12,730"), ("R", "6 se 8")),
    R("hs08", "fact", None, "Medical conference mein aapka registration pakka ho gaya, delegate code DC 83 4615 hai; us subah, registration desk par yeh code dikha dijiye.",
      ("ID", "DC 83 4615")),
    R("hs09", "fact", None, "Beti ki nayi class ki kitaabein ₹1,070 ki hain, workbook ₹265 ka; dono school office se ek saath le sakte hain.",
      ("M", "₹1,070"), ("M", "₹265")),
    R("hs10", "fact", None, "Paani ka tanker kal subah 6:12 baje aapki gali mein aayega; usse pehle, baaltiyan darwaaze par rakh dijiye.",
      ("T", "6:12", "am")),
    R("hs11", "fact", None, "Peene ke paani ke can ka monthly plan ₹560 ka hai, teen mahine ka plan ₹1,620 ka; aap kaun sa plan lena chahenge?",
      ("M", "₹560"), ("M", "₹1,620")),
    R("hs12", "fact", None, "Naye electric scooter ka daam ₹1.4 lakh hai; usmein ₹25,000 advance, baaki das mahine ki kiston mein; showroom shanivar ko scooter de dega.",
      ("M", "₹1.4 lakh"), ("M", "₹25,000")),
    R("hs13", "fact", None, "Aapke credit card ka bill ₹14,820 ka hai, aakhri tarikh 18/06/2027; samay par bharne par, jurmana nahin lagega.",
      ("M", "₹14,820"), ("D", "18/06/2027")),
    R("hs14", "fact", None, "Plumber Raju ka mobile number 98650 31472 hai; nal tapakne par, unhe seedhe phone kijiye.",
      ("PH", "98650 31472")),
    R("hs15", "fact", None, "Aapki mithai ka order ₹2,130 ka hai, aaj shaam 5:15 baje sweet shop par taiyar milega; lene aate samay, bill dikha dijiye.",
      ("M", "₹2,130"), ("T", "5:15", "pm")),
    R("hs16", "fact", None, "Beti ka arangetram 27/06/2027 ko hai, shaam 4:40 baje; parivar ke sabhi log kripya pehle se aakar baith jaiye.",
      ("D", "27/06/2027"), ("T", "4:40", "pm")),
    R("hs01c", "control", "hs01", "Aapke ghar ki TV ko deewar par lagane ka kharcha tay ho gaya hai, technician agle hafte aayega; aate samay, zaroori bracket bhi saath laayega."),
    R("hs05c", "control", "hs05", "Aapki shaadi ke registration ki arzi mil gayi hai, application ki jankari SMS par aayegi; certificate agle mahine taiyar milega."),
    R("hs06c", "control", "hs06", "Keyboard class mein beti ko jagah mil gayi: shanivar shaam, ek mahine ki class, keyboard class mein hi mil jayega."),
    R("hs10c", "control", "hs10", "Paani ka tanker kal subah aapki gali mein aayega; usse pehle, baaltiyan darwaaze par rakh dijiye."),
    R("hs12c", "control", "hs12", "Naye electric scooter ka daam tay ho gaya hai; usmein advance abhi, baaki das mahine ki kiston mein; showroom shanivar ko scooter de dega."),
    R("hs16c", "control", "hs16", "Beti ka arangetram agle mahine hai, shaam ke samay; parivar ke sabhi log kripya pehle se aakar baith jaiye."),
]
_PAIRS19 = [("01", "15"), ("02", "12"), ("03", "10"), ("04", "16"), ("05", "09"), ("06", "13"), ("07", "14"), ("08", "11")]
TA_V19 += [MSG(f"ts_mid{n}", [f"ts{a}", f"ts{b}"]) for n, (a, b) in enumerate(_PAIRS19, 1)]
HI_V19 += [MSG(f"hs_mid{n}", [f"hs{a}", f"hs{b}"]) for n, (a, b) in enumerate(_PAIRS19, 1)]
register("ta_v19", TA_V19)
register("hi_v19", HI_V19)

TA_V20 = [
    R("tu01", "fact", None, "புதுமனை புகுவிழாவுக்கு வரும் புரோகிதருக்கான தட்சிணை ₹2,150, பூஜை 18/07/2027 அன்று, காலை நேரத்தில்; தேவையான பொருட்களின் பட்டியல் WhatsApp-ல் வரும்.",
      ("M", "₹2,150"), ("D", "18/07/2027")),
    R("tu02", "fact", None, "Mobile network technician நாளை மதியம் 3:05 மணிக்கு உங்கள் வீட்டுக்கு வருவார்; அவர் வருவதற்குள், router-ஐ அணைத்து வையுங்கள்.",
      ("T", "3:05", "pm")),
    R("tu03", "fact", None, "உங்கள் gold loan-க்கு வட்டி ₹4,140, செலுத்த வேண்டிய தேதி 24/09/2027; தவறினால், கடன் புதுப்பிக்கப்படாது.",
      ("M", "₹4,140"), ("D", "24/09/2027")),
    R("tu04", "fact", None, "படுக்கையறை ஜன்னல் கண்ணாடியை மாற்ற ₹2,720 ஆகும், கடைக்காரர் நாளை மாற்றிக் கொடுப்பார்; வேலை முடிந்ததும், பழைய கண்ணாடியை எடுத்துச் செல்வார்.",
      ("M", "₹2,720")),
    R("tu05", "fact", None, "உங்கள் vehicle RC மாற்று விண்ணப்பம் ஏற்கப்பட்டது, request number 816452; புதிய RC 26/05/2027 அன்று தபாலில் வரும்.",
      ("ID", "816452"), ("D", "26/05/2027")),
    R("tu06", "fact", None, "Spoken English வகுப்பில் இடம் உறுதியானது: காலை 8:55 மணிக்கு, ஒரு மாத fees ₹3,150, புத்தகம் வகுப்பிலேயே கிடைக்கும்.",
      ("T", "8:55", "am"), ("M", "₹3,150")),
    R("tu07", "fact", None, "False ceiling அமைக்க ₹21,340 ஆகும், வேலை 9 முதல் 12 நாட்கள் எடுக்கும்; அதுவரை, அறையில் தூசி படியாமல் பொருட்களை மூடி வையுங்கள்.",
      ("M", "₹21,340"), ("R", "9 முதல் 12")),
    R("tu08", "fact", None, "Book fair-ல் உங்கள் stall பதிவானது, stall code BF 36 5128; அன்று காலை, நுழைவாயிலில் இந்த code-ஐச் சொல்லுங்கள்.",
      ("ID", "BF 36 5128")),
    R("tu09", "fact", None, "வாராந்திர காய்கறிப் பெட்டி ₹640, delivery ₹40 தனி; பணத்தைப் பெட்டியைப் பெறும்போது செலுத்தலாம்.",
      ("M", "₹640"), ("M", "₹40")),
    R("tu10", "fact", None, "Doctor-ன் video consultation இன்று இரவு 8:05 மணிக்கு நடக்கும்; அதற்கு முன், மருந்துச் சீட்டுகளையும் reports-ஐயும் எடுத்து வையுங்கள்.",
      ("T", "8:05", "pm")),
    R("tu11", "fact", None, "Mobile data-வுக்குச் சிறிய pack ₹89, பெரிய pack ₹219; நீங்கள் எதை எடுத்துக்கொள்ள விரும்புகிறீர்கள்?",
      ("M", "₹89"), ("M", "₹219")),
    R("tu12", "fact", None, "புதிய mini truck-ன் விலை ₹7.8 lakh; அதில் ₹1,30,000 முன்பணம், மீதி ஆறு மாதத்தில்; dealer அடுத்த செவ்வாய்க்கிழமை truck-ஐ ஒப்படைப்பார்.",
      ("M", "₹7.8 lakh"), ("M", "₹1,30,000")),
    R("tu13", "fact", None, "உங்கள் வாகனத்துக்கான e-challan ₹1,500; செலுத்தக் கடைசி தேதி 05/06/2027, தவறினால், வழக்கு பதிவாகும்.",
      ("M", "₹1,500"), ("D", "05/06/2027")),
    R("tu14", "fact", None, "விடுதி warden-ன் mobile number 99470 62815; இரவில் ஏதாவது அவசரம் என்றால், அவரை உடனே அழையுங்கள்.",
      ("PH", "99470 62815")),
    R("tu15", "fact", None, "உங்கள் நகை polish செய்ய ₹690 ஆகும், நாளை மதியம் 1:25 மணிக்கு கடையில் தயாராக இருக்கும்; எடுக்க வரும்போது, receipt-ஐக் கொண்டு வாருங்கள்.",
      ("M", "₹690"), ("T", "1:25", "pm")),
    R("tu16", "fact", None, "ரங்கோலிப் போட்டி 02/10/2027 அன்று, காலை 10:20 மணிக்கு; பங்கேற்பவர்கள் வண்ணப் பொடிகளைத் தாங்களே கொண்டு வர வேண்டும்.",
      ("D", "02/10/2027"), ("T", "10:20", "am")),
    R("tu01c", "control", "tu01", "புதுமனை புகுவிழாவுக்கு வரும் புரோகிதருக்கான தட்சிணை முடிவாகிவிட்டது, பூஜை அடுத்த மாதம், காலை நேரத்தில்; தேவையான பொருட்களின் பட்டியல் WhatsApp-ல் வரும்."),
    R("tu05c", "control", "tu05", "உங்கள் vehicle RC மாற்று விண்ணப்பம் ஏற்கப்பட்டது, request விவரம் SMS-ல் வரும்; புதிய RC அடுத்த மாதம் தபாலில் வரும்."),
    R("tu06c", "control", "tu06", "Spoken English வகுப்பில் இடம் உறுதியானது: திங்கள் காலை, ஒரு மாத வகுப்பு, புத்தகம் வகுப்பிலேயே கிடைக்கும்."),
    R("tu10c", "control", "tu10", "Doctor-ன் video consultation இன்று இரவு நடக்கும்; அதற்கு முன், மருந்துச் சீட்டுகளையும் reports-ஐயும் எடுத்து வையுங்கள்."),
    R("tu12c", "control", "tu12", "புதிய mini truck-ன் விலை முடிவாகிவிட்டது; அதில் முன்பணம் இப்போது, மீதி ஆறு மாதத்தில்; dealer அடுத்த செவ்வாய்க்கிழமை truck-ஐ ஒப்படைப்பார்."),
    R("tu16c", "control", "tu16", "ரங்கோலிப் போட்டி அடுத்த மாதம், காலை நேரத்தில்; பங்கேற்பவர்கள் வண்ணப் பொடிகளைத் தாங்களே கொண்டு வர வேண்டும்."),
]
HI_V20 = [
    R("hu01", "fact", None, "Grih pravesh ki pooja ke pandit ji ki dakshina ₹2,150 hai, pooja 18/07/2027 ko, subah ke samay; zaroori saamaan ki list WhatsApp par aayegi.",
      ("M", "₹2,150"), ("D", "18/07/2027")),
    R("hu02", "fact", None, "Mobile network ka technician kal dopahar 3:05 baje aapke ghar aayega; uske aane se pehle, router band kar dijiye.",
      ("T", "3:05", "pm")),
    R("hu03", "fact", None, "Aapke gold loan ka byaj ₹4,140 hai, bharne ki tarikh 24/09/2027; chook hone par, loan renew nahin hoga.",
      ("M", "₹4,140"), ("D", "24/09/2027")),
    R("hu04", "fact", None, "Bedroom ki khidki ka sheesha badalne ka kharcha ₹2,720 hoga, mistri kal badal dega; kaam hone par, purana sheesha le jayega.",
      ("M", "₹2,720")),
    R("hu05", "fact", None, "Aapki gaadi ke RC badalne ki arzi mil gayi hai, request number 816452; naya RC 26/05/2027 ko daak se aayega.",
      ("ID", "816452"), ("D", "26/05/2027")),
    R("hu06", "fact", None, "Spoken English class mein aapki jagah pakki ho gayi: subah 8:55 baje, ek mahine ki fee ₹3,150, kitaab class mein hi mil jayegi.",
      ("T", "8:55", "am"), ("M", "₹3,150")),
    R("hu07", "fact", None, "False ceiling lagwane mein ₹21,340 lagenge, kaam 9 se 12 din lega; tab tak, kamre ka saamaan dhak kar rakhiye.",
      ("M", "₹21,340"), ("R", "9 se 12")),
    R("hu08", "fact", None, "Book fair mein aapka stall darj ho gaya, stall code BF 36 5128 hai; us subah, pravesh dwaar par yeh code bata dijiye.",
      ("ID", "BF 36 5128")),
    R("hu09", "fact", None, "Saptahik sabzi ke dabbe ka daam ₹640 hai, delivery ₹40 alag; paise dabba lete samay de sakte hain.",
      ("M", "₹640"), ("M", "₹40")),
    R("hu10", "fact", None, "Doctor ka video consultation aaj raat 8:05 baje hoga; usse pehle, dawaai ki parchi aur reports nikaal kar rakhiye.",
      ("T", "8:05", "pm")),
    R("hu11", "fact", None, "Mobile data ka chhota pack ₹89 ka hai, bada pack ₹219 ka; aap kaun sa lena chahenge?",
      ("M", "₹89"), ("M", "₹219")),
    R("hu12", "fact", None, "Naye mini truck ka daam ₹7.8 lakh hai; usmein ₹1,30,000 advance, baaki chhah mahine mein; dealer agle mangalvaar ko truck de dega.",
      ("M", "₹7.8 lakh"), ("M", "₹1,30,000")),
    R("hu13", "fact", None, "Aapki gaadi ka e-challan ₹1,500 ka hai, bharne ki aakhri tarikh 05/06/2027; chook hone par, mukadma darj hoga.",
      ("M", "₹1,500"), ("D", "05/06/2027")),
    R("hu14", "fact", None, "Hostel warden ka mobile number 99470 62815 hai; raat ko koi zaroorat ho to, unhe turant phone kijiye.",
      ("PH", "99470 62815")),
    R("hu15", "fact", None, "Aapke gehne ki polish ka kharcha ₹690 hai, kal dopahar 1:25 baje dukaan par taiyar milega; lene aate samay, receipt saath laiye.",
      ("M", "₹690"), ("T", "1:25", "pm")),
    R("hu16", "fact", None, "Rangoli pratiyogita 02/10/2027 ko hai, subah 10:20 baje; bhaag lene waale apne rang khud laayen.",
      ("D", "02/10/2027"), ("T", "10:20", "am")),
    R("hu01c", "control", "hu01", "Grih pravesh ki pooja ke pandit ji ki dakshina tay ho gayi hai, pooja agle mahine, subah ke samay; zaroori saamaan ki list WhatsApp par aayegi."),
    R("hu05c", "control", "hu05", "Aapki gaadi ke RC badalne ki arzi mil gayi hai, request ki jankari SMS par aayegi; naya RC agle mahine daak se aayega."),
    R("hu06c", "control", "hu06", "Spoken English class mein aapki jagah pakki ho gayi: somvar subah, ek mahine ki class, kitaab class mein hi mil jayegi."),
    R("hu10c", "control", "hu10", "Doctor ka video consultation aaj raat hoga; usse pehle, dawaai ki parchi aur reports nikaal kar rakhiye."),
    R("hu12c", "control", "hu12", "Naye mini truck ka daam tay ho gaya hai; usmein advance abhi, baaki chhah mahine mein; dealer agle mangalvaar ko truck de dega."),
    R("hu16c", "control", "hu16", "Rangoli pratiyogita agle mahine hai, subah ke samay; bhaag lene waale apne rang khud laayen."),
]
_PAIRS20 = [("06", "11"), ("03", "14"), ("01", "13"), ("02", "15"), ("04", "08"), ("05", "16"), ("07", "10"), ("09", "12")]
TA_V20 += [MSG(f"tu_mid{n}", [f"tu{a}", f"tu{b}"]) for n, (a, b) in enumerate(_PAIRS20, 1)]
HI_V20 += [MSG(f"hu_mid{n}", [f"hu{a}", f"hu{b}"]) for n, (a, b) in enumerate(_PAIRS20, 1)]
register("ta_v20", TA_V20)
register("hi_v20", HI_V20)

# ================================================================================ v22: one comparison, 90 per language
# Three v21-sized blocks (slots 1-16, 17-32, 33-48; the slot kinds of v21 in each), new topics, numbers, dates and times:
# 48 replies with facts, 18 controls (slots 1, 5, 6, 10, 12, 16 of each block), 24 messages of two replies (the v21 pairs
# inside each block; every reply with facts in exactly one message).
_F22 = [
    # block A
    [("M", "₹1,060"), ("D", "03/04/2027")], [("T", "7:12", "am")], [("M", "₹3,460"), ("D", "14/05/2027")], [("M", "₹2,820")],
    [("ID", "462913"), ("D", "06/06/2027")], [("T", "4:43", "pm"), ("M", "₹4,770")], [("M", "₹16,000"), ("R", "6|10")], [("ID", "MR 52 7380")],
    [("M", "₹6,080"), ("M", "₹150")], [("T", "9:22", "pm")], [("M", "₹380"), ("M", "₹4,340")], [("M", "₹8.4 lakh"), ("M", "₹20,100")],
    [("M", "₹7,230"), ("D", "19/07/2027")], [("PH", "98430 27618")], [("M", "₹8,140"), ("T", "2:37", "pm")], [("D", "12/08/2027"), ("T", "10:17", "am")],
    # block B
    [("M", "₹1,210"), ("D", "09/04/2027")], [("T", "6:18", "am")], [("M", "₹3,670"), ("D", "17/05/2027")], [("M", "₹2,620")],
    [("ID", "538076"), ("D", "22/06/2027")], [("T", "5:32", "pm"), ("M", "₹4,950")], [("M", "₹22,700"), ("R", "3|9")], [("ID", "ZT 18 6043")],
    [("M", "₹6,520"), ("M", "₹300")], [("T", "8:27", "pm")], [("M", "₹620"), ("M", "₹5,760")], [("M", "₹1.8 lakh"), ("M", "₹46,200")],
    [("M", "₹7,630"), ("D", "24/07/2027")], [("PH", "97910 53284")], [("M", "₹8,410"), ("T", "12:12", "pm")], [("D", "06/08/2027"), ("T", "11:07", "am")],
    # block C
    [("M", "₹1,340"), ("D", "12/04/2027")], [("T", "8:17", "am")], [("M", "₹3,830"), ("D", "22/05/2027")], [("M", "₹2,680")],
    [("ID", "971240"), ("D", "03/06/2027")], [("T", "3:27", "pm"), ("M", "₹4,890")], [("M", "₹34,900"), ("R", "11|14")], [("ID", "KP 74 2951")],
    [("M", "₹6,690"), ("M", "₹810")], [("T", "10:42", "am")], [("M", "₹770"), ("M", "₹4,350")], [("M", "₹6.4 lakh"), ("M", "₹58,500")],
    [("M", "₹7,940"), ("D", "14/07/2027")], [("PH", "99620 48175")], [("M", "₹8,720"), ("T", "1:43", "pm")], [("D", "27/08/2027"), ("T", "9:07", "am")],
]
_CTRL22 = (1, 5, 6, 10, 12, 16)

# (reply, punctuation-matched control or None), slot by slot
_T22 = [
    ("கண் பரிசோதனைக்கும் கண்ணாடிக்கும் சேர்த்து ₹1,060 ஆகும், பரிசோதனை 03/04/2027 அன்று, காலை நேரத்தில்; பழைய கண்ணாடியை எடுத்து வாருங்கள்.",
     "கண் பரிசோதனைக்கும் கண்ணாடிக்கும் சேர்த்த கட்டணம் முடிவாகிவிட்டது, பரிசோதனை அடுத்த வாரம், காலை நேரத்தில்; பழைய கண்ணாடியை எடுத்து வாருங்கள்."),
    ("Painter நாளை காலை 7:12 மணிக்கு உங்கள் வீட்டுக்கு வருவார்; அவர் வருவதற்கு முன், சுவரில் உள்ள photo frame-களை இறக்கி வையுங்கள்.", None),
    ("உங்கள் yoga retreat booking-க்கு ₹3,460 செலுத்தியது பெறப்பட்டது, முகாம் 14/05/2027 அன்று தொடங்கும்; அன்று காலை, reception-ல் உங்கள் பெயரைச் சொல்லுங்கள்.", None),
    ("படுக்கை mattress-ஐ முழுவதும் சுத்தம் செய்ய ₹2,820 ஆகும், worker இரண்டு மணி நேரத்தில் முடித்துவிடுவார்; அதன் பிறகு, mattress-ஐ வெயிலில் காய வையுங்கள்.", None),
    ("உங்கள் ஆயுஷ்மான் card விண்ணப்பம் ஏற்கப்பட்டது, application number 462913; புதிய card 06/06/2027 அன்று தபாலில் வரும்.",
     "உங்கள் ஆயுஷ்மான் card விண்ணப்பம் ஏற்கப்பட்டது, application விவரம் SMS-ல் வரும்; புதிய card அடுத்த மாதம் தபாலில் வரும்."),
    ("Zumba வகுப்பில் உங்களுக்கு இடம் கிடைத்தது: மாலை 4:43 மணிக்கு, மூன்று மாத fees ₹4,770, உடற்பயிற்சி ஆடையை நீங்களே கொண்டு வர வேண்டும்.",
     "Zumba வகுப்பில் உங்களுக்கு இடம் கிடைத்தது: வார நாட்களில் மாலை, மூன்று மாத வகுப்பு, உடற்பயிற்சி ஆடையை நீங்களே கொண்டு வர வேண்டும்."),
    ("சமையலறை granite மேடை அமைக்க ₹16,000 ஆகும், வேலை 6 முதல் 10 நாட்கள் ஆகும்; அதுவரை, அடுப்பைப் பயன்படுத்த வேண்டாம்.", None),
    ("தியான முகாமுக்கு உங்கள் பதிவு உறுதியானது, registration code MR 52 7380; அன்று காலை, வாசலில் இந்த code-ஐக் காட்டுங்கள்.", None),
    ("மகனின் பிறந்தநாளுக்காகத் தேர்ந்தெடுத்த cycle ₹6,080, helmet ₹150; இரண்டையும் ஒரே bill-ல் showroom-லேயே வாங்கிக்கொள்ளலாம்.", None),
    ("உங்கள் railway station cab இன்று இரவு 9:22 மணிக்கு வாசலில் வரும்; அதற்கு முன், பெட்டிகளை வெளியே எடுத்து வையுங்கள்.",
     "உங்கள் railway station cab இன்று இரவு வாசலில் வரும்; அதற்கு முன், பெட்டிகளை வெளியே எடுத்து வையுங்கள்."),
    ("Tiffin-க்கு வார plan ₹380, மூன்று மாத plan ₹4,340; நீங்கள் எதைத் தேர்வு செய்ய விரும்புகிறீர்கள்?", None),
    ("திருமண catering-க்கு மொத்தம் ₹8.4 lakh ஆகும்; அதில் ₹20,100 முன்பணம், மீதி நிகழ்ச்சிக்கு முன்; caterer மாதிரி உணவை வெள்ளிக்கிழமை கொண்டு வருவார்.",
     "திருமண catering-க்கான செலவு முடிவாகிவிட்டது; அதில் முன்பணம் இப்போது, மீதி நிகழ்ச்சிக்கு முன்; caterer மாதிரி உணவை வெள்ளிக்கிழமை கொண்டு வருவார்."),
    ("உங்கள் education loan EMI ₹7,230; கடைசி தேதி 19/07/2027, அதற்குள் செலுத்தினால் கூடுதல் வட்டி இல்லை.", None),
    ("மருந்தகத்தின் delivery நபரின் mobile number 98430 27618; மருந்து வராவிட்டால், அவரை நேரடியாக அழையுங்கள்.", None),
    ("நீங்கள் ஆர்டர் செய்த photo frame ₹8,140, இன்று மதியம் 2:37 மணிக்கு studio-வில் தயாராக இருக்கும்; எடுக்க வரும்போது, bill-ஐக் காட்டுங்கள்.", None),
    ("பள்ளிகளுக்கிடையிலான quiz போட்டி 12/08/2027 அன்று, காலை 10:17 மணிக்கு; மாணவர்கள் அனைவரும் நேரத்துக்கு வர வேண்டும் என்று கேட்டுக்கொள்கிறோம்.",
     "பள்ளிகளுக்கிடையிலான quiz போட்டி அடுத்த மாதம், காலை நேரத்தில்; மாணவர்கள் அனைவரும் நேரத்துக்கு வர வேண்டும் என்று கேட்டுக்கொள்கிறோம்."),
    # block B
    ("Suit தைப்பதற்கான முன்பணம் ₹1,210, அளவு பார்க்கும் நாள் 09/04/2027, மாலை நேரத்தில்; பழைய shirt-ஐயும் கொண்டு வாருங்கள்.",
     "Suit தைப்பதற்கான முன்பணம் பெறப்பட்டது, அளவு பார்க்கும் நாள் அடுத்த வாரம், மாலை நேரத்தில்; பழைய shirt-ஐயும் கொண்டு வாருங்கள்."),
    ("Borewell தண்ணீர் சோதனைக்கு technician நாளை காலை 6:18 மணிக்கு வருவார்; அவர் வரும்போது, motor-ஐ நிறுத்தி வையுங்கள்.", None),
    ("பிறந்தநாள் விழாவுக்கான tent வாடகை ₹3,670, tent 17/05/2027 அன்று உங்கள் தெருவில் அமைக்கப்படும்; அன்று காலை, வேலையாட்கள் வந்துவிடுவார்கள்.", None),
    ("Geyser-ன் coil-ஐ மாற்ற ₹2,620 ஆகும், plumber நாளையே முடித்துவிடுவார்; வேலை முடிந்ததும், geyser-ஐச் சோதித்துக் காட்டுவார்.", None),
    ("மூத்த குடிமக்கள் card விண்ணப்பம் பதிவானது, application number 538076; card 22/06/2027 அன்று தயாராக இருக்கும்.",
     "மூத்த குடிமக்கள் card விண்ணப்பம் பதிவானது, application விவரம் SMS-ல் வரும்; card அடுத்த மாதம் தயாராக இருக்கும்."),
    ("Painting வகுப்பில் இடம் உறுதியானது: மாலை 5:32 மணிக்கு, இரண்டு மாத fees ₹4,950, வண்ணங்களை வகுப்பே தரும்.",
     "Painting வகுப்பில் இடம் உறுதியானது: வெள்ளிக்கிழமை மாலை, இரண்டு மாத வகுப்பு, வண்ணங்களை வகுப்பே தரும்."),
    ("மரத்தில் wardrobe செய்ய ₹22,700 ஆகும், வேலை 3 முதல் 9 நாட்கள் எடுக்கும்; அதுவரை, அறையின் ஒரு பக்கத்தை வெறுமையாக வையுங்கள்.", None),
    ("Drone workshop-க்கு உங்கள் பதிவு உறுதியானது, entry token ZT 18 6043; அன்று காலை, வாசலில் இந்த token-ஐக் காட்டுங்கள்.", None),
    ("மகளின் விடுதிக்குத் தேவையான இரும்புப் trunk ₹6,520, அதற்கான பூட்டு ₹300; இரண்டையும் சேர்த்து இன்றே ஆர்டர் செய்யலாம்.", None),
    ("Airport shuttle இன்று இரவு 8:27 மணிக்கு உங்கள் வீட்டு வாசலில் வரும்; அதற்கு முன், கடவுச்சீட்டை எடுத்து வைத்துக்கொள்ளுங்கள்.",
     "Airport shuttle இன்று இரவு உங்கள் வீட்டு வாசலில் வரும்; அதற்கு முன், கடவுச்சீட்டை எடுத்து வைத்துக்கொள்ளுங்கள்."),
    ("Cab pass-க்கு மாத plan ₹620, வருட plan ₹5,760; நீங்கள் எதைத் தேர்வு செய்ய விரும்புகிறீர்கள்?", None),
    ("புதிய Royal Enfield-ன் விலை ₹1.8 lakh; அதில் ₹46,200 முன்பணம், மீதி பன்னிரண்டு மாதத் தவணைகளில்; dealer சனிக்கிழமை வண்டியை ஒப்படைப்பார்.",
     "புதிய Royal Enfield-ன் விலை முடிவாகிவிட்டது; அதில் முன்பணம் இப்போது, மீதி பன்னிரண்டு மாதத் தவணைகளில்; dealer சனிக்கிழமை வண்டியை ஒப்படைப்பார்."),
    ("மகளின் school fees இரண்டாம் தவணை ₹7,630; கடைசி தேதி 24/07/2027, அதற்குள் செலுத்தினால் தாமதக் கட்டணம் இல்லை.", None),
    ("பள்ளி வாகன ஓட்டுநரின் mobile number 97910 53284; வாகனம் தாமதமானால், அவரை நேரடியாக அழையுங்கள்.", None),
    ("நீங்கள் ஆர்டர் செய்த dry fruits hamper ₹8,410, இன்று மதியம் 12:12 மணிக்கு கடையில் தயாராக இருக்கும்; எடுக்க வரும்போது, bill-ஐக் காட்டுங்கள்.", None),
    ("சுகாதார விழிப்புணர்வுக் கூட்டம் 06/08/2027 அன்று, காலை 11:07 மணிக்கு; எல்லா அண்டை வீட்டாரும் கலந்துகொள்ள வேண்டும் என்று அழைக்கிறோம்.",
     "சுகாதார விழிப்புணர்வுக் கூட்டம் அடுத்த மாதம், காலை நேரத்தில்; எல்லா அண்டை வீட்டாரும் கலந்துகொள்ள வேண்டும் என்று அழைக்கிறோம்."),
    # block C
    ("வயலின் மண் பரிசோதனைக்கு ₹1,340 ஆகும், அலுவலர் 12/04/2027 அன்று வருவார்; அன்று காலை, வயலின் வரைபடத்தை எடுத்து வையுங்கள்.",
     "வயலின் மண் பரிசோதனைக் கட்டணம் முடிவாகிவிட்டது, அலுவலர் அடுத்த வாரம் வருவார்; அன்று காலை, வயலின் வரைபடத்தை எடுத்து வையுங்கள்."),
    ("Internet fibre technician நாளை காலை 8:17 மணிக்கு வருவார்; அவர் வருவதற்கு முன், router இருக்கும் அறையைத் திறந்து வையுங்கள்.", None),
    ("வாடகை ஒப்பந்தப் புதுப்பிப்புக்கு ₹3,830 ஆகும், ஒப்பந்தம் 22/05/2027 அன்று பதிவாகும்; அன்று மாலை, வீட்டு உரிமையாளரும் வருவார்.", None),
    ("வாசல் gate-ஐ welding செய்து சரிசெய்ய ₹2,680 ஆகும், welder நாளை வந்துவிடுவார்; வேலை முடிந்ததும், புதிய பூட்டையும் பொருத்துவார்.", None),
    ("நில ஆவணக் கோரிக்கை பெறப்பட்டது, request number 971240; ஆவணம் 03/06/2027 அன்று அலுவலகத்தில் கிடைக்கும்.",
     "நில ஆவணக் கோரிக்கை பெறப்பட்டது, request விவரம் SMS-ல் வரும்; ஆவணம் அடுத்த மாதம் அலுவலகத்தில் கிடைக்கும்."),
    ("Cricket பயிற்சியில் மகனுக்கு இடம் கிடைத்தது: மதியம் 3:27 மணிக்கு, மூன்று மாத fees ₹4,890, bat-ஐ நீங்களே கொண்டு வர வேண்டும்.",
     "Cricket பயிற்சியில் மகனுக்கு இடம் கிடைத்தது: சனிக்கிழமை மதியம், மூன்று மாதப் பயிற்சி, bat-ஐ நீங்களே கொண்டு வர வேண்டும்."),
    ("கூரைக் கசிவைச் சரிசெய்ய ₹34,900 ஆகும், வேலை 11 முதல் 14 நாட்கள் நடக்கும்; அதுவரை, மேல் மாடியில் யாரும் தங்க வேண்டாம்.", None),
    ("Trekking permit-க்கு உங்கள் பதிவு உறுதியானது, permit code KP 74 2951; அன்று காலை, காவலர் சாவடியில் இந்த code-ஐக் காட்டுங்கள்.", None),
    ("மகளின் படிப்பு மேசை ₹6,690, நாற்காலி ₹810; இரண்டையும் சேர்த்து ஒரு வாரத்துக்குள் வீட்டுக்கு அனுப்புவோம்.", None),
    ("Ferry நாளை காலை 10:42 மணிக்கு துறைமுகத்தில் இருந்து புறப்படும்; அதற்கு முன், பயணச்சீட்டைச் சரிபார்த்துக்கொள்ளுங்கள்.",
     "Ferry நாளை காலை துறைமுகத்தில் இருந்து புறப்படும்; அதற்கு முன், பயணச்சீட்டைச் சரிபார்த்துக்கொள்ளுங்கள்."),
    ("விடுதி அறைக்கு இரவு வாடகை ₹770, வார வாடகை ₹4,350; நீங்கள் எதைத் தேர்வு செய்ய விரும்புகிறீர்கள்?", None),
    ("புதிய auto-rickshaw-வின் விலை ₹6.4 lakh; அதில் ₹58,500 முன்பணம், மீதி மூன்று ஆண்டுத் தவணைகளில்; dealer செவ்வாய்க்கிழமை auto-வை ஒப்படைப்பார்.",
     "புதிய auto-rickshaw-வின் விலை முடிவாகிவிட்டது; அதில் முன்பணம் இப்போது, மீதி மூன்று ஆண்டுத் தவணைகளில்; dealer செவ்வாய்க்கிழமை auto-வை ஒப்படைப்பார்."),
    ("உங்கள் club subscription ₹7,940; புதுப்பிக்கக் கடைசி தேதி 14/07/2027, தவறினால், உறுப்பினர் உரிமை நிறுத்தப்படும்.", None),
    ("கால்நடை மருத்துவரின் mobile number 99620 48175; மாடு உணவு உண்ணாவிட்டால், அவரை உடனே அழையுங்கள்.", None),
    ("நீங்கள் ஆர்டர் செய்த பட்டுச் சேலை ₹8,720, இன்று மதியம் 1:43 மணிக்கு கடையில் தயாராக இருக்கும்; எடுக்க வரும்போது, bill-ஐக் காட்டுங்கள்.", None),
    ("விவசாயிகள் கூட்டம் 27/08/2027 அன்று, காலை 9:07 மணிக்கு; எல்லா விவசாயிகளும் முன்கூட்டியே வர வேண்டும் என்று கேட்டுக்கொள்கிறோம்.",
     "விவசாயிகள் கூட்டம் அடுத்த மாதம், காலை நேரத்தில்; எல்லா விவசாயிகளும் முன்கூட்டியே வர வேண்டும் என்று கேட்டுக்கொள்கிறோம்."),
]
_H22 = [
    ("Aankhon ki jaanch aur chashme ka kul kharcha ₹1,060 hai, jaanch 03/04/2027 ko, subah ke samay; purana chashma saath laiye.",
     "Aankhon ki jaanch aur chashme ka kharcha tay ho gaya hai, jaanch agle hafte, subah ke samay; purana chashma saath laiye."),
    ("Painter kal subah 7:12 baje aapke ghar aayega; uske aane se pehle, deewar se photo frame utaar dijiye.", None),
    ("Aapke yoga retreat booking ke ₹3,460 mil gaye hain, retreat 14/05/2027 ko shuru hoga; us subah, reception par apna naam bataiye.", None),
    ("Bistar ke mattress ki poori safai ka kharcha ₹2,820 hoga, worker do ghante mein kaam kar dega; uske baad, mattress ko dhoop mein sukhne dijiye.", None),
    ("Aapke Ayushman card ki arzi mil gayi hai, application number 462913; naya card 06/06/2027 ko daak se aayega.",
     "Aapke Ayushman card ki arzi mil gayi hai, application ki jankari SMS par aayegi; naya card agle mahine daak se aayega."),
    ("Zumba class mein aapko jagah mil gayi: shaam 4:43 baje, teen mahine ki fee ₹4,770, exercise ke kapde aapko khud laane honge.",
     "Zumba class mein aapko jagah mil gayi: hafte ke din shaam, teen mahine ki class, exercise ke kapde aapko khud laane honge."),
    ("Kitchen ke granite platform mein ₹16,000 lagenge, kaam 6 se 10 din lega; tab tak, chulha istemaal mat kijiye.", None),
    ("Dhyaan shivir ke liye aapka registration pakka ho gaya, registration code MR 52 7380 hai; us subah, darwaaze par yeh code dikha dijiye.", None),
    ("Bete ke janmadin ke liye chuni gayi cycle ₹6,080 ki hai, helmet ₹150 ka; dono ek hi bill mein showroom se le sakte hain.", None),
    ("Aapki railway station cab aaj raat 9:22 baje gate par aayegi; usse pehle, saamaan bahar nikaal kar rakhiye.",
     "Aapki railway station cab aaj raat gate par aayegi; usse pehle, saamaan bahar nikaal kar rakhiye."),
    ("Tiffin ka hafte bhar ka plan ₹380 ka hai, teen mahine ka plan ₹4,340 ka; aap kaun sa plan chunna chahenge?", None),
    ("Shaadi ke catering ka kul kharcha ₹8.4 lakh hoga; usmein ₹20,100 advance, baaki samaroh se pehle; caterer shukravaar ko namoona khana le aayega.",
     "Shaadi ke catering ka kharcha tay ho gaya hai; usmein advance abhi, baaki samaroh se pehle; caterer shukravaar ko namoona khana le aayega."),
    ("Aapke education loan ki kist ₹7,230 hai, aakhri tarikh 19/07/2027; samay par bharne par, extra byaj nahin lagega.", None),
    ("Dawaai ki dukaan ke delivery wale ka mobile number 98430 27618 hai; dawaai na aaye to, unhe seedhe phone kijiye.", None),
    ("Aapka mangwaya hua photo frame ₹8,140 ka hai, aaj dopahar 2:37 baje studio par taiyar milega; lene aate samay, bill dikha dijiye.", None),
    ("Schools ki quiz pratiyogita 12/08/2027 ko hai, subah 10:17 baje; kripya sabhi vidyarthi samay par pahunchein.",
     "Schools ki quiz pratiyogita agle mahine hai, subah ke samay; kripya sabhi vidyarthi samay par pahunchein."),
    # block B
    ("Suit silwane ka advance ₹1,210 hai, naap ka din 09/04/2027, shaam ke samay; purani shirt bhi saath laiye.",
     "Suit silwane ka advance mil gaya hai, naap ka din agle hafte, shaam ke samay; purani shirt bhi saath laiye."),
    ("Borewell ke paani ki jaanch ke liye technician kal subah 6:18 baje aayega; uske aane par, motor band rakhiye.", None),
    ("Janmadin ki party ke tent ka kiraya ₹3,670 hai, tent 17/05/2027 ko aapki gali mein lagega; us subah, mazdoor aa jayenge.", None),
    ("Geyser ka coil badalne ka kharcha ₹2,620 hoga, plumber kal hi kaam kar dega; kaam hone par, geyser chalakar dikha dega.", None),
    ("Varishth nagrik card ki arzi darj ho gayi hai, application number 538076; card 22/06/2027 ko taiyar milega.",
     "Varishth nagrik card ki arzi darj ho gayi hai, application ki jankari SMS par aayegi; card agle mahine taiyar milega."),
    ("Painting class mein aapki jagah pakki ho gayi: shaam 5:32 baje, do mahine ki fee ₹4,950, rang class hi dega.",
     "Painting class mein aapki jagah pakki ho gayi: shukravaar shaam, do mahine ki class, rang class hi dega."),
    ("Lakdi ki almari banwane mein ₹22,700 lagenge, kaam 3 se 9 din lega; tab tak, kamre ka ek kona khaali rakhiye.", None),
    ("Drone workshop ke liye aapka registration pakka ho gaya, entry token ZT 18 6043 hai; us subah, gate par yeh token dikha dijiye.", None),
    ("Beti ke hostel ke liye lohe ka trunk ₹6,520 ka hai, uska tala ₹300 ka; dono aaj hi saath mangwa sakte hain.", None),
    ("Airport shuttle aaj raat 8:27 baje aapke ghar ke gate par aayegi; usse pehle, passport nikaal kar rakhiye.",
     "Airport shuttle aaj raat aapke ghar ke gate par aayegi; usse pehle, passport nikaal kar rakhiye."),
    ("Cab pass ka monthly plan ₹620 ka hai, saal bhar ka plan ₹5,760 ka; aap kaun sa plan lena chahenge?", None),
    ("Nayi Royal Enfield ka daam ₹1.8 lakh hai; usmein ₹46,200 advance, baaki barah mahine ki kiston mein; dealer shanivar ko gaadi de dega.",
     "Nayi Royal Enfield ka daam tay ho gaya hai; usmein advance abhi, baaki barah mahine ki kiston mein; dealer shanivar ko gaadi de dega."),
    ("Beti ki school fee ki doosri kist ₹7,630 hai, aakhri tarikh 24/07/2027; samay par bharne par, late fee nahin lagegi.", None),
    ("School van ke driver ka mobile number 97910 53284 hai; van late ho to, unhe seedhe phone kijiye.", None),
    ("Aapne jo dry fruits hamper mangwaya hai woh ₹8,410 ka hai, aaj dopahar 12:12 baje dukaan par taiyar milega; lene aate samay, bill dikha dijiye.", None),
    ("Swasthya jaagrukta sabha 06/08/2027 ko hai, subah 11:07 baje; kripya sabhi padosi zaroor aayein.",
     "Swasthya jaagrukta sabha agle mahine hai, subah ke samay; kripya sabhi padosi zaroor aayein."),
    # block C
    ("Khet ki mitti ki jaanch ka kharcha ₹1,340 hai, adhikari 12/04/2027 ko aayenge; us subah, khet ka naksha taiyar rakhiye.",
     "Khet ki mitti ki jaanch ka kharcha tay ho gaya hai, adhikari agle hafte aayenge; us subah, khet ka naksha taiyar rakhiye."),
    ("Internet fibre ka technician kal subah 8:17 baje aayega; uske aane se pehle, router wala kamra khol dijiye.", None),
    ("Kiraye ke agreement ke naveekaran ka kharcha ₹3,830 hai, agreement 22/05/2027 ko darj hoga; us shaam, makaan malik bhi aayenge.", None),
    ("Ghar ke gate ki welding ka kharcha ₹2,680 hoga, welder kal aa jayega; kaam hone par, naya tala bhi laga dega.", None),
    ("Zameen ke dastavez ki arzi mil gayi hai, request number 971240; dastavez 03/06/2027 ko office mein milega.",
     "Zameen ke dastavez ki arzi mil gayi hai, request ki jankari SMS par aayegi; dastavez agle mahine office mein milega."),
    ("Cricket coaching mein bete ko jagah mil gayi: dopahar 3:27 baje, teen mahine ki fee ₹4,890, bat aapko khud laana hoga.",
     "Cricket coaching mein bete ko jagah mil gayi: shanivar dopahar, teen mahine ki class, bat aapko khud laana hoga."),
    ("Chhat ke risaav ki marammat mein ₹34,900 lagenge, kaam 11 se 14 din chalega; tab tak, upar wali manzil par koi na ruke.", None),
    ("Trekking permit ke liye aapka registration pakka ho gaya, permit code KP 74 2951 hai; us subah, chowki par yeh code dikha dijiye.", None),
    ("Beti ki padhai ki mez ₹6,690 ki hai, kursi ₹810 ki; dono hafte ke andar ghar pahunch jayengi.", None),
    ("Ferry kal subah 10:42 baje ghat se chalegi; usse pehle, ticket ek baar dekh lijiye.",
     "Ferry kal subah ghat se chalegi; usse pehle, ticket ek baar dekh lijiye."),
    ("Kamre ka ek raat ka kiraya ₹770 hai, hafte bhar ka kiraya ₹4,350; aap kaun sa chunna chahenge?", None),
    ("Naye auto-rickshaw ka daam ₹6.4 lakh hai; usmein ₹58,500 advance, baaki teen saal ki kiston mein; dealer mangalvaar ko auto de dega.",
     "Naye auto-rickshaw ka daam tay ho gaya hai; usmein advance abhi, baaki teen saal ki kiston mein; dealer mangalvaar ko auto de dega."),
    ("Aapke club ki membership ₹7,940 ki hai, naveekaran ki aakhri tarikh 14/07/2027; chook hone par, sadasyata band ho jayegi.", None),
    ("Pashu doctor ka mobile number 99620 48175 hai; gaay khana na khaye to, unhe turant phone kijiye.", None),
    ("Aapki mangwayi reshmi saadi ₹8,720 ki hai, aaj dopahar 1:43 baje dukaan par taiyar milegi; lene aate samay, bill dikha dijiye.", None),
    ("Kisan sabha 27/08/2027 ko hai, subah 9:07 baje; kripya sabhi kisan pehle se aa jayein.",
     "Kisan sabha agle mahine hai, subah ke samay; kripya sabhi kisan pehle se aa jayein."),
]


def _v22(lang):
    pre, table = ("tv", _T22) if lang == "ta" else ("hv", _H22)
    assert len(table) == 48 == len(_F22)
    spec, ctl = [], []
    for n, ((text, ctext), facts) in enumerate(zip(table, _F22), 1):
        facts = [(f[0], f[1].replace("|", " முதல் " if lang == "ta" else " se ")) + f[2:] if f[0] == "R" else f for f in facts]
        spec.append(R(f"{pre}{n:02d}", "fact", None, text, *facts))
        if (n - 1) % 16 + 1 in _CTRL22:
            assert ctext, n
            ctl.append(R(f"{pre}{n:02d}c", "control", f"{pre}{n:02d}", ctext))
        else:
            assert ctext is None, n
    msgs, k = [], 0
    for b in range(3):
        for a, c in _PAIRS21:
            k += 1
            msgs.append(MSG(f"{pre}_mid{k}", [f"{pre}{16 * b + int(a):02d}", f"{pre}{16 * b + int(c):02d}"]))
    return spec + ctl + msgs


register("ta_v22", _v22("ta"))
register("hi_v22", _v22("hi"))

# first used by v17 and v18
HI_NEW.update({"aate": "आते", "aaye": "आए", "bachi": "बची", "bichhauna": "बिछौना", "chhaon": "छाँव", "daal": "डाल", "dabba": "डिब्बा",
               "doosra": "दूसरा", "kamre": "कमरे", "khabar": "ख़बर", "kharabi": "ख़राबी", "laut": "लौट", "lega": "लेगा", "pahunchte": "पहुँचते",
               "sukhne": "सूखने", "to": "तो", "unhe": "उन्हें", "aankh": "आँख", "aapne": "आपने", "aapse": "आपसे", "ab": "अब",
               "adhoora": "अधूरा", "agar": "अगर", "baare": "बारे", "batayega": "बताएगा", "bechne": "बेचने", "bhai": "भाई", "bhara": "भरा",
               "boond": "बूँद", "chahta": "चाहता", "chal": "चल", "chhapkar": "छपकर", "chhota": "छोटा", "chhutti": "छुट्टी", "chuki": "चुकी",
               "daale": "डाले", "daaliye": "डालिए", "dalwa": "डलवा", "dalwaya": "डलवाया", "dekhkar": "देखकर", "dikhana": "दिखाना",
               "dobara": "दोबारा", "hota": "होता", "humein": "हमें", "jaakar": "जाकर", "jalan": "जलन", "jis": "जिस", "kabhi": "कभी",
               "kitaabein": "किताबें", "kiya": "किया", "kyunki": "क्योंकि", "lag": "लग", "lautaa": "लौटा", "li": "ली", "mila": "मिला",
               "milna": "मिलना", "naagha": "नागा", "ne": "ने", "nikal": "निकल", "nikalna": "निकलना", "pada": "पड़ा", "pasand": "पसंद",
               "poochhna": "पूछना", "pul": "पुल", "rehne": "रहने", "roop": "रूप", "saamne": "सामने", "sambhaal": "सँभाल", "sauda": "सौदा",
               "sone": "सोने", "thi": "थी", "uthkar": "उठकर", "wajah": "वजह", "warna": "वरना"})
EN_EXTRA.update(["alumni", "box", "broadband", "carpet", "clean", "contractor", "geometry", "mail", "meet", "monthly", "notebooks", "orientation", "renovation", "shampoo", "stationery", "therapist", "worker", "yearly", "branch", "broker", "care", "coding", "confirmation", "dining", "drops", "eye", "free", "link", "main", "park", "pipeline", "place", "press", "printing", "seller", "showroom", "size", "trainer", "warehouse", "website"])

# first used by v19 and v20
HI_NEW.update({"baaltiyan": "बाल्टियाँ", "baith": "बैठ", "bartan": "बर्तन", "chhidakne": "छिड़कने", "darwaaze": "दरवाज़े", "dawa": "दवा",
               "deewar": "दीवार", "dukaandaar": "दुकानदार", "laayega": "लाएगा", "mithai": "मिठाई", "peene": "पीने", "saadi": "साड़ी",
               "tapakne": "टपकने", "bada": "बड़ा", "bhaag": "भाग", "chook": "चूक", "dabbe": "डिब्बे", "dakshina": "दक्षिणा", "dwaar": "द्वार",
               "grih": "गृह", "ji": "जी", "laayen": "लाएँ", "mangalvaar": "मंगलवार", "mukadma": "मुक़दमा", "pandit": "पंडित", "parchi": "पर्ची",
               "pooja": "पूजा", "pravesh": "प्रवेश", "rangoli": "रंगोली", "sabzi": "सब्ज़ी", "saptahik": "साप्ताहिक", "sheesha": "शीशा",
               "waale": "वाले"})
EN_EXTRA.update(["arangetram", "bracket", "conference", "delegate", "electric", "fall", "keyboard", "medical", "raju", "scooter", "shop", "sweet", "tanker", "workbook", "ceiling", "echallan", "english", "fair", "false", "list", "mini", "router", "spoken", "stall", "truck", "video", "warden"])

# first used by v22
HI_NEW.update({"aankhon": "आँखों", "almari": "अलमारी", "banwane": "बनवाने", "barah": "बारह", "bistar": "बिस्तर", "chalakar": "चलाकर",
               "chashme": "चश्मे", "chowki": "चौकी", "chuni": "चुनी", "dastavez": "दस्तावेज़", "dhoop": "धूप", "dhyaan": "ध्यान", "gaay": "गाय",
               "ghat": "घाट", "jaagrukta": "जागरूकता", "janmadin": "जन्मदिन", "jayein": "जाएँ", "jayengi": "जाएँगी", "kamra": "कमरा",
               "khaye": "खाए", "khol": "खोल", "kiraye": "किराये", "kisan": "किसान", "kona": "कोना", "kursi": "कुर्सी", "laane": "लाने",
               "lohe": "लोहे", "makaan": "मकान", "malik": "मालिक", "mangwa": "मँगवा", "mangwaya": "मँगवाया", "mangwayi": "मँगवाई",
               "mazdoor": "मज़दूर", "mez": "मेज़", "naap": "नाप", "nagrik": "नागरिक", "naksha": "नक़्शा", "namoona": "नमूना",
               "naveekaran": "नवीनीकरण", "padhai": "पढ़ाई", "padosi": "पड़ोसी", "pahunchein": "पहुँचें", "pashu": "पशु", "reshmi": "रेशमी",
               "risaav": "रिसाव", "ruke": "रुके", "sabha": "सभा", "sadasyata": "सदस्यता", "samaroh": "समारोह", "shivir": "शिविर",
               "silwane": "सिलवाने", "swasthya": "स्वास्थ्य", "tala": "ताला", "utaar": "उतार", "varishth": "वरिष्ठ", "vidyarthi": "विद्यार्थी",
               "zameen": "ज़मीन"})
EN_EXTRA.update(["agreement", "auto", "autorickshaw", "ayushman", "bat", "caterer", "catering", "club", "coil", "drone", "enfield", "exercise", "extra", "ferry", "fibre", "frame", "fruits", "granite", "hamper", "helmet", "mattress", "painter", "party", "permit", "photo", "railway", "retreat", "royal", "shirt", "shuttle", "studio", "tent", "trekking", "trunk", "welder", "welding", "zumba", "schools"])


HI_WORDS.update(HI_NEW)

if __name__ == "__main__":
    out, made = freeze(sys.argv[1])
    for r in made:
        print(r["id"], "|", r["expected"])
    print("wrote", out, len(made))
