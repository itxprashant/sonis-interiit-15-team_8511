"""EBNF grammars for the escalation LLM (xgrammar): the reading of a span can only be spoken words.

    ebnf = build(tag, lang, pair)        # tag: tagger type or None (unsure); lang: "en"/"hi"/"ta" or None (unsure)

Every grammar is "word (space word)*" over word classes that cannot hold a digit or a symbol, so whatever the model
wants, nothing unreadable reaches the TTS. The grammar's *scripts* follow the reading language: ``en`` = Latin words
(capital letters on their own are spelled letters, "O T P"); ``hi`` = Devanagari words, or romanised words in lowercase
(the pipeline transliterates those, like any Hindi word); ``ta`` = Tamil likewise. ``lang=None`` allows the pair's
scripts. Numeric tags add the renderer's own number words (``frontend.common.reading``: EN_ONES, HI_NUM, ta_int ...) as
explicit alternatives, which is where the model lands when it copies the few-shot style; LETTERS allows spelled capitals,
letter names in the reading script, or a pronounced word (at most 8 words). The grammar does not try to encode App. B (that is the renderer's job for parsed spans): it is a safety net
with a bias, and MuRIL picks among the k samples afterwards.
"""
from __future__ import annotations

import functools
import re

NUMERIC = {"CARDINAL", "ORDINAL", "FRACTION", "MONEY", "MEASURE", "DATETIME", "RANGE"}
MAX_WORDS = 16
_ORD_N = tuple(range(1, 101)) + (200, 500, 1000)
_SAFE = re.compile(r"^[^\s\"\\\d]+$")

_CONN = {"en": "and of the to per point half quarter a an o'clock oh double triple percent rupees rupee paise dollars "
               "cents am pm hours minutes seconds year years month months day days week weeks hour minute second "
               "lakh lakhs crore crores thousand hundred million billion first second third fourth fifth sixth seventh "
               "eighth ninth tenth hundredth thousandth cent past quarters pounds euro euros night morning evening "
               "noon midnight Monday Tuesday Wednesday Thursday Friday Saturday Sunday minus plus by upon",
         "hi": "से तक और का की के में पर प्रति दशमलव पॉइंट आधा आधे साढ़े सवा पौने डेढ़ ढाई सौ हज़ार हजार लाख करोड़ "
               "रुपये रुपए रुपया पैसे प्रतिशत फ़ीसदी बजे बजकर मिनट घंटे घंटा सेकंड साल वर्ष महीने महीना दिन हफ़्ते "
               "हफ़्ता तारीख़ तारीख सुबह दोपहर शाम रात पहला पहली पहले दूसरा दूसरी दूसरे तीसरा तीसरी तीसरे चौथा चौथी "
               "चौथे वाँ वीं वें परसेंट डॉलर पाउंड यूरो बटा पाव माइनस ऋण प्लस सोमवार मंगलवार बुधवार गुरुवार "
               "शुक्रवार शनिवार रविवार",
         "ta": "முதல் வரை மற்றும் க்கு இல் க்கு புள்ளி அரை கால் முக்கால் நூறு ஆயிரம் லட்சம் கோடி ரூபாய் பைசா "
               "சதவீதம் மணி மணிக்கு நிமிடம் நிமிடங்கள் நொடி வருடம் ஆண்டு மாதம் நாள் நாட்கள் வாரம் காலை மதியம் "
               "மாலை இரவு முதலாவது இரண்டாவது மூன்றாவது ஆம் ஆவது மைனஸ் பிளஸ் திங்கள் செவ்வாய் புதன் வியாழன் வெள்ளி "
               "சனி ஞாயிறு டாலர்"}


def _words(ws):
    return sorted({w for w in ws if w and _SAFE.match(w)})


@functools.cache
def number_words(lang: str) -> tuple[str, ...]:
    """The renderer's number words of one language (every word that can occur in a cardinal, ordinal or time)."""
    from frontend.common.reading import namespace
    L = namespace()
    out = set()
    if lang == "en":
        out.update(L["EN_ONES"]); out.update(L["EN_TENS"]); out.update(L["EN_ORD_ONES"].values())
        out.update(L["en_ord"](n).split()[-1] for n in range(1, 32))
        out.update(w for n in range(100) for w in L["en_int"](n).split())
        out.update(L["EN_MONTH"] + L["EN_MON_ABBR"] + ["hundred", "thousand", "lakh", "crore", "million", "billion"])
        out.update(w for n in _ORD_N for w in L["en_ord"](n).split())
    elif lang == "hi":
        out.update(w for n in _ORD_N for w in str(L["_hi_ord"](n)).split())
        out.update(L["HI_NUM"]); out.update(L["HI_MONTH"]); out.update(L["HI_SCALE"].values())
        out.update(w for n in (100, 1000, 1500, 2500, 100000, 10000000, 2026) for w in L["hi_int"](n).split())
    elif lang == "ta":
        out.update(w for n in list(range(100)) + [100, 200, 1000, 2000, 100000, 10000000, 2026] for w in L["ta_int"](n).split())
        out.update(L["TA_MONTH"] + L["TA_DIGIT"] + L["TA_HOUR"] + L["TA_ARAI"])
        out.update(L["TA_HOUR_ALT"].values()); out.update(L["TA_ARAI_ALT"].values())
        out.update(w for n in _ORD_N for w in str(L["_ta_ord"](n)).split())
    return tuple(_words(out))


def _alt(name, words):
    return f"{name} ::= " + " | ".join(f'"{w}"' for w in words) + "\n"


def _seq(root, word, n=MAX_WORDS):
    """root ::= word (" " word)? ... nested n deep: at most n words, no leading/trailing space."""
    tail = ""
    for _ in range(n - 1):
        tail = f'(" " {word}{tail})?'
    return f"{root} ::= {word}{tail}\n"


def scripts_for(lang: str | None, pair: str) -> tuple[str, ...]:
    if lang in ("en", "hi", "ta"):
        return (lang,)
    return ("en", pair[:2]) if pair[:2] in ("hi", "ta") else ("en",)


def build(tag: str | None, lang: str | None, pair: str = "hi-en") -> str:
    """EBNF (xgrammar dialect) for one escalated span. ``tag`` None = type unknown."""
    scripts = scripts_for(lang, pair)
    rules = ["latin_lower ::= [a-z]+\n", "latin_cap ::= [A-Z][a-z]+\n", "letter ::= [A-Z]\n",
             "deva ::= [\\u0900-\\u0965\\u0970-\\u097F]+\n",         # the block minus its digits ०-९
             "tamil ::= [\\u0B80-\\u0BE5\\u0BF0-\\u0BFF]+\n"]        # minus ௦-௯
    alts = []
    if tag == "LETTERS":
        # spelled capitals (O T P), letter names in the reading script (जी एस टी, ஓ டி பி; at most 8 words), or one
        # pronounced word (NASA, sim). Letters and words do not mix, so "O T P hai" cannot carry context along.
        rules.append(_seq("spelled", "letter", 8))
        alts = ["spelled"]
        for sc in scripts:
            if sc == "en":
                alts += ["latin_cap", "latin_lower"]
            else:
                name = {"hi": "deva", "ta": "tamil"}[sc]
                rules.append(_seq(f"{name}_spelled", name, 8))
                alts += [f"{name}_spelled", "latin_lower"]
        return "".join(rules) + "root ::= " + " | ".join(dict.fromkeys(alts)) + "\n"
    for s in scripts:
        if tag in NUMERIC or tag is None:
            rules.append(_alt(f"num_{s}", number_words(s) + tuple(_words(_CONN[s].split()))))
            alts.append(f"num_{s}")
        if s == "en":
            alts += ["latin_lower", "latin_cap", "letter"]
        elif s == "hi":
            alts += ["deva", "latin_lower"]
        elif s == "ta":
            alts += ["tamil", "latin_lower"]
    seen = []
    for a in alts:
        if a not in seen:
            seen.append(a)
    rules.append("word ::= " + " | ".join(seen) + "\n")
    rules.append(_seq("root", "word"))
    return "".join(rules)


def choice_grammar(choices: list[str]) -> str:
    """EBNF allowing exactly these readings (code-made: see ``choices.py``)."""
    quoted = ('"' + c.replace("\\", "\\\\").replace('"', '\\"') + '"' for c in choices)
    return "root ::= " + " | ".join(quoted) + "\n"


def _options(choices) -> str:
    return "(" + " | ".join('"' + c.replace("\\", "\\\\").replace('"', '\\"') + '"' for c in choices) + ")"


# what a symbol between two numbers of an unparsed span may be said as (or nothing): a closed list, so a slot cannot
# carry a number, a currency or a piece of the sentence (the first run filled free slots with "रुपये रुपये।" and "twelve")
JOINERS = {"en": ["to", "by", "plus", "minus", "equals", "per", "or", "and", "is to", "not out", "out of", "into",
                  "times", "point", "number", "slash", "dash", "star", "colon", "at", "for", "in", "degrees", "percent",
                  "less than", "more than"],
           "hi": ["से", "बाई", "प्लस", "माइनस", "बराबर", "प्रति", "या", "और", "अनुपात", "नॉट आउट", "में से", "गुणा",
                  "नंबर", "स्लैश", "डैश", "स्टार", "पर", "डिग्री", "प्रतिशत"],
           "ta": ["முதல்", "பை", "பிளஸ்", "மைனஸ்", "சமம்", "அல்லது", "மற்றும்", "நாட் அவுட்", "பெருக்கல்",
                  "நம்பர்", "ஸ்லாஷ்", "டேஷ்", "ஸ்டார்", "டிகிரி", "சதவீதம்"]}
GLUED = {"ta": ["க்கு", "ல"]}     # Tamil endings written onto the number before them: மூன்றுக்கு இரண்டு (3:2), 2004ல


def template_grammar(parts, pair: str) -> str:
    """EBNF for a span read piece by piece (``choices.Template``): listed readings for the digit groups, free words between."""
    scripts = scripts_for(None, pair)
    rules = "latin_lower ::= [a-z]+\nlatin_cap ::= [A-Z][a-z]+\nletter ::= [A-Z]\n"
    rules += "deva ::= [\\u0900-\\u0963\\u0970-\\u097F]+\ntamil ::= [\\u0B80-\\u0BE5\\u0BF0-\\u0BFF]+\n"   # no digits, no danda
    rules += "word ::= latin_lower | latin_cap | letter" + "".join(f" | { {'hi': 'deva', 'ta': 'tamil'}[x]}" for x in scripts if x != "en") + "\n"
    rules += "join ::= " + _options([j for x in scripts for j in JOINERS[x]]) + "\n"
    glued = [g for x in scripts for g in GLUED.get(x, [])]
    if glued:
        rules += "glued ::= " + _options(glued) + "\n"
    body, first = "", True
    for i, part in enumerate(parts):
        if isinstance(part, tuple) and len(part) > 2:                    # a symbol: a joining word of the list, or nothing
            body += ' (join " ")?' if first else (' (" " join | glued)?' if glued else ' (" " join)?')
            continue
        if isinstance(part, tuple):
            rules += _seq(f"free{i}", "word", part[1])
            term = f"free{i}"
            if glued and i and isinstance(parts[i - 1], list):           # 9ku: the word may be an ending on the number
                body += f' (" " {term} | glued)'
                continue
        else:
            term = _options(part)
        body += f" {term}" if first else f' " " {term}'
        first = False
    return rules + "root ::=" + body + "\n"


def ebnf_for(req: dict, kinds=None) -> str:
    """The grammar of one request: its code-made readings when it has them, else the one for its type and language.
    ``kinds``: the answer starts with a line holding one of these labels (what the span is), then the reading."""
    if req.get("template"):
        g = template_grammar(req["template"], req["pair"])
    else:
        g = choice_grammar(req["choices"]) if req.get("choices") else build(req.get("tag"), req.get("lang"), req["pair"])
    if kinds:
        g = g.replace("root ::=", "reading ::=", 1) + "root ::= " + _options(kinds) + ' "\\n" reading\n'
    return g


def xlit_ebnf(lang: str, max_words: int = 2) -> str:
    """EBNF allowing 1 to ``max_words`` words strictly in the target native script (for transliteration fallback)."""
    if lang == "hi":
        return "native ::= [\\u0900-\\u0963\\u0970-\\u097F]+\n" + _seq("root", "native", max_words)
    if lang == "ta":
        return "native ::= [\\u0B80-\\u0BE5\\u0BF0-\\u0BFF]+\n" + _seq("root", "native", max_words)
    raise ValueError(f"xlit_ebnf: unsupported lang {lang!r}")


def leaks(reading: str) -> bool:
    """True if a reading still holds a digit or a symbol the TTS cannot say (the invariant the grammar enforces)."""
    return re.search(r"[0-9०-९௦-௯₹$€£%@#&+=/\\*_<>|~^]", reading) is not None
