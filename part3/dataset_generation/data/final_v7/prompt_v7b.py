"""Tagging prompt v7b = v7a + the endterm fixes (docs/plans/endterm_tagger_renderer_fixes.md, Stage 2: #1 #2 #4 #5 #6 #9).

Built from v7a (`prompt.py`) by the exact edits in EDITS below (each must match once, so a change to v7a fails loudly). What changes:
NAME = any proper noun (#9; product numbers keep their own class); a bare mixed number is one FRACTION (#1); a 4-5 digit count is
CARDINAL, an ID only with an ID word or a leading zero (#2); a clock time written h.mm next to a time cue is DATETIME (#4);
Bhojpuri `आ` between two numbers is "and", not a RANGE (#5); Bhojpuri function words are PLAIN (#6). The output format, the examples,
the parser and the value pass are v7a's (label.py `--prompt v7b` swaps only the tag-pass system text).
Stdlib only (loaded by path on the cluster).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_generation.data.final_v7 import prompt as V7A

VERSION = "v7b"
CLASSES, TAGS, LANGS = V7A.CLASSES, V7A.TAGS, V7A.LANGS

EDITS = [
    # ---- NAME = any proper noun (#9)
    ("""NAME: a person's given name, surname or nickname, in any script. Every token of a full name is NAME.""",
     """NAME: a proper noun, in any script: the name of a person (given name, surname, nickname), a place, an organisation, a brand, an app, a product or a work (film, book, song, series). Every token of a full name is NAME."""),
    ("""  NAME is a PERSON only. Institutions, streets, places, buildings, brands and works are PLAIN even when they contain a person's name: St. Joseph's College · Gandhi Nagar · Palm Grove · Sony.
  A common word that is also a name is PLAIN with the word's own lang when it is used as a word: abhi (now), khushi (happiness), zara (a bit), prasad (offering).
  No: titles (TITLE) · honorifics and words used as epithets for a person (thalaivar, king, boss, anna, bhai, sir: PLAIN) · characters and famous titles used as common words (superman: PLAIN) · places in any script (Kerala, கேரளா, சென்னை: PLAIN) · institutions (Lok Adalat: PLAIN) · places, companies, brands, products (PLAIN, or LETTERS if spoken letter by letter).""",
     """  Any proper noun is NAME, whatever the nationality or the script: Ingrid · Takeshi Yamamoto · Kyoto · Chennai · கேரளா · Lok Adalat · Infosys · Swiggy · Paytm · Amul · WhatsApp · Dolo · Galaxy · Baahubali. A multi-word proper noun is all NAME: Tata Motors · New Delhi · St. Joseph's College · Gandhi Nagar.
  A number inside a product name keeps its own class and is not part of the NAME: iPhone 15 (NAME, then the number as its own fact) · Galaxy S24 · Dolo 650 (NAME, CARDINAL).
  An organisation said as a word is NAME (ISRO, NASA, AIIMS); a name spelled letter by letter stays LETTERS (SBI, HDFC, UPI, ATM).
  A common word that is also a name is PLAIN with the word's own lang when it is used as a word: abhi (now), khushi (happiness), zara (a bit), prasad (offering), asha (hope), apple (the fruit). Days, months, festivals (Diwali, Pongal), languages (Hindi, Tamil) and nationalities (Indian, Tamilian) are PLAIN.
  Bhojpuri function words are PLAIN, never NAME: रउआ · रउरा · हमनी · तोहनी · आजु · काल्हु · बा · गइल · आइल · ओकर · कहवाँ.
  No: titles (TITLE) · honorifics and words used as epithets for a person (thalaivar, king, boss, anna, bhai, sir: PLAIN) · characters and famous titles used as common words (superman: PLAIN) · a generic word for a kind of place or thing (hospital, bank, station, school: PLAIN) · a code or number (ID, CARDINAL)."""),
    ("""  No: capitals SPOKEN as a word (PIN, PAN, SIM, NEFT, NASA, ISRO, AIIMS, Paytm, Swiggy: PLAIN, also when a code follows: PAN ABCPS1234F = PLAIN ID)""",
     """  No: capitals SPOKEN as a word (PIN, PAN, SIM, NEFT: PLAIN, also when a code follows: PAN ABCPS1234F = PLAIN ID; names such as NASA, ISRO, Paytm, Swiggy are NAME)"""),
    ("""PLAIN: every other token: words in any language or script, punctuation, emoji, honorifics, places, brands, number words written in letters, and suffix tokens.
  Yes: aapka · hai · account · உங்க · pannunga · ji · sir · Chennai · Paytm · Swiggy · PIN · subah · ek ·""",
     """PLAIN: every other token: words in any language or script, punctuation, emoji, honorifics, number words written in letters, and suffix tokens. Proper nouns are NAME, not PLAIN.
  Yes: aapka · hai · account · உங்க · pannunga · ji · sir · PIN · subah · ek ·"""),
    ("""(a model name like iPhone15 is PLAIN).""", """(a model name glued to its number, like iPhone15, is one NAME)."""),
    ("""- NAME → the reply's native language: hi in hi-en, ta in ta-en.""",
     """- NAME → hi in hi-en and ta in ta-en for an Indian name or place said in the reply's own language (Meera, Chennai, கார்த்திக்); en for an English brand, product, app or organisation and for a foreign name (Swiggy, WhatsApp, Ingrid, Tokyo)."""),
    # ---- mixed fraction (#1)
    ("""  A fraction is a share or a part: 1/3 hissa · 3/4 bhaag.""",
     """  A fraction is a share or a part: 1/3 hissa · 3/4 bhaag.
  A bare mixed number (a whole number, then a fraction, no unit) is ONE FRACTION: 3 1/2 (2 tokens) · 2 3/4 roti (2 tokens) · 1 1/4 hissa (2 tokens). With a unit it is ONE MEASURE (above)."""),
    # ---- count vs ID (#2)
    ("""· Article 21 · 2 BHK (2 = CARDINAL, BHK = LETTERS) · 3BHK (one token: CARDINAL)""",
     """· Article 21 · 2 BHK (2 = CARDINAL, BHK = LETTERS) · 3BHK (one token: CARDINAL)
  A 4-5 digit number that counts people or things is CARDINAL: 12000 log · 2500 farmers · 1,250 students · 4500 यात्री · கூடுதல் 3000 பேர் · kul 15000 votes · total 8500 · 15000 members. It is an ID only with an ID word before it (order, OTP, PIN, booking, ticket, ref, ID, number) or with a leading zero (0042): order 48213 (ID) · OTP 4821 (ID) · PIN 560001 (ID)."""),
    # ---- dotted clock (#4)
    ("""  A year with a short form glued or a two-digit year is DATETIME: FY24 · FY25 · '26 · Q3 is LETTERS (Q3 FY25 = LETTERS DATETIME).""",
     """  A year with a short form glued or a two-digit year is DATETIME: FY24 · FY25 · '26 · Q3 is LETTERS (Q3 FY25 = LETTERS DATETIME).
  A clock time written with a dot, h.mm (mm up to 59), next to a time cue (baje, बजे, AM / PM, subah, shaam, सुबह, शाम, மணி, காலை, மாலை) is DATETIME: 2.45 baje · 9.30 am · शाम 6.15 · காலை 7.45 மணி. The same shape with a unit, a currency mark, a percent sign or a rating word is a decimal, not a time: 2.45 kg (MEASURE) · ₹2.45 (MONEY) · 7.45% (MEASURE) · rating 4.5 (SCORE or CARDINAL, never DATETIME)."""),
    # ---- and between numbers (#5)
    ("""  A financial or assessment year is a RANGE of years after its short form: FY 2024-25 (FY = SHORT, 2024-25 = RANGE) · AY 2026-27.""",
     """  A financial or assessment year is a RANGE of years after its short form: FY 2024-25 (FY = SHORT, 2024-25 = RANGE) · AY 2026-27.
  "and" between two quantities (aur, और, and, மற்றும், Bhojpuri आ) joins TWO facts, not one RANGE: 20 aur 30 kg (two MEASURE) · 5 और 7 बजे (two facts) · 20 आ 6.7 लीटर (two facts, आ is PLAIN). Only a range word (se, से, to, முதல், tak, a dash) makes a RANGE."""),
]

SYSTEM = V7A.SYSTEM
for _old, _new in EDITS:
    assert SYSTEM.count(_old) == 1, f"v7a text changed, edit does not apply once: {_old[:80]!r}"
    SYSTEM = SYSTEM.replace(_old, _new)

EXAMPLES, FORMAT = V7A.EXAMPLES, V7A.FORMAT
parse, tokens_of, show, is_caps = V7A.parse, V7A.tokens_of, V7A.show, V7A.is_caps
user_text, answer_text = V7A.user_text, V7A.answer_text


def build_messages(item, examples=EXAMPLES):
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in examples:
        msgs += [{"role": "user", "content": user_text(ex)}, {"role": "assistant", "content": answer_text(ex)}]
    msgs.append({"role": "user", "content": user_text(item)})
    return msgs
