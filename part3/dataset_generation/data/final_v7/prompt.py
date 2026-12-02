"""Tagging prompt v7a: prompt v5a + the approved conventions of the final tagger run (2026-11-28) + B-/I- span starts.

Built from v5a (`dataset_generation/data/tagging_v5/prompt.py`) by the exact edits in EDITS below (each must match once, so a change
to v5a fails loudly). Conventions: `docs/plans/final_tagger_conventions.md` (A1-A2, B1-B27, C1-C6). Context values (the five
subheads of `shared/tags_v7.py`) are NOT asked here: the value pass (`attr.py`) asks them per span with a closed list.

Answer format: `<index> <TAG> <lang>`, TAG = PLAIN, B-<CLASS> (first token of a fact) or I-<CLASS> (the next tokens of the same fact),
so two facts side by side stay two facts (B26). Labels stay absolute (hi / en / ta); the tagger's native/en is computed from the pair.
Stdlib only (loaded by path on the cluster).
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_generation.data.tagging_v5 import prompt as V5

VERSION = "v7a"
CLASSES = [t for t in V5.TAGS if t != "PLAIN"]
TAGS = V5.TAGS
LANGS = V5.LANGS

EDITS = [
    # ---- output format: B- / I-
    ("""1. TAG: what kind of thing the token is, so the speech system knows how to read it (a word, a name, an amount, a date, an ID read digit by digit, ...).""",
     """1. TAG: what kind of thing the token is, so the speech system knows how to read it (a word, a name, an amount, a date, an ID read digit by digit, ...), and where each fact starts."""),
    ("""<index> <TAG> <lang>
- index: the token's number. TAG: one of the 16 tags below, in capitals. lang: hi, en or ta.
- Every token of a multi-token fact gets the same TAG and the same lang ("₹2.5 lakh" → both MONEY hi; "4 se 7 baje" → all four RANGE hi).""",
     """<index> <TAG> <lang>
- index: the token's number. lang: hi, en or ta.
- TAG: PLAIN for a token outside every fact. For a fact: B-<CLASS> on its FIRST token and I-<CLASS> on each next token of the SAME fact, with CLASS one of the 15 fact classes below, in capitals ("₹2.5 lakh" → B-MONEY hi, I-MONEY hi; "4 se 7 baje" → B-RANGE hi, I-RANGE hi, I-RANGE hi, I-RANGE hi).
- Two facts side by side are two facts: each starts with B- ("5 Jan 10 AM" → B-DATETIME, I-DATETIME, B-DATETIME, I-DATETIME; "SBIN0001234 50100234567" → B-ID, B-ID).
- Every token of a multi-token fact gets the same CLASS and the same lang."""),
    ("""# The 16 tags
Decide in this order""", """# The 16 tags (PLAIN + 15 fact classes)
Decide in this order"""),
    # ---- RANGE: weekday ranges (B7), closing date / clock word (B8), FY years (B13)
    ("""  Two numbers side by side that mean "about X to Y" are one RANGE too: 20 30 rupaye (3 tokens) · 10 15 din (3 tokens).""",
     """  Two numbers side by side that mean "about X to Y" are one RANGE too: 20 30 rupaye (3 tokens) · 10 15 din (3 tokens).
  A range of weekdays is RANGE with lang en: Mon-Fri · Mon to Sat (3 tokens) · Sat-Sun. A single weekday is PLAIN.
  A date word or clock word that closes the range is INSIDE it: 5 se 10 tareekh (4 tokens) · 7 முதல் 8 மணிக்குள் (4 tokens) · 4 se 7 baje (4 tokens).
  A financial or assessment year is a RANGE of years after its short form: FY 2024-25 (FY = SHORT, 2024-25 = RANGE) · AY 2026-27."""),
    ("""  No: two different facts next to each other ("15 Nov ko 4:30 PM", "3 tickets ₹450") · dates with slashes (15/08/2025: DATETIME) · scores, ratios and dose patterns (3-1, 4.9/10, 1-0-1: SCORE).""",
     """  No: two different facts next to each other ("15 Nov ko 4:30 PM", "3 tickets ₹450") · dates with slashes (15/08/2025: DATETIME) · scores, ratios and dose patterns (3-1, 4.9/10, 1-0-1: SCORE) · a house or plot number with a slash (122/79: ID)."""),
    # ---- MONEY: salary words (B24), Nk (B12)
    ("""  A number with a scale word (lakh, crore, k, thousand, hazaar, லட்சம், கோடி) is MONEY when the sentence is about money, also with no currency mark: 2 lakh mil gaya · 25 lakh ka cover · 65k · 52 k refund · saade 3 lakh (3 tokens: the fraction word is inside).""",
     """  A number with a scale word (lakh, crore, k, thousand, hazaar, லட்சம், கோடி) is MONEY when the sentence is about money, also with no currency mark: 2 lakh mil gaya · 25 lakh ka cover · 65k · 52 k refund · saade 3 lakh (3 tokens: the fraction word is inside).
  A salary or package with LPA or Cr is MONEY: 12 LPA (2 tokens) · 18.5 LPA · 1.2 Cr (2 tokens).
  Nk is MONEY only with a currency mark or a money word around it: ₹5k · 5k ka cashback. A race or distance is MEASURE (5k run, 10k marathon); a count is CARDINAL (5k followers, 10k steps)."""),
    # ---- MEASURE: number word + unit (B9), h:mm durations (B11), mixed numbers (B19)
    ("""  A unit word with NO number right before it is PLAIN: har week · din mein · ek hafte · எத்தனை வருஷம் · per month.""",
     """  A number WORD right before a unit is inside the MEASURE: do din (2 tokens) · ek hafte (2 tokens) · பத்து min (2 tokens) · ஒரு மணி நேரம் (3 tokens) · teen ghante (2 tokens).
  A duration written as h:mm with an hours word is MEASURE: 2:30 ghante (2 tokens) · 1:30 மணி நேரம் (3 tokens).
  A mixed number with a unit is ONE MEASURE: 1 1/2 cup (3 tokens) · 2½ kg (2 tokens).
  A unit word with NO number (digits or a number word) right before it is PLAIN: har week · din mein · எத்தனை வருஷம் · per month · கி.மீ. alone.
  A number + ONE unit letter (25m, 25 m, 5k, 2L) is MEASURE when it measures something (metres, minutes, km, karat, litres); 2.5 L for a loan is lakh (MONEY) and 1M views is a count (CARDINAL)."""),
    # ---- DATETIME: day of month without a month (B2), FY24 (B13), '26
    ("""  A day of the month with its date word is DATETIME: 5 tareekh · 1ஆம் தேதி (2 tokens) · 5th of last month ("5th" only). An AM/PM word before a time is inside: மு.ப 10.30 · பி.ப 4 மணி.""",
     """  A day of the month with its date word is DATETIME: 5 tareekh · 1ஆம் தேதி (2 tokens) · 5th of last month ("5th" only). An AM/PM word before a time is inside: மு.ப 10.30 · பி.ப 4 மணி.
  A day of the month with NO month, followed by ko / tak / se / தேதி, is DATETIME, also with an ordinal ending: 20th ko · 5th tak · 1st se ("20th", "5th", "1st" only).
  A day/month written d/m with a date cue is DATETIME, not FRACTION: 1/3 tak · 5/8 ko · 15/8 se.
  A year with a short form glued or a two-digit year is DATETIME: FY24 · FY25 · '26 · Q3 is LETTERS (Q3 FY25 = LETTERS DATETIME)."""),
    # ---- PHONE: account / card numbers stay ID (B14)
    ("""  No: a 10-digit PNR, account or order number (ID) · OTP (ID).""",
     """  A 10-digit number or a 5+5 digit pair that is called, dialled or messaged is PHONE (98765 43210, 2 tokens).
  No: a 10-digit PNR, account, card or order number (ID) · OTP (ID)."""),
    # ---- ID: letter codes for seats (B21), house numbers (B20), document numbers (B22), extension (B15)
    ("""  No: the word that introduces it (PNR, OTP, order, account: LETTERS or PLAIN) · seat / platform / gate / floor / token numbers (CARDINAL).""",
     """  A seat, gate, coach, berth or platform code WITH a letter is ID: H7 · 35B · B3 · coach S4. With digits only it is CARDINAL (seat 23, gate 5).
  A house, plot or door number written with a slash is ID: 122/79 · H.No. 4/12 (4/12 only) · plot 158/95.
  A law or document number with letters or brackets is ID: Section 498A (498A only) · 3(1)(b). With digits only it is CARDINAL: Article 21 · Form 16 · Section 138.
  An extension number is ID after the SHORT ext.: ext. 204 (SHORT, ID).
  No: the word that introduces it (PNR, OTP, order, account: LETTERS or PLAIN) · seat / platform / gate / floor / token numbers with digits only (CARDINAL)."""),
    # ---- ORDINAL: day of the month (B2)
    ("""  No: a day inside a date ("5th Nov", "1ஆம் தேதி" are DATETIME) · "3 வது" with a space: 3 is CARDINAL, வது is PLAIN.""",
     """  No: a day inside a date ("5th Nov", "1ஆம் தேதி", "20th ko", "5th tak" are DATETIME) · "3 வது" with a space: 3 is CARDINAL, வது is PLAIN."""),
    # ---- FRACTION: shares only (B2)
    ("""  No: ½ kg (MEASURE) · 4.9/10, 56/100 scores (SCORE) · 15/08 (DATETIME).""",
     """  A fraction is a share or a part: 1/3 hissa · 3/4 bhaag.
  No: ½ kg (MEASURE) · 4.9/10, 56/100 scores (SCORE) · 15/08, 1/3 tak (DATETIME) · 122/79 house numbers (ID)."""),
    # ---- CARDINAL: BHK (B23)
    ("""  Yes: seat 23 · platform 4 · gate 5 · token 47 · floor 2 · 3 tickets · 2 tablets · 1.5 · -5 · press 1 · Class XII · Metformin 500 · Dolo 650""",
     """  Yes: seat 23 · platform 4 · gate 5 · token 47 · floor 2 · 3 tickets · 2 tablets · 1.5 · -5 · press 1 · Class XII · Metformin 500 · Dolo 650 · Article 21 · 2 BHK (2 = CARDINAL, BHK = LETTERS) · 3BHK (one token: CARDINAL)"""),
    # ---- LETTERS: Q3 (B13)
    ("""  The word ID / id itself is LETTERS ("UPI ID" = LETTERS LETTERS); the tag ID is only for the code.""",
     """  The word ID / id itself is LETTERS ("UPI ID" = LETTERS LETTERS); the tag ID is only for the code. A quarter Q1-Q4 is LETTERS."""),
    # ---- TITLE: only before a person's name (B3, B4)
    ("""  No: honorifics after a name (ji, sir, madam, anna, akka: PLAIN) · a title with no name after it ("Doctor se milein": PLAIN).""",
     """  A title is TITLE only directly before a person's name. Dr / Dr. with NO name after it is SHORT (said "doctor": "Dr. ne checkup kiya"); Dr meaning debit and Dr. meaning Drive are SHORT; St. (Street, Saint) is SHORT.
  No: honorifics after a name (ji, sir, madam, anna, akka: PLAIN) · a title word written in full with no name after it ("Doctor se milein": PLAIN)."""),
    # ---- SHORT: more short forms (B3, B13, B15)
    ("""· asap · FY (financial year) · COD (cash on delivery) ·""",
     """· asap · FY (financial year) · AY (assessment year) · COD (cash on delivery) · p.a. (per annum) · thx · ext. (extension) · min (minimum: "min 5 ka order") · Dr (debit) · Cr (credit, a bank entry; not a salary) · St. (Street / Saint) · Dr. (Drive) ·"""),
    # ---- NAME: persons only (B5, B6)
    ("""  No: titles (TITLE) · honorifics and words used as epithets for a person (thalaivar, king, boss, anna, bhai, sir: PLAIN) · characters and famous titles used as common words (superman: PLAIN) · places in any script (Kerala, கேரளா, சென்னை: PLAIN) · institutions (Lok Adalat: PLAIN) · places, companies, brands, products (PLAIN, or LETTERS if spoken letter by letter).""",
     """  NAME is a PERSON only. Institutions, streets, places, buildings, brands and works are PLAIN even when they contain a person's name: St. Joseph's College · Gandhi Nagar · Palm Grove · Sony.
  A common word that is also a name is PLAIN with the word's own lang when it is used as a word: abhi (now), khushi (happiness), zara (a bit), prasad (offering).
  No: titles (TITLE) · honorifics and words used as epithets for a person (thalaivar, king, boss, anna, bhai, sir: PLAIN) · characters and famous titles used as common words (superman: PLAIN) · places in any script (Kerala, கேரளா, சென்னை: PLAIN) · institutions (Lok Adalat: PLAIN) · places, companies, brands, products (PLAIN, or LETTERS if spoken letter by letter)."""),
    # ---- EMAIL: lone @ (B25)
    ("""  No: a web address without @ (ID).""",
     """  No: a web address without @ (ID) · a lone @ (PLAIN)."""),
    # ---- final checks
    ("""- One line per token, numbered exactly as given, no token skipped or merged.
- A fact's tokens all share one TAG and one lang.""",
     """- One line per token, numbered exactly as given, no token skipped or merged.
- Each fact starts with B-<CLASS>; its next tokens are I-<CLASS>; tokens outside facts are PLAIN. A fact's tokens all share one CLASS and one lang."""),
]

SYSTEM = V5.SYSTEM
for _old, _new in EDITS:
    assert SYSTEM.count(_old) == 1, f"v5a text changed, edit does not apply once: {_old[:80]!r}"
    SYSTEM = SYSTEM.replace(_old, _new)

FORMAT = "Answer with one line per token, in order: `<index> <TAG> <lang>` (TAG = PLAIN, B-<CLASS> or I-<CLASS>). Nothing else."


def _bio(gold):
    """v5a example gold (one class per token, runs = facts) -> PLAIN / B-X / I-X"""
    out = []
    for k, g in enumerate(gold):
        if g == "PLAIN": out.append("PLAIN")
        else: out.append(("I-" if k and gold[k - 1] == g else "B-") + g)
    return out


EXAMPLES = []
for _ex in V5.EXAMPLES:
    _e = dict(_ex); _e["gold"] = _bio(_ex["gold"])
    EXAMPLES.append(_e)

tokens_of, show, is_caps = V5.tokens_of, V5.show, V5.is_caps


def user_text(item):
    lines = "\n".join(f"{i}{'*' if is_caps(t) else ''} {show(t)}" for i, t in enumerate(item["tokens"], 1))
    return f"pair: {item['pair']}\nreply ({len(item['tokens'])} tokens):\n{lines}\n\n{FORMAT}"


def answer_text(item):
    return "\n".join(f"{i} {g} {l}" for i, (g, l) in enumerate(zip(item["gold"], item["lang"]), 1))


def build_messages(item, examples=EXAMPLES):
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in examples:
        msgs += [{"role": "user", "content": user_text(ex)}, {"role": "assistant", "content": answer_text(ex)}]
    msgs.append({"role": "user", "content": user_text(item)})
    return msgs


LINE = re.compile(r"^\s*[`*\-]*\s*(\d+)\s*\*?[.):]?\s+([BIbi]-)?([A-Za-z]+)\s+([A-Za-z]{2})\b")


def parse(text, n):
    """-> (spans [(i, j, CLASS)], tags (v16 leaf or PLAIN per token), langs, status ok | short | bad).
    A class token without B-/I- opens a fact unless the previous token has the same class (v5a reading). An I- after PLAIN or after
    another class opens a fact (counted as bad only if the class is unknown). A fact whose tokens disagree on lang -> status bad."""
    bio, cls, langs = [None] * n, [None] * n, [None] * n
    for line in text.splitlines():
        m = LINE.match(line)
        if not m: continue
        i = int(m.group(1)) - 1
        if not 0 <= i < n or cls[i] is not None: continue
        t, l = m.group(3).upper(), m.group(4).lower()
        if t not in TAGS or l not in LANGS: continue
        cls[i], langs[i], bio[i] = t, l, (m.group(2) or "").upper()[:1] or None
    if any(c is None for c in cls): return [], cls, langs, "short"
    spans = []
    for k in range(n):
        if cls[k] == "PLAIN": continue
        cont = (k > 0 and spans and spans[-1][1] == k and spans[-1][2] == cls[k]
                and (bio[k] == "I" or (bio[k] is None and cls[k - 1] == cls[k])))
        if cont: spans[-1][1] = k + 1
        else: spans.append([k, k + 1, cls[k]])
    status = "ok"
    for i, j, _c in spans:
        if len({langs[k] for k in range(i, j)}) > 1: status = "bad"
    return [tuple(s) for s in spans], cls, langs, status
