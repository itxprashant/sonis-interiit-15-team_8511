"""Tagging prompt v7c = v7b + the C2 conventions (docs/plans/endterm_tagger_renderer_fixes.md, C1 regression result -> C2 mix).

Built from v7b (`prompt_v7b.py`) by the exact edits in EDITS below (each must match once, so a change to v7b fails loudly). What changes:
- product / model convention: brand or series = NAME; the model number is its own fact (digits only = CARDINAL, letters glued to digits =
  ID); never MONEY / MEASURE without a currency mark or a unit word; NAME lang en for non-Indian brands, hi / ta for Indian names and places;
- Unicode math: vulgar fractions alone = FRACTION, with a unit = MEASURE, glued mixed (2½) = one span, fraction slash = slash, superscript
  units (m², ft²) inside MEASURE, degrees in MEASURE, comparison / math signs (>= <= != ~= +- / x =) are their own PLAIN token and the
  number next to them keeps its class;
- homograph rule: a romanised Hindi / Tamil word is PLAIN with lang hi / ta even when an English word is spelled the same (tab = then,
  to, do, main, me, hi, par ...); never SHORT / LETTERS / NAME.
Output format, examples, parser and value pass are v7a's (label.py `--prompt v7c`). This prompt is not free of the held-out regression
vocabulary (tagger/tests/regress/heldout_vocab.json): its SYSTEM text names 14 held-out items (o'clock, dozen from v7a; Ingrid, Takeshi,
Kyoto, Amul, तोहनी, कहवाँ from v7b; ⅖ ⅗ ⅘ ⅚, km², m³ from the v7c edits), checked 30 Nov. Stdlib only (loaded by path on the cluster).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_generation.data.final_v7 import prompt as V7A
from dataset_generation.data.final_v7 import prompt_v7b as V7B

VERSION = "v7c"
CLASSES, TAGS, LANGS = V7A.CLASSES, V7A.TAGS, V7A.LANGS

EDITS = [
    # ---- product / model convention
    ("""  A number inside a product name keeps its own class and is not part of the NAME: iPhone 15 (NAME, then the number as its own fact) · Galaxy S24 · Dolo 650 (NAME, CARDINAL).""",
     """  Products and models: the brand or series is NAME and the model number after it is its own fact. Digits only = CARDINAL: iPhone 15 · Pixel 8 · Redmi Note 13 (Redmi Note = NAME, 13 = CARDINAL) · Dolo 650 · Crocin 500. Letters glued to digits = ID: Galaxy S24 (S24 = ID) · A54 · M14 · Mi 11X. A series or suffix word is NAME too: Pro · Pro+ · Max · Ultra · Plus · Lite (13 Pro+ = CARDINAL, NAME). A model or strength number is NEVER MONEY or MEASURE unless a currency mark or a unit word is written with it: Crocin 500 (NAME, CARDINAL) · Crocin 500 mg (NAME, MEASURE) · Crocin ₹500 (NAME, MONEY) · 10 Crocin tablets (CARDINAL) · iPhone 15 ka price ₹79,900 (NAME, CARDINAL, MONEY)."""),
    ("""- NAME → hi in hi-en and ta in ta-en for an Indian name or place said in the reply's own language (Meera, Chennai, கார்த்திக்); en for an English brand, product, app or organisation and for a foreign name (Swiggy, WhatsApp, Ingrid, Tokyo).""",
     """- NAME → hi in hi-en and ta in ta-en for an Indian name or place said in the reply's own language (Meera, Chennai, கார்த்திக்); en for an English brand, product, app or organisation and for a foreign name (Swiggy, WhatsApp, Ingrid, Tokyo). Every non-Indian brand, series or product name is en whatever the sentence around it (Samsung, iPhone, Pixel, Galaxy, Sony: en); only a name of Indian origin said in the reply's language is hi / ta (Tata, Meera, Chennai). One name has one lang: both tokens of "Redmi Note" are en."""),
    # ---- Unicode math: fractions
    ("""  No: ½ kg (MEASURE) · 4.9/10, 56/100 scores (SCORE) · 15/08, 1/3 tak (DATETIME) · 122/79 house numbers (ID).""",
     """  Unicode fractions ½ ⅓ ⅔ ¼ ¾ ⅕ ⅖ ⅗ ⅘ ⅙ ⅚ ⅛ ⅜ ⅝ ⅞ follow the same rules as 1/2, whichever of them it is: alone = FRACTION (one token: ⅜ · ⅞ · ⅔); glued to a whole number it is ONE FRACTION token (2½ · 1⅓) and with a space it is one FRACTION of 2 tokens (2 ½); with a unit it is ONE MEASURE (½ kg · 2⅓ cup · ⅛ tsp). The fraction slash ⁄ is a slash: 1⁄2 · 3⁄4 are FRACTION like 1/2 · 3/4.
  No: ½ kg (MEASURE) · 4.9/10, 56/100 scores (SCORE) · 15/08, 1/3 tak (DATETIME) · 122/79 house numbers (ID)."""),
    # ---- Unicode math: units and degrees
    ("""  A mixed number with a unit is ONE MEASURE: 1 1/2 cup (3 tokens) · 2½ kg (2 tokens).""",
     """  A mixed number with a unit is ONE MEASURE: 1 1/2 cup (3 tokens) · 2½ kg (2 tokens).
  A superscript unit is part of the unit, inside the MEASURE: 1200 ft² (2 tokens) · 25m² (1 token) · 850 sq ft · 3 m³ · 10 km². Degrees are MEASURE: 25°C · 25 °C (2 tokens) · 98.6°F · 90° (a turn or an angle).
  A comparison or math sign (≥ ≤ ≠ ≈ ± ÷ × = < > +) written as its own token is PLAIN, and the number next to it keeps its own class: ≥ 18 (sign PLAIN, 18 CARDINAL) · ≤ ₹500 (PLAIN, MONEY) · ≈ 2.5 km (PLAIN, MEASURE) · ± 5% (PLAIN, MEASURE) · ≠ 0 (PLAIN, CARDINAL) · 2 × 3 = 6 (five tokens: 2, 3 and 6 are CARDINAL; × and = are PLAIN). A sign written WITHOUT a space is one token with the number and that token takes the number's class: ≥18 (one CARDINAL token) · ≤₹5,000 (one MONEY token) · ≠0 (CARDINAL) · ±2 kg (2 tokens, ONE MEASURE span) · ≈7% (one MEASURE token). The sign never makes a RANGE or a SCORE."""),
    # ---- homographs
    ("""- Collisions are decided by meaning: hi-en "the" = थे (hi), "main" = मैं/में (hi), "to" = तो (hi), "bas" = बस (hi), "par" = पर (hi), "is" = इस (hi), "me" = में (hi); but "the bus", "main road", "go to" are en.""",
     """- Collisions are decided by meaning: hi-en "the" = थे (hi), "main" = मैं/में (hi), "to" = तो (hi), "bas" = बस (hi), "par" = पर (hi), "is" = इस (hi), "me" = में (hi); but "the bus", "main road", "go to" are en.
- A romanised Hindi or Tamil word is PLAIN with lang hi / ta even when an English word is spelled the same: tab (= then: "tab tak", "tab main aaunga"), to, do (= two), main (= I), me (= in), hi (= emphasis), par (= on / but), bas, mat (= don't), log (= people); Tamil than, ipo (= now), ur (= village), per (= name), en (= my). Decide by the sense in THIS sentence: a Hindi sense is hi (and PLAIN, never SHORT, LETTERS or NAME: "Tab tak" = PLAIN PLAIN), an English sense is en ("the tab key", "to go", "do it", "main road", "me and you", "hi there", "par value", "so"). The same word is hi in one sentence and en in the next when the sense differs. "Tab." / "Tab" before a dose or after a number (Tab. 500 mg · 1/2 tab) stays SHORT (tablet)."""),
]

SYSTEM = V7B.SYSTEM
for _old, _new in EDITS:
    assert SYSTEM.count(_old) == 1, f"v7b text changed, edit does not apply once: {_old[:80]!r}"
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
