"""Tagging prompt v7d = v7c + unit shapes (1 Dec, after "dimensions 40 x 30 x 20 cm." was left unread and a probe of ~100 measure shapes).

Built from v7c (`prompt_v7c.py`) by the exact edits in EDITS (each must match once). What changes:
- a unit written in capitals or as a one-letter / symbol unit is a unit: 5 CM, 10 KG, 220 V, 45 W, 2 A, 60 Hz, 5000 mAh, 20 MP, 1.5 kW;
- dimensions and products with a unit are ONE MEASURE: 40 x 30 x 20 cm, 20x10 cm, 12 ft x 10 ft, 2 x 500 mg, 6 x 1 litre;
- several amounts each with its own currency mark are separate MONEY facts; a + or = between them is PLAIN: ₹2,499 (₹1,999 + ₹500).
Output format, examples, parser and value pass are v7a's (label.py `--prompt v7d`). Stdlib only.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_generation.data.final_v7 import prompt as V7A  # noqa: E402
from dataset_generation.data.final_v7 import prompt_v7c as V7C  # noqa: E402

VERSION = "v7d"
CLASSES, TAGS, LANGS = V7A.CLASSES, V7A.TAGS, V7A.LANGS

EDITS = [
    ("""  A duration written as h:mm with an hours word is MEASURE: 2:30 ghante (2 tokens) · 1:30 மணி நேரம் (3 tokens).""",
     """  A duration written as h:mm with an hours word is MEASURE: 2:30 ghante (2 tokens) · 1:30 மணி நேரம் (3 tokens).
  A unit written in capitals, glued, or as a one-letter or symbol unit is a unit: 5 CM · 10 KG · 5CM · 220 V · 45 W · 2 A · 60 Hz · 5000 mAh · 20 MP · 1.5 kW · 3.7V (never MONEY, LETTERS or CARDINAL + LETTERS).
  Dimensions and products written with a unit are ONE MEASURE, every number and the x inside: 40 x 30 x 20 cm (6 tokens) · 20x10 cm (2 tokens) · 12 ft x 10 ft (5 tokens) · 2 x 500 mg (4 tokens) · 6 x 1 litre (4 tokens). Without a unit, 24x7 and 3 x 4 stay SCORE."""),
    ("""  No: 5 lakh acres (MEASURE) · lakh or crore alone without a number (PLAIN) ·""",
     """  Several amounts that each carry their own currency mark are separate MONEY facts, and a + or = between them is PLAIN: ₹2,499 (₹1,999 + ₹500 delivery) = MONEY, MONEY, PLAIN, MONEY · ₹1,200 + ₹216 GST.
  No: 5 lakh acres (MEASURE) · 220 V, 45 W (MEASURE: volts, watts) · lakh or crore alone without a number (PLAIN) ·"""),
]

SYSTEM = V7C.SYSTEM
for _old, _new in EDITS:
    assert SYSTEM.count(_old) == 1, f"v7c text changed, edit does not apply once: {_old[:80]!r}"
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
