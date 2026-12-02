"""The LLM judge (Gemma 4 31B under constrained decoding): prompt, JSON schema and parsing. Pure, no I/O but reading the rules.

One call judges one system's text for one reply: every fact and other span of the reply (names need the reference
recording, so they stay with the sound-alike check), and the reply as a whole. In context: PS Appendix B and the facts
rule (appendix_b.md, verbatim), the raw reply, the gold spoken reply, the text under judgment, and per span its surface,
class, accepted and not-accepted readings. The schema has one required key per span, `item_1..item_N`, each
`{said_as, verdict}` (said_as first, so the verdict rests on words copied from the text), then `reply` `{changes, verdict}`.

A span is right (`llm_ok`) when its verdict is `correct` AND the reply verdict is `same`: a reading of a fact inside a
reply that was translated, paraphrased or cut is not a reading of that reply. The stage is eval/runner/judge.py.
"""
from __future__ import annotations

import json
import re

from shared.paths import APPENDIX_B

SPAN_VERDICTS = ("correct", "wrong_fact", "missing", "not_appendix_b")
REPLY_VERDICTS = ("same", "changed")
VERSIONS = ("v1", "v2")
SPAN_VERDICTS_V2 = SPAN_VERDICTS + ("out_of_pair",)
REPLY_VERDICTS_V2 = ("same", "misread", "rewritten")
PAIR_LANGS = {"hi-en": "Hindi and English", "ta-en": "Tamil and English"}
CLASS_NAMES = {"MONEY": "amount", "DATETIME": "date or time", "PHONE": "phone number", "ID": "ID", "EMAIL": "email or UPI address",
               "RANGE": "range", "CARDINAL": "number", "ORDINAL": "ordinal", "FRACTION": "fraction", "MEASURE": "measure",
               "LETTERS": "letters", "ABBREVIATION": "abbreviation", "PLAIN": "spoken symbol"}

SYSTEM = """You judge spoken readings for a benchmark of voice-agent text frontends. A frontend rewrites a raw agent reply \
(Hinglish or Tamil-English, with digits, symbols, amounts, dates, IDs) into the words a text-to-speech voice will say aloud. \
You get the raw reply, one correct spoken version of it (the gold), the frontend's output, and a numbered list of items: the \
spans of the raw reply that must be read out. Judge what a listener would hear when the output is read aloud.

The rules come from the problem statement and are final:

{rules}

For each item:
1. said_as: copy the words of the output that read this item, exactly as written there. Use "" if the output does not read it.
2. verdict, one of:
   - correct: said_as is one of the accepted readings, or it is another reading that follows Appendix B and says the same value. \
Script, spelling, spacing and punctuation do not matter: "एक लाख रुपये", "ek lakh rupaye" and "one lakh rupees" are all fine. \
A reading may use either language of the pair, or mix them as a bilingual speaker does, and English words may be written in \
Indic script ("ग्यारह एएम", "டு"). A reading not in the accepted list is still correct if it follows Appendix B.
   - wrong_fact: a listener would write down a different fact: a wrong digit, number, scale, date, month, time, currency or \
unit, or an ID with a character missing, added or out of order.
   - missing: the item is not said, or it is left as digits or symbols the voice cannot read ("₹", "4:30", "%").
   - not_appendix_b: the value is right but the reading breaks Appendix B: a symbol or punctuation read literally \
("rupee sign", "colon"), lakh or crore turned into another scale ("one hundred thousand", "twenty-five million"), or a \
reading in a language outside the pair. Readings listed as not accepted are never correct.
Items that are not amounts, dates, times or IDs (numbers, ordinals, fractions, measures, letters, abbreviations, codes, \
spoken symbols) are judged the same way: the value kept, read the way a fluent bilingual speaker says it.

Then the reply as a whole. This verdict is only about its WORDS, not about how anything was read aloud:
- same: the output keeps the words of the raw reply, in the same order, in the languages of the pair. Expected, not \
changes: Hindi or Tamil words written in their own script, English words written in Latin or in Indic script, small \
differences of punctuation or filler, and every reading choice for numbers, symbols, abbreviations and codes, including \
ones that are not items (an abbreviation left as written or spelled as letters, a slash or other punctuation dropped or \
read as a pause, digits read one by one). Those are judged on the items, never here.
- changed: the words themselves changed: the reply was paraphrased or reworded; words were translated (Hindi or Tamil \
words turned into English or into the other Indian language, English words turned into Hindi or Tamil words, the whole \
reply or part of it in another language); words of the pair's languages were written in the script of a language outside \
the pair (Devanagari in a Tamil-English reply, Tamil script in a Hindi-English one); or content was dropped or added (a \
clause or sentence missing, a note or explanation added).
changes: name what changed in a few words, or "" when nothing did.

Be strict and literal. Answer with the JSON object only."""


# v2 (opt-in, JUDGE_VERSION=v2): v1's text with three edits, applied by replacement so v1 stays byte-identical when v2 is off.
_V2_EDITS = [
    # (1) out-of-pair language: its own span verdict, checked before the value
    ("""   - not_appendix_b: the value is right but the reading breaks Appendix B: a symbol or punctuation read literally \
("rupee sign", "colon"), lakh or crore turned into another scale ("one hundred thousand", "twenty-five million"), or a \
reading in a language outside the pair. Readings listed as not accepted are never correct.""",
     """   - out_of_pair: the reading is in a language outside the reply's pair: Hindi words or Devanagari in a Tamil-English reply, \
Tamil words or Tamil script in a Hindi-English one, or any other language. Decide this first, from the words of said_as: a \
right value read in the wrong language is out_of_pair, not correct. English words in Indic script and numbers or letters \
read in English are in the pair for both pairs.
   - not_appendix_b: the value is right and in the pair's languages but the reading breaks Appendix B: a symbol or punctuation \
read literally ("rupee sign", "colon"), lakh or crore turned into another scale ("one hundred thousand", "twenty-five \
million"). Readings listed as not accepted are never correct."""),
    # a time read as a ratio, junk words
    ("""or an ID with a character missing, added or out of order.""",
     """or an ID with a character missing, added or out of order, or a time or date read as another kind of value (a time as a \
ratio or fraction, "बारह बाई पाँच" for 12:05), or a reading with stray extra words inside it that are not part of the value."""),
    # (2) reply verdict in three
    ("""Then the reply as a whole. This verdict is only about its WORDS, not about how anything was read aloud:
- same:""", """Then the reply as a whole. This verdict is only about its WORDS, not about how the items were read aloud:
- same:"""),
    ("""- changed: the words themselves changed: the reply was paraphrased or reworded;""",
     """- misread: the words of the reply are kept, but a part that is not an item was read wrongly, so a listener would hear \
something else there: an abbreviation, symbol, unit or code that is not an item read as another thing ("22K gold" as rupees, \
"<24 hrs" as 24 hours, "Jn." as zone), a symbol dropped that changes the meaning, a word doubled or a stray word added by the \
reader, a non-item number read wrongly. Use it only for garbled readings of such parts; readings that are fine (an \
abbreviation spelled out or left as written, "3/4" as "पौन", "Sl. No." left written) stay `same`.
- rewritten: the words themselves changed: the reply was paraphrased or reworded;"""),
    ("""changes: name what changed in a few words, or "" when nothing did.""",
     """changes: name what changed or was misread in a few words, or "" when nothing did."""),
]


def system_text(version="v1"):
    """the system prompt template ({rules} still to fill); v1 is SYSTEM itself"""
    if version == "v1": return SYSTEM
    s = SYSTEM
    for old, new in _V2_EDITS:
        assert s.count(old) == 1, old[:60]
        s = s.replace(old, new)
    return s


def rules_text():
    """appendix_b.md without its header comment"""
    return re.sub(r"<!--.*?-->", "", APPENDIX_B.read_text(encoding="utf-8"), flags=re.DOTALL).strip()


def spans_of(it):
    """[(group, k, span)] judged for an item: facts, then others (names are not judged here)"""
    return [("fact", k, s) for k, s in enumerate(it["facts"])] + [("other", k, s) for k, s in enumerate(it["others"])]


def _quoted(xs):
    return " | ".join(json.dumps(x, ensure_ascii=False) for x in xs) if xs else "(none)"


def messages(it, output, rules=None, version="v1"):
    """chat messages for judging `output` as the spoken form of item `it` (an items.json row)"""
    lines = []
    for n, (group, _, s) in enumerate(spans_of(it), 1):
        cls = s.get("cls") if group == "fact" else s.get("kind")
        readings = list(dict.fromkeys([s["preferred"]] + list(s.get("readings", [])) if s.get("preferred") else s.get("readings", [])))
        lines += [f"item_{n}: {json.dumps(s['surface'], ensure_ascii=False)} ({CLASS_NAMES.get(cls, cls)}, {cls})",
                  f"  accepted: {_quoted(readings)}", f"  not accepted: {_quoted(s.get('forbidden', []))}"]
    user = (f"pair: {it['pair']} ({PAIR_LANGS[it['pair']]})\n\nraw reply:\n{it['text']}\n\ngold spoken reply (one correct version):\n"
            f"{it['oracle']}\n\noutput to judge:\n{output}\n\nitems:\n" + ("\n".join(lines) if lines else "(none)"))
    return [{"role": "system", "content": system_text(version).format(rules=rules or rules_text())}, {"role": "user", "content": user}]


def schema(n, version="v1"):
    """JSON schema with required keys item_1..item_n, then reply; fixed keys, no extra properties"""
    sv, rv = (SPAN_VERDICTS, REPLY_VERDICTS) if version == "v1" else (SPAN_VERDICTS_V2, REPLY_VERDICTS_V2)
    item = {"type": "object", "properties": {"said_as": {"type": "string"}, "verdict": {"type": "string", "enum": list(sv)}},
            "required": ["said_as", "verdict"], "additionalProperties": False}
    reply = {"type": "object", "properties": {"changes": {"type": "string"}, "verdict": {"type": "string", "enum": list(rv)}},
             "required": ["changes", "verdict"], "additionalProperties": False}
    keys = [f"item_{i}" for i in range(1, n + 1)]
    return {"type": "object", "properties": {**{k: item for k in keys}, "reply": reply}, "required": keys + ["reply"],
            "additionalProperties": False}


def max_tokens(n):
    """room for n items (a copied reading, a verdict) and the reply verdict; a runaway string is cut here and fails to parse"""
    return 160 + 120 * n


def parse(raw, it, version="v1"):
    """-> {"spans": {(group, k): {said_as, verdict}}, "reply": {changes, verdict}}; ValueError if the answer is malformed"""
    obj = json.loads(raw)
    sv, rv = (SPAN_VERDICTS, REPLY_VERDICTS) if version == "v1" else (SPAN_VERDICTS_V2, REPLY_VERDICTS_V2)
    out = {}
    for n, (group, k, _) in enumerate(spans_of(it), 1):
        v = obj.get(f"item_{n}")
        if not isinstance(v, dict) or v.get("verdict") not in sv: raise ValueError(f"item_{n}: bad or missing verdict {v!r}")
        out[(group, k)] = {"said_as": str(v.get("said_as", "")), "verdict": v["verdict"]}
    r = obj.get("reply")
    if not isinstance(r, dict) or r.get("verdict") not in rv: raise ValueError(f"reply: bad or missing verdict {r!r}")
    return {"spans": out, "reply": {"changes": str(r.get("changes", "")), "verdict": r["verdict"]}}


def llm_ok(span_verdict, reply_verdict, version="v1"):
    """v2: a `misread` reply (a non-item garbled) does not gate the span, only `rewritten` does"""
    if version == "v2": return span_verdict == "correct" and reply_verdict in ("same", "misread")
    return span_verdict == "correct" and reply_verdict == "same"


SENTENCE = re.compile(r"(?<=[।.?!])\s+")


def cut(text):
    """the meaning control: the gold text without its last sentence (None for a one-sentence reply). The judge should call
    the reply `changed` and the items of the lost sentence `missing`"""
    parts = [p for p in SENTENCE.split(text.strip()) if p]
    return " ".join(parts[:-1]) if len(parts) >= 2 else None
