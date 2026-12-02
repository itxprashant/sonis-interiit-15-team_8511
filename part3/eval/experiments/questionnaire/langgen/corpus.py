"""An optional real-text prior: how often a candidate reading occurs, word for word, in real text of the language (no
gold: unlabelled text only). A reading the language actually writes (அறுநூறு) gains support over one only weak models
compose (ஆறு நூறு); a language with no text gets no prior.

    phrases("ta") -> Counter of 1-3 word sequences in the language's script
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import re
from functools import cache
from pathlib import Path

from eval.experiments.questionnaire.langgen.spec import LANGS

INPUTS = Path(__file__).resolve().parents[1] / "inputs"


def _texts(code):
    from shared.paths import GEMMA_V1
    pair = f"{code}-en"
    if Path(GEMMA_V1).exists() and code in ("hi", "ta"):
        with gzip.open(GEMMA_V1, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("pair") == pair:
                    yield " ".join(r["tokens"])
    if code == "te":
        for name in ("telugu_tagger_sentences.jsonl", "telugu_tagger_dev_sentences.jsonl"):
            p = INPUTS / name
            if p.exists():
                with open(p, encoding="utf-8") as _fh:
                    for line in _fh:
                        yield json.loads(line).get("text", "")


@cache
def phrases(code):
    lg = LANGS[code]
    c = collections.Counter()
    for text in _texts(code):
        toks = [t for t in re.split(r"[\s.,!?;:()\"'“”‘’]+", text) if t and lg.letters.search(t)]
        for n in (1, 2, 3):
            c.update(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))
    return c


def bonus(code, reading):
    """0.5 when the reading occurs in the language's text, else 0"""
    return 0.5 if reading and phrases(code)[reading] > 0 else 0.0


# ------------------------------------------------------------------------------------------------- real number words
# value -> the spoken forms of a number in real text, with their hits in unambiguous numeral contexts (a count before a
# classifier, an amount, a duration, a clock time). Bhojpuri: the Vaani transcripts (201,767 human-written transcripts,
# licensed, PS section 9), counted by eval/experiments/bhojpuri/real_text.py (table) on 29 Nov; only the counts are kept.
NUMBER_TABLES = {"bho": INPUTS / "bho_number_table.csv"}


def fold(s: str) -> str:
    """a spelling folded: chandrabindu as anusvara, no nukta (पाँच = पांच)"""
    return (s or "").replace("ँ", "ं").replace("़", "")


@cache
def number_forms(code) -> dict:
    """value -> Counter(form -> hits) from the language's real-text number table ({} when it has none); rows that are
    only the Hindi fallback (no hit) are not evidence"""
    p = NUMBER_TABLES.get(code)
    if not p or not p.exists():
        return {}
    out = {}
    for r in csv.DictReader(p.read_text(encoding="utf-8-sig").splitlines()):
        if not r["source"].startswith("corpus") or not int(r["hits"] or 0):
            continue
        others = collections.Counter()
        for part in (r["other_forms"] or "").split("|"):
            if ":" in part:
                form, n = part.rsplit(":", 1)
                others[form.strip()] += int(n)
        forms = collections.Counter({r["bhojpuri_form"]: int(r["hits"]) - sum(others.values())})
        forms.update(others)
        out[int(r["value"])] = forms
    return out
