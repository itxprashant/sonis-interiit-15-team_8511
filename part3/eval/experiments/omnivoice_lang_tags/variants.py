"""Pick code-mixed hand-written replies and write each one three ways for OmniVoice.

English = maximal Latin-script runs in the gold spoken form (`normalised`): there Hindi / Tamil are native script and English
stays Latin, so script is the language boundary.

  plain : the text as the eval sends it today (eval/runner/audio.py: one language= per clip, no inline tags)
  wrap  : each English run wrapped, <|lang_start|>appointment<|lang_end|> (the literal "tag the English phrase")
  switch: OmniVoice's own syntax, a language id between the tags, at every switch:
          ... <|lang_start|>en<|lang_end|>appointment<|lang_start|>ta<|lang_end|> ...
"""
from __future__ import annotations

import json
import re

from shared.paths import EVAL_DATA

PER_PAIR = 5
MIN_RUNS = 2
LS, LE = "<|lang_start|>", "<|lang_end|>"
BASE = {"hi-en": "hi", "ta-en": "ta"}
# a Latin run: starts and ends on a Latin letter or digit, may span spaces and light punctuation between English words
EN_RUN = re.compile(r"[A-Za-z][A-Za-z0-9'&/.,\- ]*[A-Za-z0-9]|[A-Za-z]")


def en_runs(text):
    return [m.span() for m in EN_RUN.finditer(text)]


def tagged(text, pair, mode):
    out, last = [], 0
    for a, b in en_runs(text):
        out.append(text[last:a])
        run = text[a:b]
        out.append(f"{LS}{run}{LE}" if mode == "wrap" else f"{LS}en{LE}{run}{LS}{BASE[pair]}{LE}")
        last = b
    out.append(text[last:])
    return "".join(out)


def rows():
    """First PER_PAIR rows per pair (file order, no cherry-picking) with at least MIN_RUNS English runs."""
    picked = {p: [] for p in BASE}
    for line in (EVAL_DATA / "handwritten" / "final.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        t = r["normalised"]
        if len(picked[r["pair"]]) < PER_PAIR and len(en_runs(t)) >= MIN_RUNS:
            picked[r["pair"]].append({"id": r["id"], "pair": r["pair"], "raw": r["text"], "plain": t,
                                          "wrap": tagged(t, r["pair"], "wrap"), "switch": tagged(t, r["pair"], "switch"),
                                          "en_runs": [t[a:b] for a, b in en_runs(t)]})
    return [r for p in BASE for r in picked[p]]


if __name__ == "__main__":
    for r in rows():
        print(r["id"], r["en_runs"]); print("  ", r["wrap"]); print("  ", r["switch"][:200])
