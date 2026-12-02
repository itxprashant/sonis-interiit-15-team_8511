"""The answers to the language builder's questions, per item: one record per model (its greedy answer, alternatives and
the 3 samples), checked without any reference: parsed, in the language's script, no digit.

    load("ta", ["sarvam", "gemma4_e4b", "qwen27b", "gemma4_31b", "deepseek_v32"]) -> {item: [Vote, ...]}

``legacy=True`` also reads the Telugu rounds' number and quantity answers (``te|num|te.num.N``, ``te|qty|te.qty.X``) as
items ``N<n>`` / ``Q<x>``: only to test the number core on answers that exist before this round's.
"""
from __future__ import annotations

import collections
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from eval.experiments.questionnaire import prompts as P
from eval.experiments.questionnaire.langgen.spec import LANGS

ANSWERS = Path(__file__).resolve().parents[4] / "outputs" / "questionnaire" / "answers"
MODELS = ["sarvam", "gemma4_e4b", "qwen27b", "gemma4_31b", "deepseek_v32"]
DIGIT = re.compile(r"[0-9०-९০-৯੦-੯૦-૯௦-௯౦-౯೦-೯൦-൯]")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = re.sub(r"[\"“”'‘’.,!?;:()\[\]{}]", " ", s)
    return " ".join(s.split())


def parse(text):
    """(main, alternatives) of one answer text ({"spoken": ...} or {"answer": ...})"""
    obj = P.parse(text or "") or {}
    sp = obj.get("spoken") or obj.get("answer")
    alts = [norm(a) for a in (obj.get("alternatives") or []) if isinstance(a, str) and a.strip()]
    return (norm(sp) if isinstance(sp, str) and sp.strip() else None), alts


@dataclass
class Vote:
    model: str
    main: str | None
    alts: list = field(default_factory=list)
    samples: list = field(default_factory=list)          # the main reading of each sample

    @property
    def consistency(self) -> float:
        return sum(s == self.main for s in self.samples) / len(self.samples) if self.samples and self.main else 0.0

    def ok(self, lg) -> bool:
        """a usable reading: parsed, no digit, mostly in the language's script"""
        return bool(self.main) and not DIGIT.search(self.main) and lg.share(self.main) >= 0.8


def load(code, models=MODELS, run=ANSWERS, legacy=False):
    LANGS[code]
    out = collections.defaultdict(list)
    for m in models:
        p = Path(run) / m / "answers.jsonl"
        if not p.exists():
            continue
        g, s = {}, collections.defaultdict(list)
        with open(p, encoding="utf-8") as _fh:
            for line in _fh:
                x = json.loads(line)
                key = x["key"]
                item = None
                if key.startswith(f"lg.{code}|"):
                    item = key.split("|")[2]
                elif legacy and code == "te" and key.startswith(("te|num|te.num.", "te|qty|te.qty.")):
                    item = ("N" if "|num|" in key else "Q") + key.split("|")[2].split(".", 2)[2]
                if item is None:
                    continue
                if key.endswith("|s"):
                    s[item] = [parse(t)[0] for t in x["texts"]]
                else:
                    g[item] = parse(x["texts"][0] if x["texts"] else "")
        for item, (main, alts) in g.items():
            out[item].append(Vote(m, main, alts, s.get(item, [])))
    return dict(out)


def majority(votes, lg, extra=None):
    """the reading most models give (one vote per model, usable readings only); ties go to the higher self-consistency,
    then to ``extra`` (a preference function). -> (reading, n_models, n_usable) or (None, 0, n)"""
    ok = [v for v in votes if v.ok(lg)]
    c = collections.Counter(v.main for v in ok)
    if not c:
        return None, 0, len(ok)
    def rank(kv):
        cons = max(v.consistency for v in ok if v.main == kv[0])
        return (kv[1], (extra(kv[0]) if extra else 0), cons)
    best = max(c.items(), key=rank)
    return best[0], best[1], len(ok)
