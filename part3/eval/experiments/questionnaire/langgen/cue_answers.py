"""Answers to round 13's KB / KL questions (and the W abbreviation batches): one record per model with its greedy answer and its 3
samples, checked without a reference (parsed, lists of strings). ``answers.load`` reads the single-reading formats (LN, L, C, D);
these formats hold lists, so they have their own reader. Same files: ``outputs/questionnaire/answers/<model>/answers.jsonl``,
key ``lg.<code>|KB|KB.<family>.<k>`` (``|s`` for the 3 samples).

    load_lists("te", ["sarvam", ...]) -> {"KB.address.0": [ListVote(model, items, samples), ...], "KL.postposition": [...], "W.abbr.0": [...]}

``ListVote.items``: ``{seed: (script forms, latin forms)}`` for a KB / W answer, ``{"words": (..), "continuers": (..)}`` for a KL answer.
A model supports a form when the form is in its greedy answer or in at least two of its three samples (``seed_forms`` / ``list_forms``).
"""
from __future__ import annotations

import collections
import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from eval.experiments.questionnaire import prompts as P
from eval.experiments.questionnaire.langgen.answers import ANSWERS, MODELS

FORMATS = ("KB", "KL", "W")


def clean(s) -> str:
    """one form: NFC, quotes and surrounding space removed, inner space collapsed (dots, hyphens and slashes are kept)"""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFC", s).strip().strip("\"'“”‘’`").strip()
    return " ".join(s.split())


def key_of(seed: str) -> str:
    return clean(seed).lower()


def _forms(x) -> tuple:
    if isinstance(x, str):
        x = [x]
    if not isinstance(x, list):
        return ()
    out = []
    for f in x:
        f = clean(f)
        if f and f not in out:
            out.append(f)
    return tuple(out)


def _items(obj, seeds=None) -> dict:
    """{seed key: (script forms, latin forms)} of a KB answer; a seed the model did not echo exactly is matched by its position"""
    raw = obj.get("items") if isinstance(obj, dict) else None
    if not isinstance(raw, dict):
        return {}
    got = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            got[key_of(k)] = (_forms(v.get("script")), _forms(v.get("latin")))
        elif isinstance(v, list):                              # a bare list: script forms only
            got[key_of(k)] = (_forms(v), ())
    if seeds:
        want = [key_of(s) for s in seeds]
        if not all(w in got for w in want) and len(got) == len(want):        # echoed with changes: by position
            pos = list(got.values())
            got = dict(zip(want, pos))
    return got


def _list(obj) -> dict:
    if not isinstance(obj, dict):
        return {}
    return {"words": _forms(obj.get("words")), "continuers": _forms(obj.get("continuers"))}


@dataclass
class ListVote:
    model: str
    items: dict
    samples: list = field(default_factory=list)          # one ``items`` per sample


def seed_forms(vote: ListVote, seed: str, which: int) -> list:
    """forms of one seed the model supports: its greedy forms, plus any form that is in at least two samples; which 0 script, 1 latin"""
    k = key_of(seed)
    out = list(vote.items.get(k, ((), ()))[which])
    n = collections.Counter(f for s in vote.samples for f in set(s.get(k, ((), ()))[which]))
    out += [f for f, c in n.items() if c >= 2 and f not in out]
    return out


def list_forms(vote: ListVote, name: str) -> list:
    out = list(vote.items.get(name, ()))
    n = collections.Counter(f for s in vote.samples for f in set(s.get(name, ())))
    out += [f for f, c in n.items() if c >= 2 and f not in out]
    return out


def load_lists(code, models=MODELS, run=ANSWERS, seeds_of=None):
    """-> {item: [ListVote]} for the KB / KL / W items of round 13. ``seeds_of(item)`` (the seeds of a batch, from langgen/seeds.py)
    lets a KB answer whose keys were not echoed exactly be matched by position."""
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
                if not key.startswith(f"lg.{code}|"):
                    continue
                parts = key.split("|")
                if parts[1] not in FORMATS:
                    continue
                item = parts[2]
                seeds = seeds_of(item) if seeds_of else None
                parse = (lambda t: _list(P.parse(t))) if parts[1] == "KL" else (lambda t: _items(P.parse(t), seeds))  # noqa: B023 - closure left as written (frozen study)
                if key.endswith("|s"):
                    s[item] = [parse(t) for t in x["texts"]]
                else:
                    g[item] = parse(x["texts"][0] if x["texts"] else "")
        for item, items in g.items():
            out[item].append(ListVote(m, items, s.get(item, [])))
    return dict(out)
