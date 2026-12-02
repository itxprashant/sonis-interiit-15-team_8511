"""The frozen development replies and their handoff.

    for case in load("ta_v1"): h = handoff(case)          # frontend.handoff.Handoff, checked against the frozen text

A case: id, pair, kind (fact | control | medium | long), control_of, text (raw reply), labels (one per whitespace word),
word_native (Hindi: native form per word, or null), expected (the plain handoff at freeze time), facts (eval-set schema:
cls, surface, value, readings, forbidden), final (statement | question | exclamation), note.
"""
from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

from frontend.handoff import Handoff, build, letters

HERE = Path(__file__).parent


EXTRA_DIRS: list[Path] = []          # other folders holding ``cases_<name>.jsonl`` (``prosody_goal.design_goal`` registers its own)


def path_of(name: str) -> Path:
    """The frozen file of a set: a full path to a .jsonl file, else ``cases_<name>.jsonl`` here (or in an ``EXTRA_DIRS`` folder)."""
    if name.endswith(".jsonl"):
        return Path(name)
    for folder in (HERE, *EXTRA_DIRS):
        if (folder / f"cases_{name}.jsonl").exists():
            return folder / f"cases_{name}.jsonl"
    return HERE / f"cases_{name}.jsonl"


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@functools.cache
def load(name: str) -> tuple[dict, ...]:
    rows = [json.loads(l) for l in path_of(name).read_text(encoding="utf-8").splitlines() if l.strip()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate case id")
    return tuple(rows)


def handoff(case: dict) -> Handoff:
    """The sidecar of a case; refuses to continue when the frontend no longer writes the frozen handoff."""
    h = build(case["text"], case["labels"], case["pair"], case.get("word_native"))
    if h.text("current") != case["expected"]:
        raise ValueError(f"{case['id']}: the frontend's handoff changed since the cases were frozen")
    return h


def facts_said(case: dict, text: str) -> list[bool]:
    """Per fact: does ``text`` contain one of its accepted readings (the benchmark's own text check)?"""
    from eval.runner.score import Judge  # noqa: F401 - module or torch import kept as it was (side effects)
    judge = _judge()
    return [bool(judge.strict(f, text)[0]) for f in case["facts"]]


@functools.lru_cache(maxsize=1)
def _judge():
    from eval.runner.score import Judge
    return Judge()


def same_letters(a: str, b: str) -> bool:
    return letters(a) == letters(b)
