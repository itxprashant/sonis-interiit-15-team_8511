"""Expose first/last-role shortcuts in constructed context evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.context_report import summarize
from eval.experiments.pronunciation_editor.report import prediction, rule_pick
from frontend.editor.facts import atoms, plans
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .nearest_context import CUES

POLICY = "first_last_explicit_role_v1"


def choose(row, position):
    if position not in ("first", "last"):
        raise ValueError("explicit first/last control required")
    choices = plans(row["text"], row["lang"])
    fixed = [p for p in choices if p["operation"] in ("MONEY", "ORDINAL")]
    if fixed:
        return max(fixed, key=lambda p:p["end"]-p["start"])
    cues = [op for token in atoms(row["text"]) for op, words in CUES.items()
            if token["text"].casefold() in words]
    if cues:
        operation = cues[0 if position == "first" else -1]
        selected = [p for p in choices if p["operation"] == operation]
        if selected:
            return max(selected, key=lambda p:p["end"]-p["start"])
    return rule_pick(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise ValueError("new immutable positional control output required")
    pairs = read(a.pairs)
    predictions = {name: [prediction(row, choose(row, name)) for pair in pairs
                         for row in (pair["original"], pair["mutation"])] for name in ("first", "last")}
    for name, rows in predictions.items():
        write(a.out/(name+".jsonl"), rows)
    result = summarize(pairs, predictions)
    result["configuration"] = {"policy": POLICY, "input_sha256": sha(a.pairs), "source_sha256": sha(Path(__file__)),
        "cues": {k:sorted(v) for k,v in CUES.items()}, "features": "source_and_language_only", "diagnostic": True}
    write_json(a.out/"report.json", result)
    print(json.dumps({k:v["slices"]["all"] for k,v in result["reports"].items()}, indent=2))


if __name__ == "__main__":
    main()
