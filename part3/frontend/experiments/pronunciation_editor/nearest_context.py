"""Fixed nearest-role cue control; no templates, targets or learned parameters."""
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

POLICY = "nearest_explicit_role_atom_v1"
CUES = {"DIGITS": frozenset(("code", "id", "otp", "pin", "कोड", "குறியீடு")),
        "QUANTITY": frozenset(("count", "quantity", "गिनती", "எண்ணிக்கை"))}


def choose(row, fallback):
    choices = plans(row["text"], row["lang"])
    if fallback not in choices:
        raise ValueError("fallback must be a legal plan for this source")
    complete = [p for p in choices if p["operation"] in ("MONEY", "ORDINAL")]
    if complete:
        return max(complete, key=lambda p: p["end"]-p["start"])
    tokens = atoms(row["text"])
    anchor = next(i for i, token in enumerate(tokens) if token["kind"] == "number")
    matches = [(abs(i-anchor), operation) for i, token in enumerate(tokens)
               for operation, words in CUES.items() if token["text"].casefold() in words]
    if not matches:
        return fallback
    nearest = min(distance for distance, _ in matches)
    operations = {op for distance, op in matches if distance == nearest}
    if len(operations) != 1:
        return fallback
    selected = [p for p in choices if p["operation"] in operations]
    return max(selected, key=lambda p: p["end"]-p["start"]) if selected else fallback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--incumbent", type=Path, required=True, help="already completed same-cohort fixed-incumbent predictions")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise ValueError("new immutable nearest-cue control output required")
    pairs, incumbent = read(a.pairs), read(a.incumbent)
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    previous = {r["id"]: r for r in incumbent}
    if len(previous) != len(incumbent) or set(previous) != {r["id"] for r in rows}:
        raise ValueError("complete already evaluated incumbent cohort required")
    predictions = {"incumbent_fixes": incumbent}
    for name in ("nearest_rule", "nearest_incumbent"):
        predictions[name] = [prediction(row, choose(row, rule_pick(row) if name == "nearest_rule" else previous[row["id"]]["plan"])) for row in rows]
    for name, values in predictions.items():
        write(a.out/(name+".jsonl"), values)
    cfg = {"policy": POLICY, "cues": {k: sorted(v) for k, v in CUES.items()},
               "distance": "absolute_source_atom_distance", "tie": "keep_legal_fallback", "explicit_currency_ordinal_priority": True,
               "input_sha256": sha(a.pairs), "incumbent_sha256": sha(a.incumbent), "source_sha256": sha(Path(__file__)),
               "label_features": False, "evaluated_confirmation_is_posthoc_diagnostic": True}
    write_json(a.out/"config.json", cfg)
    result = summarize(pairs, predictions, [("nearest_rule", "incumbent_fixes"), ("nearest_incumbent", "incumbent_fixes")])
    result["configuration_sha256"] = sha(a.out/"config.json")
    write_json(a.out/"report.json", result)
    print(json.dumps({k:v["slices"]["all"] for k,v in result["reports"].items()}), flush=True)


if __name__ == "__main__":
    main()
