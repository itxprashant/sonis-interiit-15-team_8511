"""Exact capacity of frozen source-group descriptors; no weights or labels."""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.editor.facts import plans
from frontend.editor.group_program import FEATURES, descriptors
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

POLICY = "source_group_exact_descriptor_capacity_v1"
WITNESSES = ("2", "2 cr", "₹2", "₹2 cr", "2 ₹", "2 cr ₹", "2 ₹ cr", "2nd")


def row_basis(rows):
    """Return an exact independent subset and its reduced row echelon form."""
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("nonempty rectangular descriptor matrix required")
    basis, indices = [], []
    for i, original in enumerate(rows):
        row = [Fraction(x) for x in original]
        for pivot, vector in basis:
            coefficient = row[pivot]
            row = [a - coefficient * b for a, b in zip(row, vector)]
        pivot = next((j for j, x in enumerate(row) if x), None)
        if pivot is None:
            continue
        divisor = row[pivot]
        row = [x / divisor for x in row]
        basis = [(j, [a - vector[pivot] * b for a, b in zip(vector, row)]) for j, vector in basis]
        basis.append((pivot, row)); basis.sort(key=lambda item: item[0]); indices.append(i)
    return {"rank": len(basis), "independent_rows": indices, "pivot_columns": [p for p, _ in basis],
                "rref": [[str(x) for x in row] for _, row in basis]}


def witness_inventory():
    observed, examples = set(), []
    for lang in ("en", "hi", "ta"):
        for text in WITNESSES:
            row = {"text": text, "lang": lang}
            choices = plans(text, lang)
            for plan, vector in zip(choices, descriptors(row, choices)):
                value = tuple(map(int, vector)); observed.add(value)
                examples.append({"text": text, "lang": lang, "operation": plan["operation"],
                    "group": plan["group"], "descriptor": list(value)})
    return observed, examples


def audit(run, out):
    if out.exists():
        raise ValueError("new immutable capacity audit required")
    manifest = json.loads((run / "feature_manifest.json").read_text())
    path = run / "group_descriptors.jsonl"
    if (sha(path) != manifest["descriptors_sha256"] or manifest["features"] != list(FEATURES)
            or not manifest["full_backbone_frozen"]):
        raise ValueError("unchanged source-only group descriptor inventory required")
    rows = read(path)
    if len(rows) != 10320 or len({r["id"] for r in rows}) != len(rows) or manifest["rows"] != len(rows):
        raise ValueError("complete old numerical/context train and validation cache required")
    observed = set()
    for row in rows:
        for vector in row["descriptors"]:
            if len(vector) != len(FEATURES) or any(x not in (0., 1.) for x in vector):
                raise ValueError("unaltered binary operation/group indicators required")
            observed.add(tuple(map(int, vector)))
    expected, witnesses = witness_inventory()
    if observed != expected:
        raise ValueError("source grammar witnesses and complete cached descriptor inventory differ")
    matrix = sorted(observed)
    copy = [1] + [0] * (len(FEATURES) - 1)
    if tuple(copy) not in observed:
        raise ValueError("COPY common-score reference required")
    differences = [[a - b for a, b in zip(row, copy)] for row in matrix]
    full, relative = row_basis(matrix), row_basis(differences)
    rank, hidden = relative["rank"], 5120
    result = {"policy": POLICY, "complete_source_rows": len(rows), "legal_plans": sum(len(r["descriptors"]) for r in rows),
        "feature_names": list(FEATURES), "unique_descriptors": matrix, "grammar_witnesses": witnesses,
        "all_observed_descriptors_have_source_witnesses": True, "descriptor_basis": full, "relative_to_copy_basis": relative,
        "always_zero_features": [name for j, name in enumerate(FEATURES) if all(row[j] == 0 for row in matrix)],
        "parameter_counts": {"rank4": hidden * 4 + 4 * len(FEATURES) + len(FEATURES),
            "rank256": hidden * 256 + 256 * len(FEATURES) + len(FEATURES),
            "sufficient_factor_rank": rank, "sufficient_factor_parameters": hidden * rank + rank * len(FEATURES) + len(FEATURES),
            "unrestricted_relative_linear": hidden * rank + rank},
        "scope": "exact_descriptor_capacity_not_trained_head_rank_optimizer_equivalence_or_numerical_replay",
        "no_model_weights_read": True, "no_predictions_read": True, "no_gold_targets_read": True,
        "no_fitting": True, "no_fresh_data_read": True, "backbone_cost_unchanged": True,
        "input_sha256": sha(path), "feature_manifest_sha256": sha(run / "feature_manifest.json"),
        "runtime_sources": {p: sha(ROOT / p) for p in (
            "frontend/experiments/pronunciation_editor/capacity_audit.py",
            "frontend/editor/group_program.py", "frontend/editor/facts.py")}}
    write_json(out / "report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = audit(args.run, args.out)
    print(json.dumps({k: result[k] for k in ("complete_source_rows", "legal_plans", "parameter_counts", "always_zero_features")}, indent=2))


if __name__ == "__main__":
    main()
