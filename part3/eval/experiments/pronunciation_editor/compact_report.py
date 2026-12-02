"""Reconstruct frozen-head compression decisions and numerical drift on CPU."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.pronunciation_editor.compact_basis import (
    ARMS,
    COUNTS,
    POLICY,
    RUNTIME_FILES,
    TOLERANCE,
)
from frontend.experiments.pronunciation_editor.compact_inputs import (
    allocated,
    arguments,
    bind_inputs,
)
from frontend.experiments.pronunciation_editor.confirm import parity
from frontend.experiments.pronunciation_editor.program_choice import request
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .report import prediction


def probabilities(logits):
    largest = max(logits)
    values = [math.exp(x - largest) for x in logits]
    total = sum(values)
    return [x / total for x in values]


def compare_row(row, item):
    choices = request(row)["legal_plans"]
    copies = [i for i, p in enumerate(choices) if p["operation"] == "COPY"]
    if len(copies) != 1 or item["id"] != row["id"] or item["copy_index"] != copies[0]:
        raise ValueError("unique source-bound COPY index and row identity required")
    original, compact = item["original"], item["compact"]
    for value in (original, compact):
        logits = value["logits"]
        if len(logits) != len(choices) or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in logits):
            raise ValueError("all finite legal candidate scores required")
        pick = max(range(len(logits)), key=logits.__getitem__)
        executed = dict(prediction(row, choices[pick]), pick=pick, logits=logits)
        if value != executed:
            raise ValueError("saved prediction is not its actual executed legal argmax")
    a, b = original["logits"], compact["logits"]
    c = copies[0]
    pa, pb = probabilities(a), probabilities(b)
    relative = max(abs((x - a[c]) - (y - b[c])) for x, y in zip(a, b))
    return {"id": row["id"], "lang": row["lang"], "kind": row["kind"], "format": row["format"],
        "choices_changed": int(original["pick"] != compact["pick"]),
        "plans_changed": int(original["plan"] != compact["plan"]),
        "facts_changed": int(original["plan"]["fact"] != compact["plan"]["fact"]),
        "operations_changed": int(original["plan"]["operation"] != compact["plan"]["operation"]),
        "groups_changed": int(original["plan"]["group"] != compact["plan"]["group"]),
        "spoken_changed": int(original["spoken"] != compact["spoken"]),
        "original_complete_edit": int(original["complete_edit"]), "compact_complete_edit": int(compact["complete_edit"]),
        "max_relative_logit_difference": relative,
        "max_absolute_logit_difference": max(abs(x - y) for x, y in zip(a, b)),
        "max_probability_difference": max(abs(x - y) for x, y in zip(pa, pb)),
        "probability_l1_difference": sum(abs(x - y) for x, y in zip(pa, pb)),
        "original_margin": max(a) - sorted(a)[-2], "compact_margin": max(b) - sorted(b)[-2]}


def totals(rows):
    if not rows:
        raise ValueError("empty replay slices are not evidence")
    summed = ("choices_changed", "plans_changed", "facts_changed", "operations_changed", "groups_changed",
              "spoken_changed", "original_complete_edit", "compact_complete_edit")
    maximum = ("max_relative_logit_difference", "max_absolute_logit_difference", "max_probability_difference",
               "probability_l1_difference")
    result = dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in summed},
                  **{k: max(r[k] for r in rows) for k in maximum},
                  minimum_original_margin=min(r["original_margin"] for r in rows),
                  minimum_compact_margin=min(r["compact_margin"] for r in rows))
    result["admitted"] = result["choices_changed"] == 0 and result["max_relative_logit_difference"] <= TOLERANCE
    return result


def summarize(cohorts, comparisons):
    if {k: len(v) for k, v in cohorts.items()} != COUNTS or set(comparisons) != set(ARMS):
        raise ValueError("all three arms and six complete cohorts required")
    result, all_rows, failures = {}, [], []
    for arm in ARMS:
        if set(comparisons[arm]) != set(COUNTS):
            raise ValueError("a replay cannot omit a cohort")
        result[arm], arm_rows = {}, []
        for name, source in cohorts.items():
            entries = comparisons[arm][name]
            if [p["id"] for p in entries] != [r["id"] for r in source]:
                raise ValueError("complete unique source order required")
            checked = [compare_row(row, item) for row, item in zip(source, entries)]
            slices = {"all": checked}
            for field in ("lang", "kind", "format"):
                for value in sorted({r[field] for r in checked}):
                    slices[field + ":" + value] = [r for r in checked if r[field] == value]
            result[arm][name] = {key: totals(part) for key, part in slices.items()}
            failures.extend(dict(row, arm=arm, cohort=name) for row in checked
                            if row["choices_changed"] or row["max_relative_logit_difference"] > TOLERANCE)
            arm_rows.extend(checked)
        result[arm]["all"] = totals(arm_rows)
        all_rows.extend(arm_rows)
    combined = totals(all_rows)
    return {"arms": result, "all": combined, "failure_rows": len(failures),
                "admission": all(combined[k] == 0 for k in
                    ("choices_changed", "plans_changed", "facts_changed", "operations_changed", "groups_changed", "spoken_changed"))
                    and combined["admitted"]}, failures


def reference_gate(references, predictions):
    expected = {k: n for k, n in COUNTS.items() if not k.endswith("_train")}
    if set(references) != set(ARMS) or set(predictions) != set(ARMS):
        raise ValueError("all original wide heads must replay before compression")
    checks = {}
    for arm in ARMS:
        if set(references[arm]) != set(expected) or set(predictions[arm]) != set(COUNTS):
            raise ValueError("all historical validation/exposed references required")
        checks[arm] = {}
        for name, count in expected.items():
            if len(references[arm][name]) != count or len(predictions[arm][name]) != count:
                raise ValueError("partial original-head parity cannot admit compression")
            checks[arm][name] = parity(references[arm][name], predictions[arm][name], tolerance=0.)
    return {"policy": POLICY, "all_checks_pass": True, "heads": checks,
                "referenced_prediction_rows": len(ARMS) * sum(expected.values()),
                "exact_logit_tolerance": 0., "cached_backbone_features_only": True}


def audit(run, args):
    result = json.loads((run / "report.json").read_text())
    cohorts, _prepared, references, proof, bindings = bind_inputs(args)
    if (result["policy"] != POLICY or result["relative_logit_tolerance"] != TOLERANCE
            or not result["complete"] or not result["no_fitting"] or not result["no_model_selection"]
            or not result["backbone_not_loaded"] or not result["posthoc_on_exposed_data"]
            or result["fresh_data_read"] or result["original_corpus_holdout_read"]
            or set(result["runtime_sources"]) != set(RUNTIME_FILES)):
        raise ValueError("unchanged complete no-fitting compression contract required")
    execution = allocated(run, result["git_sha"], result["runtime_sources"])
    for file, expected in (("inputs.json", bindings), ("basis.json", proof)):
        if (json.loads((run / file).read_text()) != expected or sha(run / file) != result["artifacts"][file]):
            raise ValueError("compression input binding or basis certificate changed")
    expected_files = {f"comparisons/{arm}/{name}.jsonl" for arm in ARMS for name in COUNTS}
    other = {"inputs.json", "basis.json", "original_reference_gate.json", "failures.jsonl", "transform_checks.json"}
    other.update("heads/" + arm + ".pt" for arm in ARMS)
    if set(result["artifacts"]) != expected_files | other:
        raise ValueError("complete fixed compression artifact inventory required")
    for file, digest in result["artifacts"].items():
        if sha(run / file) != digest:
            raise ValueError("frozen replay artifact changed: " + file)
    comparisons = {arm: {name: read(run / f"comparisons/{arm}/{name}.jsonl") for name in COUNTS} for arm in ARMS}
    original = {a: {c: [r["original"] for r in rows] for c, rows in parts.items()} for a, parts in comparisons.items()}
    if reference_gate(references, original) != json.loads((run / "original_reference_gate.json").read_text()):
        raise ValueError("exact original-head replay does not reconstruct")
    repeated, failures = summarize(cohorts, comparisons)
    if repeated != result["comparison"] or failures != read(run / "failures.jsonl"):
        raise ValueError("complete decision/drift/evidence report differs on CPU replay")
    checks = json.loads((run / "transform_checks.json").read_text())
    if set(checks) != set(ARMS):
        raise ValueError("every transformed checkpoint must have an allocated roundtrip check")
    for arm, info in checks.items():
        if (not info["checkpoint_roundtrip_exact"] or info["original_parameters"] != 1313547
                or info["compact_parameters"] != 35928
                or info["original_sha256"] != bindings["original_head_sha256"][arm]
                or info["compact_sha256"] != sha(run / "heads" / (arm + ".pt"))
                or info["compact_bytes"] != (run / "heads" / (arm + ".pt")).stat().st_size
                or info["original_bytes"] != (args.training_run / arm / "head.pt").stat().st_size):
            raise ValueError("declared transformation/checkpoint inventory changed")
    return {"all_checks_pass": True, "report_sha256": sha(run / "report.json"),
        "archive_sha256": execution["archive_sha256"], "paired_decisions": repeated["all"]["n"],
        "all_decisions_executions_slices_and_drifts_recomputed": True, "original_references_exact": True,
        "mathematical_basis_verified": True, "tensor_cache_and_transform_reloaded_on_cpu": False,
        "admission": repeated["admission"], "cached_allocated_tensor_checks_referenced": True,
        "no_new_quality_or_latency_claim": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("new immutable independent CPU report required")
    result = audit(args.run, args)
    write_json(args.out, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
