"""Frozen seven-arm transfer contract and independent CPU report replay."""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.pronunciation_editor.backbone_control import load_prepared
from frontend.experiments.pronunciation_editor.confirm import parity
from frontend.experiments.pronunciation_editor.execution_targets import ARMS
from frontend.experiments.pronunciation_editor.program_execution import (
    RUNTIME_FILES as TRAINING_FILES,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .execution_objective_report import comparisons
from .execution_training_audit import audit_training

POLICY = "frozen_execution_objective_exposed_transfer_v1"
EXPOSED_SHA = "4bae337044876f6b5bf24f8dc97a84e062bd439a8a64ca28e489cd46441acd83"
COHORTS = ("exposed_numeric", "exposed_context")
REFERENCES = {
    "frozen_prefix": "frozen_prefix",
    "historical_group_augmentation": "group_augmentation",
    "index_augmentation": "index_augmentation",
    "incumbent_repaired": "incumbent_fixes",
}
RUNTIME_FILES = tuple(sorted(set(TRAINING_FILES).union((
    "frontend/experiments/pronunciation_editor/program_execution_transfer.py",
    "frontend/experiments/pronunciation_editor/program_confirm.py",
    "frontend/experiments/pronunciation_editor/program_group_confirm.py",
    "frontend/experiments/pronunciation_editor/backbone_control.py",
    "frontend/fallback/propose.py", "frontend/experiments/retrieval_research/llm.py",
    "eval/experiments/pronunciation_editor/execution_training_audit.py",
    "eval/experiments/pronunciation_editor/execution_transfer_report.py",
))))


def check_mode(validation_only, exposed_data, exposed_sha):
    if validation_only:
        if exposed_data is not None or exposed_sha is not None:
            raise ValueError("validation-only mode must not receive exposed sources")
    elif exposed_data is None or exposed_sha != EXPOSED_SHA:
        raise ValueError("the complete preregistered exposed pack and checksum are required")


def verify_gate(gate, bundle_sha):
    """An incomplete replay may not admit even the already-exposed data."""
    if (gate["policy"] != POLICY or gate["training_bundle_sha256"] != bundle_sha
            or not gate["all_checks_pass"] or gate["exposed_data_read"]
            or not gate["descriptors_identical"] or gate["tensors"]["rows"] != 2160
            or gate["tensors"]["feature_maximum_differences"] != {"hidden": 0., "logits": 0.}
            or set(gate["heads"]) != {"frozen_prefix", *ARMS}):
        raise ValueError("complete exact validation feature and seven-head replay required")
    for parts in gate["heads"].values():
        if set(parts) != {"numeric", "context"}:
            raise ValueError("both complete old validation tasks are required")
        for task, expected in (("numeric", 720), ("context", 1440)):
            check = parts[task]
            if (check["rows"] != expected or not check["picks_identical"]
                    or check["maximum_logit_difference"] != 0. or check["tolerance"] != 0.):
                raise ValueError("every complete selected-head output must reproduce exactly")


def open_exposed(directory, expected_sha, gate, bundle_sha):
    verify_gate(gate, bundle_sha)
    if expected_sha != EXPOSED_SHA or sha(directory / "manifest.json") != expected_sha:
        raise ValueError("the pinned exposed manifest changed")
    pack = load_prepared(directory)
    if pack["pilot_only"] or not pack["posthoc_on_exposed_confirmation"]:
        raise ValueError("complete already-exposed cohorts required")
    tasks, references = {}, {name: {} for name in REFERENCES}
    for cohort in COHORTS:
        info = pack["cohorts"][cohort]
        pairs = read(directory / info["source"])
        ids = [row["id"] for pair in pairs for row in (pair["original"], pair["mutation"])]
        if len(pairs) != 360 or len(set(ids)) != 720 or info["rows"] != 720:
            raise ValueError("each exposed cohort must retain all 360 distinct pairs")
        tasks[cohort] = {"validation": pairs}
        for name, original in REFERENCES.items():
            references[name][cohort] = read(directory / info["references"][original]["file"])
    return tasks, references


def report_predictions(tasks, predictions, references, out):
    if (set(tasks) != set(COHORTS) or set(predictions) != {"frozen_prefix", *ARMS}
            or set(references) != set(REFERENCES)
            or any(set(p) != set(COHORTS) for p in (*predictions.values(), *references.values()))):
        raise ValueError("all seven learned arms, both cohorts and fixed references required")
    checks = {task: parity(references["frozen_prefix"][task], predictions["frozen_prefix"][task], tolerance=0.)
              for task in COHORTS}
    result = comparisons(tasks, dict(references, **predictions), out)
    return result, checks


def check_inventory(result):
    names = set(REFERENCES).union(ARMS)
    expected = {f"comparison_predictions/{task}/{name}{suffix}.jsonl"
                for task in COHORTS for name in names for suffix in ("", "_fixes")}
    if (set(result["prediction_files"]) != expected
            or set(result["feature_manifests"]) != {"validation", "exposed"}
            or set(result["metrics"]) != {"validation", "exposed"}
            or set(result["tasks"]) != set(COHORTS)):
        raise ValueError("complete raw/fixed policy, feature and cohort inventories required")


def audit(args):
    if args.out.exists():
        raise ValueError("new immutable transfer replay directory required")
    run = args.run
    result = json.loads((run / "comparison.json").read_text())
    check_inventory(result)
    execution = json.loads((run.parent / "execution.json").read_text())
    manifest = json.loads((run.parent / "manifest.json").read_text())
    tasks, saved, _, trained = audit_training(args.training_run, args.numeric_data_dir,
        args.context_data_dir, args.index_run, args.group_run)
    bundle = sha(args.training_run / "frozen_heads.json")
    if (result["policy"] != POLICY or execution["exit_status"] != 0 or not execution["snapshot_verified"]
            or execution["git_sha"] != result["git_sha"] or manifest["git_sha"] != result["git_sha"]
            or execution["archive_sha256"] != manifest["code_archive_sha256"]
            or execution["archive_sha256"] != sha(run.parent / "code.tar")
            or result["training_bundle_sha256"] != bundle or result["training_audit"] != trained
            or not result["no_fitting"] or not result["no_model_selection"]
            or not result["posthoc_on_exposed_confirmation"] or result["original_corpus_holdout_read"]
            or result["fresh_confirmation_read"] or set(result["runtime_sources"]) != set(RUNTIME_FILES)):
        raise ValueError("successful immutable seven-arm transfer and training bindings required")
    with tarfile.open(run.parent / "code.tar") as archive:
        for path, digest in result["runtime_sources"].items():
            if sha(ROOT / path) != digest or hashlib.sha256(archive.extractfile(path).read()).hexdigest() != digest:
                raise ValueError("transfer runtime differs from its allocated archive: " + path)
    gate = json.loads((run / "validation_gate.json").read_text())
    verify_gate(gate, bundle)
    if result["validation_gate_sha256"] != sha(run / "validation_gate.json"):
        raise ValueError("actual validation gate changed")
    if gate["actual_validation_feature_manifest_sha256"] != result["feature_manifests"]["validation"]:
        raise ValueError("actual validation feature binding differs from admission")
    for name in ("frozen_prefix", *ARMS):
        for task in tasks:
            values = read(run / "validation_predictions" / task / (name + ".jsonl"))
            if values != saved[name][task] or parity(saved[name][task], values, tolerance=0.) != gate["heads"][name][task]:
                raise ValueError("complete saved validation replay differs from frozen training")
    features = json.loads((args.index_run / "feature_manifest.json").read_text())
    if result["model"] != features["model"] or result["versions"] != features["versions"]:
        raise ValueError("actual frozen backbone/tokenizer/library identities changed")
    for phase, digest in result["feature_manifests"].items():
        path = run / phase / "feature_manifest.json"
        current = json.loads(path.read_text())
        if (sha(path) != digest or not current["source_only"]
                or current["source_features_sha256"] != sha(run / phase / "source_features.jsonl")
                or current["metrics"] != result["metrics"][phase]
                or current["metrics"]["rows"] != (2160 if phase == "validation" else 1440)):
            raise ValueError("source encodings or measured feature records changed")
    for path, digest in result["prediction_files"].items():
        if sha(run / path) != digest:
            raise ValueError("saved complete transfer prediction changed")
    exposed, references = open_exposed(args.exposed_data, result["exposed_manifest_sha256"], gate, bundle)
    raw = {name: {task: read(run / "comparison_predictions" / task / (name + ".jsonl"))
                  for task in COHORTS} for name in ("frozen_prefix", *ARMS)}
    actual, prefix_checks = report_predictions(exposed, raw, references, args.out)
    if actual != result["tasks"] or prefix_checks != result["exposed_prefix_parity"]:
        raise ValueError("complete independent exposed reports and intervals differ")
    for path in args.out.rglob("*.jsonl"):
        if sha(path) != sha(run / path.relative_to(args.out)):
            raise ValueError("recomputed outputs, errors or positive proofs differ")
    if (result["errors_sha256"] != sha(run / "errors.jsonl")
            or result["equivalence_sha256"] != sha(run / "equivalent_outputs.jsonl")):
        raise ValueError("complete failure or positive execution evidence changed")
    checked = {"all_checks_pass": True, "report_sha256": sha(run / "comparison.json"),
        "all_training_and_selected_head_bindings_verified": True, "all_reports_intervals_predictions_recomputed": True,
        "exact_validation_replay_verified_in_allocation": True, "actual_tensor_cache_reloaded_here": False,
        "no_new_confirmation": True, "auditor_sha256": sha(Path(__file__))}
    write_json(args.out / "audit.json", checked)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "training-run", "numeric-data-dir", "context-data-dir", "index-run", "group-run", "exposed-data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(audit(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
