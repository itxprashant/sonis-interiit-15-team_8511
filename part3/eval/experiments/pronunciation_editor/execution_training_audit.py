"""Independent CPU audit/replay of frozen seven-arm objective experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.editor.group_program import FEATURES, descriptors
from frontend.experiments.pronunciation_editor.confirm import parity
from frontend.experiments.pronunciation_editor.execution_targets import (
    ARMS,
    POLICY,
    positive_statistics,
    supervision,
)
from frontend.experiments.pronunciation_editor.program_choice import request
from frontend.experiments.pronunciation_editor.program_execution import RUNTIME_FILES
from frontend.experiments.pronunciation_editor.program_residual import load_tasks
from frontend.experiments.pronunciation_editor.train import schedule
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .execution_objective_report import comparisons
from .execution_target_audit import audit_pairs
from .report import prediction, report


def check_history(history, best, config, baseline_reports, selected_reports, selected_positive):
    validation = [v for v in history if "validation" in v]
    training = [v for v in history if "mean_losses" in v]
    steps, every = config["steps"], config["eval_every"]
    if (len(validation) + len(training) != len(history)
            or [v["step"] for v in validation] != list(range(0, steps + 1, every))
            or [v["step"] for v in training] != list(range(50, steps, 50)) + [steps]):
        raise ValueError("complete declared checkpoint and loss history required")
    for frame in validation:
        if set(frame["validation"]) != set(baseline_reports) or set(frame["positive_validation"]) != set(baseline_reports):
            raise ValueError("all tasks required at every checkpoint")
        for task in baseline_reports:
            canonical = frame["validation"][task]["slices"]["all"]
            positive = frame["positive_validation"][task]
            n = baseline_reports[task]["slices"]["all"]["n"]
            if (canonical["n"] != n or positive["n"] != n
                    or not 0 <= canonical["complete_edit"] <= positive["verified_execution_union"] <= n
                    or canonical["accuracy"] != canonical["complete_edit"] / n
                    or positive["accuracy"] != positive["verified_execution_union"] / n
                    or not math.isfinite(positive["mean_positive_set_nll"])
                    or positive["mean_positive_set_nll"] < -1e-9):
                raise ValueError("canonical and positive execution counts must remain separate and complete")
        macro = sum(v["accuracy"] for v in frame["positive_validation"].values()) / len(baseline_reports)
        canonical_macro = sum(v["slices"]["all"]["accuracy"] for v in frame["validation"].values()) / len(baseline_reports)
        if frame["macro_accuracy"] != macro or frame["canonical_macro_accuracy"] != canonical_macro:
            raise ValueError("selection must use the common positive-execution union")
    selected = max(validation, key=lambda v: v["macro_accuracy"])
    if (validation[0]["validation"] != baseline_reports or best["step"] != selected["step"]
            or best["macro_accuracy"] != selected["macro_accuracy"]
            or best["canonical_macro_accuracy"] != selected["canonical_macro_accuracy"]
            or best["reports"] != selected["validation"] or best["reports"] != selected_reports
            or best["positive_reports"] != selected["positive_validation"]
            or best["positive_reports"] != selected_positive):
        raise ValueError("earliest best checkpoint, step zero and complete selected outputs must agree")
    for frame in training:
        losses = frame["mean_losses"]
        if (frame["loss_names"] != ["total", "edit_CE", "fact_JS", "operation_JS"] or len(losses) != 4
                or any(not math.isfinite(x) or x < -1e-6 for x in losses)
                or abs(losses[0] - losses[1] - config["consistency_weight"] * (losses[2] + losses[3]) / 2) > 1e-6
                or (config["consistency_weight"] == 0 and losses[2:] != [0., 0.])):
            raise ValueError("complete finite declared CE/consistency loss history required")


def audit_training(run, numeric, context, index_run, group_run, *, allow_pilot=False):
    experiment = json.loads((run / "experiment.json").read_text())
    execution = json.loads((run.parent / "execution.json").read_text())
    manifest = json.loads((run.parent / "manifest.json").read_text())
    bundle = json.loads((run / "frozen_heads.json").read_text())
    comparison = json.loads((run / "comparison.json").read_text())
    pilot = bundle["pilot_only"]
    caps = {"train_per_cell": 2, "validation_per_cell": 1} if pilot else {"train_per_cell": 0, "validation_per_cell": 0}
    if (experiment["policy"] != POLICY or bundle["policy"] != POLICY
            or not bundle["complete"] or not bundle["frozen_before_exposed_transfer"]
            or set(bundle["arms"]) != set(ARMS) or set(bundle["head_freezes"]) != set(ARMS)
            or execution["exit_status"] != 0 or not execution["snapshot_verified"]
            or execution["git_sha"] != experiment["git_sha"]
            or execution["archive_sha256"] != manifest["code_archive_sha256"]
            or execution["archive_sha256"] != sha(run.parent / "code.tar")
            or experiment["caps"] != caps or (pilot and not allow_pilot)
            or comparison["pilot_only"] != pilot or comparison["policy"] != POLICY
            or set(comparison["performance"]) != set(ARMS)
            or any(comparison[k] for k in ("confirmation_read", "original_corpus_holdout_read", "exposed_transfer_read"))
            or any(experiment[k] for k in ("backbone_loaded", "backbone_updated", "confirmation_read",
                                           "original_corpus_holdout_read", "exposed_transfer_read"))):
        raise ValueError("complete successful frozen objective experiment required")
    for field, filename in (("experiment_sha256", "experiment.json"), ("comparison_sha256", "comparison.json"),
                            ("canonical_reproduction_sha256", "canonical_reproduction.json")):
        if bundle[field] != sha(run / filename):
            raise ValueError("outer seven-head freeze changed")
    if set(experiment["runtime_sources"]) != set(RUNTIME_FILES):
        raise ValueError("complete frozen runtime inventory required")
    with tarfile.open(run.parent / "code.tar") as archive:
        for file, digest in experiment["runtime_sources"].items():
            if sha(ROOT / file) != digest or hashlib.sha256(archive.extractfile(file).read()).hexdigest() != digest:
                raise ValueError("frozen objective runtime source changed: " + file)
    full_tasks, _ = load_tasks(numeric, context, 0, 0)
    tasks, sources = load_tasks(numeric, context, caps["train_per_cell"], caps["validation_per_cell"])
    for task, parts in tasks.items():
        for split, pairs in parts.items():
            if (sources[task][split]["sha256"] != experiment["sources"][task][split]["sha256"]
                    or len(pairs) != experiment["task_pair_counts"][task][split]):
                raise ValueError("unchanged complete or fixed compatibility sources required")
    features = json.loads((run / "feature_manifest.json").read_text())
    old_features = json.loads((index_run / "feature_manifest.json").read_text())
    if (experiment["feature_manifest_sha256"] != sha(run / "feature_manifest.json")
            or experiment["source_features_sha256"] != sha(run / "source_features.jsonl")
            or sha(run / "source_features.jsonl") != sha(index_run / "source_features.jsonl")
            or features["prior_source_features_sha256"] != sha(run / "source_features.jsonl")
            or features["prior_feature_manifest_sha256"] != sha(index_run / "feature_manifest.json")
            or features["prior_feature_sha256"] != old_features["feature_sha256"]
            or features["descriptors_sha256"] != sha(run / "group_descriptors.jsonl")
            or features["features"] != list(FEATURES) or features["metadata_poisoning_cells"] != 6
            or not features["full_backbone_frozen"] or features["backbone_loaded"]
            or not features["all_candidate_reversals_verified"]):
        raise ValueError("unchanged source-only canonical feature cache/descriptors required")
    full_rows = {r["id"]: r for t in full_tasks.values() for pairs in t.values()
                 for p in pairs for r in (p["original"], p["mutation"])}
    prepared_rows = read(run / "source_features.jsonl")
    prepared = {r["id"]: r for r in prepared_rows}
    encoded = read(run / "group_descriptors.jsonl")
    if (len(prepared) != len(prepared_rows) or set(prepared) != set(full_rows)
            or features["rows"] != len(prepared) or len(encoded) != len(prepared)):
        raise ValueError("complete cached feature cohort required")
    for p, d in zip(prepared_rows, encoded):
        row = full_rows[p["id"]]
        if p["plans"] != request(row)["legal_plans"] or d != {"id": p["id"],
                "descriptors": descriptors(row, p["plans"]), "source_encoding_sha256": p["encoding_sha256"]}:
            raise ValueError("source-bound prompt ordering or descriptors changed")
    rows = {r["id"]: r for t in tasks.values() for pairs in t.values()
            for p in pairs for r in (p["original"], p["mutation"])}
    targets = {k: supervision(r, prepared[k]["plans"]) for k, r in rows.items()}
    saved_targets = read(run / "loss_supervision.jsonl")
    sensitivity = {t + "_" + s: audit_pairs(p)[0] for t, parts in tasks.items() for s, p in parts.items()}
    if (len(saved_targets) != len(targets) or {p["id"]: p for p in saved_targets} != targets
            or experiment["loss_supervision_sha256"] != sha(run / "loss_supervision.jsonl")
            or experiment["positive_sensitivity_sha256"] != sha(run / "positive_sensitivity.json")
            or json.loads((run / "positive_sensitivity.json").read_text()) != sensitivity):
        raise ValueError("complete positive supervision or loss-only sensitivity changed")
    steps, every = (30, 10) if pilot else (800, 100)
    schedules = {t: schedule(len(v["train"]), steps, 8) for t, v in tasks.items()}
    batch_ids = [[tasks[t]["train"][i]["id"] for t in tasks for i in schedules[t][s]] for s in range(steps)]
    if experiment["schedule_sha256"] != hashlib.sha256(json.dumps(batch_ids).encode()).hexdigest():
        raise ValueError("matched pair exposure changed")
    group = json.loads((group_run / "experiment.json").read_text())
    if (experiment["prior_group_experiment_sha256"] != sha(group_run / "experiment.json")
            or experiment["versions"] != group["versions"]
            or (not pilot and experiment["schedule_sha256"] != group["schedule_sha256"])):
        raise ValueError("historical control/cache provenance changed")
    predictions = {n: {} for n in ("frozen_prefix", "historical_group_augmentation", *ARMS)}
    for task, parts in tasks.items():
        ids = {r["id"] for p in parts["validation"] for r in (p["original"], p["mutation"])}
        predictions["frozen_prefix"][task] = read(run / (task + "_frozen_prefix.jsonl"))
        if {p["id"]: p for p in predictions["frozen_prefix"][task]} != {
                p["id"]: p for p in read(index_run / (task + "_frozen_prefix.jsonl")) if p["id"] in ids}:
            raise ValueError("frozen prefix reference changed")
        predictions["historical_group_augmentation"][task] = [p for p in read(
            group_run / "augmentation" / (task + "_predictions.jsonl")) if p["id"] in ids]
    baseline = {t: report(parts["validation"], predictions["frozen_prefix"][t]) for t, parts in tasks.items()}
    baseline_positive = {t: positive_statistics(parts["validation"], predictions["frozen_prefix"][t], targets)
                         for t, parts in tasks.items()}
    configs = {}
    for name, (target_kind, exposure, projection) in ARMS.items():
        folder = run / name; bound = json.loads((folder / "freeze.json").read_text())["files"]
        required = {"config.json", "head.pt", "best.json", "training_log.json", "metrics.json",
                    "reload_parity.json", "zero_parity.json", *[t + "_predictions.jsonl" for t in tasks]}
        if (bundle["head_freezes"][name] != sha(folder / "freeze.json") or set(bound) != required
                or any(sha(folder / file) != digest for file, digest in bound.items())):
            raise ValueError("complete immutable selected-head files required")
        cfg = json.loads((folder / "config.json").read_text()); configs[name] = cfg
        expected = {"arm": name, "positive_targets": target_kind, "exposure": exposure,
            "consistency_projection": projection, "rank": 4, "hidden_size": 5120, "features": list(FEATURES),
            "trainable_parameters": 20535, "lr": 2e-4, "steps": steps, "eval_every": every, "batch_pairs": 16,
            "supervised_rows_per_step": 32, "consistency_weight": .5 if projection != "none" else 0.,
            "dropout": 0., "weight_decay": .01, "gradient_clip": 1., "warmup_steps": max(1, steps // 20), "seed": 4,
            "backbone_updated": False, "selection": "equal_task_positive_execution_union; includes_step_zero; earliest_on_tie"}
        if any(cfg[k] != v for k, v in {**experiment, **expected}.items()):
            raise ValueError("fixed matched seven-arm recipe changed")
        selected_reports, positive = {}, {}
        for task, parts in tasks.items():
            values = read(folder / (task + "_predictions.jsonl")); predictions[name][task] = values
            selected_reports[task] = report(parts["validation"], values)
            positive[task] = positive_statistics(parts["validation"], values, targets)
            for p in values:
                expected_prediction = prediction(rows[p["id"]], prepared[p["id"]]["plans"][p["pick"]])
                if any(p[k] != v for k, v in expected_prediction.items()):
                    raise ValueError("saved learned output differs from its legal source-bound argmax")
        history = json.loads((folder / "training_log.json").read_text())
        if history[0]["positive_validation"] != baseline_positive:
            raise ValueError("step-zero positive execution statistics changed")
        check_history(history, json.loads((folder / "best.json").read_text()), cfg, baseline, selected_reports, positive)
        metrics = json.loads((folder / "metrics.json").read_text())
        if (metrics != comparison["performance"][name] or metrics["trainable_parameters"] != 20535
                or not metrics["cached_training_only"] or not math.isfinite(metrics["seconds"])
                or metrics["seconds"] <= 0 or metrics["peak_memory_bytes"] <= 0):
            raise ValueError("complete measured head performance required")
        for filename, tolerance in (("zero_parity.json", 0.), ("reload_parity.json", 1e-6)):
            values = json.loads((folder / filename).read_text())
            if set(values) != set(tasks) or any(not v["picks_identical"]
                    or v["rows"] != 2 * len(tasks[t]["validation"])
                    or not 0 <= v["maximum_logit_difference"] <= tolerance for t, v in values.items()):
                raise ValueError("complete zero-initialization and selected-weight replay required")
    if len({c["initial_trainable_sha256"] for c in configs.values()}) != 1:
        raise ValueError("identical seven-arm initialization required")
    for arm in ("original", "augmentation", "consistency"):
        folder = group_run / arm
        bound = json.loads((folder / "freeze.json").read_text())["files"]
        if any(sha(folder / f) != digest for f, digest in bound.items()):
            raise ValueError("historical control freeze changed")
    if configs["canonical_original"]["initial_trainable_sha256"] != json.loads(
            (group_run / "original/config.json").read_text())["initial_trainable_sha256"]:
        raise ValueError("same rank-four historical initialization required in compatibility too")
    reproduction = json.loads((run / "canonical_reproduction.json").read_text())
    if reproduction["required"] != (not pilot) or reproduction["pilot_only"] != pilot:
        raise ValueError("explicit historical-control reproduction scope required")
    if set(reproduction["arms"]) != (set() if pilot else {"canonical_" + a for a in ("original", "augmentation", "consistency")}):
        raise ValueError("complete declared canonical reproduction scope required")
    if not pilot:
        for arm in ("original", "augmentation", "consistency"):
            name = "canonical_" + arm
            before = json.loads((group_run / arm / "training_log.json").read_text())
            after = json.loads((run / name / "training_log.json").read_text())
            if ({v["step"]: v["validation"] for v in before if "validation" in v}
                    != {v["step"]: v["validation"] for v in after if "validation" in v}):
                raise ValueError("canonical control failed historical trajectory reproduction")
            if configs[name]["initial_trainable_sha256"] != json.loads(
                    (group_run / arm / "config.json").read_text())["initial_trainable_sha256"]:
                raise ValueError("canonical control initialization changed")
            old_best = json.loads((group_run / arm / "best.json").read_text())
            new_best = json.loads((run / name / "best.json").read_text())
            checks = {} if old_best["step"] != new_best["step"] else {
                t: parity(read(group_run / arm / (t + "_predictions.jsonl")), predictions[name][t]) for t in tasks}
            expected = {"canonical_validation_trajectory_identical": True, "initialization_identical": True,
                "old_selected_step": old_best["step"], "positive_union_selected_step": new_best["step"],
                "same_step_prediction_parity": checks}
            if reproduction["arms"][name] != expected:
                raise ValueError("historical selected-model reproduction evidence changed")
    return tasks, predictions, configs, {"all_checks_pass": True, "pilot_only": pilot,
        "training_snapshot": experiment["git_sha"], "source_rows": len(rows), "cached_feature_rows": len(prepared),
        "learned_prediction_rows": sum(len(p) for n in ARMS for p in predictions[n].values()),
        "report_sha256": sha(run / "comparison.json"), "bundle_sha256": sha(run / "frozen_heads.json"),
        "all_positive_targets_and_loss_views_recomputed": True, "complete_selection_exposure_verified": True,
        "actual_tensor_cache_reloaded_here": False, "archive_sha256": execution["archive_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "numeric-data-dir", "context-data-dir", "index-run", "group-run", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--allow-pilot", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("new immutable independent audit directory required")
    tasks, predictions, _, checked = audit_training(args.run, args.numeric_data_dir,
        args.context_data_dir, args.index_run, args.group_run, allow_pilot=args.allow_pilot)
    actual = comparisons(tasks, predictions, args.out)
    if actual != json.loads((args.run / "comparison.json").read_text())["tasks"]:
        raise ValueError("complete independent report and interval replay differs")
    for path in args.out.rglob("*.jsonl"):
        if sha(path) != sha(args.run / path.relative_to(args.out)):
            raise ValueError("recomputed predictions, errors or positive proofs differ")
    checked.update(all_reports_intervals_predictions_recomputed=True, auditor_sha256=sha(Path(__file__)))
    write_json(args.out / "audit.json", checked)
    print(json.dumps(checked, sort_keys=True))


if __name__ == "__main__":
    main()
