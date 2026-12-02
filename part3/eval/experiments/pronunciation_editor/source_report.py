"""Independent freeze/report checks for the six matched source-readout arms."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tarfile
from collections import defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.editor.group_program import FEATURES, descriptors
from frontend.experiments.pronunciation_editor.program_choice import request
from frontend.experiments.pronunciation_editor.program_residual import load_tasks
from frontend.experiments.pronunciation_editor.program_source import (
    ARCHITECTURES,
    PARAMETERS,
    comparisons,
)
from frontend.experiments.pronunciation_editor.train import ARMS, schedule
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import request_hash, sha
from shared.paths import ROOT

from .context_report import summarize as context_report
from .execution_equivalence import analyze as execution_equivalence
from .group_confirmation_report import block_interval
from .program_report import check_history, source_fixes
from .report import paired_interval, prediction, report

NAMES = tuple(a + "_" + arm for a in ARCHITECTURES for arm in ARMS)


def audit_training(run, tasks, sources, *, allow_pilot=False):
    experiment = json.loads((run / "experiment.json").read_text())
    execution = json.loads((run.parent / "execution.json").read_text())
    bundle = json.loads((run / "frozen_heads.json").read_text())
    comparison = json.loads((run / "comparison.json").read_text())
    if (execution["exit_status"] != 0 or not execution["snapshot_verified"]
            or execution["archive_sha256"] != sha(run.parent / "code.tar")
            or execution["git_sha"] != experiment["git_sha"]
            or not bundle["complete"] or not bundle["frozen_before_exposed_transfer"]
            or bundle["experiment_sha256"] != sha(run / "experiment.json")
            or bundle["comparison_sha256"] != sha(run / "comparison.json")
            or bundle["pilot_only"] != comparison["pilot_only"]
            or (bundle["pilot_only"] and not allow_pilot)
            or set(bundle["head_freezes"]) != set(NAMES)
            or any(experiment[k] for k in ("confirmation_read", "original_corpus_holdout_read", "exposed_transfer_read"))):
        raise ValueError("complete successful frozen six-arm experiment required")
    pilot = bundle["pilot_only"]
    expected_caps = {"train_per_cell": 2, "validation_per_cell": 1} if pilot else {"train_per_cell": 0, "validation_per_cell": 0}
    if experiment["caps"] != expected_caps:
        raise ValueError("declared complete or compatibility input cohort required")
    with tarfile.open(run.parent / "code.tar") as archive:
        for name, digest in experiment["runtime_sources"].items():
            if digest != sha(ROOT / name) or hashlib.sha256(archive.extractfile(name).read()).hexdigest() != digest:
                raise ValueError("frozen source-head runtime changed: " + name)
    for task in tasks:
        for split in tasks[task]:
            if (sources[task][split]["sha256"] != experiment["sources"][task][split]["sha256"]
                    or len(tasks[task][split]) != experiment["task_pair_counts"][task][split]):
                raise ValueError("unchanged complete training/validation input bindings required")
    feature_manifest = json.loads((run / "feature_manifest.json").read_text())
    historical = json.loads((run / "historical_feature_parity.json").read_text())
    if (sha(run / "feature_manifest.json") != experiment["feature_manifest_sha256"]
            or sha(run / "source_features.jsonl") != feature_manifest["source_features_sha256"]
            or sha(run / "historical_feature_parity.json") != experiment["historical_parity_sha256"]
            or not feature_manifest["full_backbone_frozen"]
            or (not pilot and not historical.get("hidden_and_logits_identical"))):
        raise ValueError("bound source cache and required historical parity must precede fitting")
    rows = {r["id"]: r for task in tasks.values() for pairs in task.values()
            for p in pairs for r in (p["original"], p["mutation"])}
    prepared_rows = read(run / "source_features.jsonl")
    prepared = {p["id"]: p for p in prepared_rows}
    if len(prepared) != len(prepared_rows) or set(prepared) != set(rows):
        raise ValueError("complete unique source feature cohort required")
    metrics = feature_manifest["metrics"]
    cells = {(r["provenance"]["spec"], r["lang"]) for r in rows.values()}
    if (metrics["rows"] != len(rows) or metrics["batch_size"] != 8
            or metrics["metadata_poisoning_cells"] != len(cells) or metrics["actual_offset_probes"] != 3
            or {tuple(cell) for c in metrics["forward_checks"] for cell in c["cells"]} != cells
            or any(not c["canonical_hidden_and_logits_identical"]
                   or not 0 <= c["maximum_logit_difference"] <= 1e-5 for c in metrics["forward_checks"])
            or metrics["maximum_source_tokens"] != max(len(p["source_token_indices"]) for p in prepared_rows)
            or metrics["source_cache_bytes"] != len(rows) * metrics["maximum_source_tokens"] * 5120 * 2):
        raise ValueError("complete actual-token, source-mask and frozen-forward checks required")
    for key, row in rows.items():
        item = prepared[key]
        req = request(row)
        encoding = {k: item[k] for k in ("input_ids", "label_token_ids", "plans")}
        source_encoding = {k: v for k, v in item.items() if k not in ("id", "request_sha256", "source_encoding_sha256")}
        if (item["plans"] != req["legal_plans"] or item["request_sha256"] != request_hash(req)
                or item["encoding_sha256"] != hashlib.sha256(json.dumps(encoding, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                or item["source_encoding_sha256"] != hashlib.sha256(json.dumps(source_encoding, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                or item["descriptors"] != descriptors(row, item["plans"])
                or not item["source_token_indices"]
                or item["source_token_indices"] != sorted(set(item["source_token_indices"]))
                or not 0 <= min(item["source_token_indices"]) <= max(item["source_token_indices"]) < len(item["input_ids"])):
            raise ValueError("source-only canonical prefix, candidate or token-mask binding changed")
    predictions = {"frozen_prefix": {t: read(run / (t + "_frozen_prefix.jsonl")) for t in tasks},
                   "group_augmentation": {t: read(run / "comparison_predictions" / t / "group_augmentation.jsonl") for t in tasks}}
    configs = {}
    for name in NAMES:
        folder = run / name
        frozen = json.loads((folder / "freeze.json").read_text())
        expected_files = {"config.json", "head.pt", "best.json", "training_log.json", "metrics.json",
                          "reload_parity.json", "zero_parity.json", *[t + "_predictions.jsonl" for t in tasks]}
        if (sha(folder / "freeze.json") != bundle["head_freezes"][name]
                or set(frozen["files"]) != expected_files
                or any(not (folder / f).resolve().is_relative_to(folder.resolve()) or sha(folder / f) != h
                       for f, h in frozen["files"].items())):
            raise ValueError("complete unchanged head/configuration/prediction freeze required")
        cfg = json.loads((folder / "config.json").read_text())
        architecture, arm = name.split("_", 1)
        expected = {"architecture": architecture, "arm": arm, "hidden_size": 5120, "seed": 4,
            "width": 128 if architecture == "source" else None, "rank": 256 if architecture == "wide" else None,
            "trainable_parameters": PARAMETERS[architecture], "steps": 30 if pilot else 800,
            "eval_every": 10 if pilot else 100, "batch_pairs": 16, "lr": 2e-4, "weight_decay": .01, "dropout": 0.,
            "backbone_updated": False, "consistency_weight": .5 if arm == "consistency" else 0.,
            "original_second_slot": "duplicate_original" if arm == "original" else "counterfactual",
            "supervised_rows_per_step": 32, "gradient_clip": 1.,
            "features": list(FEATURES), "warmup_steps": 1 if pilot else 40,
            "selection": "equal_task_accuracy; includes_frozen_step_zero; earliest_on_tie"}
        if any(cfg[k] != v for k, v in {**experiment, **expected}.items()):
            raise ValueError("preregistered matched architecture and training recipe required")
        predictions[name] = {t: read(folder / (t + "_predictions.jsonl")) for t in tasks}
        check_history(json.loads((folder / "training_log.json").read_text()),
            json.loads((folder / "best.json").read_text()), cfg,
            {t: report(v["validation"], predictions["frozen_prefix"][t]) for t, v in tasks.items()},
            {t: report(v["validation"], predictions[name][t]) for t, v in tasks.items()})
        for filename in ("zero_parity.json", "reload_parity.json"):
            checks = json.loads((folder / filename).read_text())
            if set(checks) != set(tasks) or any(c["rows"] != 2 * len(tasks[t]["validation"])
                    or not c["picks_identical"] or not 0 <= c["maximum_logit_difference"] <= 1e-6 for t, c in checks.items()):
                raise ValueError("complete step-zero and selected-model reload parity required")
        configs[name] = cfg
    for architecture in ARCHITECTURES:
        if len({configs[architecture + "_" + arm]["initial_trainable_sha256"] for arm in ARMS}) != 1:
            raise ValueError("matched arms must use the same architecture initialization")
    steps = 30 if pilot else 800
    schedules = {t: schedule(len(v["train"]), steps, 8) for t, v in tasks.items()}
    batches = [[tasks[t]["train"][i]["id"] for t in tasks for i in schedules[t][step]] for step in range(steps)]
    if hashlib.sha256(json.dumps(batches).encode()).hexdigest() != experiment["schedule_sha256"]:
        raise ValueError("training exposure does not match the original balanced schedule")
    for policies in predictions.values():
        for task, entries in policies.items():
            report(tasks[task]["validation"], entries)
            for item in entries:
                logits = item["logits"]
                choices = prepared[item["id"]]["plans"]
                if (len(logits) != len(choices) or not all(math.isfinite(x) for x in logits)
                        or item["pick"] != max(range(len(logits)), key=logits.__getitem__)
                        or item["plan"] != choices[item["pick"]]
                        or any(item[k] != v for k, v in prediction(rows[item["id"]], item["plan"]).items())):
                    raise ValueError("saved prediction is not the complete executed legal argmax")
    checked = {"all_checks_pass": True, "pilot_only": pilot, "source_rows": len(rows),
        "learned_prediction_rows": 6 * sum(2 * len(v["validation"]) for v in tasks.values()),
        "complete_selection_exposure_and_freezes_verified": True, "actual_tensor_cache_reloaded_here": False,
        "report_sha256": sha(run / "comparison.json"), "bundle_sha256": sha(run / "frozen_heads.json"),
        "runtime_sources": experiment["runtime_sources"], "archive_sha256": execution["archive_sha256"]}
    return configs, predictions, prepared_rows, checked


def exposed_cohort(name, pairs, values):
    """Retain canonical scores and positive execution evidence with coarse blocks."""
    if name not in ("exposed_numeric", "exposed_context") or not set(NAMES).union(
            {"group_augmentation", "frozen_prefix"}).issubset(values):
        raise ValueError("both declared cohorts require every frozen head and primary control")
    contrasts = [("source_augmentation", "wide_augmentation"), ("source_consistency", "source_augmentation"),
        ("source_augmentation", "group_augmentation"), ("source_consistency", "group_augmentation"),
        ("wide_augmentation", "group_augmentation"), ("wide_consistency", "wide_augmentation"),
        ("source_augmentation", "source_original"), ("wide_augmentation", "wide_original")]
    contrasts = [(a + suffix, b + suffix) for a, b in contrasts for suffix in ("", "_fixes")]
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    values = dict(values)
    for policy, entries in list(values.items()):
        report(pairs, entries)
        if policy.endswith("_fixes"):
            continue
        table = {p["id"]: p for p in entries}
        values[policy + "_fixes"] = [prediction(r, source_fixes(r, table[r["id"]]["plan"]))
            if table[r["id"]].get("response_valid", True) else dict(table[r["id"]]) for r in rows]
    result = context_report(pairs, values) if name.endswith("context") else {
        "reports": {n: report(pairs, v) for n, v in values.items()}}
    result["contrasts"] = {a + "_minus_" + b: paired_interval(pairs, values[a], values[b]) for a, b in contrasts}
    counts, evidence = execution_equivalence(pairs, values)
    result["execution_equivalence"] = counts
    equal = {(e["policy"], e["source"]["id"]) for e in evidence}
    checked = {n: {p["id"]: p["complete_edit"] for p in entries} for n, entries in values.items()}
    union = {n: {p["id"]: p["complete_edit"] or (n, p["id"]) in equal for p in entries} for n, entries in values.items()}
    blocks, structural, families = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        key = row["context_template" if name.endswith("context") else "format_block"]
        blocks[key].append(row)
        structural[key.split(":", 1)[1]].append(row)
        families[row["family_id"]].append(row)
    result["by_block"] = {n: {k: {"n": len(part), "complete_edit": sum(checked[n][r["id"]] for r in part)}
                              for k, part in blocks.items()} for n in values}
    result["source_block_contrasts"] = {a + "_minus_" + b: {
        "language_blocks": block_interval(blocks, checked, a, b, name=name + "_language_blocks"),
        "structural_blocks": block_interval(structural, checked, a, b, name=name + "_structural_blocks")} for a, b in contrasts}
    result["execution_union_contrasts"] = {a + "_minus_" + b: {
        "families": block_interval(families, union, a, b, name=name + "_execution_families"),
        "language_blocks": block_interval(blocks, union, a, b, name=name + "_execution_language_blocks"),
        "structural_blocks": block_interval(structural, union, a, b, name=name + "_execution_structural_blocks")} for a, b in contrasts}
    errors = []
    tables = {n: {p["id"]: p for p in entries} for n, entries in values.items()}
    for row in rows:
        failed = [n for n in values if n.startswith(ARCHITECTURES) and not checked[n][row["id"]]]
        if failed:
            errors.append({"cohort": name, "source": row, "failed_policies": failed,
                               "predictions": {n: table[row["id"]] for n, table in tables.items()}})
    return result, values, evidence, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "numeric-data-dir", "context-data-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--allow-pilot", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("new immutable source-head audit directory required")
    exp = json.loads((args.run / "experiment.json").read_text())
    tasks, sources = load_tasks(args.numeric_data_dir, args.context_data_dir,
        exp["caps"]["train_per_cell"], exp["caps"]["validation_per_cell"])
    _, predictions, _, checked = audit_training(args.run, tasks, sources, allow_pilot=args.allow_pilot)
    result = comparisons(tasks, predictions, args.out)
    if result != json.loads((args.run / "comparison.json").read_text())["tasks"]:
        raise ValueError("recomputed complete reports and intervals differ")
    for path in args.out.rglob("*.jsonl"):
        if sha(path) != sha(args.run / path.relative_to(args.out)):
            raise ValueError("recomputed prediction/error/equivalence rows differ")
    checked["all_reports_intervals_predictions_recomputed"] = True
    checked["auditor_sha256"] = sha(Path(__file__))
    write_json(args.out / "audit.json", checked)
    print(json.dumps({k: v for k, v in checked.items() if k != "runtime_sources"}, sort_keys=True))


if __name__ == "__main__":
    main()
