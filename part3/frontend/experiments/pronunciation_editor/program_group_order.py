"""Frozen group-head inference on the existing rotated-prompt development cache."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.order_report import summarize as order_report
from eval.experiments.pronunciation_editor.program_report import (
    audit,
    check_history,
    source_fixes,
)
from eval.experiments.pronunciation_editor.report import (
    paired_interval,
    prediction,
    report,
)
from frontend.editor.group_program import FEATURES, build
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import request_hash, sha
from shared.paths import ROOT

from .confirm import parity
from .program_group import cached_features, comparisons, evaluate, offset_scorer
from .program_permutation import ordered_request, semantic_key
from .program_residual import load_tasks
from .train import ARMS, schedule


def validate_group_run(run, tasks, sources):
    experiment = json.loads((run / "experiment.json").read_text())
    execution = json.loads((run.parent / "execution.json").read_text())
    manifest = json.loads((run.parent / "manifest.json").read_text())
    if (execution["exit_status"] != 0 or not execution["snapshot_verified"]
            or execution["archive_sha256"] != sha(run.parent / "code.tar")
            or execution["archive_sha256"] != manifest["code_archive_sha256"]
            or experiment["git_sha"] != execution["git_sha"]
            or any(experiment["caps"].values()) or experiment["confirmation_read"]
            or experiment["original_corpus_holdout_read"]):
        raise ValueError("complete verified full group training required")
    for task in tasks:
        for split in tasks[task]:
            if sources[task][split]["sha256"] != experiment["sources"][task][split]["sha256"]:
                raise ValueError("unchanged full joint training/validation inputs required")
    for name, digest in experiment["runtime_sources"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("frozen group runtime source changed: " + name)
    if experiment["versions"] != {k: metadata.version(k) for k in ("torch", "transformers")}:
        raise ValueError("frozen group libraries changed")
    configs, saved = {}, {n: {} for n in ("frozen_prefix", *ARMS, "descriptor_offsets")}
    for task in tasks:
        saved["frozen_prefix"][task] = read(run / (task + "_frozen_prefix.jsonl"))
    for name in (*ARMS, "descriptor_offsets"):
        folder = run / name
        bound = json.loads((folder / "freeze.json").read_text())["files"]
        required = {"offsets.json", "reload_parity.json"} if name == "descriptor_offsets" else {
            "config.json", "head.pt", "best.json", "reload_parity.json", "training_log.json", "metrics.json"}
        required |= {t + "_predictions.jsonl" for t in tasks}
        if set(bound) != required or any(sha(folder / f) != h for f, h in bound.items()):
            raise ValueError("complete unchanged group/control freezes required")
        for task in tasks:
            saved[name][task] = read(folder / (task + "_predictions.jsonl"))
        if name == "descriptor_offsets":
            continue
        cfg = json.loads((folder / "config.json").read_text())
        if (cfg["steps"] != 800 or cfg["batch_pairs"] != 16 or cfg["rank"] != 4
                or cfg["features"] != list(FEATURES) or cfg["trainable_parameters"] != 20535
                or any(cfg[k] != v for k, v in experiment.items())):
            raise ValueError("full frozen group architecture and exposure required")
        check_history(json.loads((folder / "training_log.json").read_text()),
            json.loads((folder / "best.json").read_text()), cfg,
            {t: report(v["validation"], saved["frozen_prefix"][t]) for t, v in tasks.items()},
            {t: report(v["validation"], saved[name][t]) for t, v in tasks.items()})
        configs[name] = cfg
    if len({c["initial_trainable_sha256"] for c in configs.values()}) != 1:
        raise ValueError("identical matched-arm initialization required")
    schedules = {t: schedule(len(v["train"]), 800, 8) for t, v in tasks.items()}
    batches = [[tasks[t]["train"][i]["id"] for t in tasks for i in schedules[t][step]] for step in range(800)]
    if hashlib.sha256(json.dumps(batches).encode()).hexdigest() != experiment["schedule_sha256"]:
        raise ValueError("frozen matched training schedule changed")
    return configs, saved, experiment


def predict(run, tasks, features, prepared, indices, configs):
    import torch
    _, _, baseline = evaluate(tasks, features, prepared, indices)
    outputs = {"frozen_prefix": baseline}
    offsets = json.loads((run / "descriptor_offsets/offsets.json").read_text())
    _, _, outputs["descriptor_offsets"] = evaluate(
        tasks, features, prepared, indices, offset_scorer(features, offsets))
    for name, cfg in configs.items():
        model = build(cfg["hidden_size"], rank=cfg["rank"]).eval()
        model.load_state_dict(torch.load(run / name / "head.pt", map_location="cuda", weights_only=True))
        def score(ids, model=model):
            return model(features["hidden"][ids], features["logits"][ids], features["descriptors"][ids])
        _, _, outputs[name] = evaluate(tasks, features, prepared, indices, score)
        del model
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group-run", type=Path, required=True)
    p.add_argument("--index-run", type=Path, required=True)
    p.add_argument("--rotated-run", type=Path, required=True)
    p.add_argument("--numeric-data-dir", type=Path, required=True)
    p.add_argument("--context-data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("new immutable group order probe required")
    tasks, sources = load_tasks(a.numeric_data_dir, a.context_data_dir, 0, 0)
    _prior, _, checked = audit(a.index_run, tasks)
    configs, saved, experiment = validate_group_run(a.group_run, tasks, sources)
    group_features = json.loads((a.group_run / "feature_manifest.json").read_text())
    if (group_features["prior_feature_manifest_sha256"] != sha(a.index_run / "feature_manifest.json")
            or experiment["feature_manifest_sha256"] != sha(a.group_run / "feature_manifest.json")):
        raise ValueError("group heads must use the exact audited index feature source")
    rotation = json.loads((a.rotated_run / "comparison.json").read_text())
    rotated_manifest = json.loads((a.rotated_run / "feature_manifest.json").read_text())
    rotated_execution = json.loads((a.rotated_run.parent / "execution.json").read_text())
    if (rotated_execution["exit_status"] != 0 or rotation["rotation"] != 1
            or not rotation["no_fitting"] or rotation["confirmation_read"]
            or rotation["feature_manifest_sha256"] != sha(a.rotated_run / "feature_manifest.json")
            or rotated_manifest["canonical_real_rows"] != 48
            or any(v != 0 for cell in rotated_manifest["canonical_feature_differences"] for v in cell.values())
            or rotated_manifest["model"] != json.loads((a.index_run / "feature_manifest.json").read_text())["model"]):
        raise ValueError("the original verified, source-only rotated feature cache is required")
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(4)
    torch.cuda.manual_seed_all(4)
    canonical_dir = a.out / "canonical_features"
    canonical_dir.mkdir()
    prepared, features, indices = cached_features(a.index_run, tasks, canonical_dir)
    if sha(canonical_dir / "group_descriptors.jsonl") != group_features["descriptors_sha256"]:
        raise ValueError("canonical candidate descriptors changed")
    actual = predict(a.group_run, tasks, features, prepared, indices, configs)
    checks = {n: {t: parity(saved[n][t], v) for t, v in values.items()} for n, values in actual.items()}
    write_json(a.out / "canonical_parity.json", checks)
    print(json.dumps({"canonical_parity": True, "policies": len(checks), "rows": 2160}), flush=True)
    del features
    canonical_plans = {x["id"]: x["plans"] for x in prepared}
    rotated_dir = a.out / "rotated_features"
    rotated_dir.mkdir()
    prepared, features, indices = cached_features(a.rotated_run, tasks, rotated_dir)
    rows = {r["id"]: r for v in tasks.values() for pair in v["validation"] for r in (pair["original"], pair["mutation"])}
    if set(indices) != set(rows):
        raise ValueError("complete unchanged rotated development cohort required")
    for item in prepared:
        row = rows[item["id"]]
        original = canonical_plans[row["id"]]
        request = ordered_request(row, 1)
        encoding = {k: item[k] for k in ("input_ids", "label_token_ids", "plans")}
        if (item["plans"] != original[-1:] + original[:-1]
                or request_hash(request) != item["request_sha256"]
                or hashlib.sha256(json.dumps(encoding, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                   != item["encoding_sha256"]):
            raise ValueError("only the existing complete one-place prompt rotation is allowed")
    rotated = predict(a.group_run, tasks, features, prepared, indices, configs)
    controls = {t: {n: read(a.rotated_run / "rotated" / (t + "_" + n + ".jsonl"))
                   for n in ("frozen_prefix", *ARMS)} for t in tasks}
    frozen_parity = {t: parity(controls[t]["frozen_prefix"], rotated["frozen_prefix"][t]) for t in tasks}
    comparison, systems = comparisons(tasks, rotated, controls)
    order, agreement = {}, {}
    for task, values in tasks.items():
        combined, contrasts = {}, []
        agreement[task] = {}
        for name in actual:
            for suffix in ("", "_fixes"):
                policy = name + suffix
                before = actual[name][task]
                if suffix:
                    by_id = {v["id"]: v for v in before}
                    before = [prediction(row, source_fixes(row, by_id[row["id"]]["plan"]))
                              for pair in values["validation"] for row in (pair["original"], pair["mutation"])]
                after = systems[task][policy]
                left, right = [{v["id"]: v for v in x} for x in (before, after)]
                if set(left) != set(right):
                    raise ValueError("complete same cohorts for order agreement required")
                agreement[task][policy] = {"rows": len(before), "same_semantic_decision": sum(
                    semantic_key(left[k]["plan"]) == semantic_key(right[k]["plan"]) for k in left)}
                combined["canonical_" + policy] = before
                combined["rotated_" + policy] = after
                contrasts.append(("rotated_" + policy, "canonical_" + policy))
        if task == "context":
            order[task] = order_report(values["validation"], combined, contrasts)
        else:
            order[task] = {"reports": {n: report(values["validation"], v) for n, v in combined.items()},
                "contrasts": {x + "_minus_" + y: paired_interval(values["validation"], combined[x], combined[y])
                           for x, y in contrasts}}
        for name, entries in systems[task].items():
            write(a.out / "predictions" / task / (name + ".jsonl"), entries)
    write_json(a.out / "comparison.json", {"rotated": comparison, "order": order, "semantic_agreement": agreement,
        "canonical_parity": checks, "frozen_rotated_parity": frozen_parity, "prior_index_audit": checked,
        "group_experiment_sha256": sha(a.group_run / "experiment.json"),
        "group_comparison_sha256": sha(a.group_run / "comparison.json"),
        "rotated_input_manifest_sha256": sha(a.rotated_run / "feature_manifest.json"),
        "no_fitting": True, "confirmation_read": False, "original_corpus_holdout_read": False,
        "scope": "exposed_development_actual_prompt_order_diagnostic; cached_features_only"})
    print(json.dumps({"complete": True, "scores": {t: {n: r["slices"]["all"]["complete_edit"]
        for n, r in v["reports"].items()} for t, v in comparison.items()}, "semantic_agreement": agreement}), flush=True)


if __name__ == "__main__":
    main()
