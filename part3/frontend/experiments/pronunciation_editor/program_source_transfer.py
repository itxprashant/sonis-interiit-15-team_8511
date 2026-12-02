"""Verify six frozen heads, then evaluate the two already-exposed cohorts.

No fitting, selection, original-corpus holdout or newly sealed data access. The
complete actual validation cache and all selected logits must reproduce first.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.source_report import (
    NAMES,
    audit_training,
    exposed_cohort,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .backbone_control import load_prepared
from .confirm import parity
from .program_group import evaluate
from .program_residual import load_tasks
from .program_source import build, scorer
from .source_features import collect

POLICY = "frozen_source_readout_exposed_transfer_v1"


def cached_validation_parity(run, prepared, values, old_prepared):
    """Compare actual source tokens, masks, descriptors and prefix states/logits."""
    import torch
    manifest = json.loads((run / "feature_manifest.json").read_text())
    cache = run / "cache/features.pt"
    if sha(cache) != manifest["feature_sha256"]:
        raise ValueError("frozen complete training tensor cache changed")
    old_indices = {p["id"]: i for i, p in enumerate(old_prepared)}
    ids = [old_indices[p["id"]] for p in prepared]
    if any(p != old_prepared[i] for p, i in zip(prepared, ids)):
        raise ValueError("actual validation source-token encoding changed")
    previous = torch.load(cache, map_location="cpu", weights_only=True)
    if set(previous) != set(values):
        raise ValueError("complete same frozen tensor fields required")
    extra = previous["source_tokens"].shape[1] - values["source_tokens"].shape[1]
    if extra < 0:
        raise ValueError("a validation subset cannot exceed its full source-cache width")
    if extra:
        values["source_tokens"] = torch.nn.functional.pad(values["source_tokens"], (0, 0, 0, extra))
        values["source_mask"] = torch.nn.functional.pad(values["source_mask"], (0, extra), value=False)
    # Matching the historical padding width also preserves the reduction shape
    # for exact head replay. It introduces no visible source or grounding token.
    for key in values:
        for at in range(0, len(ids), 128):
            if not torch.equal(values[key][at:at + 128], previous[key][ids[at:at + 128]]):
                raise ValueError("actual validation tensor differs from training: " + key)
    return {"rows": len(ids), "fields": sorted(values), "all_tensors_identical": True,
                "maximum_difference": 0., "historical_padding_width": previous["source_tokens"].shape[1],
                "additional_masked_padding": extra, "original_cache_sha256": manifest["feature_sha256"]}


def predict(run, configs, tasks, prepared, values):
    import torch
    indices = {p["id"]: i for i, p in enumerate(prepared)}
    features = {k: v.to("cuda") for k, v in values.items()}
    _, _, baseline = evaluate(tasks, features, prepared, indices)
    predictions = {"frozen_prefix": baseline}
    for name in NAMES:
        architecture = configs[name]["architecture"]
        model = build(architecture).eval()
        model.load_state_dict(torch.load(run / name / "head.pt", map_location="cuda", weights_only=True))
        _, _, predictions[name] = evaluate(tasks, features, prepared, indices, scorer(model, architecture, features))
        print(json.dumps({"inference_policy": name, "rows": sum(map(len, predictions[name].values()))}), flush=True)
        del model
    del features
    gc.collect()
    torch.cuda.empty_cache()
    return predictions


def development_gate(results):
    context = results["exposed_context"]
    numeric = results["exposed_numeric"]["execution_equivalence"]
    contrasts = ("source_augmentation_minus_wide_augmentation", "source_augmentation_minus_group_augmentation")
    positive = all(context["contrasts"][name]["ci95"][0] > 0
        and all(c["ci95"][0] > 0 for c in context["source_block_contrasts"][name].values()) for name in contrasts)
    numeric_preserved = all(numeric["source_augmentation" + suffix]["verified_execution_union"] >=
        numeric[other + suffix]["verified_execution_union"]
        for other in ("wide_augmentation", "group_augmentation") for suffix in ("", "_fixes"))
    matched = "source_consistency_minus_source_augmentation"
    consistency_positive = context["contrasts"][matched]["ci95"][0] > 0 and all(
        c["ci95"][0] > 0 for c in context["source_block_contrasts"][matched].values())
    return {"context_positive_all_three_clusterings_against_both_controls": positive,
        "raw_and_fixed_numerical_execution_noninferior_by_observed_count": numeric_preserved,
        "pass_for_separately_frozen_fresh_test": positive and numeric_preserved,
        "matched_consistency_context_positive": consistency_positive,
        "no_new_confirmation_opened": True, "exposed_development_gate_not_population_inference": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "numeric-data-dir", "context-data-dir", "exposed-data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--exposed-sha", required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("new immutable frozen source-head transfer required")
    tasks, sources = load_tasks(args.numeric_data_dir, args.context_data_dir, 0, 0)
    configs, saved, old_prepared, audited = audit_training(args.run, tasks, sources)
    training_features = json.loads((args.run / "feature_manifest.json").read_text())
    versions = {k: metadata.version(k) for k in ("torch", "transformers")}
    if versions != training_features["versions"] or any(c["versions"] != versions for c in configs.values()):
        raise ValueError("frozen model libraries changed")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(4)
    torch.cuda.manual_seed_all(4)
    args.out.mkdir(parents=True, exist_ok=True)
    validation = {t: {"validation": v["validation"]} for t, v in tasks.items()}
    rows = [r for task in validation.values() for p in task["validation"] for r in (p["original"], p["mutation"])]
    prepared, values, validation_manifest = collect(rows, manifest["models"]["baseline"], args.out / "validation",
        expected_model=training_features["model"], reference_prepared={p["id"]: {
            k: p[k] for k in ("id", "input_ids", "label_token_ids", "plans", "request_sha256", "encoding_sha256")}
            for p in old_prepared})
    tensor_check = cached_validation_parity(args.run, prepared, values, old_prepared)
    predictions = predict(args.run, configs, validation, prepared, values)
    checks = {name: {task: parity(saved[name][task], entries) for task, entries in parts.items()}
              for name, parts in predictions.items()}
    if any(c["maximum_logit_difference"] > 1e-6 for tasks_checked in checks.values() for c in tasks_checked.values()):
        raise ValueError("frozen selected-policy validation replay failed")
    write_json(args.out / "validation_gate.json", {"tensors": tensor_check, "predictions": checks,
        "training_bundle_sha256": sha(args.run / "frozen_heads.json"), "all_checks_pass": True,
        "exposed_data_read": False, "actual_validation_feature_manifest_sha256": sha(args.out / "validation/feature_manifest.json")})
    for name, parts in predictions.items():
        for task, entries in parts.items():
            write(args.out / "validation_predictions" / task / (name + ".jsonl"), entries)
    del prepared, values, predictions
    gc.collect()
    torch.cuda.empty_cache()

    # Opening even these previously exposed cohorts follows complete actual
    # validation replay; the original natural-corpus holdout is never read.
    if sha(args.exposed_data / "manifest.json") != args.exposed_sha:
        raise ValueError("the predeclared exposed source pack changed")
    exposed = load_prepared(args.exposed_data)
    if exposed["pilot_only"] or not exposed["posthoc_on_exposed_confirmation"]:
        raise ValueError("complete previously exposed source pack required")
    transfer_tasks = {name: {"validation": read(args.exposed_data / exposed["cohorts"]["exposed_" + name]["source"])}
                      for name in ("numeric", "context")}
    rows = [r for task in transfer_tasks.values() for p in task["validation"] for r in (p["original"], p["mutation"])]
    prepared, values, transfer_manifest = collect(rows, manifest["models"]["baseline"], args.out / "exposed",
                                                 expected_model=training_features["model"])
    predictions = predict(args.run, configs, transfer_tasks, prepared, values)
    results, equivalents, errors, prefix_checks = {}, [], [], {}
    for task, parts in transfer_tasks.items():
        name = "exposed_" + task
        references = {n: read(args.exposed_data / info["file"]) for n, info in exposed["cohorts"][name]["references"].items()}
        prefix_checks[task] = parity(references["frozen_prefix"], predictions["frozen_prefix"][task], tolerance=0.)
        policies = dict(references, **{n: parts_by_task[task] for n, parts_by_task in predictions.items()})
        results[name], complete, evidence, failures = exposed_cohort(name, parts["validation"], policies)
        equivalents.extend(dict(e, cohort=name) for e in evidence)
        errors.extend(failures)
        for n, entries in complete.items():
            write(args.out / "predictions" / name / (n + ".jsonl"), entries)
        results[name]["prediction_files"] = {n: sha(args.out / "predictions" / name / (n + ".jsonl")) for n in complete}
    write(args.out / "equivalent_outputs.jsonl", equivalents)
    write(args.out / "errors.jsonl", errors)
    result = {"policy": POLICY, "training_bundle_sha256": sha(args.run / "frozen_heads.json"), "training_audit": audited,
        "tasks": results, "exposed_prefix_parity": prefix_checks, "exposed_manifest_sha256": args.exposed_sha,
        "validation_gate_sha256": sha(args.out / "validation_gate.json"),
        "feature_manifests": {n: sha(args.out / n / "feature_manifest.json") for n in ("validation", "exposed")},
        "runtime_sources": {p: sha(ROOT / p) for p in (
            "frontend/experiments/pronunciation_editor/program_source_transfer.py",
            "eval/experiments/pronunciation_editor/source_report.py")},
        "metrics": {"validation": validation_manifest["metrics"], "exposed": transfer_manifest["metrics"]},
        "errors_sha256": sha(args.out / "errors.jsonl"), "equivalence_sha256": sha(args.out / "equivalent_outputs.jsonl"),
        "no_fitting": True, "no_model_selection": True, "posthoc_on_exposed_confirmation": True,
        "original_corpus_holdout_read": False, "fresh_confirmation_read": False,
        "admission": development_gate(results), "git_sha": manifest["git_sha"]}
    write_json(args.out / "comparison.json", result)
    print(json.dumps({"complete": True, "admission": result["admission"], "scores": {t: {
        n: r["slices"]["all"]["complete_edit"] for n, r in v["reports"].items()}
        for t, v in results.items()}}), flush=True)


if __name__ == "__main__":
    main()
