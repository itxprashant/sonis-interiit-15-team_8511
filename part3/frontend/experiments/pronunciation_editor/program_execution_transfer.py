"""Replay all seven frozen objective heads before their exposed transfer."""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.execution_objective_report import comparisons
from eval.experiments.pronunciation_editor.execution_training_audit import (
    audit_training,
)
from eval.experiments.pronunciation_editor.execution_transfer_report import (
    POLICY,
    RUNTIME_FILES,
    check_mode,
    open_exposed,
    report_predictions,
    verify_gate,
)
from frontend.editor.group_program import build
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .confirm import parity
from .execution_targets import ARMS
from .program_confirm import encode, validation_parity
from .program_group import evaluate
from .program_group_confirm import descriptor_rows
from .program_residual import model_identity


def predict(run, configs, tasks, rows, prepared, features, out):
    import torch
    vectors, _, encoded = descriptor_rows(rows, prepared)
    features["descriptors"] = torch.tensor(vectors, device="cuda", dtype=torch.float32)
    write(out / "group_descriptors.jsonl", encoded)
    indices = {p["id"]: i for i, p in enumerate(prepared)}
    result = {}
    _, _, result["frozen_prefix"] = evaluate(tasks, features, prepared, indices)
    started = time.perf_counter()
    for name in ARMS:
        cfg = configs[name]
        head = build(cfg["hidden_size"], rank=cfg["rank"])
        head.load_state_dict(torch.load(run / name / "head.pt", map_location="cuda", weights_only=True))
        head.eval().requires_grad_(False)
        if sum(p.numel() for p in head.parameters()) != 20535:
            raise ValueError("unchanged rank-four group head required")
        def score(ids, head=head):
            return head(features["hidden"][ids], features["logits"][ids], features["descriptors"][ids])
        _, _, result[name] = evaluate(tasks, features, prepared, indices, score)
        del head
        print(json.dumps({"phase": out.name, "policy": name, "prediction_rows": len(rows)}), flush=True)
    torch.cuda.synchronize()
    return result, encoded, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "index-run", "group-run", "numeric-data-dir", "context-data-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--exposed-data", type=Path)
    parser.add_argument("--exposed-sha")
    args = parser.parse_args()
    check_mode(args.validation_only, args.exposed_data, args.exposed_sha)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("new immutable seven-head transfer output required")
    tasks, saved, configs, checked = audit_training(args.run, args.numeric_data_dir,
        args.context_data_dir, args.index_run, args.group_run)
    args.out.mkdir(parents=True, exist_ok=True)
    repeated = comparisons(tasks, saved, args.out / "training_report_replay")
    if repeated != json.loads((args.run / "comparison.json").read_text())["tasks"]:
        raise ValueError("complete frozen training reports must reproduce before inference")
    for path in (args.out / "training_report_replay").rglob("*.jsonl"):
        if sha(path) != sha(args.run / path.relative_to(args.out / "training_report_replay")):
            raise ValueError("complete training output/proof replay differs")
    previous = json.loads((args.index_run / "feature_manifest.json").read_text())
    versions = {k: metadata.version(k) for k in ("torch", "transformers")}
    if versions != previous["versions"] or any(c["versions"] != versions for c in configs.values()):
        raise ValueError("frozen model libraries changed")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from transformers import AutoTokenizer

    from frontend.fallback.propose import _load_causal
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True); torch.manual_seed(4); torch.cuda.manual_seed_all(4)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    directory = Path(manifest["models"]["baseline"])
    identity = model_identity(directory)
    if identity != previous["model"]:
        raise ValueError("actual backbone/tokenizer bytes differ from frozen training")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, fix_mistral_regex=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    started = time.perf_counter()
    model = _load_causal(str(directory), torch.bfloat16, "cuda", None, "eager").eval().requires_grad_(False)
    load_seconds = time.perf_counter() - started
    validation = {t: {"validation": v["validation"]} for t, v in tasks.items()}
    rows = [r for task in validation.values() for p in task["validation"] for r in (p["original"], p["mutation"])]
    prepared, features = encode(model, tokenizer, rows, args.out / "validation")
    predictions, encoded, validation_head_seconds = predict(args.run, configs, validation, rows, prepared,
                                                           features, args.out / "validation")
    tensor_check = validation_parity(args.index_run, {"frozen_prefix": predictions["frozen_prefix"]},
                                    prepared, {k: features[k] for k in ("hidden", "logits")})
    old = {p["id"]: p for p in read(args.run / "group_descriptors.jsonl")}
    if any(p != old.get(p["id"]) for p in encoded):
        raise ValueError("actual source-only descriptors changed from training")
    heads = {name: {t: parity(saved[name][t], values, tolerance=0.) for t, values in parts.items()}
             for name, parts in predictions.items()}
    bundle_sha = sha(args.run / "frozen_heads.json")
    gate = {"policy": POLICY, "training_bundle_sha256": bundle_sha, "tensors": tensor_check, "heads": heads,
        "descriptors_identical": True, "exposed_data_read": False, "all_checks_pass": True,
        "actual_validation_feature_manifest_sha256": sha(args.out / "validation/feature_manifest.json")}
    verify_gate(gate, bundle_sha)
    for name, parts in predictions.items():
        for task, values in parts.items():
            write(args.out / "validation_predictions" / task / (name + ".jsonl"), values)
    write_json(args.out / "validation_gate.json", gate)
    base = {"policy": POLICY, "training_bundle_sha256": bundle_sha, "training_audit": checked,
        "validation_gate_sha256": sha(args.out / "validation_gate.json"), "model": identity, "versions": versions,
        "runtime_sources": {p: sha(ROOT / p) for p in RUNTIME_FILES}, "git_sha": manifest["git_sha"],
        "no_fitting": True, "no_model_selection": True, "original_corpus_holdout_read": False, "fresh_confirmation_read": False}
    if args.validation_only:
        write_json(args.out / "compatibility.json", dict(base, complete=True, exposed_data_read=False))
        print(json.dumps({"complete": True, "validation_only": True, "exact_validation_replay": True}), flush=True)
        return
    del features, prepared, predictions
    gc.collect(); torch.cuda.empty_cache()
    exposed, references = open_exposed(args.exposed_data, args.exposed_sha, gate, bundle_sha)
    rows = [r for task in exposed.values() for p in task["validation"] for r in (p["original"], p["mutation"])]
    prepared, features = encode(model, tokenizer, rows, args.out / "exposed")
    predictions, _, exposed_head_seconds = predict(args.run, configs, exposed, rows, prepared,
                                                  features, args.out / "exposed")
    results, prefix_checks = report_predictions(exposed, predictions, references, args.out)
    phases = ("validation", "exposed")
    feature_manifests = {n: sha(args.out / n / "feature_manifest.json") for n in phases}
    metrics = {n: json.loads((args.out / n / "feature_manifest.json").read_text())["metrics"] for n in phases}
    result = dict(base, tasks=results, exposed_manifest_sha256=args.exposed_sha, exposed_prefix_parity=prefix_checks,
        posthoc_on_exposed_confirmation=True, feature_manifests=feature_manifests, metrics=metrics,
        head_seconds={"validation": validation_head_seconds, "exposed": exposed_head_seconds}, model_load_seconds=load_seconds,
        prediction_files={str(p.relative_to(args.out)): sha(p) for p in sorted((args.out / "comparison_predictions").rglob("*.jsonl"))},
        errors_sha256=sha(args.out / "errors.jsonl"), equivalence_sha256=sha(args.out / "equivalent_outputs.jsonl"),
        reference_names=REFERENCES_DESCRIPTION)
    write_json(args.out / "comparison.json", result)
    print(json.dumps({"complete": True, "positive_scores": {t: {
        n: v["execution_equivalence"][n]["verified_execution_union"] for n in ARMS}
        for t, v in results.items()}}), flush=True)


REFERENCES_DESCRIPTION = "incumbent_repaired is the preserved incumbent-with-fixes reference; other controls are raw"


if __name__ == "__main__":
    main()
