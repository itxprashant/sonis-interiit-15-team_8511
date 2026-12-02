"""Confirm frozen editor arms only after checkpoint and validation parity checks.

The confirmation file is not opened until all three selected checkpoints, the
runtime sources and the public encoder are verified, and validation predictions
are reproduced. No training, checkpoint selection or threshold tuning occurs.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.report import (
    baseline,
    paired_interval,
    report,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .train import ARMS, evaluate, validate_inputs

RUNTIME_FILES = (
    "frontend/editor/facts.py", "frontend/editor/model.py", "frontend/retrieval/constraints.py",
    "frontend/common/reading/verbalisers/english.py", "frontend/common/reading/verbalisers/hindi.py",
    "frontend/common/reading/verbalisers/tamil.py", "tagger/rule_chunker.py",
    "eval/experiments/pronunciation_editor/report.py",
    "frontend/experiments/pronunciation_editor/train.py",
    "dataset_generation/data/pronunciation_editor/build.py",
)


def audit_checkpoints(run, *, current_code=ROOT, runtime_files=RUNTIME_FILES):
    run = Path(run)
    execution = json.loads((run.parent/"execution.json").read_text())
    if execution.get("exit_status") != 0 or not (run/"comparison.json").is_file():
        raise ValueError("all three training arms must complete successfully before confirmation")
    archive = run.parent/"code"
    context_flags = [json.loads((run/arm/"config.json").read_text()).get("context_attention", False) for arm in ARMS]
    if len(set(context_flags)) != 1:
        raise ValueError("unmatched frozen architectures")
    if context_flags[0]:
        runtime_files = (*runtime_files, "frontend/editor/context_model.py")
    grounding = [json.loads((run/arm/"config.json").read_text()).get("grounding_weight", 0.) for arm in ARMS]
    if len(set(grounding)) != 1 or (grounding[0] and not context_flags[0]):
        raise ValueError("unmatched frozen grounding supervision")
    # Frozen inference needs runtime equality, not the current implementation of
    # training-only targets. Default confirmation still pins all training code.
    full_training_audit = "frontend/experiments/pronunciation_editor/train.py" in runtime_files
    if grounding[0] and full_training_audit:
        runtime_files = (*runtime_files, "frontend/experiments/pronunciation_editor/grounding.py",
                         "dataset_generation/data/pronunciation_editor/context_scope.py")
    if full_training_audit and any(json.loads((run/arm/"config.json").read_text()).get("dataset") == "context_order_v1"
                                   for arm in ARMS):
        runtime_files = (*runtime_files, "dataset_generation/data/pronunciation_editor/context_order.py",
                         "eval/experiments/pronunciation_editor/order_report.py")
    masking = [json.loads((run/arm/"config.json").read_text()).get("mask_number", False) for arm in ARMS]
    if len(set(masking)) != 1:
        raise ValueError("unmatched frozen numeral encoding")
    if masking[0]:
        runtime_files = (*runtime_files, "frontend/editor/value_mask.py")
    runtime = {}
    for relative in runtime_files:
        digest = sha(archive/relative)
        if sha(current_code/relative) != digest:
            raise ValueError("runtime source differs from the trained/frozen experiment: "+relative)
        runtime[relative] = digest
    configs, freezes = {}, {}
    for arm in ARMS:
        directory = run/arm
        cfg = json.loads((directory/"config.json").read_text())
        frozen = json.loads((directory/"freeze.json").read_text())
        for name, digest in frozen["files"].items():
            path = (directory/name).resolve()
            if not path.is_relative_to(directory.resolve()) or sha(path) != digest:
                raise ValueError("frozen checkpoint/configuration changed")
        if sha(directory/"validation_predictions.jsonl") != frozen["validation_predictions_sha256"]:
            raise ValueError("frozen validation predictions changed")
        if (cfg["git_sha"] != execution["git_sha"] or cfg["arm"] != arm
                or any(cfg["caps"].values()) or cfg["steps"] != 800):
            raise ValueError("confirmation requires the complete preregistered experiment")
        configs[arm], freezes[arm] = cfg, sha(directory/"freeze.json")
    for field in ("initial_trainable_sha256", "schedule_sha256", "train_sha256", "validation_sha256", "encoder_files"):
        if any(configs[a][field] != configs[ARMS[0]][field] for a in ARMS):
            raise ValueError("unmatched frozen arms")
    return configs, {"freezes": freezes, "runtime_sources": runtime, "training_git_sha": execution["git_sha"]}


def validate_confirmation(pairs, training, validation):
    known = {p["original"]["stem_id"] for p in training+validation}
    ids, views = set(), []
    for pair in pairs:
        for side in ("original", "mutation"):
            row = pair[side]
            if row["id"] in ids or row["split"] != "confirmation" or row["stem_id"] in known:
                raise ValueError("confirmation identity/split/numerical stem leakage")
            ids.add(row["id"])
        # Reuse the strict relation/content/provenance checks on a local view.
        # Only the validation split marker changes; neither source nor target does.
        views.append(dict(pair, original=dict(pair["original"], split="validation"),
                          mutation=dict(pair["mutation"], split="validation")))
    if len(pairs) != 360:
        raise ValueError("complete 360-pair confirmation cohort required")
    validate_inputs(training, views)


def parity(saved, actual, *, tolerance=1e-6):
    table = {p["id"]: p for p in saved}
    if len(table) != len(saved) or len(actual) != len(table) or {p["id"] for p in actual} != set(table):
        raise ValueError("validation parity needs complete unique predictions")
    maximum = 0.
    for current in actual:
        old = table[current["id"]]
        if current["pick"] != old["pick"] or current["plan"] != old["plan"] or len(current["logits"]) != len(old["logits"]):
            raise ValueError("frozen validation choices changed on reload")
        maximum = max(maximum, max(abs(x-y) for x, y in zip(current["logits"], old["logits"])))
    if maximum > tolerance:
        raise ValueError("validation logits changed beyond numerical tolerance")
    return {"rows": len(actual), "picks_identical": True, "maximum_logit_difference": maximum, "tolerance": tolerance}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="successful three-arm training output")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("new immutable confirmation output required")
    configs, contract = audit_checkpoints(a.run)
    first = configs[ARMS[0]]
    training_path, validation_path = a.data_dir/"train.pairs.jsonl", a.data_dir/"validation.pairs.jsonl"
    if sha(training_path) != first["train_sha256"] or sha(validation_path) != first["validation_sha256"]:
        raise ValueError("training/validation dataset version changed")
    training, validation = read(training_path), read(validation_path)
    validate_inputs(training, validation)
    encoder = Path(first["encoder"])
    if any(sha(encoder/name) != digest for name, digest in first["encoder_files"].items()):
        raise ValueError("public encoder changed")
    if any(metadata.version(k) != v for k, v in first["versions"].items()):
        raise ValueError("model library versions changed")
    manifest = json.loads((a.data_dir/"manifest.json").read_text())
    expected = manifest["files"]["confirmation"]
    if expected["pairs"] != 360 or expected["sealed"] is not True:
        raise ValueError("original sealed confirmation manifest required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if first.get("context_attention", False):
        from frontend.editor.context_model import load
    else:
        from frontend.editor.model import load
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA device required")
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True, exist_ok=True)
    contract.update(confirmation_sha256=expected["sha256"], selection_or_training_allowed=False,
                    contrasts=[list(p) for p in (("consistency", "augmentation"), ("augmentation", "original"),
                                                ("original", "rule_fixes"), ("consistency", "rule_fixes"))])
    write_json(a.out/"evaluation_contract.json", contract)
    validation_parity = {}
    for arm in ARMS:
        model, coder = load(a.run/arm, encoder)
        cache = {r["id"]: coder.prepare(r) for pair in validation for r in (pair["original"], pair["mutation"])}
        _, actual = evaluate(model, coder, validation, cache, 2*configs[arm]["batch_pairs"])
        validation_parity[arm] = parity(read(a.run/arm/"validation_predictions.jsonl"), actual)
        del model, coder, cache
        gc.collect(); torch.cuda.empty_cache()
    write_json(a.out/"validation_parity.json", validation_parity)
    # Only now are the previously sealed examples opened.
    confirmation_path = a.data_dir/"confirmation.pairs.jsonl"
    if sha(confirmation_path) != expected["sha256"]:
        raise ValueError("confirmation dataset hash changed")
    pairs = read(confirmation_path)
    validate_confirmation(pairs, training, validation)
    predictions = {"rule_current": baseline(pairs, fixes=False), "rule_fixes": baseline(pairs)}
    results = {name: report(pairs, values) for name, values in predictions.items()}
    for arm in ARMS:
        model, coder = load(a.run/arm, encoder)
        cache = {r["id"]: coder.prepare(r) for pair in pairs for r in (pair["original"], pair["mutation"])}
        results[arm], predictions[arm] = evaluate(model, coder, pairs, cache, 2*configs[arm]["batch_pairs"])
        del model, coder, cache
        gc.collect(); torch.cuda.empty_cache()
    for name, values in predictions.items():
        write(a.out/(name+".jsonl"), values)
    contrasts = {}
    for left, right in contract["contrasts"]:
        result = paired_interval(pairs, predictions[left], predictions[right])
        result["selected_validation_descriptive"] = False
        result["scope"] = "frozen_policy_constructed_confirmation_not_natural_reply_or_audio_quality"
        contrasts[left+"_minus_"+right] = result
    write_json(a.out/"comparison.json", {"reports": results, "contrasts": contrasts,
               "contract_sha256": sha(a.out/"evaluation_contract.json"), "parity_sha256": sha(a.out/"validation_parity.json"),
               "no_fitting_or_selection_on_confirmation": True, "original_corpus_heldout_read": False})
    print(json.dumps({"complete": True, "contrasts": contrasts}), flush=True)


if __name__ == "__main__":
    main()
