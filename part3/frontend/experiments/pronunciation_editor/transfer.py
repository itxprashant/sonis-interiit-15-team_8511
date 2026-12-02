"""Evaluate frozen editors on another exposed validation grammar, without fitting."""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import os
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.context_report import summarize
from eval.experiments.pronunciation_editor.report import (
    paired_interval,
    prediction,
    report,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .confirm import RUNTIME_FILES, audit_checkpoints, parity
from .incumbent import choose
from .train import ARMS, evaluate, validate_inputs

INFERENCE_FILES = tuple(p for p in RUNTIME_FILES if p not in (
    "frontend/experiments/pronunciation_editor/train.py", "dataset_generation/data/pronunciation_editor/build.py"))


def evaluate_source_hash(path):
    tree = ast.parse(Path(path).read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate")
    return hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest()


def target_pairs(path, source_training, source_validation):
    pairs = read(path)
    if len(pairs) != 360 or any(r["split"] != "validation" for p in pairs for r in (p["original"], p["mutation"])):
        raise ValueError("transfer accepts complete 360-pair validation only, never confirmation")
    validate_inputs(source_training, pairs)
    known = {r["id"] for p in source_training+source_validation for r in (p["original"], p["mutation"])}
    known_stems = {p["original"]["stem_id"] for p in source_training+source_validation}
    if any(r["id"] in known or r["stem_id"] in known_stems for p in pairs for r in (p["original"], p["mutation"])):
        raise ValueError("transfer target is not a distinct validation dataset")
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--source-data-dir", type=Path, required=True)
    p.add_argument("--target-pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("new immutable transfer output required")
    configs, contract = audit_checkpoints(a.run, runtime_files=INFERENCE_FILES)
    driver = "frontend/experiments/pronunciation_editor/train.py"
    evaluate_hash = evaluate_source_hash(ROOT/driver)
    if evaluate_hash != evaluate_source_hash(a.run.parent/"code"/driver):
        raise ValueError("frozen editor evaluation function changed")
    first = configs[ARMS[0]]
    training_path = a.source_data_dir/"train.pairs.jsonl"
    validation_path = a.source_data_dir/"validation.pairs.jsonl"
    if sha(training_path) != first["train_sha256"] or sha(validation_path) != first["validation_sha256"]:
        raise ValueError("source training/validation dataset changed")
    training, validation = read(training_path), read(validation_path)
    validate_inputs(training, validation)
    encoder = Path(first["encoder"])
    if any(sha(encoder/name) != digest for name, digest in first["encoder_files"].items()):
        raise ValueError("frozen public encoder changed")
    if any(metadata.version(k) != v for k, v in first["versions"].items()):
        raise ValueError("model library versions changed")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if first.get("context_attention", False):
        from frontend.editor.context_model import load
    else:
        from frontend.editor.model import load
    from tagger.muril import MurilTagger
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(4)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    contract.update(git_sha=manifest["git_sha"], evaluation_function_sha256=evaluate_hash,
                    target_sha256=sha(a.target_pairs), fitting_or_selection=False,
                    inference_sources_only=True, target_scope="exposed_validation_transfer_diagnostic")
    write_json(a.out/"evaluation_contract.json", contract)
    reload_parity, predictions = {}, {}
    # Target rows are read only after source-model bindings are established.
    pairs = target_pairs(a.target_pairs, training, validation)
    for arm in ARMS:
        model, coder = load(a.run/arm, encoder)
        cache = {r["id"]: coder.prepare(r) for p in validation for r in (p["original"], p["mutation"])}
        _, actual = evaluate(model, coder, validation, cache, 2*configs[arm]["batch_pairs"])
        reload_parity[arm] = parity(read(a.run/arm/"validation_predictions.jsonl"), actual)
        cache = {r["id"]: coder.prepare(r) for p in pairs for r in (p["original"], p["mutation"])}
        _, predictions[arm] = evaluate(model, coder, pairs, cache, 2*configs[arm]["batch_pairs"])
        del model, coder, cache
        gc.collect(); torch.cuda.empty_cache()
    write_json(a.out/"validation_parity.json", reload_parity)
    directory = Path(manifest["models"]["legacy_tagger"])
    assets = [x for x in directory.iterdir() if x.is_file() and (x.suffix in (".pt", ".json", ".txt", ".model"))]
    write_json(a.out/"incumbent_config.json", {"checkpoint": str(directory),
        "files": {x.name: sha(x) for x in sorted(assets)}, "use": "frozen_incumbent_inference_only",
        "policy_sha256": sha(ROOT/"frontend/experiments/pronunciation_editor/incumbent.py")})
    tagger = MurilTagger(directory, encoder=encoder, device="cuda")
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    labels = tagger.tag([r["text"].split() for r in rows], ["ta-en" if r["lang"] == "ta" else "hi-en" for r in rows])
    for name, fixes in (("incumbent", False), ("incumbent_fixes", True)):
        predictions[name] = [dict(prediction(row, choose(row, lab, fixes=fixes)), tagger_labels=lab)
                             for row, lab in zip(rows, labels)]
    for name, values in predictions.items():
        write(a.out/(name+".jsonl"), values)
    contrasts = [(arm, "incumbent_fixes") for arm in ARMS]+[("consistency", "augmentation")]
    result = {"reports": {name: report(pairs, values) for name, values in predictions.items()},
        "contrasts": {left+"_minus_"+right: paired_interval(pairs, predictions[left], predictions[right]) for left, right in contrasts},
        "contract_sha256": sha(a.out/"evaluation_contract.json"), "parity_sha256": sha(a.out/"validation_parity.json"),
        "fitting_or_selection": False, "confirmation_read": False}
    write_json(a.out/"comparison.json", result)
    if all("context_template" in r for r in rows):
        write_json(a.out/"template_report.json", summarize(pairs, predictions, contrasts))
    print(json.dumps({name: scored["slices"]["all"] for name, scored in result["reports"].items()}), flush=True)


if __name__ == "__main__":
    main()
