"""Probe frozen editors on balanced rewrites of their already exposed validation."""
from __future__ import annotations

import argparse
import gc
import json
import os
from importlib import metadata
from pathlib import Path

from dataset_generation.data.pronunciation_editor.context_order import (
    VIEWS,
    grouped,
    pair_views,
)
from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.order_report import summarize
from eval.experiments.pronunciation_editor.report import baseline, prediction, rule_pick
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .confirm import audit_checkpoints, parity
from .incumbent import choose as incumbent_pick
from .nearest_context import choose as nearest_pick
from .positional_context import choose as positional_pick
from .train import ARMS, evaluate, validate_inputs
from .transfer import INFERENCE_FILES, evaluate_source_hash


def check_target(pairs, parents):
    grouped(pairs)
    if len(parents) != 360 or len(pairs) != 720:
        raise ValueError("complete 360-parent / 720-pair diagnostic required")
    if any(r["split"] != "validation" for p in parents for r in (p["original"], p["mutation"])):
        raise ValueError("only the source model's exposed validation can be rewritten")
    expected = [view for parent in parents for view in pair_views(parent)]
    if pairs != expected:
        raise ValueError("target must be the exact balanced views of source validation")


def check_features(rows, original, rewritten):
    for row in rows:
        before, after = original[row["parent_id"]], rewritten[row["id"]]
        if (before["id"] != row["parent_id"] or after["id"] != row["id"]
                or dict(after, id=row["parent_id"]) != before):
            raise ValueError("as-written views may change bookkeeping IDs only, never neural features")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--source-data-dir", type=Path, required=True)
    p.add_argument("--target-pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("new immutable order-probe output required")
    configs, contract = audit_checkpoints(a.run, runtime_files=INFERENCE_FILES)
    driver = "frontend/experiments/pronunciation_editor/train.py"
    evaluate_hash = evaluate_source_hash(ROOT/driver)
    if evaluate_hash != evaluate_source_hash(a.run.parent/"code"/driver):
        raise ValueError("frozen inference evaluation function changed")
    first = configs[ARMS[0]]
    paths = [a.source_data_dir/(s+".pairs.jsonl") for s in ("train", "validation")]
    if [sha(p) for p in paths] != [first["train_sha256"], first["validation_sha256"]]:
        raise ValueError("source model's training/validation data changed")
    training, validation = [read(p) for p in paths]
    validate_inputs(training, validation)
    encoder = Path(first["encoder"])
    if any(sha(encoder/name) != digest for name, digest in first["encoder_files"].items()):
        raise ValueError("frozen encoder changed")
    if any(metadata.version(k) != v for k, v in first["versions"].items()):
        raise ValueError("model library versions changed")
    pairs = read(a.target_pairs)
    check_target(pairs, validation)
    validate_inputs(training, pairs)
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
                    target_scope="balanced_rewrites_of_exposed_validation_not_fresh_confirmation",
                    inference_sources_only=True, confirmation_read=False)
    write_json(a.out/"evaluation_contract.json", contract)
    reload_checks, rewrite_checks, predictions, performance = {}, {}, {}, {}
    for arm in ARMS:
        model, coder = load(a.run/arm, encoder)
        cache = {r["id"]: coder.prepare(r) for p in validation for r in (p["original"], p["mutation"])}
        _, actual = evaluate(model, coder, validation, cache, 2*configs[arm]["batch_pairs"])
        reload_checks[arm] = parity(read(a.run/arm/"validation_predictions.jsonl"), actual)
        predictions[arm], performance[arm] = [], {}
        for view in VIEWS:
            subset = [p for p in pairs if p["original"]["context_order"] == view]
            rows = [r for p in subset for r in (p["original"], p["mutation"])]
            features = {r["id"]: coder.prepare(r) for r in rows}
            metrics, output = evaluate(model, coder, subset, features, 2*configs[arm]["batch_pairs"])
            if view == "as_written":
                check_features(rows, cache, features)
                parents = {r["id"]: r["parent_id"] for r in rows}
                rewrite_checks[arm] = parity(actual, [dict(r, id=parents[r["id"]]) for r in output])
            predictions[arm].extend(output)
            performance[arm][view] = metrics["inference"]
        del model, coder, cache, features
        gc.collect(); torch.cuda.empty_cache()
    write_json(a.out/"validation_parity.json", reload_checks)
    write_json(a.out/"as_written_parity.json", rewrite_checks)
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    predictions.update(rule_fixes=baseline(pairs))
    predictions.update({view: [prediction(r, positional_pick(r, view)) for r in rows] for view in ("first", "last")})
    predictions["nearest"] = [prediction(r, nearest_pick(r, rule_pick(r))) for r in rows]
    directory = Path(manifest["models"]["legacy_tagger"])
    assets = [x for x in directory.iterdir() if x.is_file() and x.suffix in (".pt", ".json", ".txt", ".model")]
    controls = ("incumbent.py", "nearest_context.py", "positional_context.py")
    write_json(a.out/"control_config.json", {"checkpoint": str(directory),
        "files": {x.name: sha(x) for x in sorted(assets)}, "use": "frozen_incumbent_inference_only",
        "policy_sources": {p:sha(Path(__file__).parent/p) for p in controls},
        "tagger_source_sha256": sha(ROOT/"tagger/muril.py")})
    tagger = MurilTagger(directory, encoder=encoder, device="cuda")
    labels = tagger.tag([r["text"].split() for r in rows], ["ta-en" if r["lang"] == "ta" else "hi-en" for r in rows])
    predictions["incumbent_fixes"] = [dict(prediction(r, incumbent_pick(r, lab, fixes=True)), tagger_labels=lab)
                                     for r, lab in zip(rows, labels)]
    for name, values in predictions.items():
        write(a.out/(name+".jsonl"), values)
    contrasts = [("consistency", "augmentation"), ("augmentation", "original")]
    contrasts += [(arm, control) for arm in ARMS for control in ("first", "last", "nearest", "incumbent_fixes")]
    result = summarize(pairs, predictions, contrasts)
    result.update(contract_sha256=sha(a.out/"evaluation_contract.json"),
                  parity_sha256=sha(a.out/"validation_parity.json"),
                  as_written_parity_sha256=sha(a.out/"as_written_parity.json"),
                  performance=performance, fitting_or_selection=False, confirmation_read=False)
    write_json(a.out/"comparison.json", result)
    print(json.dumps({k:v["slices"]["all"] for k,v in result["reports"].items()}), flush=True)


if __name__ == "__main__":
    main()
