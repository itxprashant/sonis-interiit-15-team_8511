"""Freeze a validation-selected checkpoint, then infer or score without retuning."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from shared.rng import rng_for

from .campaign import write_json
from .llm import load_jsonl, sha


def checkpoint_files(directory):
    files = [directory / "config.json", directory / "head.pt", *sorted((directory / "adapter").glob("*"))]
    if not (directory / "adapter" / "adapter_config.json").exists():
        raise ValueError("complete trained adapter required")
    return {str(p.relative_to(directory)): sha(p) for p in files if p.is_file()}


def evidence_probe(rows, mode):
    if mode == "original":
        return rows
    if any(r["split"] != "validation" for r in rows):
        raise ValueError("evidence perturbation probes are validation-only")
    if mode == "none":
        return [dict(r, evidence=[]) for r in rows]
    order = list(range(len(rows)))
    rng_for("evidence_permutation").shuffle(order)
    return [dict(r, evidence=rows[order[i]].get("evidence", [])) for i, r in enumerate(rows)]


def validate_inputs(rows, *, unlabeled):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("nonempty, unique inference decisions required")
    if unlabeled and any("acceptable" in row for row in rows):
        raise ValueError("unlabeled inference requires inputs without acceptable labels")
    if not unlabeled and any("acceptable" not in row for row in rows):
        raise ValueError("scored inference requires explicit acceptable labels; use --unlabeled before judgment")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "predict"))
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--decisions", type=Path)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--unlabeled", action="store_true", help="predict without targets or accuracy metrics")
    p.add_argument("--evidence", choices=("original", "none", "shuffled"), default="original")
    a = p.parse_args()
    files = checkpoint_files(a.directory)
    cfg = json.loads((a.directory / "config.json").read_text())
    if a.mode == "freeze":
        if a.out.exists():
            raise SystemExit("a freeze artifact cannot be overwritten")
        write_json(a.out, {"files": files, "selected_on": "validation", "seed": 4,
                   "validation_sha256": cfg["validation_sha256"], "inference": {"abstention": "trained NONE argmax", "max_length": 512}})
        return
    if a.freeze is None or a.decisions is None:
        raise SystemExit("explicit --freeze and --decisions required")
    frozen = json.loads(a.freeze.read_text())
    if frozen["files"] != files:
        raise SystemExit("checkpoint changed after freeze")
    import torch

    from frontend.retrieval.ranker import infer, load

    from .train import evaluate
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    torch.manual_seed(4)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    encoder = Path(manifest["models"]["encoder"])
    if any(sha(encoder / name) != expected for name, expected in cfg["encoder_files"].items()):
        raise SystemExit("base encoder files changed since training")
    rows = evidence_probe(load_jsonl(a.decisions), a.evidence)
    validate_inputs(rows, unlabeled=a.unlabeled)
    if a.out.exists():
        raise SystemExit("prediction file already exists; compare its manifest before rerunning")
    model, coder = load(a.directory, manifest["models"]["encoder"])
    start = time.monotonic()
    if a.unlabeled:
        report, preds = None, infer(model, coder, rows, a.batch_size)
    else:
        report, preds = evaluate(model, coder, rows, a.batch_size)
    elapsed = time.monotonic()-start
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        for row in preds:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True)+"\n")
    write_json(a.out.with_suffix(".metrics.json"), {"report": report, "seconds": elapsed, "n": len(rows),
           "peak_memory_bytes": torch.cuda.max_memory_allocated(), "decisions_sha256": sha(a.decisions),
           "freeze_sha256": sha(a.freeze), "code_sha": manifest["git_sha"], "evidence": a.evidence,
           "labels": "not_supplied" if a.unlabeled else "open_model_proxy"})


if __name__ == "__main__":
    main()
