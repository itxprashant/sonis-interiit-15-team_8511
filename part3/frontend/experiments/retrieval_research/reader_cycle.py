"""One bounded research cycle on frozen training/validation inputs.

Use one batch allocation to avoid repeatedly queuing dependent stages. Fail closed
at judge calibration and candidate-coverage gates. No held-out read or promotion.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from dataset_generation.data.retrieval_research.build import balanced
from dataset_generation.data.retrieval_research.supervision import (
    candidate_judging,
    candidate_requests,
    decisions,
    read,
    with_fact_comparison,
    write,
)
from eval.experiments.retrieval_research.report import analyze, guarded_top
from frontend.retrieval.bank import ExampleBank

from .campaign import now, write_json
from .llm import sha


def model_family(path):
    cfg = json.loads((Path(path) / "config.json").read_text())
    match = re.search(r"gemma|mistral|qwen|llama|deepseek|phi", cfg["model_type"].lower())
    if not match:
        raise ValueError("unrecognized model family; register its lineage before use")
    return match[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True, help="frozen raw version directory")
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True, help="new derived dataset version")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--control-requests", type=Path, required=True)
    p.add_argument("--control-expected", type=Path, required=True)
    p.add_argument("--generator", default="baseline", help="pinned Sarvam-M campaign asset")
    p.add_argument("--judge", default="judge_gemma31")
    p.add_argument("--retrieval", choices=("character", "hybrid"), default="hybrid")
    p.add_argument("--embeddings", type=Path, help="reuse a frozen source-only cache; exact ID/text hashes are checked")
    p.add_argument("--train-cap", type=int, default=0)
    p.add_argument("--validation-cap", type=int, default=0)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--stop-after", choices=("coverage", "training"), default="training")
    a = p.parse_args()
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    workspace = Path(manifest["remote_workspace"]).resolve()
    if any(not path.resolve().is_relative_to(workspace) for path in (a.out, a.data_dir)):
        raise ValueError("all artifacts must remain inside the campaign workspace")
    generator_family, judge_family = [model_family(manifest["models"][name]) for name in (a.generator, a.judge)]
    if generator_family == judge_family:
        raise ValueError("candidate generator and judge must be different model families")
    if a.embeddings and a.retrieval != "hybrid":
        raise ValueError("an embedding cache requires hybrid retrieval")
    if min(a.train_cap, a.validation_cap) < 0 or min(a.steps, a.eval_every) < 1:
        raise ValueError("caps must be nonnegative and training intervals positive")
    a.out.mkdir(parents=True, exist_ok=True)
    a.data_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"git_sha": manifest["git_sha"], "seed": 4, "generator": a.generator, "judge": a.judge,
               "generator_family": generator_family, "judge_family": judge_family, "bank_sha256": sha(a.bank),
               "input_hashes": {s: sha(a.inputs / f"{s}.jsonl") for s in ("train", "validation")},
               "controls_sha256": sha(a.control_requests), "expected_sha256": sha(a.control_expected),
               "train_cap": a.train_cap, "validation_cap": a.validation_cap, "steps": a.steps, "eval_every": a.eval_every,
               "retrieval": a.retrieval,
               "external_embeddings_sha256": sha(a.embeddings) if a.embeddings else None,
               "beams": 4, "generator_batch": 4, "max_new_reading": 96, "judge_batch": 8, "max_new_judgment": 512,
               "headroom_gate": 0.02, "headroom_control": "guarded_top_candidate",
               "min_train": 100, "min_validation": 30, "stop_after": a.stop_after}
    config = a.out / "cycle_config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("cycle configuration changed; use a new version")
    write_json(config, cfg)
    stages_path = a.out / "stages.json"
    stages = json.loads(stages_path.read_text()) if stages_path.exists() else []

    def run(stage, module, args):
        record = {"stage": stage, "started_at": now(), "command": [sys.executable, "-m", module, *map(str, args)]}
        stages.append(record)
        write_json(a.out / "stages.json", stages)
        print(json.dumps(record, sort_keys=True), flush=True)
        start = time.monotonic()
        result = subprocess.run(record["command"], check=False)
        record.update(seconds=time.monotonic()-start, exit_status=result.returncode, finished_at=now())
        write_json(a.out / "stages.json", stages)
        if result.returncode:
            raise SystemExit(f"{stage} failed; dependent stages were not started")

    rows = []
    for split, cap in (("train", a.train_cap), ("validation", a.validation_cap)):
        part = read(a.inputs / f"{split}.jsonl")
        if any(r["split"] != split for r in part):
            raise ValueError("source file contains an unexpected split")
        rows.extend(balanced(part, min(cap, len(part)), f"reader_cycle:{split}") if cap else part)
    prepared = a.data_dir / "candidates"
    embeddings = a.embeddings
    if a.retrieval == "hybrid" and embeddings is None:
        queries = a.data_dir / "query_inputs.jsonl"
        write(queries, rows)
        embeddings = a.out / "embeddings.npz"
        run("embeddings", "frontend.experiments.retrieval_research.embed", [
            "--inputs", a.bank, queries, "--out", embeddings])
    candidate_requests(rows, ExampleBank.from_path(a.bank, embeddings), prepared)
    generated = a.out / "candidates.jsonl"
    generator_args = ["--requests", prepared / "candidate_requests.jsonl", "--output", generated,
                      "--model", a.generator, "--beams", 4, "--batch-size", 4, "--max-new", 96, "--spoken-only"]
    if generator_family == "mistral":
        generator_args.append("--fix-mistral-regex")
    run("candidates", "frontend.experiments.retrieval_research.llm", generator_args)
    pending = a.data_dir / "pending"
    candidate_judging(read(prepared / "evidence.jsonl"), generated, pending)
    factual = pending / "factual_requests.jsonl"
    write(factual, [with_fact_comparison(r) for r in read(pending / "candidate_judge_requests.jsonl")])
    judged = a.out / "judge"
    run("candidate_judgments", "frontend.experiments.retrieval_research.judge", [
        "--control-requests", a.control_requests, "--control-expected", a.control_expected,
        "--requests", factual, "--out", judged, "--model", a.judge,
        "--batch-size", 8, "--max-new", 512, "--constraints"])
    labeled = a.data_dir / "decisions"
    labeled.mkdir(parents=True, exist_ok=True)
    decisions(read(pending / "unlabeled_decisions.jsonl"), factual, judged / "judgments.jsonl", labeled)
    coverage = json.loads((labeled / "coverage.json").read_text())
    train, validation = read(labeled / "train.jsonl"), read(labeled / "validation.jsonl")
    guarded_accuracy = sum(guarded_top(r) in r["acceptable"] for r in validation)/len(validation) if validation else 0
    headroom = coverage["validation"]["oracle"]-guarded_accuracy if validation else 0
    eligible = headroom >= cfg["headroom_gate"] and len(train) >= cfg["min_train"] and len(validation) >= cfg["min_validation"]
    result = {"coverage": coverage, "validation_headroom": headroom,
                  "headroom_control": cfg["headroom_control"], "guarded_top_candidate": guarded_accuracy,
                  "training_gate_passes": eligible,
                  "labels": "open_model_proxy_with_literal_guard", "promotion": "not assessed", "heldout": "unopened"}
    write_json(a.out / "cycle_result.json", result)
    if a.stop_after == "coverage" or not eligible:
        print(json.dumps(result, sort_keys=True), flush=True)
        return
    systems = {}
    for name in ("evidence", "no_evidence"):
        directory = a.out / name
        metrics = directory / "metrics.json"
        if not metrics.exists():
            args = ["--train", labeled / "train.jsonl", "--validation", labeled / "validation.jsonl",
                    "--out", directory, "--steps", a.steps, "--eval-every", a.eval_every]
            if name == "no_evidence":
                args.append("--no-evidence")
            if (directory / "checkpoint.pt").exists():
                args.append("--resume")
            run(name, "frontend.experiments.retrieval_research.train", args)
        systems[name] = read(directory / "validation_predictions.jsonl")
        frozen = directory / "freeze.json"
        if not frozen.exists():
            run(name+"_freeze", "frontend.experiments.retrieval_research.predict", [
                "freeze", "--directory", directory, "--out", frozen])
    for mode in ("none", "shuffled"):
        path = a.out / f"evidence_{mode}.jsonl"
        if not path.exists():
            run("evidence_probe_"+mode, "frontend.experiments.retrieval_research.predict", [
                "predict", "--directory", a.out / "evidence", "--freeze", a.out / "evidence/freeze.json",
                "--decisions", labeled / "validation.jsonl", "--evidence", mode, "--out", path])
        systems["evidence_"+mode] = read(path)
    comparison = analyze(validation, systems)
    comparison["interval_interpretation"] = "descriptive validation intervals after checkpoint selection; requires frozen heldout confirmation"
    write_json(a.out / "validation_comparison.json", comparison)
    result.update(training_complete=True, selection_gate_passes=comparison["selection_gate_passes"],
                  guarded_selection_gate_passes=comparison["guarded_selection_gate_passes"],
                  evidence_contribution_gate_passes=comparison["evidence_contribution_gate_passes"],
                  confirmation="requires frozen heldout evaluation")
    write_json(a.out / "cycle_result.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
