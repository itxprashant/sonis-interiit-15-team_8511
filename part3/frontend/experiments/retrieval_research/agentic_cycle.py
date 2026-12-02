"""Two bounded grammar rounds with training-only feedback and matched validation."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from dataset_generation.data.retrieval_research.build import balanced
from dataset_generation.data.retrieval_research.supervision import (
    candidate_judging,
    decisions,
    read,
    with_fact_comparison,
    write,
)
from eval.experiments.retrieval_research.report import metrics, paired
from frontend.retrieval.bank import normalize, provenance_ok

from .agentic import (
    compile_responses,
    critique_feedback,
    probe,
    render,
    synthesis_requests,
)
from .campaign import now, write_json
from .llm import request_hash, sha
from .reader_cycle import model_family


def validation_candidates(rows, rule_sets, incumbent):
    """Blind joint judgments; never count an uncovered grammar as a regex answer."""
    baseline = {r["id"]: r for r in incumbent}
    if len(baseline) != len(incumbent):
        raise ValueError("duplicate incumbent IDs")
    decorated, predictions = [], []
    for row in rows:
        other = baseline[row["id"]]
        if any(other[k] != row[k] for k in ("orig", "lang", "tag", "split", "raw_text_sha256")):
            raise ValueError("incumbent prediction belongs to a different source span")
        if len(other["cands"]) > 1:
            raise ValueError("expected a single incumbent reading")
        proposed = {"regex": other["cands"][0] if other["cands"] else None}
        proposed.update({name: render(rules, row) for name, rules in rule_sets.items()})
        texts = [text for text in proposed.values() if text]
        decorated.append(dict(row, system_readings=proposed))
        predictions.append({"id": row["id"], "texts": texts, "scores": [0.0]*len(texts),
                                "request_sha256": request_hash({"row": row, "system_readings": proposed})})
    return decorated, predictions


def comparison(rows, requested, round_names, resamples=2000, *, contrasts=(), include_last_fallback=True):
    """All systems share exclusions; requested-case scores retain their cost."""
    report = {"labels": "open_model_proxy_not_human_gold", "requested": requested,
                  "judged_usable": len(rows), "unusable_or_invalid": requested-len(rows),
                  "heldout": "unopened", "promotion": "not assessed", "slices": {}, "paired": {}}
    if not rows:
        return report
    selections = {}
    for name in ["regex", *round_names]:
        picks = []
        for row in rows:
            target = row["system_readings"][name]
            index = next((i for i, text in enumerate(row["cands"])
                          if target and normalize(text) == normalize(target)), len(row["cands"]))
            picks.append(index)
        selections[name] = picks
    final = round_names[-1]
    if include_last_fallback:
        selections["final_with_regex_fallback"] = [
            a if a < len(row["cands"]) else b
            for row, a, b in zip(rows, selections[final], selections["regex"])]
    if any(left not in selections or right not in selections or left == right for left, right in contrasts):
        raise ValueError("contrasts require two distinct declared systems")
    subsets = {"all": list(range(len(rows)))}
    for key in ("pair", "lang", "tag", "level"):
        for value in sorted({r[key] for r in rows}):
            subsets[f"{key}:{value}"] = [i for i, r in enumerate(rows) if r[key] == value]
    for key, indices in subsets.items():
        part = [rows[i] for i in indices]
        picks = {name: [values[i] for i in indices] for name, values in selections.items()}
        report["slices"][key] = {name: metrics(part, values) for name, values in picks.items()}
        report["paired"][key] = {name+" - regex": paired(part, values, picks["regex"], resamples)
                                  for name, values in picks.items() if name != "regex"}
        if len(round_names) == 2:
            report["paired"][key][f"{final} - {round_names[0]}"] = paired(part, picks[final], picks[round_names[0]], resamples)
        for left, right in contrasts:
            report["paired"][key][f"{left} - {right}"] = paired(part, picks[left], picks[right], resamples)
    report["correct_of_requested"] = {name: item["correct"]/requested
                                       for name, item in report["slices"]["all"].items()}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--checked-train", type=Path, required=True)
    p.add_argument("--incumbent-decisions", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--control-requests", type=Path, required=True)
    p.add_argument("--control-expected", type=Path, required=True)
    p.add_argument("--writer", default="baseline")
    p.add_argument("--judge", default="judge_gemma31")
    p.add_argument("--rounds", type=int, choices=(1, 2), default=2)
    p.add_argument("--train-cap", type=int, default=240)
    a = p.parse_args()
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    workspace = Path(manifest["remote_workspace"]).resolve()
    if any(not path.resolve().is_relative_to(workspace) for path in (a.out, a.data_dir)):
        raise ValueError("all artifacts must remain inside the campaign workspace")
    writer_family, judge_family = [model_family(manifest["models"][name]) for name in (a.writer, a.judge)]
    if writer_family == judge_family:
        raise ValueError("writer and judge must have different model families")
    if not 1 <= a.train_cap <= 240:
        raise ValueError("training critique is capped at 240 examples")
    cfg = {"git_sha": manifest["git_sha"], "seed": 4, "writer": a.writer, "judge": a.judge,
               "writer_family": writer_family, "judge_family": judge_family, "rounds": a.rounds, "train_cap": a.train_cap,
               "checked_train_sha256": sha(a.checked_train), "incumbent_sha256": sha(a.incumbent_decisions),
               "inputs_sha256": {s: sha(a.inputs/f"{s}.jsonl") for s in ("train", "validation")},
               "controls_sha256": sha(a.control_requests), "expected_sha256": sha(a.control_expected),
               "writer_batch": 1, "writer_max_new": 4096, "judge_batch": 8, "judge_max_new": 512}
    a.out.mkdir(parents=True, exist_ok=True)
    a.data_dir.mkdir(parents=True, exist_ok=True)
    config = a.out / "cycle_config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("cycle configuration changed; use a new version")
    write_json(config, cfg)
    stages_path = a.out / "stages.json"
    stages = json.loads(stages_path.read_text()) if stages_path.exists() else []

    def run(stage, module, args):
        record = {"stage": stage, "started_at": now(), "command": [sys.executable, "-m", module, *map(str, args)]}
        stages.append(record)
        write_json(stages_path, stages)
        print(json.dumps(record, sort_keys=True), flush=True)
        start = time.monotonic()
        result = subprocess.run(record["command"], check=False)
        record.update(seconds=time.monotonic()-start, exit_status=result.returncode, finished_at=now())
        write_json(stages_path, stages)
        if result.returncode:
            raise SystemExit(f"{stage} failed; dependent stages were not started")

    def label(name, rows, predictions):
        data, out = a.data_dir/name, a.out/name
        out.mkdir(parents=True, exist_ok=True)
        source = out/"predictions.jsonl"
        write(source, predictions)
        candidate_judging(rows, source, data/"pending")
        factual = data/"pending/factual_requests.jsonl"
        requests = [with_fact_comparison(r) for r in read(data/"pending/candidate_judge_requests.jsonl")]
        write(factual, requests)
        judged = out/"judge/judgments.jsonl"
        if requests:
            run(name+"_judgments", "frontend.experiments.retrieval_research.judge", [
                "--control-requests", a.control_requests, "--control-expected", a.control_expected,
                "--requests", factual, "--out", out/"judge", "--model", a.judge,
                "--batch-size", 8, "--max-new", 512, "--constraints"])
        else:
            write(judged, [])  # all readers abstained; no accepted target or calibration claim
        decisions(read(data/"pending/unlabeled_decisions.jsonl"), factual, judged, data/"decisions")
        return factual, judged, data/"decisions"

    checked = read(a.checked_train)
    original = {r["id"]: r for r in read(a.inputs/"train.jsonl")}
    if not checked or len({r["id"] for r in checked}) != len(checked):
        raise ValueError("nonempty unique checked training examples required")
    if any(r["split"] != "train" or r["tag"] not in ("MEASURE", "ORDINAL") or not provenance_ok(r)
           or r["id"] not in original or any(r[k] != original[r["id"]][k]
           for k in ("orig", "tag", "lang", "raw_text_sha256")) for r in checked):
        raise ValueError("synthesis accepts only checked examples from the frozen training inputs")
    training_probe = balanced(checked, min(a.train_cap, len(checked)), "agentic_cycle:training")
    previous, feedback, rule_sets = None, None, {}
    for index in range(1, a.rounds+1):
        name = f"round{index}"
        data, out = a.data_dir/name, a.out/name
        data.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        synthesis_requests(checked, data, previous, feedback)
        args = ["--requests", data/"synthesis_requests.jsonl", "--output", out/"writer.jsonl",
                "--model", a.writer, "--batch-size", 1, "--max-new", 4096]
        if writer_family == "mistral":
            args.append("--fix-mistral-regex")
        run(name+"_writer", "frontend.experiments.retrieval_research.llm", args)
        compile_responses(read(data/"tasks.jsonl"), read(out/"writer.jsonl"), out)
        rules = read(out/"rules.jsonl")
        rule_sets[name] = rules
        if index < a.rounds:
            probe_dir = out/"training_probe"
            probe_dir.mkdir(parents=True, exist_ok=True)
            probe(rules, training_probe, probe_dir)
            if read(probe_dir/"mutation_failures.jsonl"):
                raise SystemExit("training numeric mutation failed; revision/evaluation stopped")
            factual, judged, _ = label(name+"_critique", training_probe, read(probe_dir/"grammar_predictions.jsonl"))
            critique_feedback(rules, training_probe, read(factual), read(judged), data)
            previous, feedback = rules, read(data/"feedback.jsonl")
    # No validation input or answer has been read by synthesis or revision.
    write_json(a.out/"rules_freeze.json", {"config_sha256": sha(config),
               "rules_sha256": {name: sha(a.out/name/"rules.jsonl") for name in rule_sets},
               "feedback_split": "train", "heldout": "unopened"})
    validation = [r for r in read(a.inputs/"validation.jsonl") if r["tag"] in ("MEASURE", "ORDINAL")]
    if not validation or any(r["split"] != "validation" for r in validation):
        raise ValueError("nonempty frozen validation inputs required")
    for name, rules in rule_sets.items():
        out = a.out/name/"validation_probe"
        out.mkdir(parents=True, exist_ok=True)
        probe(rules, validation, out)
        if read(out/"mutation_failures.jsonl"):
            raise SystemExit("validation numeric mutation failed; evaluation stopped")
    rows, predictions = validation_candidates(validation, rule_sets, read(a.incumbent_decisions))
    _, _, labeled = label("validation", rows, predictions)
    result = comparison(read(labeled/"validation.jsonl"), len(rows), list(rule_sets))
    write_json(a.out/"validation_comparison.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("slices", "paired")}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
