"""Isolate individual rule admission using the original frozen writer responses.

No new writer/feedback loop: retain independently valid rules from both original
rounds, abstain on conflicts, freeze, then prepare joint validation judgments.
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
from pathlib import Path

from dataset_generation.data.retrieval_research.build import balanced
from dataset_generation.data.retrieval_research.supervision import (
    candidate_judging,
    read,
    with_fact_comparison,
    write,
)
from frontend.retrieval.bank import normalize, provenance_ok

from .agentic import compile_responses, probe
from .agentic_cycle import validation_candidates
from .campaign import write_json
from .llm import request_hash, sha

POLICY = "individual_rule_union_v1"
SYSTEM = "grammar_union"


def verify_training_tasks(tasks, requests, checked):
    training, prompts = [{r["id"]: r for r in rows} for rows in (checked, requests)]
    if (not training or len(training) != len(checked) or len(prompts) != len(requests)
            or len({t["id"] for t in tasks}) != len(tasks) or set(prompts) != {t["id"] for t in tasks}):
        raise ValueError("complete unique training/task/request sets required")
    if any(r["split"] != "train" or not provenance_ok(r) for r in checked):
        raise ValueError("only independently checked training sources may support rules")
    for task in tasks:
        request = prompts[task["id"]]
        allowed = set(task["allowed_evidence"])
        if (not allowed or not allowed <= set(training)
                or request_hash(request) != task["request_sha256"]):
            raise ValueError("task request or training citation binding changed")
        expected = {identity: {k: training[identity][k] for k in ("orig", "lang", "tag")}
                    for identity in allowed}
        if task["evidence"] != expected or any((r["lang"], r["tag"]) != (task["lang"], task["tag"])
                                               for r in expected.values()):
            raise ValueError("cited source text or language/tag differs from checked training")
        payload = json.loads(request["messages"][-1]["content"])
        for example in payload["examples"]:
            if example["id"] not in allowed or example != {k: training[example["id"]][k]
                                                          for k in ("id", "orig", "reading")}:
                raise ValueError("writer example differs from checked training")
        if any(item["id"] not in allowed for item in payload.get("feedback", [])):
            raise ValueError("writer feedback cites an unbound example")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original-run", type=Path, required=True, help="original agentic run's out directory")
    p.add_argument("--original-data", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--checked-train", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.data_dir.exists():
        raise SystemExit("use new immutable compiler output and data versions")
    original_config = a.original_run/"cycle_config.json"
    cfg = json.loads(original_config.read_text())
    original_freeze = a.original_run/"rules_freeze.json"
    frozen = json.loads(original_freeze.read_text())
    if (cfg["rounds"] != 2 or frozen["config_sha256"] != sha(original_config)
            or cfg["checked_train_sha256"] != sha(a.checked_train)
            or cfg["incumbent_sha256"] != sha(a.baseline)
            or frozen["feedback_split"] != "train"
            or any(cfg["inputs_sha256"][s] != sha(a.inputs/f"{s}.jsonl") for s in ("train", "validation"))):
        raise ValueError("original training, source or policy freeze changed")
    checked = read(a.checked_train)
    source = {r["id"]: r for r in read(a.inputs/"train.jsonl")}
    if any(r["id"] not in source or any(r[k] != source[r["id"]][k]
                                       for k in ("orig", "lang", "tag", "raw_text_sha256")) for r in checked):
        raise ValueError("checked training differs from frozen raw inputs")
    rules, lineage = [], {}
    for name in ("round1", "round2"):
        original_rules = a.original_run/name/"rules.jsonl"
        tasks_path = a.original_data/name/"tasks.jsonl"
        requests_path = a.original_data/name/"synthesis_requests.jsonl"
        writer_path = a.original_run/name/"writer.jsonl"
        writer_config = a.original_run/name/"writer.config.json"
        wcfg = json.loads(writer_config.read_text())
        if (sha(original_rules) != frozen["rules_sha256"][name]
                or wcfg["requests_sha256"] != sha(requests_path) or wcfg["git_sha"] != cfg["git_sha"]):
            raise ValueError("original writer or grammar lineage changed")
        tasks = read(tasks_path)
        verify_training_tasks(tasks, read(requests_path), checked)
        compile_responses(tasks, read(writer_path), a.out/name, admission="rule")
        accepted = read(a.out/name/"rules.jsonl")
        rules.extend(accepted)
        lineage[name] = {"tasks_sha256": sha(tasks_path), "requests_sha256": sha(requests_path),
                             "writer_sha256": sha(writer_path), "writer_config_sha256": sha(writer_config),
                             "compiled_sha256": sha(a.out/name/"rules.jsonl"), "accepted": len(accepted)}
    write(a.out/"rules.jsonl", rules)
    training = balanced(checked, min(cfg["train_cap"], len(checked)), "agentic_cycle:training")
    probe(rules, training, a.out/"training_probe")
    if read(a.out/"training_probe/mutation_failures.jsonl"):
        raise ValueError("training numeric mutation failed; validation not prepared")
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    # No validation predictions or judgments select the union or alter a rule.
    write_json(a.out/"rules_freeze.json", {"policy": POLICY, "git_sha": code, "seed": 4,
               "rules_sha256": sha(a.out/"rules.jsonl"), "original_freeze_sha256": sha(original_freeze),
               "checked_train_sha256": sha(a.checked_train), "writer_rounds": lineage,
               "conflicts": "abstain", "feedback": "unchanged original training-only prompts", "heldout": "unopened"})
    raw_validation, baseline = read(a.inputs/"validation.jsonl"), read(a.baseline)
    incumbent = {r["id"]: r for r in baseline}
    if (len(incumbent) != len(baseline) or len({r["id"] for r in raw_validation}) != len(raw_validation)
            or set(incumbent) != {r["id"] for r in raw_validation}
            or any(r["split"] != "validation" or any(incumbent[r["id"]].get(k) != v for k, v in r.items())
                   for r in raw_validation)):
        raise ValueError("complete validation sources and incumbent records must match")
    rows = [r for r in raw_validation if r["tag"] in ("MEASURE", "ORDINAL")]
    if not rows:
        raise ValueError("nonempty MEASURE/ORDINAL validation cohort required")
    probe(rules, rows, a.out/"validation_probe")
    if read(a.out/"validation_probe/mutation_failures.jsonl"):
        raise ValueError("validation numeric mutation failed; judgments not prepared")
    decorated, predictions = validation_candidates(rows, {SYSTEM: rules}, baseline)
    predictions_path = a.out/"predictions.jsonl"
    write(predictions_path, predictions)
    candidate_judging(decorated, predictions_path, a.data_dir)
    write(a.data_dir/"factual_requests.jsonl", [with_fact_comparison(r)
                                               for r in read(a.data_dir/"candidate_judge_requests.jsonl")])
    counts = collections.Counter(requested=len(rows), accepted_rule_proposals=len(rules))
    for row in decorated:
        proposed = row["system_readings"]
        covered = proposed[SYSTEM] is not None
        counts["covered"] += covered
        counts["changed"] += covered and normalize(proposed[SYSTEM]) != normalize(proposed["regex"] or "")
    manifest = {"system": SYSTEM, "policy": POLICY, "purpose": "compiler_ablation_not_training_supervision",
                    "git_sha": code, "seed": 4, "counts": dict(counts), "freeze_sha256": sha(a.out/"rules_freeze.json"),
                    "inputs_sha256": sha(a.inputs/"validation.jsonl"), "baseline_sha256": sha(a.baseline),
                    "predictions_sha256": sha(predictions_path),
                    "decisions_sha256": sha(a.data_dir/"unlabeled_decisions.jsonl"),
                    "requests_sha256": sha(a.data_dir/"factual_requests.jsonl"),
                    "heldout": "unopened", "correctness": "unscored; fresh independent joint judgments required"}
    write_json(a.out/"manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
