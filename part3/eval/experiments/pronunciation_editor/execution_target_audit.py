"""Audit loss conflicts between proven-equivalent source edits before fitting."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import write
from frontend.editor.facts import plans, projection_ids
from frontend.experiments.pronunciation_editor.execution_targets import (
    POLICY,
    supervision,
)
from frontend.experiments.pronunciation_editor.program_residual import load_tasks
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT


def audit_pairs(pairs):
    counts = Counter(pairs=0, rows=0, canonical_programs=0, positive_programs=0,
        additional_positive_programs=0, rows_with_alternatives=0,
        positive_pair_combinations=0, legacy_positive_fact_conflicts=0,
        legacy_positive_operation_conflicts=0, legacy_positive_any_conflicts=0,
        quotient_positive_any_conflicts=0, pairs_with_legacy_positive_conflict=0,
        outside_positive_both_zero_combinations=0,
        quotient_outside_positive_both_zero_combinations=0)
    details, targets = [], []
    for pair in pairs:
        rows = [pair[k] for k in ("original", "mutation")]
        choices = [plans(r["text"], r["lang"]) for r in rows]
        labels = [supervision(r, p) for r, p in zip(rows, choices)]
        targets.extend(labels)
        legacy = [projection_ids(*choices, pair["relation"], operations=op) for op in (False, True)]
        quotient = [projection_ids(*(x["loss_plans"] for x in labels), pair["relation"], operations=op)
                    for op in (False, True)]
        counts.update(pairs=1, rows=2,
            canonical_programs=sum(len(x["canonical"]) for x in labels),
            positive_programs=sum(len(x["execution"]) for x in labels),
            additional_positive_programs=sum(len(x["additional_proofs"]) for x in labels),
            rows_with_alternatives=sum(bool(x["additional_proofs"]) for x in labels))
        conflicts = []
        for i in range(len(choices[0])):
            for j in range(len(choices[1])):
                old = [a[i] != b[j] for a, b, _ in legacy]
                new = [a[i] != b[j] for a, b, _ in quotient]
                if i in labels[0]["execution"] and j in labels[1]["execution"]:
                    counts.update(positive_pair_combinations=1, legacy_positive_fact_conflicts=old[0],
                        legacy_positive_operation_conflicts=old[1], legacy_positive_any_conflicts=any(old),
                        quotient_positive_any_conflicts=any(new))
                    if any(new):
                        raise ValueError("accepted executions disagree after the declared factual intervention")
                    if any(old):
                        conflicts.append({"left_index": i, "right_index": j,
                            "legacy_fact_conflict": old[0], "legacy_operation_conflict": old[1]})
                elif i not in labels[0]["execution"] and j not in labels[1]["execution"]:
                    counts["outside_positive_both_zero_combinations"] += not any(old)
                    counts["quotient_outside_positive_both_zero_combinations"] += not any(new)
        if conflicts:
            counts["pairs_with_legacy_positive_conflict"] += 1
            details.append({"pair_id": pair["id"], "sources": rows, "relation": pair["relation"],
                "candidates": choices, "conflicts": conflicts,
                "meaning": "one_hot_JS_is_log_two_per_conflicting_projection; not_model_soft_loss"})
    if len({r["id"] for r in targets}) != len(targets):
        raise ValueError("unique complete pair rows required")
    if counts["outside_positive_both_zero_combinations"] != counts["quotient_outside_positive_both_zero_combinations"]:
        raise ValueError("projection must leave nonpositive candidate signatures unchanged")
    return dict(counts), details, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("numeric-data-dir", "context-data-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("new immutable objective-sensitivity audit required")
    tasks, sources = load_tasks(args.numeric_data_dir, args.context_data_dir, 0, 0)
    summaries, details, targets = {}, [], []
    for task, parts in tasks.items():
        for split, pairs in parts.items():
            name = task + "_" + split
            summaries[name], conflict, labels = audit_pairs(pairs)
            details.extend(dict(v, cohort=name) for v in conflict)
            targets.extend(dict(v, cohort=name) for v in labels)
    for parts in sources.values():
        for source in parts.values():
            if sha(Path(source["path"])) != source["sha256"]:
                raise ValueError("source supervision changed during audit")
    write(args.out / "positive_conflicts.jsonl", details)
    write(args.out / "loss_supervision.jsonl", targets)
    runtime = ("frontend/experiments/pronunciation_editor/execution_targets.py",
        "eval/experiments/pronunciation_editor/execution_target_audit.py", "frontend/editor/facts.py",
        "frontend/retrieval/constraints.py", "frontend/common/reading/verbalisers/english.py",
        "frontend/common/reading/verbalisers/hindi.py", "frontend/common/reading/verbalisers/tamil.py",
        "frontend/experiments/pronunciation_editor/program_residual.py",
        "frontend/experiments/pronunciation_editor/train.py")
    write_json(args.out / "report.json", {"policy": POLICY, "sources": sources, "cohorts": summaries,
        "files": {name: sha(args.out / name) for name in ("positive_conflicts.jsonl", "loss_supervision.jsonl")},
        "runtime_sources": {p: sha(ROOT / p) for p in runtime}, "no_fitting": True,
        "source_data_unchanged": True, "supervision_is_loss_only": True, "confirmation_read": False,
        "original_corpus_holdout_read": False, "model_soft_consistency_not_measured": True,
        "unresolved_consistent_nonpositive_programs_retained": True})
    print(json.dumps(summaries, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
