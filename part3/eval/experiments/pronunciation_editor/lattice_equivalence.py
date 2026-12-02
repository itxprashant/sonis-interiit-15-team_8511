"""Enumerate conservative execution-equivalent alternatives in old supervision.

This is an input-label coverage audit, not model fitting or new training labels.
Nonmatching realizations remain unverified; they are not speech-error judgments.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import write
from frontend.editor.facts import plans, realize
from frontend.experiments.pronunciation_editor.program_residual import load_tasks
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

POLICY = "old_editor_lattice_execution_equivalence_v1"


def inspect_row(row):
    choices = plans(row["text"], row["lang"])
    canonical = [i for i, p in enumerate(choices) if p["fact"] == row["target_fact"]
        and p["operation"] == row["target_operation"] and [p["start"], p["end"]] == row["target_span"]]
    if not canonical:
        raise ValueError("independent target must have a legal canonical program")
    accepted = {realize(row["text"], row["lang"], choices[i], style=style)
                for i in canonical for style in ("literal", "expanded")}
    literal, alternate, evidence = [], [], []
    for i, plan in enumerate(choices):
        if i in canonical:
            continue
        outputs = {style: realize(row["text"], row["lang"], plan, style=style) for style in ("literal", "expanded")}
        default_equal = outputs["literal"] in accepted
        alternate_only = not default_equal and outputs["expanded"] in accepted
        if default_equal:
            literal.append(i)
        elif alternate_only:
            alternate.append(i)
        if default_equal or alternate_only:
            evidence.append({"source": row, "candidate_index": i, "candidate": plan,
                "canonical_plans": [choices[j] for j in canonical], "accepted_realizations": sorted(accepted),
                "candidate_realizations": outputs, "default_literal_equivalent": default_equal,
                "alternate_style_only_equivalent": alternate_only,
                "operation_differs": plan["operation"] != row["target_operation"],
                "fact_record_differs": plan["fact"] != row["target_fact"],
                "group_differs": [plan["start"], plan["end"]] != row["target_span"],
                "basis": "sufficient_positive_exact_full_execution_equality"})
    index = {"id": row["id"], "legal_plans": len(choices), "canonical_indices": canonical,
                 "additional_literal_indices": literal, "alternate_style_only_indices": alternate}
    return index, evidence


def audit_pairs(pairs):
    counters, indices, evidence = defaultdict(Counter), [], []
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("unique complete source rows required")
    for row in rows:
        item, extra = inspect_row(row)
        indices.append(item)
        evidence.extend(extra)
        count = {"source_rows": 1, "legal_plans": item["legal_plans"], "canonical_plans": len(item["canonical_indices"]),
            "rows_with_additional_literal_equivalents": int(bool(item["additional_literal_indices"])),
            "additional_literal_plans": len(item["additional_literal_indices"]),
            "alternate_style_only_plans": len(item["alternate_style_only_indices"]),
            "literal_equivalents_with_other_operation": sum(e["default_literal_equivalent"] and e["operation_differs"] for e in extra),
            "literal_equivalents_with_other_fact_record": sum(e["default_literal_equivalent"] and e["fact_record_differs"] for e in extra),
            "literal_equivalents_with_other_group": sum(e["default_literal_equivalent"] and e["group_differs"] for e in extra)}
        for label in ("all", *[field + ":" + row[field] for field in ("lang", "kind", "format")]):
            counters[label].update(count)
    return {k: dict(v) for k, v in sorted(counters.items())}, indices, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("numeric-data-dir", "context-data-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("new immutable lattice-equivalence audit required")
    tasks, sources = load_tasks(args.numeric_data_dir, args.context_data_dir, 0, 0)
    results, indices, evidence = {}, [], []
    for task, parts in tasks.items():
        for split, pairs in parts.items():
            cohort = task + "_" + split
            results[cohort], rows, extra = audit_pairs(pairs)
            indices.extend(dict(r, cohort=cohort) for r in rows)
            evidence.extend(dict(e, cohort=cohort) for e in extra)
    if any(sha(Path(v["path"])) != v["sha256"] for parts in sources.values() for v in parts.values()):
        raise ValueError("source files changed during the audit")
    write(args.out / "all_rows.jsonl", indices)
    write(args.out / "equivalent_programs.jsonl", evidence)
    result = {"policy": POLICY, "cohorts": results, "sources": sources,
        "rows_sha256": sha(args.out / "all_rows.jsonl"), "evidence_sha256": sha(args.out / "equivalent_programs.jsonl"),
        "runtime_sources": {p: sha(ROOT / p) for p in (
            "eval/experiments/pronunciation_editor/lattice_equivalence.py", "frontend/editor/facts.py",
            "frontend/common/reading/verbalisers/english.py", "frontend/common/reading/verbalisers/hindi.py",
            "frontend/common/reading/verbalisers/tamil.py")},
        "no_fitting": True, "no_training_labels_written": True, "original_source_files_unchanged": True,
        "confirmation_read": False, "original_corpus_holdout_read": False,
        "negative_equality_is_not_a_spoken_error_verdict": True,
        "claim": "finite_old_data_label_coverage; positive_equivalence_lower_bound_only"}
    write_json(args.out / "report.json", result)
    print(json.dumps({n: r["all"] for n, r in results.items()}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
