"""Find wrong legal edits that the current fact/group consistency cannot separate."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from dataset_generation.data.pronunciation_editor.build import _CONTEXT, record
from dataset_generation.data.retrieval_research.supervision import write
from eval.experiments.pronunciation_editor.program_report import audit
from frontend.editor.facts import plans, projection_ids
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import EDITOR_DATA

from .program_residual import load_tasks

POLICY = "deterministic_fact_group_consistency_sensitivity_v1"


def lattice(pair):
    a, b = pair["original"], pair["mutation"]
    left, right = plans(a["text"], a["lang"]), plans(b["text"], b["lang"])
    fa, fb, _ = projection_ids(left, right, pair["relation"])
    oa, ob, _ = projection_ids(left, right, pair["relation"], operations=True)
    # Same semantic acceptance predicate, kept independent of tensor libraries.
    def correct(row, choices):
        return {i for i, p in enumerate(choices) if p["fact"] == row["target_fact"]
                and p["operation"] == row["target_operation"] and [p["start"], p["end"]] == row["target_span"]}
    good_a, good_b = correct(a, left), correct(b, right)
    if not good_a or not good_b:
        raise ValueError("both independent absolute targets must be covered")
    matching = {(i, j) for i in range(len(left)) for j in range(len(right)) if fa[i] == fb[j] and oa[i] == ob[j]}
    if any((i, j) not in matching for i in good_a for j in good_b):
        raise ValueError("correct edits must satisfy the declared fact/group relation")
    counts = Counter(total_candidate_pairs=len(left)*len(right), zero_joint_pairs=len(matching))
    wrong_groups = []
    for i, j in sorted(matching):
        p, q = left[i], right[j]
        if p["operation"] == "COPY" or q["operation"] == "COPY":
            counts["copy_pairs"] += 1
        elif i in good_a and j in good_b:
            counts["correct_pairs"] += 1
        elif i not in good_a and j not in good_b:
            counts["both_wrong_noncopy_pairs"] += 1
            if p["operation"] == a["target_operation"] and q["operation"] == b["target_operation"]:
                counts["correct_operations_wrong_groups"] += 1
                wrong_groups.append({"original": p, "mutation": q})
        else:
            counts["one_wrong_noncopy_pairs"] += 1
    return {"counts": counts, "wrong_groups": wrong_groups}, (left, right, good_a, good_b, matching)


def scale_probe(lang, kind, relation):
    if lang not in ("en", "hi", "ta") or kind not in ("money", "quantity") or relation not in ("value", "equivalent"):
        raise ValueError("declared algebraic probe required")
    currency = "₹" if kind == "money" else ""
    surfaces = [currency+"2.500 cr", currency+("7.500 cr" if relation == "value" else "25.000 million")]
    values = [25000000, 75000000 if relation == "value" else 25000000]
    frame = _CONTEXT[lang][kind][0]
    before, after = frame.split("{x}")
    family = f"{POLICY}:{lang}:{kind}:{relation}"
    result = {"id": family, "relation": {"kind": "value", "ratio": "3" if relation == "value" else "1"}}
    for side, surface, value in zip(("original", "mutation"), surfaces, values):
        result[side] = {"id": family+":"+side, "text": before+surface+after, "lang": lang,
            "target_operation": "MONEY" if kind == "money" else "QUANTITY",
            "target_span": [len(before), len(before)+len(surface)],
            "target_fact": record(kind, value, currency="INR" if kind == "money" else None)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numeric-data-dir", type=Path, default=EDITOR_DATA/"out/mechanical_editor_v1")
    parser.add_argument("--context-data-dir", type=Path, default=EDITOR_DATA/"out/context_order_v1")
    parser.add_argument("--index-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("new immutable sensitivity output required")
    tasks, sources = load_tasks(args.numeric_data_dir, args.context_data_dir, 0, 0)
    predictions, _, checked = audit(args.index_run, tasks)
    summary, choices, records = {}, {}, []
    for task, splits in tasks.items():
        summary[task], choices[task] = {}, {}
        tables = {n: {r["id"]: r["plan"] for r in rows} for n, rows in predictions[task].items()}
        selected = {n: Counter() for n in tables}
        for split, pairs in splits.items():
            cells = {}
            for pair in pairs:
                info, (left, right, good_a, good_b, matching) = lattice(pair)
                counts = info["counts"]
                records.append({"id": pair["id"], "task": task, "split": split, "counts": dict(counts)})
                for group in ("all", pair["original"]["kind"]):
                    stats = cells.setdefault(group, Counter())
                    stats["pairs"] += 1
                    stats["with_wrong_noncopy_zero_solution"] += counts["both_wrong_noncopy_pairs"] > 0
                    stats["with_correct_operation_wrong_group_zero_solution"] += counts["correct_operations_wrong_groups"] > 0
                if split == "validation":
                    for name, table in tables.items():
                        i = left.index(table[pair["original"]["id"]]); j = right.index(table[pair["mutation"]["id"]])
                        errors = int(i not in good_a)+int(j not in good_b)
                        copied = left[i]["operation"] == "COPY" or right[j]["operation"] == "COPY"
                        stats = selected[name]
                        stats["pairs"] += 1; stats["wrong_rows"] += errors
                        stats["pairs_with_errors"] += errors > 0
                        stats["error_pairs_with_zero_onehot_joint_loss"] += errors > 0 and (i, j) in matching
                        stats["error_pairs_with_copy"] += errors > 0 and copied
                        stats["error_noncopy_pairs_with_zero_onehot_joint_loss"] += errors > 0 and not copied and (i, j) in matching
            summary[task][split] = {k: dict(v) for k, v in cells.items()}
        choices[task] = {k: dict(v) for k, v in selected.items()}
    probes = []
    for lang in ("en", "hi", "ta"):
        for kind in ("money", "quantity"):
            for relation in ("value", "equivalent"):
                pair = scale_probe(lang, kind, relation)
                info, _ = lattice(pair)
                probes.append({"pair": pair, "counts": dict(info["counts"]), "wrong_groups": info["wrong_groups"]})
    write(args.out/"pair_sensitivity.jsonl", records)
    write(args.out/"algebraic_probes.jsonl", probes)
    result = {"policy": POLICY, "sources": sources, "input_model_audit": checked, "summary": summary,
        "selected_validation_choices": choices, "probes": [{"id": p["pair"]["id"], "counts": p["counts"]} for p in probes],
        "files": {n: sha(args.out/n) for n in ("pair_sensitivity.jsonl", "algebraic_probes.jsonl")},
        "source_sha256": sha(Path(__file__)), "confirmation_read": False, "no_fitting": True,
        "scope": "onehot_objective_identifiability_not_actual_model_soft_JS_or_new_accuracy"}
    write_json(args.out/"report.json", result)
    print(json.dumps({"selected_validation_choices": choices, "probes": result["probes"]}, indent=2))


if __name__ == "__main__":
    main()
