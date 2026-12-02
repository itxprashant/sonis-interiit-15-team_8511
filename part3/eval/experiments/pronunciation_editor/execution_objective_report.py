"""Mechanical reports for the fixed seven-arm execution-supervision ablation."""
from __future__ import annotations

from collections import defaultdict

from dataset_generation.data.retrieval_research.supervision import write
from frontend.experiments.pronunciation_editor.execution_targets import (
    ARMS,
    CONTRASTS,
    positive_statistics,
    supervision,
)
from frontend.experiments.pronunciation_editor.program_choice import request

from .context_report import summarize as context_report
from .execution_equivalence import analyze as execution_equivalence
from .group_confirmation_report import block_interval
from .order_report import summarize as order_report
from .program_report import source_fixes
from .report import paired_interval, prediction, report


def cohort(name, pairs, raw_values):
    if not set(ARMS).issubset(raw_values) or any(n.endswith("_fixes") for n in raw_values):
        raise ValueError("all seven declared raw arms required")
    rows = [r for pair in pairs for r in (pair["original"], pair["mutation"])]
    values = dict(raw_values)
    contrasts = [(a + s, b + s) for a, b in CONTRASTS for s in ("", "_fixes")]
    for policy, entries in raw_values.items():
        report(pairs, entries)
        table = {p["id"]: p for p in entries}
        values[policy + "_fixes"] = [prediction(r, source_fixes(r, table[r["id"]]["plan"])) for r in rows]
    if all("cluster_id" in p for p in pairs):
        result = order_report(pairs, values, contrasts)
    else:
        result = context_report(pairs, values, contrasts) if name.endswith("context") else {
            "reports": {n: report(pairs, v) for n, v in values.items()}}
        result["contrasts"] = {a + "_minus_" + b: paired_interval(pairs, values[a], values[b]) for a, b in contrasts}
    counts, evidence = execution_equivalence(pairs, values)
    result["execution_equivalence"] = counts
    proven = {(e["policy"], e["source"]["id"]) for e in evidence}
    flags = {n: {p["id"]: p["complete_edit"] for p in entries} for n, entries in values.items()}
    union = {n: {p["id"]: p["complete_edit"] or (n, p["id"]) in proven for p in entries}
             for n, entries in values.items()}
    families, blocks, structural = defaultdict(list), defaultdict(list), defaultdict(list)
    for pair in pairs:
        for row in (pair["original"], pair["mutation"]):
            families[pair.get("cluster_id", pair["id"])].append(row)
            if name.endswith("context"):
                block = row.get("base_context_template", row["context_template"])
                shape = block.split(":", 1)[1]
            else:
                block = row.get("format_block", row["lang"] + ":" + row["format"])
                shape = block.split(":", 1)[1]
            blocks[block].append(row); structural[shape].append(row)
    result["source_block_counts"] = {"families": len(families), "language_blocks": len(blocks),
                                         "structural_blocks": len(structural)}
    result["source_block_contrasts"] = {a + "_minus_" + b: {
        "language_blocks": block_interval(blocks, flags, a, b, name=name + "_language_blocks"),
        "structural_blocks": block_interval(structural, flags, a, b, name=name + "_structural_blocks")}
        for a, b in contrasts}
    result["execution_union_contrasts"] = {a + "_minus_" + b: {
        label: block_interval(groups, union, a, b, name=name + "_execution_" + label)
        for label, groups in (("families", families), ("language_blocks", blocks), ("structural_blocks", structural))}
        for a, b in contrasts}
    targets, choices = {}, {}
    for row in rows:
        choices[row["id"]] = request(row)["legal_plans"]
        targets[row["id"]] = supervision(row, choices[row["id"]])
    result["positive_score_statistics"] = {}
    for policy, entries in raw_values.items():
        if not all("logits" in p and "pick" in p for p in entries):
            if policy in ARMS:
                raise ValueError("all learned policy logits must remain auditable")
            continue
        for pred in entries:
            legal = choices[pred["id"]]
            if not 0 <= pred["pick"] < len(legal) or legal[pred["pick"]] != pred["plan"]:
                raise ValueError("saved pick does not execute the canonical source-bound candidate")
        stats = positive_statistics(pairs, entries, targets)
        if stats["verified_execution_union"] != counts[policy]["verified_execution_union"]:
            raise ValueError("loss-positive acceptance and independent execution proof disagree")
        result["positive_score_statistics"][policy] = stats
    errors, tables = [], {n: {p["id"]: p for p in entries} for n, entries in values.items()}
    for row in rows:
        failed = [n + s for n in ARMS for s in ("", "_fixes") if not flags[n + s][row["id"]]]
        if failed:
            errors.append({"cohort": name, "source": row, "failed_policies": failed,
                "predictions": {n: table[row["id"]] for n, table in tables.items()}})
    return result, values, evidence, errors


def comparisons(tasks, predictions, out):
    results, evidence, errors = {}, [], []
    for task, parts in tasks.items():
        result, values, positive, failures = cohort(task, parts["validation"],
                                                   {n: p[task] for n, p in predictions.items()})
        results[task] = result
        evidence.extend(dict(v, cohort=task) for v in positive); errors.extend(failures)
        for policy, rows in values.items():
            write(out / "comparison_predictions" / task / (policy + ".jsonl"), rows)
    write(out / "equivalent_outputs.jsonl", evidence)
    write(out / "errors.jsonl", errors)
    return results
