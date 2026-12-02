"""Audit proven output equivalence without replacing frozen program metrics.

Exact equality to an accepted executor realization is sufficient positive
evidence only. Nonmatches do not rule out other acceptable spoken forms.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.facts import plans, realize
from frontend.experiments.pronunciation_editor.backbone_control import (
    POLICY as BACKBONE,
)
from frontend.experiments.pronunciation_editor.backbone_control import load_prepared
from frontend.experiments.pronunciation_editor.value_binding import POLICY as VISIBILITY
from frontend.experiments.pronunciation_editor.value_binding import (
    load_prepared as load_visibility,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .program_report import source_fixes
from .report import prediction

POLICY = "exposed_executed_output_equivalence_audit_v1"


def analyze(pairs, policies):
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows):
        raise ValueError("unique complete source rows required")
    targets, accepted = {}, {}
    for row in rows:
        correct = [p for p in plans(row["text"], row["lang"])
                   if p["fact"] == row["target_fact"] and p["operation"] == row["target_operation"]
                   and [p["start"],p["end"]] == row["target_span"]]
        if not correct:
            raise ValueError("independently constructed target must have a legal realization")
        targets[row["id"]] = correct
        accepted[row["id"]] = {realize(row["text"], row["lang"], p, style=style)
                               for p in correct for style in ("literal", "expanded")}
    counts, evidence = {}, []
    for name, predictions in policies.items():
        table = {p["id"]:p for p in predictions}
        if len(table) != len(predictions) or set(table) != ids:
            raise ValueError("complete unique prediction cohort required")
        total = {"rows": len(rows), "complete_program": 0, "additional_equal_outputs": 0,
                     "verified_execution_union": 0, "not_verified_here": 0}
        for row in rows:
            pred = table[row["id"]]; checked = prediction(row, pred["plan"])
            if any(pred[k] != v for k,v in checked.items() if k != "spoken"):
                raise ValueError("frozen prediction flags or plan changed")
            legal_outputs = {realize(row["text"], row["lang"], pred["plan"], style=style)
                             for style in ("literal", "expanded")}
            if pred["spoken"] not in legal_outputs:
                raise ValueError("stored output is not a permitted realization of its plan")
            complete = checked["complete_edit"]
            equal = not complete and pred["spoken"] in accepted[row["id"]]
            total["complete_program"] += complete
            total["additional_equal_outputs"] += equal
            total["verified_execution_union"] += complete or equal
            total["not_verified_here"] += not (complete or equal)
            if equal:
                evidence.append({"policy": name, "source": row, "prediction": pred,
                    "target_plans": targets[row["id"]], "accepted_realizations": sorted(accepted[row["id"]]),
                    "basis": "exact_complete_output_equal_to_an_accepted_executor_realization",
                    "program_metric_unchanged": True})
        counts[name] = total
    return counts, evidence


def run(args):
    if args.out.exists():
        raise ValueError("new immutable execution-equivalence audit required")
    config = load_prepared(args.data)
    if config["pilot_only"]:
        raise ValueError("the full four exposed cohorts are required")
    controls, bindings = {}, {}
    for name, raw in args.control:
        directory = Path(raw); result = json.loads((directory/"comparison.json").read_text())
        audit = json.loads((directory.parent/"integrity_audit_v1.json").read_text())
        if name in controls or name == "reference":
            raise ValueError("unique control label required")
        if (result["pilot_only"] or not result["posthoc_on_exposed_confirmation"]
                or result["original_corpus_holdout_read"] or not result["no_fitting"]
                or not audit["all_checks_pass"] or audit["report_sha256"] != sha(directory/"comparison.json")
                or set(result["tasks"]) != set(config["cohorts"])):
            raise ValueError("only complete independently audited exposed controls may enter")
        if result["policy"] == BACKBONE:
            expected = sha(args.data/"manifest.json"); variants = ("candidate", "candidate_fixes")
        elif result["policy"] == VISIBILITY and args.value_data is not None:
            value_config, _ = load_visibility(args.value_data)
            if value_config["parent_manifest_sha256"] != sha(args.data/"manifest.json"):
                raise ValueError("visibility control uses a different source cohort")
            expected = sha(args.value_data/"manifest.json")
            variants = ("surface", "surface_fixes", "masked", "masked_fixes")
        else:
            raise ValueError("unsupported control protocol or missing bound visibility data")
        if result["prepared_manifest_sha256"] != expected:
            raise ValueError("control data binding changed")
        controls[name] = (directory, result, variants)
        bindings[name] = {"report_sha256": sha(directory/"comparison.json"),
                             "integrity_audit_sha256": sha(directory.parent/"integrity_audit_v1.json")}
    reports, evidence = {}, []
    for cohort, info in config["cohorts"].items():
        pairs = read(args.data/info["source"])
        rows = [r for p in pairs for r in (p["original"], p["mutation"])]
        policies = {"reference."+name:read(args.data/ref["file"]) for name,ref in info["references"].items()}
        for name in ("frozen_prefix", "group_augmentation", "index_augmentation", "descriptor_offsets"):
            table = {p["id"]:p for p in policies["reference."+name]}
            policies["reference."+name+"_fixes"] = [prediction(r,source_fixes(r,table[r["id"]]["plan"])) for r in rows]
        for name, (directory, result, variants) in controls.items():
            for variant in variants:
                path = directory/cohort/(variant+".jsonl")
                if sha(path) != result["tasks"][cohort]["prediction_files"][variant]:
                    raise ValueError("frozen control prediction changed")
                policies[name+"."+variant] = read(path)
        counts, extra = analyze(pairs, policies)
        reports[cohort] = counts
        evidence.extend(dict(e,cohort=cohort) for e in extra)
    write(args.out/"equivalent_outputs.jsonl", evidence)
    result = {"policy": POLICY, "cohorts": reports, "controls": bindings,
        "source_manifest_sha256": sha(args.data/"manifest.json"),
        "evidence_sha256": sha(args.out/"equivalent_outputs.jsonl"), "auditor_sha256": sha(Path(__file__)),
        "comparison": "program_metric_and_sufficient_positive_execution_equivalence_separately",
        "negative_equality_is_not_a_spoken_error_verdict": True, "frozen_metrics_unchanged": True,
        "posthoc_on_exposed_confirmation": True, "original_corpus_holdout_read": False,
        "no_fitting": True, "no_human_or_audio_claim": True}
    write_json(args.out/"report.json", result)
    print(json.dumps({"cohorts": reports,"equivalent_policy_rows": len(evidence)},ensure_ascii=False,sort_keys=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--value-data", type=Path)
    parser.add_argument("--control", nargs=2, action="append", default=[], metavar=("NAME", "SCORED_DIR"))
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
