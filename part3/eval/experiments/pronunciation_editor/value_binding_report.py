"""Complete, mechanically scored matched numeral-visibility diagnostics."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.backbone_control import (
    decoded_prediction,
)
from frontend.experiments.pronunciation_editor.value_binding import (
    MODEL_ROLES,
    POLICY,
    VARIANTS,
    decode_for,
    load_prepared,
    pair_audit,
    source_requests,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .context_report import summarize as context_report
from .group_confirmation_report import block_interval
from .order_report import summarize as order_report
from .program_report import source_fixes
from .report import paired_interval, prediction, report


def invariance_report(pairs, values):
    """Measure decisions independently; identical prompts do not force agreement."""
    result = {}
    for variant in VARIANTS:
        table = {p["id"]:p for p in values[variant]}
        groups = defaultdict(list)
        for pair in pairs:
            left, right = (table[pair[side]["id"]] for side in ("original", "mutation"))
            audit = pair_audit(pair)
            same = all(left["plan"][k] == right["plan"][k] for k in ("operation", "group"))
            groups[audit["relation"]].append({"eligible": audit["invariant_eligible"],
                "same": same, "both_correct": left["complete_edit"] and right["complete_edit"],
                "both_valid": left["response_valid"] and right["response_valid"]})
        result[variant] = {kind:{"pairs": len(rows), "both_correct": sum(r["both_correct"] for r in rows),
            "invariant_eligible": sum(r["eligible"] for r in rows),
            "invariant_decisions": sum(r["eligible"] and r["same"] and r["both_valid"] for r in rows),
            "invalid_eligible_pairs": sum(r["eligible"] and not r["both_valid"] for r in rows)}
            for kind, rows in sorted(groups.items())}
    return result


def score(args):
    config, parent = load_prepared(args.data)
    if args.out.exists():
        raise ValueError("new immutable diagnostic score required")
    execution = json.loads((args.run.parent/"execution.json").read_text())
    job = json.loads((args.run.parent/"manifest.json").read_text())
    protocol = json.loads((args.run/"protocol.json").read_text())
    runtime = json.loads((args.run/"responses.config.json").read_text())
    metrics = json.loads((args.run/"responses.metrics.json").read_text())
    role = protocol["model_role"]
    if (execution["exit_status"] != 0 or not execution["snapshot_verified"]
            or execution["archive_sha256"] != job["code_archive_sha256"]
            or sha(args.run.parent/"code.tar") != execution["archive_sha256"]
            or protocol["policy"] != POLICY or role not in MODEL_ROLES
            or protocol["pilot_only"] != config["pilot_only"] or not protocol["no_fitting"]
            or not protocol["posthoc_on_exposed_confirmation"] or not protocol["deterministic_algorithms"]
            or protocol["prepared_manifest_sha256"] != sha(args.data/"manifest.json")
            or protocol["config_sha256"] != sha(args.run/"responses.config.json")
            or runtime["requests_sha256"] != config["files"]["requests.jsonl"]
            or runtime["git_sha"] != job["git_sha"] or runtime["model"] != job["models"][role]
            or any(runtime[k] != v for k,v in decode_for(role).items())
            or not metrics["complete"] or metrics["n"] != config["rows"]):
        raise ValueError("complete checksum-verified matched inference required")
    responses = read(args.run/"responses.jsonl"); table = {r["id"]:r for r in responses}
    requests = read(args.data/"requests.jsonl"); request_table = {r["id"]:r for r in requests}
    if (len(table) != len(responses) or len(request_table) != len(requests)
            or len(requests) != config["rows"] or set(table) != set(request_table)):
        raise ValueError("complete unique response cohort required; no favorable subset")
    results, errors = {}, []
    for cohort, info in parent["cohorts"].items():
        pairs = read(args.data/"parent"/info["source"])
        if any(req != request_table[req["id"]] for req in source_requests(pairs)):
            raise ValueError("source-only matched requests changed")
        rows = [r for p in pairs for r in (p["original"], p["mutation"])]
        values = {name:read(args.data/"parent"/ref["file"]) for name,ref in info["references"].items()}
        for name in ("frozen_prefix", "group_augmentation", "index_augmentation", "descriptor_offsets"):
            refs = {p["id"]:p for p in values[name]}
            values[name+"_fixes"] = [prediction(r, source_fixes(r, refs[r["id"]]["plan"])) for r in rows]
        for variant in VARIANTS:
            for fixes in (False, True):
                name = variant+("_fixes" if fixes else "")
                values[name] = [decoded_prediction(r, request_table[variant+":"+r["id"]],
                    table[variant+":"+r["id"]], fixes=fixes) for r in rows]
        contrasts = [("masked", "surface"), ("masked_fixes", "surface_fixes")]
        contrasts += [(v, "group_augmentation") for v in VARIANTS]
        contrasts += [(v+"_fixes", "group_augmentation_fixes") for v in VARIANTS]
        if "frozen_json_program" in values:
            contrasts += [(v, "frozen_json_program") for v in VARIANTS]
        if cohort == "validation_context":
            result = order_report(pairs, values, contrasts)
        elif cohort == "exposed_context":
            result = context_report(pairs, values, contrasts)
            result["contrasts"] = {a+"_minus_"+b:paired_interval(pairs, values[a], values[b]) for a,b in contrasts}
        else:
            result = {"reports": {n:report(pairs, v) for n,v in values.items()},
                "contrasts": {a+"_minus_"+b:paired_interval(pairs, values[a], values[b]) for a,b in contrasts}}
        if cohort.startswith("exposed_"):
            blocks, structural = defaultdict(list), defaultdict(list)
            for row in rows:
                block = row["context_template" if cohort.endswith("context") else "format_block"]
                blocks[block].append(row); structural[block.split(":",1)[1]].append(row)
            tables = {n:{p["id"]:p for p in v} for n,v in values.items()}
            checked = {n:{r["id"]:prediction(r,t[r["id"]]["plan"])["complete_edit"] for r in rows}
                       for n,t in tables.items()}
            result["by_block"] = {n:{b:{"n": len(part),"complete_edit": sum(checked[n][r["id"]] for r in part)}
                                      for b,part in sorted(blocks.items())} for n in values}
            result["source_block_contrasts"] = {a+"_minus_"+b:{
                "language_blocks": block_interval(blocks,checked,a,b,name=cohort+"_language_blocks"),
                "structural_blocks": block_interval(structural,checked,a,b,name=cohort+"_structural_blocks")}
                for a,b in contrasts}
        result["value_invariance"] = invariance_report(pairs, values)
        new_names = [v+suffix for v in VARIANTS for suffix in ("", "_fixes")]
        tables = {n:{p["id"]:p for p in values[n]} for n in new_names}
        for row in rows:
            failures = [n for n in new_names if not tables[n][row["id"]]["complete_edit"]]
            if failures:
                errors.append({"cohort": cohort, "source": row, "failed_policies": failures,
                                   "predictions": {n:tables[n][row["id"]] for n in new_names}})
        for name, predictions in values.items():
            write(args.out/cohort/(name+".jsonl"), predictions)
        result.update(valid_json={v:sum(p["response_valid"] for p in values[v]) for v in VARIANTS},
            rows=len(rows), prediction_files={n:sha(args.out/cohort/(n+".jsonl")) for n in values})
        write_json(args.out/cohort/"report.json", result); results[cohort] = result
    write(args.out/"errors.jsonl", errors)
    result = {"policy": POLICY, "model_role": role, "tasks": results, "metrics": metrics,
        "prepared_manifest_sha256": sha(args.data/"manifest.json"), "configuration_sha256": sha(args.run/"responses.config.json"),
        "protocol_sha256": sha(args.run/"protocol.json"), "responses_sha256": sha(args.run/"responses.jsonl"),
        "pilot_only": config["pilot_only"], "errors_sha256": sha(args.out/"errors.jsonl"), "error_source_rows": len(errors),
        "posthoc_on_exposed_confirmation": True, "original_corpus_holdout_read": False, "no_fitting": True,
        "scorer_sha256": sha(Path(__file__))}
    write_json(args.out/"comparison.json", result)
    print(json.dumps({"model": role, "pilot_only": config["pilot_only"],
        "scores": {c:{n:r["slices"]["all"]["complete_edit"] for n,r in v["reports"].items()
                   if n in ("surface","surface_fixes","masked","masked_fixes")}
                for c,v in results.items()}, "metrics": metrics}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    score(parser.parse_args())


if __name__ == "__main__":
    main()
