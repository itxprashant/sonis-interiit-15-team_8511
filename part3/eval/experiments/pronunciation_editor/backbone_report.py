"""Complete backbone reports, with scoring separate from frozen GPU inference.

The original inference module is hash-bound to completed pilots and prepared
full data. Its unused scorer had a Path indexing typo; keep that frozen source
intact and correct only this postprocessing implementation.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.backbone_control import (
    DECODE,
    MODEL_ROLES,
    POLICY,
    decoded_prediction,
    load_prepared,
    source_requests,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .context_report import summarize as context_report
from .group_confirmation_report import block_interval
from .order_report import summarize as order_report
from .program_report import source_fixes
from .report import paired_interval, prediction, report


def score(args):
    config = load_prepared(args.data)
    if args.out.exists():
        raise ValueError("new immutable backbone score required")
    execution = json.loads((args.run.parent/"execution.json").read_text())
    job = json.loads((args.run.parent/"manifest.json").read_text())
    protocol = json.loads((args.run/"protocol.json").read_text())
    runtime = json.loads((args.run/"responses.config.json").read_text())
    metrics = json.loads((args.run/"responses.metrics.json").read_text())
    if (execution["exit_status"] != 0 or not execution["snapshot_verified"]
            or execution["archive_sha256"] != job["code_archive_sha256"]
            or sha(args.run.parent/"code.tar") != execution["archive_sha256"]
            or protocol["policy"] != POLICY or protocol["model_role"] not in MODEL_ROLES
            or protocol["pilot_only"] != config["pilot_only"] or not protocol["no_fitting"]
            or not protocol["posthoc_on_exposed_confirmation"] or not protocol["deterministic_algorithms"]
            or protocol["prepared_manifest_sha256"] != sha(args.data/"manifest.json")
            or protocol["config_sha256"] != sha(args.run/"responses.config.json")
            or runtime["requests_sha256"] != config["files"]["requests.jsonl"]
            or runtime["git_sha"] != job["git_sha"] or runtime["model"] != job["models"][protocol["model_role"]]
            or any(runtime[k] != v for k, v in DECODE.items())
            or not metrics["complete"] or metrics["n"] != config["rows"]):
        raise ValueError("complete checksum-verified same-cohort inference required")
    responses = read(args.run/"responses.jsonl"); table = {r["id"]: r for r in responses}
    requests = read(args.data/"requests.jsonl")
    if len(table) != len(responses) or set(table) != {r["id"] for r in requests}:
        raise ValueError("complete unique response cohort required")
    requests = {r["id"]: r for r in requests}; results = {}
    for cohort, info in config["cohorts"].items():
        pairs = read(args.data/info["source"])
        if any(req != requests[req["id"]] for req in source_requests(pairs)):
            raise ValueError("source-only requests changed")
        rows = [r for p in pairs for r in (p["original"], p["mutation"])]
        values = {name: read(args.data/x["file"]) for name, x in info["references"].items()}
        for name in ("frozen_prefix", "group_augmentation", "index_augmentation", "descriptor_offsets"):
            by_id = {p["id"]: p for p in values[name]}
            values[name+"_fixes"] = [prediction(r, source_fixes(r, by_id[r["id"]]["plan"])) for r in rows]
        for name, fixes in (("candidate", False), ("candidate_fixes", True)):
            values[name] = [decoded_prediction(r, requests[r["id"]], table[r["id"]], fixes=fixes) for r in rows]
        contrasts = [("candidate", n) for n in ("frozen_prefix", "group_augmentation", "index_augmentation")]
        contrasts += [("candidate_fixes", n+"_fixes") for n in ("frozen_prefix", "group_augmentation", "index_augmentation")]
        if "frozen_json_program" in values:
            contrasts.append(("candidate", "frozen_json_program"))
        if cohort == "validation_context":
            result = order_report(pairs, values, contrasts)
        elif cohort == "exposed_context":
            result = context_report(pairs, values, contrasts)
            result["contrasts"] = {a+"_minus_"+b: paired_interval(pairs, values[a], values[b]) for a, b in contrasts}
        else:
            result = {"reports": {n: report(pairs, v) for n, v in values.items()},
                "contrasts": {a+"_minus_"+b: paired_interval(pairs, values[a], values[b]) for a, b in contrasts}}
        if cohort.startswith("exposed_"):
            blocks, structural = defaultdict(list), defaultdict(list)
            for row in rows:
                block = row["context_template" if cohort.endswith("context") else "format_block"]
                blocks[block].append(row); structural[block.split(":", 1)[1]].append(row)
            tables = {n: {p["id"]: p for p in v} for n, v in values.items()}
            checked = {n: {r["id"]: prediction(r, t[r["id"]]["plan"])["complete_edit"] for r in rows}
                       for n, t in tables.items()}
            result["by_block"] = {n: {b: {"n": len(part), "complete_edit": sum(checked[n][r["id"]] for r in part)}
                                      for b, part in sorted(blocks.items())} for n in values}
            result["source_block_contrasts"] = {a+"_minus_"+b: {
                "language_blocks": block_interval(blocks, checked, a, b, name=cohort+"_language_blocks"),
                "structural_blocks": block_interval(structural, checked, a, b, name=cohort+"_structural_blocks")}
                for a, b in contrasts}
        for name, predictions in values.items():
            write(args.out/cohort/(name+".jsonl"), predictions)
        result.update(valid_json=sum(p["response_valid"] for p in values["candidate"]), rows=len(rows),
            prediction_files={n: sha(args.out/cohort/(n+".jsonl")) for n in values})
        write_json(args.out/cohort/"report.json", result); results[cohort] = result
    result = {"policy": POLICY, "model_role": protocol["model_role"], "tasks": results, "metrics": metrics,
        "prepared_manifest_sha256": sha(args.data/"manifest.json"), "configuration_sha256": sha(args.run/"responses.config.json"),
        "protocol_sha256": sha(args.run/"protocol.json"), "pilot_only": config["pilot_only"],
        "posthoc_on_exposed_confirmation": True, "original_corpus_holdout_read": False, "no_fitting": True}
    result.update(scorer_sha256=sha(Path(__file__)), frozen_inference_unchanged=True)
    write_json(args.out/"comparison.json", result)
    print(json.dumps({"model": protocol["model_role"], "pilot_only": config["pilot_only"],
        "scores": {c: {n: r["slices"]["all"]["complete_edit"] for n, r in v["reports"].items() if n.startswith("candidate")}
                for c, v in results.items()}, "metrics": metrics}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    score(parser.parse_args())


if __name__ == "__main__":
    main()
