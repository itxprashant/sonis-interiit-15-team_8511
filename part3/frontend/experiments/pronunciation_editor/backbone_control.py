"""Frozen backbone controls on complete, explicitly exposed editor cohorts."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from importlib import metadata
from pathlib import Path

from dataset_generation.data.pronunciation_editor.group_confirmation import (
    verify_policy_freeze,
)
from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.context_report import (
    summarize as context_report,
)
from eval.experiments.pronunciation_editor.group_confirmation_report import (
    block_interval,
)
from eval.experiments.pronunciation_editor.order_report import summarize as order_report
from eval.experiments.pronunciation_editor.program_report import source_fixes
from eval.experiments.pronunciation_editor.report import (
    paired_interval,
    prediction,
    report,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import main as llm_main
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import EDITOR_DATA, ROOT, outputs_for

from .program_choice import request, selected_plan
from .program_confirm import verify_files
from .program_group_confirm import DATA_MANIFEST_SHA, DATA_SHAS, check_validation
from .program_residual import load_tasks
from .train import capped

POLICY = "exposed_editor_backbone_control_v1"
CONTRACT_SHA = "e6846d5d54b1337abbdf911a3a28a94e053695b30feeb5d45239a4b607acb9f8"
MODEL_ROLES = ("judge_qwen35", "judge_large")
RUNTIME = (
    "frontend/experiments/pronunciation_editor/backbone_control.py",
    "frontend/experiments/pronunciation_editor/program_choice.py",
    "frontend/experiments/retrieval_research/llm.py", "frontend/fallback/propose.py",
    "frontend/editor/facts.py", "shared/rng.py",
    "eval/experiments/pronunciation_editor/report.py",
    "eval/experiments/pronunciation_editor/program_report.py",
    "eval/experiments/pronunciation_editor/order_report.py",
    "eval/experiments/pronunciation_editor/context_report.py",
    "eval/experiments/pronunciation_editor/group_confirmation_report.py",
)
DECODE = {"beams": 1, "batch_size": 8, "max_new": 96, "token_budget": 12000, "attention": "eager",
              "do_sample": False, "enable_thinking": False, "use_cache": True, "dtype": "bfloat16",
              "spoken_only": False, "fix_mistral_regex": False, "cap": 0, "seed": 4}


def exposed_binding(run):
    execution = json.loads((run.parent/"execution.json").read_text())
    manifest = json.loads((run.parent/"manifest.json").read_text())
    result = json.loads((run/"comparison.json").read_text())
    audit = json.loads((run/"integrity_audit_v1.json").read_text())
    if (execution["exit_status"] != 0 or not execution["snapshot_verified"]
            or execution["archive_sha256"] != sha(run.parent/"code.tar")
            or execution["archive_sha256"] != manifest["code_archive_sha256"]
            or result["contract_sha256"] != CONTRACT_SHA or audit["contract_sha256"] != CONTRACT_SHA
            or not audit["all_checks_pass"] or not audit["reports_and_intervals_identical"]
            or not result["no_fitting_or_selection_on_confirmation"] or result["original_corpus_holdout_read"]):
        raise ValueError("complete audited group confirmation must already be exposed")
    check_validation(json.loads((run/"validation_parity.json").read_text()),
                     {"validation_rows": 2160, "validation_policy_rows": 17280})
    return result, {name: sha(run/name) for name in ("comparison.json", "integrity_audit_v1.json", "validation_parity.json")}


def source_requests(pairs):
    return [request({k: r[k] for k in ("id", "text", "lang")}) for p in pairs for r in (p["original"], p["mutation"])]


def prepare(args):
    if args.out.exists() or args.cap_per_language_kind not in (0, 1):
        raise ValueError("new immutable control data; full evaluation or declared one-family pilot required")
    exposed, binding = exposed_binding(args.exposed_run)
    policies = verify_policy_freeze(args.policies)
    tasks, sources = load_tasks(args.data_root/"mechanical_editor_v1", args.data_root/"context_order_v1", 0, 0)
    fresh = args.data_root/"group_confirmation_v1"
    if sha(fresh/"manifest.json") != DATA_MANIFEST_SHA:
        raise ValueError("unchanged already-exposed group data required")
    cohorts, files, requests = {}, {}, []
    for origin in ("validation", "exposed"):
        for task in ("numeric", "context"):
            name = origin+"_"+task
            if origin == "validation":
                if sources[task]["validation"]["sha256"] != policies["training_sources"][task]["validation"]["sha256"]:
                    raise ValueError("original validation source changed")
                pairs = tasks[task]["validation"]
                parent_sha = sources[task]["validation"]["sha256"]
            else:
                path = fresh/(task+".pairs.jsonl")
                parent_sha = sha(path)
                if parent_sha != DATA_SHAS[task] or parent_sha != exposed["tasks"][task]["input_sha256"]:
                    raise ValueError("only the completed exposed confirmation may be reused")
                pairs = read(path)
            full_pairs = len(pairs)
            pairs = capped(pairs, args.cap_per_language_kind)
            relative = name+"/source.pairs.jsonl"
            write(args.out/relative, pairs); files[relative] = sha(args.out/relative)
            refs = {}
            rows = [r for p in pairs for r in (p["original"], p["mutation"])]
            for policy in ("frozen_prefix", "group_augmentation", "index_augmentation", "descriptor_offsets",
                           *(("frozen_json_program", "incumbent_fixes") if origin == "exposed" else ())):
                source = (args.exposed_run/"validation"/(task+"_"+policy+".jsonl") if origin == "validation"
                          else args.exposed_run/task/(policy+".jsonl"))
                all_values = read(source)
                if origin == "exposed" and sha(source) != exposed["tasks"][task]["prediction_files"][policy]:
                    raise ValueError("completed control prediction changed")
                table = {p["id"]: p for p in all_values}
                if len(table) != len(all_values):
                    raise ValueError("unique frozen reference rows required")
                selected = [table[r["id"]] for r in rows]
                report(pairs, selected)
                rel = name+"/"+policy+".jsonl"
                write(args.out/rel, selected); files[rel] = sha(args.out/rel)
                refs[policy] = {"file": rel, "parent_sha256": sha(source)}
            cohorts[name] = {"source": relative, "pairs": len(pairs), "rows": len(rows), "full_pairs": full_pairs,
                                 "parent_sha256": parent_sha, "references": refs}
            requests.extend(source_requests(pairs))
    if len({r["id"] for r in requests}) != len(requests):
        raise ValueError("unique IDs across all four cohorts required")
    write(args.out/"requests.jsonl", requests); files["requests.jsonl"] = sha(args.out/"requests.jsonl")
    config = {"policy": POLICY, "cohorts": cohorts, "files": files, "rows": len(requests),
        "cap_per_language_kind": args.cap_per_language_kind, "pilot_only": args.cap_per_language_kind > 0,
        "prepared_models": list(MODEL_ROLES), "exposed_run_binding": binding, "decode": DECODE,
        "runtime_sources": {p: sha(ROOT/p) for p in RUNTIME}, "seed": 4,
        "posthoc_on_exposed_confirmation": True, "fresh_confirmation_read": False,
        "original_corpus_holdout_read": False, "no_fitting": True,
        "scope": "source_program_selection_not_model_judgments_or_training_targets"}
    if config["rows"] != (150 if config["pilot_only"] else 3600):
        raise ValueError("complete preregistered four-cohort sizes required")
    write_json(args.out/"manifest.json", config)
    print(json.dumps({"rows": len(requests), "pilot_only": config["pilot_only"], "manifest_sha256": sha(args.out/"manifest.json")}), flush=True)


def load_prepared(data):
    config = json.loads((data/"manifest.json").read_text())
    if (config["policy"] != POLICY or config["decode"] != DECODE or config["prepared_models"] != list(MODEL_ROLES)
            or not config["posthoc_on_exposed_confirmation"] or config["fresh_confirmation_read"]
            or config["original_corpus_holdout_read"] or not config["no_fitting"]
            or config["rows"] != (150 if config["pilot_only"] else 3600)):
        raise ValueError("preregistered backbone control policy required")
    verify_files(data, config["files"]); verify_files(ROOT, config["runtime_sources"])
    return config


def infer(args):
    if sha(args.data/"manifest.json") != args.data_sha:
        raise ValueError("prepared data must match the submission-pinned checksum")
    config = load_prepared(args.data)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("new immutable backbone inference output required")
    if config["pilot_only"] != (args.pilot_config is None):
        raise ValueError("full evaluation needs its successful pilot configuration; pilot must omit it")
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True); torch.manual_seed(4); torch.cuda.manual_seed_all(4)
    job = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    pilot = None
    if args.pilot_config is not None:
        previous = args.pilot_config.parent
        previous_execution = json.loads((previous.parent/"execution.json").read_text())
        previous_protocol = json.loads((previous/"protocol.json").read_text())
        previous_metrics = json.loads((previous/"responses.metrics.json").read_text())
        if (previous_execution["exit_status"] != 0 or not previous_execution["snapshot_verified"]
                or previous_execution["archive_sha256"] != sha(previous.parent/"code.tar")
                or previous_protocol["policy"] != POLICY or not previous_protocol["pilot_only"]
                or previous_protocol["model_role"] != args.model_role
                or previous_protocol["config_sha256"] != sha(args.pilot_config)
                or not previous_metrics["complete"] or previous_metrics["n"] != 150):
            raise ValueError("successful complete same-model compatibility allocation required")
        pilot = json.loads(args.pilot_config.read_text())
        directory = Path(job["models"][args.model_role])
        if pilot["model"] != str(directory) or pilot["versions"] != {k: metadata.version(k) for k in ("torch", "transformers")}:
            raise ValueError("unchanged compatible backbone and libraries required")
        for key in ("model_configs", "model_weights", "tokenizer_files"):
            verify_files(directory, pilot[key])
    before = sys.argv
    try:
        sys.argv = ["llm", "--requests", str(args.data/"requests.jsonl"), "--output", str(args.out/"responses.jsonl"),
                    "--model", args.model_role]
        llm_main()
    finally:
        sys.argv = before
    actual = json.loads((args.out/"responses.config.json").read_text())
    if any(actual[k] != v for k, v in DECODE.items()):
        raise ValueError("generation deviated from the fixed control protocol")
    if pilot is not None and {k:v for k,v in actual.items() if k not in ("git_sha", "requests_sha256")} != {
            k:v for k,v in pilot.items() if k not in ("git_sha", "requests_sha256")}:
        raise ValueError("complete inference differs from the compatible pilot")
    write_json(args.out/"protocol.json", {"policy": POLICY, "model_role": args.model_role,
        "prepared_manifest_sha256": sha(args.data/"manifest.json"), "config_sha256": sha(args.out/"responses.config.json"),
        "pilot_config_sha256": sha(args.pilot_config) if args.pilot_config else None,
        "deterministic_algorithms": True, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "pilot_only": config["pilot_only"], "no_fitting": True, "posthoc_on_exposed_confirmation": True})


def decoded_prediction(row, req, response, *, fixes=False):
    chosen, valid = selected_plan(req, response)
    if fixes and valid:
        chosen = source_fixes(row, chosen)
    return dict(prediction(row, chosen), response_valid=valid)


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
        values = {name: read(args.data[x["file"]]) for name, x in info["references"].items()}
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
    write_json(args.out/"comparison.json", result)
    print(json.dumps({"model": protocol["model_role"], "pilot_only": config["pilot_only"],
        "scores": {c: {n: r["slices"]["all"]["complete_edit"] for n, r in v["reports"].items() if n.startswith("candidate")}
                for c, v in results.items()}, "metrics": metrics}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    p = modes.add_parser("prepare")
    p.add_argument("--data-root", type=Path, default=EDITOR_DATA/"out")
    p.add_argument("--policies", type=Path, default=outputs_for("retrieval_research")/"freezes/editor_group_policies_v1")
    p.add_argument("--exposed-run", type=Path, required=True)
    p.add_argument("--cap-per-language-kind", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    for mode in ("infer", "score"):
        p = modes.add_parser(mode)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if mode == "infer":
            p.add_argument("--data-sha", required=True)
            p.add_argument("--model-role", choices=MODEL_ROLES, required=True)
            p.add_argument("--pilot-config", type=Path)
        else:
            p.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "infer": infer, "score": score}[args.mode](args)


if __name__ == "__main__":
    main()
