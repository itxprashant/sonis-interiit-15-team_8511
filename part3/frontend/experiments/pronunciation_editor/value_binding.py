"""Matched numeral-visible/blinded prompts on explicitly exposed editor data."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.facts import atoms, plans
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import main as llm_main
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT
from shared.rng import rng_for

from .backbone_control import DECODE
from .backbone_control import load_prepared as load_parent
from .program_choice import SYSTEM as ORIGINAL_SYSTEM
from .program_confirm import verify_files

POLICY = "exposed_numeral_value_binding_v1"
VARIANTS = ("surface", "masked")
MODEL_ROLES = ("baseline", "judge_qwen35")
PLACEHOLDER = "<NUM>"
SYSTEM = ORIGINAL_SYSTEM + """
The group field gives relative atom boundaries around the numeral: [0,1]
contains only the numeral; negative starts include preceding atoms and larger
ends include following atoms. Candidate source snippets show the covered text.
When <NUM> appears, only the numeral's value has been hidden. Use the surrounding
context and the listed legal edits to decide its role. The executor retains the
original numeral, including every identifier zero, currency and scale."""
RUNTIME = (
    "frontend/experiments/pronunciation_editor/value_binding.py",
    "frontend/experiments/pronunciation_editor/program_confirm.py",
)


def decode_for(role):
    if role not in MODEL_ROLES:
        raise ValueError("only the two preregistered model roles are allowed")
    return dict(DECODE, fix_mistral_regex=role == "baseline")


def request(row, variant):
    """Keep values in executable plans, never in masked model messages."""
    if variant not in VARIANTS:
        raise ValueError("unknown numeral visibility variant")
    text, lang = row["text"], row["lang"]
    choices = list(plans(text, lang))
    number, = [a for a in atoms(text) if a["kind"] == "number"]
    if PLACEHOLDER in text:
        raise ValueError("reserved numeral placeholder already occurs in source")
    skeleton = text[:number["start"]] + PLACEHOLDER + text[number["end"]:]
    rng_for(POLICY, skeleton, lang).shuffle(choices)
    options = []
    for i, plan in enumerate(choices):
        snippet = text[plan["start"]:plan["end"]]
        if variant == "masked" and plan["operation"] != "COPY":
            if not plan["start"] <= number["start"] < number["end"] <= plan["end"]:
                raise ValueError("every non-COPY candidate must contain the original numeral")
            snippet = (text[plan["start"]:number["start"]] + PLACEHOLDER
                       + text[number["end"]:plan["end"]])
        options.append({"index": i, "operation": plan["operation"], "group": plan["group"], "source": snippet})
    content = json.dumps({"source": skeleton if variant == "masked" else text,
                              "reading_language": lang, "edits": options}, ensure_ascii=False, sort_keys=True)
    return {"id": variant+":"+row["id"], "source_id": row["id"], "variant": variant,
                "policy": POLICY, "legal_plans": choices,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]}


def source_requests(pairs):
    return [request({k: row[k] for k in ("id", "text", "lang")}, variant)
            for pair in pairs for row in (pair["original"], pair["mutation"]) for variant in VARIANTS]


def pair_audit(pair):
    left, right = (request(pair[side], "masked") for side in ("original", "mutation"))
    contents = [json.loads(r["messages"][1]["content"]) for r in (left, right)]
    structures = [[(p["operation"], p["group"]) for p in r["legal_plans"]] for r in (left, right)]
    same_source = contents[0]["source"] == contents[1]["source"]
    same_structure = structures[0] == structures[1]
    identical = left["messages"] == right["messages"]
    relation = pair["relation"]["kind"]
    eligible = relation in ("value", "leading_zero") and same_source and same_structure
    if eligible and not identical:
        raise ValueError("a value/zero-only mutation leaked into masked messages")
    if relation == "context" and identical:
        raise ValueError("context-role intervention disappeared from model messages")
    return {"id": pair["id"], "relation": relation, "same_masked_source": same_source,
                "same_candidate_structure": same_structure, "invariant_eligible": eligible,
                "masked_messages_identical": identical}


def prepare(args):
    if args.out.exists():
        raise ValueError("new immutable value-binding data directory required")
    parent = load_parent(args.parent_data)
    requests, audits = [], {}
    for cohort, info in parent["cohorts"].items():
        pairs = read(args.parent_data/info["source"])
        requests.extend(source_requests(pairs))
        details = [pair_audit(pair) for pair in pairs]
        audits[cohort] = {"pairs": len(pairs),
            "by_relation": dict(Counter(a["relation"] for a in details)),
            "eligible": sum(a["invariant_eligible"] for a in details),
            "identical": sum(a["masked_messages_identical"] for a in details), "details": details}
    if len(requests) != 2*parent["rows"] or len({r["id"] for r in requests}) != len(requests):
        raise ValueError("both variants of every unique parent row are required")
    for relative in ("manifest.json", *parent["files"]):
        target = args.out/"parent"/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.parent_data/relative, target)
    write(args.out/"requests.jsonl", requests)
    write_json(args.out/"pair_audit.json", audits)
    config = {"policy": POLICY, "variants": list(VARIANTS), "prepared_models": list(MODEL_ROLES),
        "source_rows": parent["rows"], "rows": len(requests), "pilot_only": parent["pilot_only"],
        "parent_manifest_sha256": sha(args.parent_data/"manifest.json"),
        "files": {name:sha(args.out/name) for name in ("requests.jsonl", "pair_audit.json")},
        "runtime_sources": {name:sha(ROOT/name) for name in RUNTIME},
        "decode": {role:decode_for(role) for role in MODEL_ROLES}, "seed": 4,
        "no_fitting": True, "posthoc_on_exposed_confirmation": True, "fresh_confirmation_read": False,
        "original_corpus_holdout_read": False, "no_response_deduplication": True}
    write_json(args.out/"manifest.json", config)
    return {"rows": len(requests), "manifest_sha256": sha(args.out/"manifest.json"),
                "audits": {c:{k:v for k,v in a.items() if k != "details"} for c,a in audits.items()}}


def load_prepared(data):
    config = json.loads((data/"manifest.json").read_text())
    parent = load_parent(data/"parent")
    if (config["policy"] != POLICY or config["variants"] != list(VARIANTS)
            or config["prepared_models"] != list(MODEL_ROLES)
            or config["decode"] != {role:decode_for(role) for role in MODEL_ROLES}
            or config["seed"] != 4 or not config["no_fitting"]
            or not config["posthoc_on_exposed_confirmation"] or config["fresh_confirmation_read"]
            or config["original_corpus_holdout_read"] or not config["no_response_deduplication"]
            or config["parent_manifest_sha256"] != sha(data/"parent/manifest.json")
            or config["pilot_only"] != parent["pilot_only"] or config["source_rows"] != parent["rows"]
            or config["rows"] != 2*parent["rows"]):
        raise ValueError("unchanged preregistered value-binding inputs required")
    verify_files(data, config["files"]); verify_files(ROOT, config["runtime_sources"])
    return config, parent


def infer(args):
    if sha(args.data/"manifest.json") != args.data_sha:
        raise ValueError("prepared data must match the submission-pinned checksum")
    config, _ = load_prepared(args.data)
    decode = decode_for(args.model_role)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("new immutable inference output required")
    if config["pilot_only"] != (args.pilot_config is None):
        raise ValueError("full inference requires its successful compatibility configuration")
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
        execution = json.loads((previous.parent/"execution.json").read_text())
        manifest = json.loads((previous.parent/"manifest.json").read_text())
        protocol = json.loads((previous/"protocol.json").read_text())
        metrics = json.loads((previous/"responses.metrics.json").read_text())
        if (execution["exit_status"] != 0 or not execution["snapshot_verified"]
                or execution["archive_sha256"] != sha(previous.parent/"code.tar")
                or execution["archive_sha256"] != manifest["code_archive_sha256"]
                or protocol["policy"] != POLICY or not protocol["pilot_only"]
                or protocol["model_role"] != args.model_role
                or protocol["config_sha256"] != sha(args.pilot_config)
                or not metrics["complete"] or metrics["n"] != 300):
            raise ValueError("successful complete same-model pilot required")
        pilot = json.loads(args.pilot_config.read_text())
        directory = Path(job["models"][args.model_role])
        if (pilot["model"] != str(directory) or any(pilot[k] != v for k,v in decode.items())
                or pilot["versions"] != {k:metadata.version(k) for k in ("torch", "transformers")}):
            raise ValueError("unchanged compatible model, libraries and decoding required")
        for key in ("model_configs", "model_weights", "tokenizer_files"):
            verify_files(directory, pilot[key])
    before = sys.argv
    try:
        sys.argv = ["llm", "--requests", str(args.data/"requests.jsonl"), "--output", str(args.out/"responses.jsonl"),
                    "--model", args.model_role]
        if decode["fix_mistral_regex"]:
            sys.argv.append("--fix-mistral-regex")
        llm_main()
    finally:
        sys.argv = before
    actual = json.loads((args.out/"responses.config.json").read_text())
    if any(actual[k] != v for k,v in decode.items()):
        raise ValueError("generation deviated from the fixed diagnostic protocol")
    if pilot is not None and {k:v for k,v in actual.items() if k not in ("git_sha", "requests_sha256")} != {
            k:v for k,v in pilot.items() if k not in ("git_sha", "requests_sha256")}:
        raise ValueError("full inference differs from its compatible pilot")
    write_json(args.out/"protocol.json", {"policy": POLICY, "model_role": args.model_role,
        "prepared_manifest_sha256": sha(args.data/"manifest.json"), "config_sha256": sha(args.out/"responses.config.json"),
        "pilot_config_sha256": sha(args.pilot_config) if args.pilot_config else None,
        "deterministic_algorithms": True, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "pilot_only": config["pilot_only"], "no_fitting": True, "posthoc_on_exposed_confirmation": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--parent-data", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    inference = sub.add_parser("infer")
    inference.add_argument("--data", type=Path, required=True)
    inference.add_argument("--data-sha", required=True)
    inference.add_argument("--model-role", choices=MODEL_ROLES, required=True)
    inference.add_argument("--pilot-config", type=Path)
    inference.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args) if args.mode == "prepare" else infer(args)
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
