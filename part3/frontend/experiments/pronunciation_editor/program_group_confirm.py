"""Bind frozen policies/data, verify real validation, and infer without fitting."""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

from dataset_generation.data.pronunciation_editor.group_confirmation import (
    INVENTORY_SHA,
    MODEL_SHA,
    cue_audit,
    fingerprint,
    verify_policy_freeze,
)
from dataset_generation.data.pronunciation_editor.group_confirmation import (
    VERSION as DATA_VERSION,
)
from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.group_confirmation_report import (
    RAW_POLICIES,
    summarize,
)
from eval.experiments.pronunciation_editor.program_report import audit
from frontend.editor.group_program import FEATURES, descriptors
from frontend.experiments.retrieval_research.campaign import now, write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .confirm import parity, validate_confirmation
from .prefix_features import prepare
from .program_confirm import (
    EXTRA_SOURCES,
    encode,
    full_controls,
    validation_parity,
    verify_files,
    verify_incumbent_assets,
)
from .program_group import evaluate, offset_scorer
from .program_group_order import validate_group_run
from .program_residual import load_tasks, model_identity

POLICY = "frozen_group_confirmation_v1"
DATA_MANIFEST_SHA = "a73aa52da817db74ab2b16e14fedfb34bc85499b47f73bc6eeff2960bd2dddcf"
DATA_SHAS = {"numeric": "b54f278e8c5e05c9e34b579982aec04fa915c648b135154249f0f63016b0153c",
                 "context": "61514274f8cc153e9c8610e98ab23d5e7a9e5ea2bb33a497aa5c4d2ee6e4577c"}
CONTROL_CONTRACT_SHA = "dfd02ca0069780f0e47082167b9880962e5ac442a867c457a3c317a10c2b051c"
COHORTS = ("numeric", "context")
LANGS = ("en", "hi", "ta")
CONTROL_FILES = ("json_control.json", "incumbent_control.json", "encoder_control.json")
NEW_SOURCES = (
    "frontend/experiments/pronunciation_editor/program_group_confirm.py",
    "frontend/experiments/pronunciation_editor/program_group_order.py",
    "eval/experiments/pronunciation_editor/group_confirmation_report.py",
    "eval/experiments/pronunciation_editor/report.py",
    "dataset_generation/data/pronunciation_editor/group_confirmation.py",
)


def run_bindings(index_run, group_run, policies):
    for name, info in policies["policies"].items():
        if name == "descriptor_offsets":
            folder = group_run/name
        else:
            head, arm = name.split("_", 1)
            folder = (group_run if head == "group" else index_run)/arm
        if sha(folder/"freeze.json") != info["freeze_sha256"]:
            raise ValueError("training policy differs from the model-only freeze")
        verify_files(folder, info["files"])
    index_feature = json.loads((index_run/"feature_manifest.json").read_text())
    group_feature = json.loads((group_run/"feature_manifest.json").read_text())
    if (index_feature["model"] != policies["model"] or index_feature["versions"] != policies["versions"]
            or group_feature["prior_feature_manifest_sha256"] != sha(index_run/"feature_manifest.json")):
        raise ValueError("both frozen readouts must share the exact source features")
    return {"index_feature_manifest_sha256": sha(index_run/"feature_manifest.json"),
        "group_feature_manifest_sha256": sha(group_run/"feature_manifest.json"),
        "group_experiment_sha256": sha(group_run/"experiment.json"),
        "group_admission_sha256": sha(group_run/"admission.json")}


def freeze(args):
    if args.out.exists():
        raise ValueError("new immutable group confirmation contract required")
    policies = verify_policy_freeze(args.policies)
    bound_runs = run_bindings(args.index_run, args.group_run, policies)
    if sha(args.confirmation_manifest) != DATA_MANIFEST_SHA:
        raise ValueError("the preregistered new confirmation manifest is required")
    data = json.loads(args.confirmation_manifest.read_text())
    if (data["version"] != DATA_VERSION or data["model_policy_sha256"] != MODEL_SHA
            or data["model_inventory_sha256"] != INVENTORY_SHA
            or data["model_predictions_consulted"] or data["original_corpus_holdout_read"]
            or set(data["files"]) != set(COHORTS)):
        raise ValueError("new data must have been constructed after the frozen policies")
    for name in COHORTS:
        if data["files"][name] != dict(data["files"][name], sha256=DATA_SHAS[name], pairs=360, rows=720, sealed=True):
            raise ValueError("complete unchanged preregistered cohorts required")
    if sha(args.controls/"contract.json") != CONTROL_CONTRACT_SHA:
        raise ValueError("existing frozen control protocol required")
    old = json.loads((args.controls/"contract.json").read_text())
    verify_files(args.controls, old["files"])
    verify_files(ROOT, old["runtime_sources"])
    runtime = {p: sha(ROOT/p) for p in sorted(set(policies["runtime_sources"])
        | set(old["runtime_sources"]) | set(EXTRA_SOURCES) | set(NEW_SOURCES))}
    args.out.mkdir(parents=True)
    shutil.copytree(args.policies, args.out/"policies")
    copies = {"confirmation_manifest.json": args.confirmation_manifest}
    copies.update({name: args.controls/name for name in CONTROL_FILES})
    for name, source in copies.items():
        shutil.copyfile(source, args.out/name)
    contract = {"policy": POLICY, "created_at": now(), "model_policy_sha256": MODEL_SHA,
        "model_inventory_sha256": INVENTORY_SHA, "run_bindings": bound_runs,
        "files": {name: sha(args.out/name) for name in copies}, "runtime_sources": runtime,
        "confirmation_sha256": DATA_SHAS, "confirmation_rows": {"numeric": 720, "context": 720},
        "confirmation_read": False, "no_fitting_or_selection_on_confirmation": True,
        "validation_rows": 2160, "validation_policy_rows": 17280, "full_feature_and_logit_tolerance": 0.0,
        "primary_loss_contrast": policies["primary_loss_contrast"],
        "primary_representation_contrast": policies["primary_representation_contrast"],
        "controls": [*CONTROL_FILES], "source_fixes": "unchanged_complete_money_ordinal_priority",
        "scope": "new_constructed_numeric_and_context_confirmation_not_original_corpus"}
    write_json(args.out/"contract.json", contract)
    print(json.dumps({"frozen": True, "contract_sha256": sha(args.out/"contract.json"),
                          "confirmation_read": False}), flush=True)


def verify_contract(args, tasks, sources):
    if sha(args.frozen/"contract.json") != args.contract_sha:
        raise ValueError("contract must match the submission-pinned checksum")
    contract = json.loads((args.frozen/"contract.json").read_text())
    if (contract["policy"] != POLICY or contract["model_policy_sha256"] != MODEL_SHA
            or contract["confirmation_sha256"] != DATA_SHAS
            or not contract["no_fitting_or_selection_on_confirmation"] or contract["confirmation_read"]):
        raise ValueError("complete preregistered group confirmation contract required")
    verify_files(args.frozen, contract["files"])
    verify_files(ROOT, contract["runtime_sources"])
    policies = verify_policy_freeze(args.frozen/"policies")
    if run_bindings(args.index_run, args.group_run, policies) != contract["run_bindings"]:
        raise ValueError("original frozen training runs changed")
    audit(args.index_run, tasks)
    validate_group_run(args.group_run, tasks, sources)
    for task, splits in sources.items():
        for split, info in splits.items():
            if info["sha256"] != policies["training_sources"][task][split]["sha256"]:
                raise ValueError("original joint train/validation inputs changed")
    return contract, policies


def descriptor_rows(rows, prepared):
    table = {r["id"]: r for r in rows}
    if len(table) != len(rows) or len(prepared) != len(rows) or {p["id"] for p in prepared} != set(table):
        raise ValueError("complete unique source encodings required")
    vectors, languages, encoded = [], [], []
    for p in prepared:
        source = {k: table[p["id"]][k] for k in ("id", "text", "lang")}
        vector = descriptors(source, p["plans"])
        if len(vector) > 10:
            raise ValueError("candidate truncation is forbidden")
        vectors.append(vector+[[0.0]*len(FEATURES)]*(10-len(vector)))
        languages.append(LANGS.index(source["lang"]))
        encoded.append({"id": p["id"], "descriptors": vector, "source_encoding_sha256": p["encoding_sha256"]})
    return vectors, languages, encoded


def predict_policies(frozen, tasks, rows, prepared, features, out):
    import torch

    from frontend.editor.group_program import build as group_model
    from frontend.editor.residual_program import build as index_model
    vectors, languages, encoded = descriptor_rows(rows, prepared)
    features["descriptors"] = torch.tensor(vectors, device="cuda", dtype=torch.float32)
    features["languages"] = torch.tensor(languages, device="cuda", dtype=torch.long)
    write(out/"group_descriptors.jsonl", encoded)
    indices = {p["id"]: i for i, p in enumerate(prepared)}
    result = {}
    _, _, result["frozen_prefix"] = evaluate(tasks, features, prepared, indices)
    offsets = json.loads((frozen/"descriptor_offsets/offsets.json").read_text())
    _, _, result["descriptor_offsets"] = evaluate(tasks, features, prepared, indices, offset_scorer(features, offsets))
    for name in RAW_POLICIES:
        if name in result:
            continue
        cfg = json.loads((frozen/name/"config.json").read_text())
        head = (group_model(cfg["hidden_size"], rank=cfg["rank"]) if name.startswith("group_")
                else index_model(cfg["hidden_size"], rank=cfg["rank"], labels=cfg["labels"]))
        head.load_state_dict(torch.load(frozen/name/"head.pt", map_location="cuda", weights_only=True))
        head.eval().requires_grad_(False)
        def score(ids, name=name, head=head):
            if name.startswith("group_"):
                return head(features["hidden"][ids], features["logits"][ids], features["descriptors"][ids])
            return head(features["hidden"][ids], features["logits"][ids])
        _, _, result[name] = evaluate(tasks, features, prepared, indices, score)
        del head
    for name, by_task in result.items():
        for task, values in by_task.items():
            write(out/(task+"_"+name+".jsonl"), values)
    return result


def mode_check(validation_only, confirmation_dir, verification):
    if validation_only:
        if confirmation_dir is not None or verification is not None:
            raise ValueError("validation-only accepts no confirmation or previous-verification path")
    elif confirmation_dir is None or verification is None:
        raise ValueError("confirmation needs its data and a completed separate validation-only run")


def check_validation(checks, contract):
    if (checks["rows"] != contract["validation_rows"] or set(checks["models"]) != set(RAW_POLICIES)
            or set(checks["feature_maximum_differences"]) != {"hidden", "logits"}
            or any(v != 0 for v in checks["feature_maximum_differences"].values())):
        raise ValueError("all real validation features and frozen policies must match exactly")
    total = 0
    for tasks in checks["models"].values():
        if set(tasks) != set(COHORTS):
            raise ValueError("both complete real validation cohorts required for each policy")
        for task, v in tasks.items():
            if (v["rows"] != (720 if task == "numeric" else 1440) or not v["picks_identical"]
                    or v["maximum_logit_difference"] != 0):
                raise ValueError("full frozen validation choices/logits must match exactly")
            total += v["rows"]
    if total != contract["validation_policy_rows"]:
        raise ValueError("complete validation policy-row count required")


def verify_previous(directory, contract_sha, contract):
    completed = json.loads((directory/"compatibility.json").read_text())
    checks = json.loads((directory/"validation_parity.json").read_text())
    execution = json.loads((directory.parent/"execution.json").read_text())
    manifest = json.loads((directory.parent/"manifest.json").read_text())
    if (not completed["complete"] or completed["confirmation_read"]
            or completed["contract_sha256"] != contract_sha
            or completed["validation_parity_sha256"] != sha(directory/"validation_parity.json")
            or checks["contract_sha256"] != contract_sha or checks["confirmation_read"]
            or execution["exit_status"] != 0 or not execution["snapshot_verified"]
            or execution["archive_sha256"] != manifest["code_archive_sha256"]
            or sha(directory.parent/"code.tar") != execution["archive_sha256"]):
        raise ValueError("separate successful same-contract validation-only allocation required")
    check_validation(checks, contract)
    return {"compatibility_sha256": sha(directory/"compatibility.json"),
                "validation_parity_sha256": sha(directory/"validation_parity.json"),
                "execution_sha256": sha(directory.parent/"execution.json")}


def open_confirmation(directory, contract, tasks):
    if sha(directory/"manifest.json") != contract["files"]["confirmation_manifest.json"]:
        raise ValueError("new confirmation manifest changed after freeze")
    cohorts, ids, marks = {}, set(), set()
    training = [p for v in tasks.values() for p in v["train"]]
    validation = [p for v in tasks.values() for p in v["validation"]]
    for name in COHORTS:
        path = directory/(name+".pairs.jsonl")
        if sha(path) != contract["confirmation_sha256"][name]:
            raise ValueError("confirmation bytes differ from the fixed dataset")
        pairs = read(path)
        validate_confirmation(pairs, training, validation)
        for p in pairs:
            current = set()
            for side in ("original", "mutation"):
                r = p[side]
                if (r["provenance"]["spec"] != DATA_VERSION or r["cohort"] != name or r["id"] in ids):
                    raise ValueError("complete independent confirmation identities required")
                ids.add(r["id"])
                current.add(fingerprint(r["text"]))
            if current & marks:
                raise ValueError("new numeral families must be disjoint across both cohorts")
            marks.update(current)
        cohorts[name] = pairs
    if cue_audit(cohorts["context"]) != json.loads((directory/"manifest.json").read_text())["cue_balance"]:
        raise ValueError("fixed context balance changed")
    return cohorts


def run(args):
    mode_check(args.validation_only, args.confirmation_dir, args.verification)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("new immutable group confirmation execution required")
    tasks, sources = load_tasks(args.numeric_data_dir, args.context_data_dir, 0, 0)
    contract, policies = verify_contract(args, tasks, sources)
    previous = None if args.validation_only else verify_previous(args.verification, args.contract_sha, contract)
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from transformers import AutoTokenizer

    from frontend.fallback.propose import _load_causal
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True); torch.manual_seed(4); torch.cuda.manual_seed_all(4)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    verify_incumbent_assets(args.frozen, manifest)
    directory = Path(manifest["models"]["baseline"])
    identity = model_identity(directory)
    if identity != policies["model"] or {k: metadata.version(k) for k in ("torch", "transformers")} != policies["versions"]:
        raise ValueError("actual backbone/tokenizer/library versions differ from the model freeze")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, fix_mistral_regex=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = _load_causal(str(directory), torch.bfloat16, "cuda", None, "eager").eval().requires_grad_(False)
    validation = {name: {"validation": v["validation"]} for name, v in tasks.items()}
    rows = [r for v in validation.values() for p in v["validation"] for r in (p["original"], p["mutation"])]
    prepared, features = encode(model, tokenizer, rows, args.out/"validation")
    actual = predict_policies(args.frozen/"policies", validation, rows, prepared, features, args.out/"validation")
    old_names = {"frozen_prefix": actual["frozen_prefix"]}
    old_names.update({arm: actual["index_"+arm] for arm in ("original", "augmentation", "consistency")})
    checks = validation_parity(args.index_run, old_names, prepared, {k: features[k] for k in ("hidden", "logits")})
    checks["models"] = {"frozen_prefix": checks["models"]["frozen_prefix"]}
    for name in RAW_POLICIES:
        if name != "frozen_prefix":
            checks["models"][name] = {t: parity(read(args.frozen/"policies"/name/(t+"_predictions.jsonl")), values, tolerance=0.0)
                                      for t, values in actual[name].items()}
    check_validation(checks, contract)
    write_json(args.out/"validation_parity.json", dict(checks, model=identity, contract_sha256=args.contract_sha,
                                                       confirmation_read=False))
    print(json.dumps({"validation_parity": True, "rows": len(rows), "policies": len(actual), "confirmation_read": False}), flush=True)
    del features, prepared, actual, old_names
    if args.validation_only:
        write_json(args.out/"compatibility.json", {"complete": True, "confirmation_read": False,
            "contract_sha256": args.contract_sha, "validation_parity_sha256": sha(args.out/"validation_parity.json")})
        return
    # First access to either fresh cohort is after every real validation check.
    cohorts = open_confirmation(args.confirmation_dir, contract, tasks)
    write_json(args.out/"confirmation_opened.json", {"at": now(), "contract_sha256": args.contract_sha,
        "previous_validation": previous, "confirmation_sha256": contract["confirmation_sha256"],
        "validation_parity_sha256": sha(args.out/"validation_parity.json")})
    fresh_tasks = {name: {"validation": pairs} for name, pairs in cohorts.items()}
    all_pairs = [p for name in COHORTS for p in cohorts[name]]
    rows = [r for p in all_pairs for r in (p["original"], p["mutation"])]
    prepared, features = encode(model, tokenizer, rows, args.out/"confirmation_features")
    # Actual tokenizer poisoning check; metadata cannot affect neural encodings.
    poisoned = set()
    for r, p in zip(rows, prepared):
        cell = (r["cohort"], r["lang"], r["kind"])
        if cell in poisoned:
            continue
        other = prepare(tokenizer, dict(r, target_fact=None, target_operation="COPY", target_span=[0, 0],
            kind="poison", context_template="poison", asserted_role_position="poison", provenance={}))
        if other != p:
            raise ValueError("supervision metadata changed the actual neural encoding")
        poisoned.add(cell)
    actual = predict_policies(args.frozen/"policies", fresh_tasks, rows, prepared, features, args.out/"confirmation_features")
    del model, tokenizer, prepared, features
    gc.collect(); torch.cuda.empty_cache()
    controls = full_controls(SimpleNamespace(out=args.out/"controls", frozen=args.frozen), all_pairs, manifest)
    results = {}
    for cohort, pairs in cohorts.items():
        ids = {r["id"] for p in pairs for r in (p["original"], p["mutation"])}
        predictions = {name: values[cohort] for name, values in actual.items()}
        predictions.update({name: [r for r in values if r["id"] in ids] for name, values in controls.items()})
        result, predictions = summarize(pairs, predictions, cohort)
        for name, values in predictions.items():
            write(args.out/cohort/(name+".jsonl"), values)
        result.update(input_sha256=contract["confirmation_sha256"][cohort],
            prediction_files={name: sha(args.out/cohort/(name+".jsonl")) for name in predictions},
            json_valid_responses=sum(p["response_valid"] for p in predictions["frozen_json_program"]))
        write_json(args.out/cohort/"comparison.json", result)
        results[cohort] = result
    write_json(args.out/"comparison.json", {"tasks": results, "contract_sha256": args.contract_sha,
        "validation_parity_sha256": sha(args.out/"validation_parity.json"), "metadata_poisoning_cells": len(poisoned),
        "previous_validation": previous, "no_fitting_or_selection_on_confirmation": True,
        "original_corpus_holdout_read": False, "scope": "frozen_constructed_group_confirmation"})
    print(json.dumps({"complete": True, "scores": {t: {n: v["slices"]["all"]["complete_edit"]
        for n, v in result["reports"].items()} for t, result in results.items()}}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("freeze", "run"):
        parser = sub.add_parser(mode)
        parser.add_argument("--index-run", type=Path, required=True)
        parser.add_argument("--group-run", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
        if mode == "freeze":
            parser.add_argument("--policies", type=Path, required=True)
            parser.add_argument("--controls", type=Path, required=True)
            parser.add_argument("--confirmation-manifest", type=Path, required=True)
        else:
            parser.add_argument("--frozen", type=Path, required=True)
            parser.add_argument("--contract-sha", required=True)
            parser.add_argument("--numeric-data-dir", type=Path, required=True)
            parser.add_argument("--context-data-dir", type=Path, required=True)
            parser.add_argument("--validation-only", action="store_true")
            parser.add_argument("--confirmation-dir", type=Path)
            parser.add_argument("--verification", type=Path)
    args = p.parse_args()
    freeze(args) if args.mode == "freeze" else run(args)


if __name__ == "__main__":
    main()
