"""CPU-only input bindings for the preregistered frozen-head compression replay."""
from __future__ import annotations

import hashlib
import json
import tarfile

from dataset_generation.data.retrieval_research.supervision import read
from eval.experiments.pronunciation_editor.source_report import audit_training
from frontend.editor.group_program import descriptors
from frontend.experiments.retrieval_research.llm import request_hash, sha
from shared.paths import ROOT

from .backbone_control import load_prepared
from .compact_basis import (
    ARMS,
    CAPACITY_SHA,
    COUNTS,
    EXPOSED_SHA,
    TRAINING_SHA,
    TRANSFER_SHA,
    certificate,
    verify_descriptors,
)
from .program_choice import request
from .program_residual import load_tasks
from .source_features import canonical_part


def allocated(run, git_sha, runtime_sources):
    execution = json.loads((run.parent / "execution.json").read_text())
    if (execution["exit_status"] != 0 or not execution["snapshot_verified"]
            or execution["git_sha"] != git_sha or execution["archive_sha256"] != sha(run.parent / "code.tar")):
        raise ValueError("complete successful allocated snapshot required")
    with tarfile.open(run.parent / "code.tar") as archive:
        for name, digest in runtime_sources.items():
            if sha(ROOT / name) != digest or hashlib.sha256(archive.extractfile(name).read()).hexdigest() != digest:
                raise ValueError("allocated runtime source changed: " + name)
    return execution


def arguments(parser):
    from pathlib import Path
    for name in ("training-run", "transfer-run", "index-run", "group-run", "capacity-report",
                 "numeric-data-dir", "context-data-dir", "exposed-data"):
        parser.add_argument("--" + name, type=Path, required=True)


def bind_inputs(args):
    """Verify old freezes/metadata without loading any tensor or new cohort."""
    if (sha(args.capacity_report) != CAPACITY_SHA
            or sha(args.training_run / "frozen_heads.json") != TRAINING_SHA
            or sha(args.transfer_run / "comparison.json") != TRANSFER_SHA
            or sha(args.exposed_data / "manifest.json") != EXPOSED_SHA):
        raise ValueError("the four preregistered immutable input bundles are required")
    capacity = json.loads(args.capacity_report.read_text())
    if (sha(args.group_run / "group_descriptors.jsonl") != capacity["input_sha256"]
            or sha(args.group_run / "feature_manifest.json") != capacity["feature_manifest_sha256"]
            or any(sha(ROOT / p) != h for p, h in capacity["runtime_sources"].items())):
        raise ValueError("original label-free descriptor audit bindings changed")
    proof = certificate(capacity)
    tasks, sources = load_tasks(args.numeric_data_dir, args.context_data_dir, 0, 0)
    _configs, saved, trained_prepared, training_check = audit_training(args.training_run, tasks, sources)
    trained_features = json.loads((args.training_run / "feature_manifest.json").read_text())
    historical = json.loads((args.training_run / "historical_feature_parity.json").read_text())
    transfer = json.loads((args.transfer_run / "comparison.json").read_text())
    transfer_execution = allocated(args.transfer_run, transfer["git_sha"], transfer["runtime_sources"])
    gate = json.loads((args.transfer_run / "validation_gate.json").read_text())
    if (transfer["training_bundle_sha256"] != TRAINING_SHA
            or transfer["exposed_manifest_sha256"] != EXPOSED_SHA
            or transfer["validation_gate_sha256"] != sha(args.transfer_run / "validation_gate.json")
            or not gate["all_checks_pass"] or gate["exposed_data_read"]
            or not gate["tensors"]["all_tensors_identical"] or gate["tensors"]["rows"] != 2160
            or gate["tensors"]["maximum_difference"] != 0. or gate["training_bundle_sha256"] != TRAINING_SHA
            or any(c["maximum_logit_difference"] != 0. or not c["picks_identical"]
                   for parts in gate["predictions"].values() for c in parts.values())
            or not transfer["no_fitting"] or not transfer["no_model_selection"]
            or transfer["original_corpus_holdout_read"] or transfer["fresh_confirmation_read"]):
        raise ValueError("exact previously allocated validation replay and frozen exposed transfer required")
    data = load_prepared(args.exposed_data)
    if data["pilot_only"] or not data["posthoc_on_exposed_confirmation"]:
        raise ValueError("complete previously exposed cohorts required")
    cohorts = {f"old_{task}_{split}": [r for p in pairs for r in (p["original"], p["mutation"])]
               for task, splits in tasks.items() for split, pairs in splits.items()}
    for name in ("exposed_numeric", "exposed_context"):
        cohorts[name] = [r for p in read(args.exposed_data / data["cohorts"][name]["source"])
                         for r in (p["original"], p["mutation"])]
    if ({k: len(v) for k, v in cohorts.items()} != COUNTS
            or len({r["id"] for rows in cohorts.values() for r in rows}) != sum(COUNTS.values())):
        raise ValueError("all 11760 unique source rows across the six declared cohorts required")
    cache_dirs = {"old": args.index_run, "exposed": args.transfer_run / "exposed"}
    manifests, prepared, bindings = {}, {}, {}
    for phase, directory in cache_dirs.items():
        manifest = json.loads((directory / "feature_manifest.json").read_text())
        if (manifest["model"] != trained_features["model"] or not manifest["full_backbone_frozen"]
                or manifest["versions"] != trained_features["versions"]
                or manifest["source_features_sha256"] != sha(directory / "source_features.jsonl")
                or any(sha(ROOT / p) != h for p, h in manifest["feature_sources"].items())):
            raise ValueError("audited source features, frozen backbone or libraries changed")
        if phase == "old":
            if (sha(directory / "feature_manifest.json") != historical["old_feature_manifest_sha256"]
                    or manifest["feature_sha256"] != historical["old_cache_sha256"]
                    or not historical["hidden_and_logits_identical"] or historical["rows"] != 10320):
                raise ValueError("complete historical prefix cache identity required")
        elif sha(directory / "feature_manifest.json") != transfer["feature_manifests"]["exposed"]:
            raise ValueError("previously allocated exposed feature manifest changed")
        prepared[phase] = read(directory / "source_features.jsonl")
        rows = {r["id"]: r for name, part in cohorts.items() if name.startswith(phase + "_") for r in part}
        entries = prepared[phase]
        if len(entries) != len(rows) or {p["id"] for p in entries} != set(rows):
            raise ValueError("complete unique encoded source cohort required")
        if phase == "old" and entries != [canonical_part(p) for p in trained_prepared]:
            raise ValueError("historical and wide-head source encoding/order must match exactly")
        for p in entries:
            row = rows[p["id"]]; req = request(row)
            encoding = {k: p[k] for k in ("input_ids", "label_token_ids", "plans")}
            if (p["plans"] != req["legal_plans"] or p["request_sha256"] != request_hash(req)
                    or p["encoding_sha256"] != hashlib.sha256(json.dumps(encoding, ensure_ascii=False, sort_keys=True).encode()).hexdigest()):
                raise ValueError("source-only plan or canonical prompt binding changed")
            vectors = descriptors(row, p["plans"])
            verify_descriptors(vectors, proof)
            if phase == "exposed" and vectors != p["descriptors"]:
                raise ValueError("exposed descriptor cache changed")
            if sum(plan["operation"] == "COPY" for plan in p["plans"]) != 1:
                raise ValueError("exactly one legal COPY reference required")
        manifests[phase] = manifest
        bindings[phase] = {"feature_manifest_sha256": sha(directory / "feature_manifest.json"),
            "cache_sha256": manifest["feature_sha256"], "source_features_sha256": manifest["source_features_sha256"],
            "rows": len(entries)}
    references, reference_sha = {}, {}
    for arm in ARMS:
        references[arm], reference_sha[arm] = {}, {}
        for task in tasks:
            name = f"old_{task}_validation"
            references[arm][name] = saved[arm][task]
            reference_sha[arm][name] = sha(args.training_run / arm / (task + "_predictions.jsonl"))
        for name in ("exposed_numeric", "exposed_context"):
            path = args.transfer_run / "predictions" / name / (arm + ".jsonl")
            if sha(path) != transfer["tasks"][name]["prediction_files"][arm]:
                raise ValueError("original exposed wide-head prediction changed")
            references[arm][name] = read(path)
            reference_sha[arm][name] = sha(path)
    bound = {"capacity_sha256": CAPACITY_SHA, "training_bundle_sha256": TRAINING_SHA,
        "training_archive_sha256": training_check["archive_sha256"], "transfer_report_sha256": TRANSFER_SHA,
        "transfer_archive_sha256": transfer_execution["archive_sha256"], "exposed_manifest_sha256": EXPOSED_SHA,
        "descriptor_inventory_sha256": capacity["input_sha256"], "caches": bindings,
        "original_head_sha256": {arm: sha(args.training_run / arm / "head.pt") for arm in ARMS},
        "reference_predictions_sha256": reference_sha,
        "sources": {t: {s: v["sha256"] for s, v in parts.items()} for t, parts in sources.items()},
        "versions": trained_features["versions"],
        "base_identity_sha256": hashlib.sha256(json.dumps(trained_features["model"], sort_keys=True).encode()).hexdigest(),
        "all_prior_metadata_bindings_verified": True, "prior_actual_validation_rows": 2160}
    return cohorts, prepared, references, proof, bound
