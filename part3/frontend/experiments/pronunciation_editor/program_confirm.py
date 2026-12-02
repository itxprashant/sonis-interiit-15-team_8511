"""Freeze joint residuals, reproduce validation, then confirm without fitting."""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.context_report import summarize
from eval.experiments.pronunciation_editor.program_report import audit, source_fixes
from eval.experiments.pronunciation_editor.report import (
    paired_interval,
    prediction,
    report,
    rule_pick,
)
from frontend.experiments.retrieval_research.campaign import now, write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .confirm import parity, validate_confirmation
from .incumbent import choose as incumbent_pick
from .nearest_context import choose as nearest_pick
from .positional_context import choose as position_pick
from .prefix_features import extract, prepare
from .program_choice import request, selected_plan
from .program_residual import evaluate, load_tasks, model_identity
from .train import ARMS

POLICY = "joint_residual_confirmation_v1"
CONFIRMATION_SHA = "93bb732fc252a6dd074b89cf22c3fe8842d25dcf2fc0734ea2b8bc5afe3cd0f4"
EXTRA_SOURCES = (
    "frontend/experiments/pronunciation_editor/program_confirm.py",
    "frontend/experiments/pronunciation_editor/confirm.py",
    "frontend/experiments/pronunciation_editor/incumbent.py",
    "frontend/experiments/pronunciation_editor/nearest_context.py",
    "frontend/experiments/pronunciation_editor/positional_context.py",
    "frontend/experiments/retrieval_research/llm.py", "frontend/fallback/propose.py",
    "frontend/common/labels.py", "tagger/muril.py", "tagger/rule_chunker.py",
    "eval/experiments/pronunciation_editor/program_report.py",
    "eval/experiments/pronunciation_editor/context_report.py",
    "dataset_generation/data/pronunciation_editor/fresh_context.py",
    "dataset_generation/data/pronunciation_editor/context_scope.py",
    "dataset_generation/data/pronunciation_editor/context_order.py",
    "dataset_generation/data/pronunciation_editor/build.py", "shared/rng.py",
)


def admission(result):
    """The declared gate uses complete fixed policies on both development tasks."""
    tasks = result["tasks"]
    limits = {}
    for task in ("numeric", "context"):
        names = ["frozen_prefix_fixes", "incumbent_fixes"]
        if task == "context":
            names.append("frozen_json_program")
        limits[task] = max(tasks[task]["reports"][n]["slices"]["all"]["accuracy"] for n in names)
    for arm in ARMS:
        if (tasks["context"]["reports"][arm+"_fixes"]["slices"]["all"]["accuracy"] <= limits["context"]
                or tasks["numeric"]["reports"][arm+"_fixes"]["slices"]["all"]["accuracy"] < limits["numeric"]):
            raise ValueError("every admitted fixed arm must pass both strongest-control gates")
        orientations = tasks["context"]["by_order"][arm+"_fixes"]
        if set(orientations) != {"as_written", "reordered"} or any(
                value["slices"]["all"]["accuracy"] <= .5 for value in orientations.values()):
            raise ValueError("both complete context orientations must exceed chance")
    return {"passed": True, "strongest_fixed_accuracy": limits, "admitted_arms": list(ARMS),
                "scope": "development_admission_not_statistical_or_human_confirmation"}


def verify_files(directory, files):
    for name, digest in files.items():
        path = (directory/name).resolve()
        if not path.is_relative_to(directory.resolve()) or sha(path) != digest:
            raise ValueError("frozen confirmation input changed: "+name)


def freeze(args):
    if args.out.exists():
        raise ValueError("new immutable confirmation freeze required")
    tasks, sources = load_tasks(args.numeric_data_dir, args.context_data_dir, 0, 0)
    predictions, configs, checked = audit(args.run, tasks)
    result = json.loads(args.joint_report.read_text())
    if result["audit"] != checked:
        raise ValueError("joint report no longer matches its complete training audit")
    # Recompute every admission score, including the preserved fixed controls.
    for task, values in tasks.items():
        for name, expected in result["tasks"][task]["reports"].items():
            rows = read(args.joint_report.parent/task/(name+".jsonl"))
            if report(values["validation"], rows) != expected:
                raise ValueError("admission report differs from complete predictions")
            if task == "context":
                for orientation in ("as_written", "reordered"):
                    subset = [p for p in values["validation"] if p["original"]["context_order"] == orientation]
                    ids = {r["id"] for p in subset for r in (p["original"],p["mutation"])}
                    if report(subset,[r for r in rows if r["id"] in ids]) != result["tasks"][task]["by_order"][name][orientation]:
                        raise ValueError("complete orientation admission report differs")
        for arm in ("frozen_prefix", *ARMS):
            saved = read(args.joint_report.parent/task/(arm+".jsonl"))
            if saved != predictions[task][arm]:
                raise ValueError("admission policy differs from frozen training predictions")
            by_id = {p["id"]:p for p in saved}
            fixed = [prediction(r, source_fixes(r, by_id[r["id"]]["plan"]))
                     for p in values["validation"] for r in (p["original"], p["mutation"])]
            if fixed != read(args.joint_report.parent/task/(arm+"_fixes.jsonl")):
                raise ValueError("fixed admission choices changed")
    gate = admission(result)
    # Read only the construction manifest here, never confirmation examples.
    fresh = json.loads(args.confirmation_manifest.read_text())
    if (fresh["version"] != "context_confirmation_v3" or fresh["files"]["confirmation"]["sha256"] != CONFIRMATION_SHA
            or fresh["files"]["confirmation"]["pairs"] != 360 or fresh["files"]["confirmation"]["templates"] != 12):
        raise ValueError("the previously sealed v3 confirmation manifest is required")
    feature = json.loads((args.run/"feature_manifest.json").read_text())
    control = json.loads(args.json_control.read_text())
    if (any(feature[k] != control[k] for k in ("seed", "attention", "dtype", "fix_mistral_regex", "versions"))
            or any(feature["model"]["files"].get(name) != digest for field in
                   ("model_configs", "model_weights", "tokenizer_files") for name,digest in control[field].items())):
        raise ValueError("JSON control must use the same frozen model/tokenizer")
    for task in sources:
        for split in ("train", "validation"):
            if sources[task][split]["sha256"] != configs[ARMS[0]]["sources"][task][split]["sha256"]:
                raise ValueError("frozen full task source differs")
    args.out.mkdir(parents=True)
    copies = {"validation_report.json":args.joint_report, "confirmation_manifest.json":args.confirmation_manifest,
              "json_control.json":args.json_control, "incumbent_control.json":args.incumbent_control,
              "encoder_control.json":args.encoder_control}
    for name, source in copies.items():
        shutil.copyfile(source, args.out/name)
    runtime = {p:sha(ROOT/p) for p in sorted(set(checked["sources_verified"]) | set(EXTRA_SOURCES))}
    contract = {"policy": POLICY, "created_at": now(), "training_git_sha": checked["training_git_sha"],
        "feature_manifest_sha256": sha(args.run/"feature_manifest.json"),
        "freezes": {arm:sha(args.run/arm/"freeze.json") for arm in ARMS},
        "sources": {t:{s:x["sha256"] for s,x in v.items()} for t,v in sources.items()},
        "runtime_sources": runtime, "files": {name:sha(args.out/name) for name in copies}, "gate": gate,
        "confirmation_sha256": CONFIRMATION_SHA, "confirmation_rows": 720, "confirmation_read": False,
        "primary_contrast": ["consistency", "augmentation"], "fixed_policy": "same_source_money_ordinal_priority",
        "no_fitting_or_selection_on_confirmation": True, "validation_rows": 2160}
    write_json(args.out/"contract.json", contract)
    print(json.dumps({"frozen": True, "gate": gate, "contract_sha256": sha(args.out/"contract.json")}), flush=True)


def verify_contract(args, tasks, sources):
    contract = json.loads((args.frozen/"contract.json").read_text())
    if contract["policy"] != POLICY or contract["confirmation_sha256"] != CONFIRMATION_SHA:
        raise ValueError("declared residual confirmation protocol required")
    verify_files(args.frozen, contract["files"])
    verify_files(ROOT, contract["runtime_sources"])
    _, configs, checked = audit(args.run, tasks)
    if (checked["training_git_sha"] != contract["training_git_sha"]
            or sha(args.run/"feature_manifest.json") != contract["feature_manifest_sha256"]):
        raise ValueError("training run differs from the confirmation freeze")
    for arm in ARMS:
        if sha(args.run/arm/"freeze.json") != contract["freezes"][arm]:
            raise ValueError("selected residual changed after freeze")
    for task in sources:
        for split in ("train", "validation"):
            if sources[task][split]["sha256"] != contract["sources"][task][split]:
                raise ValueError("frozen task inputs changed")
    if admission(json.loads((args.frozen/"validation_report.json").read_text())) != contract["gate"]:
        raise ValueError("admission gate changed after freeze")
    return contract, configs


def encode(model, tokenizer, rows, out):
    import torch
    prepared = [prepare(tokenizer, row) for row in rows]
    hidden, logits, checks = [], [], None
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.perf_counter()
    for at in range(0, len(rows), 8):
        h, values, check = extract(model, tokenizer, prepared[at:at+8], check_full_forward=at == 0)
        hidden.append(h); logits.append(values)
        if check is not None:
            checks = check
        if at % 256 == 0:
            print(json.dumps({"phase": out.name, "encoded": min(at+8,len(rows)), "total": len(rows)}), flush=True)
    torch.cuda.synchronize()
    metrics = {"rows": len(rows), "seconds": time.perf_counter()-start,
                   "peak_memory_bytes": torch.cuda.max_memory_allocated(), "forward_parity": checks}
    values = {"hidden": torch.cat(hidden), "logits": torch.cat(logits)}
    cache = out/"cache"; cache.mkdir(parents=True)
    torch.save(values, cache/"features.pt")
    write(out/"source_features.jsonl", prepared)
    write_json(out/"feature_manifest.json", {"metrics": metrics, "tensor_sha256": sha(cache/"features.pt"),
        "source_features_sha256": sha(out/"source_features.jsonl"), "source_only": True})
    return prepared, {k:v.cuda() for k,v in values.items()}


def predict_all(run, configs, tasks, prepared, features, out):
    import torch

    from frontend.editor.residual_program import build
    indices = {r["id"]:i for i,r in enumerate(prepared)}
    result = {}
    _, _, result["frozen_prefix"] = evaluate(None, tasks, features, prepared, indices)
    for arm in ARMS:
        cfg = configs[arm]
        head = build(cfg["hidden_size"], rank=cfg["rank"], labels=cfg["labels"])
        head.load_state_dict(torch.load(run/arm/"head.pt", map_location="cuda", weights_only=True))
        _, _, result[arm] = evaluate(head, tasks, features, prepared, indices)
        del head
    for name, by_task in result.items():
        for task, rows in by_task.items():
            write(out/(task+"_"+name+".jsonl"), rows)
    return result


def validation_parity(run, actual, prepared, features):
    import torch
    saved = read(run/"source_features.jsonl")
    by_id = {x["id"]:x for x in saved}
    if any(p != by_id.get(p["id"]) for p in prepared):
        raise ValueError("real validation source encodings changed")
    manifest = json.loads((run/"feature_manifest.json").read_text())
    if sha(run/"cache/features.pt") != manifest["feature_sha256"]:
        raise ValueError("training feature tensor changed")
    old = torch.load(run/"cache/features.pt", map_location="cpu", weights_only=True)
    positions = {p["id"]:i for i,p in enumerate(saved)}
    ids = [positions[p["id"]] for p in prepared]
    differences = {k:float((old[k][ids]-v.cpu()).abs().max()) for k,v in features.items()}
    if any(v > 1e-6 for v in differences.values()):
        raise ValueError("real validation features differ from training")
    checks = {}
    for name, tasks in actual.items():
        checks[name] = {}
        for task, predictions in tasks.items():
            path = run/(task+"_frozen_prefix.jsonl") if name == "frozen_prefix" else run/name/(task+"_predictions.jsonl")
            checks[name][task] = parity(read(path), predictions)
    return {"rows": len(prepared), "feature_maximum_differences": differences, "models": checks}


def verify_incumbent_assets(frozen, manifest):
    inc = json.loads((frozen/"incumbent_control.json").read_text())
    encoder = json.loads((frozen/"encoder_control.json").read_text())
    directory = Path(manifest["models"]["legacy_tagger"])
    if (str(directory) != inc["checkpoint"] or manifest["models"]["encoder"] != inc["public_encoder_config"]
            or encoder["encoder"] != inc["public_encoder_config"]):
        raise ValueError("legacy tagger asset differs from the frozen control")
    verify_files(directory, inc["checkpoint_files"])
    # The legacy checkpoint owns all weights; MurilTagger reads only this
    # public encoder configuration when constructing their tensor shapes.
    verify_files(Path(encoder["encoder"]), {"config.json":encoder["encoder_files"]["config.json"]})
    return directory


def full_controls(args, pairs, manifest):
    """Use the existing greedy decoder and tagger, with their frozen settings."""
    import torch

    from frontend.experiments.retrieval_research.llm import main as llm_main
    from tagger.muril import MurilTagger
    rows = [r for p in pairs for r in (p["original"],p["mutation"])]
    requests = [request(r) for r in rows]
    write(args.out/"confirmation_requests.jsonl", requests)
    previous = sys.argv
    try:
        sys.argv = ["llm", "--requests", str(args.out/"confirmation_requests.jsonl"),
                    "--output", str(args.out/"responses.jsonl"), "--model", "baseline", "--fix-mistral-regex"]
        llm_main()
    finally:
        sys.argv = previous
    gc.collect(); torch.cuda.empty_cache()
    runtime = json.loads((args.out/"responses.config.json").read_text())
    frozen = json.loads((args.frozen/"json_control.json").read_text())
    if {k:v for k,v in runtime.items() if k not in ("git_sha", "requests_sha256")} != {
            k:v for k,v in frozen.items() if k not in ("git_sha", "requests_sha256")}:
        raise ValueError("full JSON control settings differ from the frozen baseline")
    responses = read(args.out/"responses.jsonl"); table = {r["id"]:r for r in responses}
    if len(table) != len(responses) or set(table) != {r["id"] for r in rows}:
        raise ValueError("complete same-cohort JSON responses required")
    json_values = []
    for row, req in zip(rows, requests):
        chosen, valid = selected_plan(req, table[row["id"]])
        json_values.append(dict(prediction(row,chosen), response_valid=valid))
    directory = verify_incumbent_assets(args.frozen,manifest)
    tagger = MurilTagger(directory, encoder=manifest["models"]["encoder"], device="cuda")
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.perf_counter()
    labels = tagger.tag([r["text"].split() for r in rows], ["ta-en" if r["lang"] == "ta" else "hi-en" for r in rows])
    torch.cuda.synchronize()
    write_json(args.out/"incumbent_metrics.json", {"rows": len(rows), "seconds": time.perf_counter()-start,
               "peak_memory_bytes": torch.cuda.max_memory_allocated(), "frozen_config_sha256": sha(args.frozen/"incumbent_control.json")})
    if len(labels) != len(rows):
        raise ValueError("complete same-cohort incumbent labels required")
    values = [dict(prediction(r, incumbent_pick(r, lab, fixes=True)), tagger_labels=lab) for r,lab in zip(rows,labels)]
    del tagger
    gc.collect(); torch.cuda.empty_cache()
    return {"frozen_json_program": json_values, "incumbent_fixes": values}


def score_confirmation(args, pairs, predictions):
    rows = [r for p in pairs for r in (p["original"],p["mutation"])]
    for name, values in list(predictions.items()):
        if name not in ("frozen_prefix", *ARMS):
            continue
        by_id = {r["id"]:r for r in values}
        predictions[name+"_fixes"] = [prediction(r,source_fixes(r,by_id[r["id"]]["plan"])) for r in rows]
    for position in ("first", "last"):
        predictions[position] = [prediction(r,position_pick(r,position)) for r in rows]
    predictions["nearest"] = [prediction(r,nearest_pick(r,rule_pick(r))) for r in rows]
    contrasts = [("consistency","augmentation"),("consistency_fixes","augmentation_fixes"),("augmentation","original")]
    contrasts += [(arm+"_fixes", control) for arm in ARMS
                  for control in ("frozen_prefix_fixes","frozen_json_program","incumbent_fixes","first","last","nearest")]
    result = summarize(pairs,predictions,contrasts)
    result["contrasts"] = {a+"_minus_"+b:dict(paired_interval(pairs,predictions[a],predictions[b]),
        selected_validation_descriptive=False, scope="frozen_constructed_confirmation") for a,b in contrasts}
    strata = {"first":[], "last":[]}
    for pair in pairs:
        positions = ["first" if position_pick(r,"first")["operation"] == r["target_operation"] else "last"
                     for r in (pair["original"],pair["mutation"])]
        if positions[0] != positions[1]:
            raise ValueError("source-role stratum must retain both intervention sides")
        strata[positions[0]].append(pair)
    result["asserted_role_position"] = {}
    for position, subset in strata.items():
        ids = {r["id"] for p in subset for r in (p["original"],p["mutation"])}
        result["asserted_role_position"][position] = {name:report(subset,[r for r in v if r["id"] in ids])
                                                   for name,v in predictions.items()}
    for name, values in predictions.items():
        write(args.out/(name+".jsonl"),values)
    result.update(contract_sha256=sha(args.frozen/"contract.json"),
        validation_parity_sha256=sha(args.out/"validation_parity.json"), confirmation_sha256=sha(args.confirmation_pairs),
        prediction_files={name:sha(args.out/(name+".jsonl")) for name in predictions},
        json_valid_responses=sum(p["response_valid"] for p in predictions["frozen_json_program"]),
        no_fitting_or_selection_on_confirmation=True, natural_corpus_holdout_read=False,
        scope="new_constructed_context_clauses_only_not_new_numeric_formats_or_human_pronunciation")
    write_json(args.out/"comparison.json",result)
    print(json.dumps({"complete": True,"confirmation": True,"scores": {k:v["slices"]["all"]["complete_edit"]
                      for k,v in result["reports"].items()}}),flush=True)


def run(args):
    if (args.validation_only and args.confirmation_pairs is not None) or (not args.validation_only and args.confirmation_pairs is None):
        raise ValueError("validation-only must omit confirmation; final run must specify it")
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("new immutable confirmation execution required")
    tasks, sources = load_tasks(args.numeric_data_dir,args.context_data_dir,0,0)
    contract, configs = verify_contract(args,tasks,sources)
    args.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from transformers import AutoTokenizer

    from frontend.fallback.propose import _load_causal
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True); torch.manual_seed(4); torch.cuda.manual_seed_all(4)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    verify_incumbent_assets(args.frozen,manifest)
    training = json.loads((args.run/"feature_manifest.json").read_text())
    directory = Path(manifest["models"]["baseline"])
    identity = model_identity(directory)
    if identity != training["model"] or {k:metadata.version(k) for k in ("torch","transformers")} != training["versions"]:
        raise ValueError("actual model/tokenizer or libraries changed after training")
    tok = AutoTokenizer.from_pretrained(directory,local_files_only=True,fix_mistral_regex=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = _load_causal(str(directory),torch.bfloat16,"cuda",None,"eager").eval().requires_grad_(False)
    validation = {t:{"validation": v["validation"]} for t,v in tasks.items()}
    rows = [r for v in tasks.values() for p in v["validation"] for r in (p["original"],p["mutation"])]
    prepared, features = encode(model,tok,rows,args.out/"validation")
    actual = predict_all(args.run,configs,validation,prepared,features,args.out/"validation")
    checks = validation_parity(args.run,actual,prepared,features)
    if checks["rows"] != contract["validation_rows"]:
        raise ValueError("full real validation parity required before any fresh input")
    write_json(args.out/"validation_parity.json",dict(checks,contract_sha256=sha(args.frozen/"contract.json"),
               model=identity,confirmation_read=False))
    print(json.dumps({"validation_parity": True,"rows": len(rows),"confirmation_read": False}),flush=True)
    del features,prepared,actual
    if args.validation_only:
        write_json(args.out/"compatibility.json",{"complete": True,"confirmation_read": False,
            "contract_sha256": sha(args.frozen/"contract.json"),"validation_parity_sha256": sha(args.out/"validation_parity.json")})
        return
    # The first access to confirmation bytes is AFTER all real validation checks.
    if sha(args.confirmation_pairs) != contract["confirmation_sha256"]:
        raise ValueError("fresh confirmation bytes differ from the preregistered set")
    pairs = read(args.confirmation_pairs)
    validate_confirmation(pairs,[p for v in tasks.values() for p in v["train"]],
                          [p for v in tasks.values() for p in v["validation"]])
    if any(r["provenance"]["spec"] != "context_confirmation_v3" for p in pairs for r in (p["original"],p["mutation"])):
        raise ValueError("fresh constructed v3 examples required")
    write_json(args.out/"confirmation_opened.json",{"at": now(),"contract_sha256": sha(args.frozen/"contract.json"),
               "input_sha256": sha(args.confirmation_pairs),"validation_parity_sha256": sha(args.out/"validation_parity.json")})
    rows = [r for p in pairs for r in (p["original"],p["mutation"])]
    prepared, features = encode(model,tok,rows,args.out/"confirmation_features")
    actual = predict_all(args.run,configs,{"context": {"validation": pairs}},prepared,features,args.out/"confirmation_features")
    predictions = {name:v["context"] for name,v in actual.items()}
    del model,tok,features,prepared,actual
    gc.collect(); torch.cuda.empty_cache()
    predictions.update(full_controls(args,pairs,manifest))
    score_confirmation(args,pairs,predictions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode",required=True)
    for name in ("freeze","run"):
        command = sub.add_parser(name)
        command.add_argument("--run",type=Path,required=True)
        command.add_argument("--numeric-data-dir",type=Path,required=True)
        command.add_argument("--context-data-dir",type=Path,required=True)
        command.add_argument("--out",type=Path,required=True)
        if name == "freeze":
            command.add_argument("--joint-report",type=Path,required=True)
            command.add_argument("--json-control",type=Path,required=True)
            command.add_argument("--incumbent-control",type=Path,required=True)
            command.add_argument("--encoder-control",type=Path,required=True)
            command.add_argument("--confirmation-manifest",type=Path,required=True)
        else:
            command.add_argument("--frozen",type=Path,required=True)
            command.add_argument("--validation-only",action="store_true")
            command.add_argument("--confirmation-pairs",type=Path)
    args = p.parse_args()
    freeze(args) if args.mode == "freeze" else run(args)


if __name__ == "__main__":
    main()
