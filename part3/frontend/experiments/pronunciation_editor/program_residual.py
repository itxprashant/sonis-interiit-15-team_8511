"""Joint numeric/context training over frozen instruction features and exact edits."""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.order_report import (
    paired_interval as parent_interval,
)
from eval.experiments.pronunciation_editor.order_report import summarize
from eval.experiments.pronunciation_editor.report import (
    paired_interval,
    prediction,
    report,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .confirm import parity
from .prefix_features import LABELS, POLICY, extract, prepare
from .train import ARMS, capped, schedule, state_hash, validate_inputs


def load_tasks(numeric, context, train_cap, validation_cap):
    tasks, sources = {}, {}
    for name, directory, version in (("numeric", numeric, "mechanical_editor_v1"),
                                     ("context", context, "context_order_v1")):
        tasks[name], sources[name] = {}, {}
        manifest = json.loads((directory/"manifest.json").read_text())
        if manifest["version"] != version:
            raise ValueError("frozen source construction manifest required")
        for split, cap in (("train", train_cap), ("validation", validation_cap)):
            path = directory/(split+".pairs.jsonl")
            values = read(path)
            digest = sha(path)
            if digest != manifest["files"][split]["sha256"] or len(values) != manifest["files"][split]["pairs"]:
                raise ValueError("complete unchanged task split required")
            if any(r["provenance"]["spec"] != version for p in values for r in (p["original"], p["mutation"])):
                raise ValueError("explicit mechanical numeric / balanced-context versions required")
            sources[name][split] = {"path": str(path), "sha256": digest, "full_file_pairs": len(values)}
            tasks[name][split] = capped(values, cap)
    # Includes cross-task numerical-stem separation, not just within each task.
    validate_inputs([p for task in tasks.values() for p in task["train"]],
                    [p for task in tasks.values() for p in task["validation"]])
    return tasks, sources


def model_identity(directory):
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix in
                   (".json", ".safetensors", ".bin", ".model", ".txt", ".jinja"))
    return {"path": str(directory), "files": {p.name:sha(p) for p in files}}


def feature_cache(args, tasks, manifest):
    import torch
    from transformers import AutoTokenizer

    from frontend.fallback.propose import _load_causal
    directory = Path(manifest["models"]["baseline"])
    identity = model_identity(directory)
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True, fix_mistral_regex=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rows = [r for task in tasks.values() for split in ("train", "validation")
            for p in task[split] for r in (p["original"], p["mutation"])]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("unique cross-task source rows required")
    prepared = [prepare(tok, r) for r in rows]
    # Labels are stripped inside prepare; verify it using each task/language.
    seen = set()
    for row, item in zip(rows, prepared):
        key = (row["provenance"]["spec"], row["lang"])
        if key not in seen:
            poisoned = dict(row, target_fact=None, target_operation="COPY", target_span=[0, 0],
                            context_template="changed", context_order="changed", parent_id="changed")
            if prepare(tok, poisoned) != item:
                raise ValueError("gold metadata changed frozen features")
            seen.add(key)
    lm = _load_causal(str(directory), torch.bfloat16, "cuda", None, "eager").eval()
    for p in lm.parameters():
        p.requires_grad = False
    weights = sum(p.numel() for p in lm.parameters())
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    start = time.perf_counter(); hidden, logits, check = [], [], None
    for at in range(0, len(rows), args.feature_batch):
        h, scores, comparison = extract(lm, tok, prepared[at:at+args.feature_batch], check_full_forward=at == 0)
        hidden.append(h); logits.append(scores)
        if comparison is not None:
            check = comparison
        if at % (32*args.feature_batch) == 0:
            print(json.dumps({"feature_rows": min(at+args.feature_batch, len(rows)), "total_rows": len(rows)}), flush=True)
    torch.cuda.synchronize()
    metrics = {"seconds": time.perf_counter()-start, "rows": len(rows), "batch_size": args.feature_batch,
                   "peak_memory_bytes": torch.cuda.max_memory_allocated(), "loaded_parameters": weights,
                   "forward_parity": check, "metadata_poisoning_cells": len(seen),
                   "scope": "frozen_source_prefill_not_audio_latency_or_training_time"}
    values = {"hidden": torch.cat(hidden), "logits": torch.cat(logits)}
    cache = args.out/"cache"; cache.mkdir()
    torch.save(values, cache/"features.pt")
    write(args.out/"source_features.jsonl", prepared)
    write_json(args.out/"feature_manifest.json", {"policy": POLICY, "model": identity,
        "git_sha": manifest["git_sha"], "seed": 4, "dtype": "bfloat16", "attention": "eager", "fix_mistral_regex": True,
        "full_backbone_frozen": True, "feature_sha256": sha(cache/"features.pt"),
        "source_features_sha256": sha(args.out/"source_features.jsonl"), "metrics": metrics,
        "feature_sources": {p:sha(ROOT/p) for p in ("frontend/experiments/pronunciation_editor/prefix_features.py",
            "frontend/experiments/pronunciation_editor/program_choice.py", "frontend/editor/facts.py")},
        "versions": {p:metadata.version(p) for p in ("torch", "transformers")}})
    del lm, tok, hidden, logits
    gc.collect(); torch.cuda.empty_cache()
    # A fresh disk load also makes cached tensors ordinary autograd inputs.
    cached = torch.load(cache/"features.pt", map_location="cuda", weights_only=True)
    return prepared, cached, metrics


def evaluate(model, tasks, features, prepared, indices, *, batch_size=128):
    import torch
    if model is not None:
        model.eval()
    results, predictions = {}, {}
    with torch.inference_mode():
        for name, task in tasks.items():
            rows = [r for p in task["validation"] for r in (p["original"], p["mutation"])]
            values = []
            for at in range(0, len(rows), batch_size):
                part = rows[at:at+batch_size]; ids = [indices[r["id"]] for r in part]
                logits = model(features["hidden"][ids], features["logits"][ids]) if model is not None else features["logits"][ids]
                for row, vector in zip(part, logits):
                    choices = prepared[indices[row["id"]]]["plans"]
                    vector = vector[:len(choices)]
                    if not torch.isfinite(vector).all():
                        raise ValueError("finite source-program scores required")
                    pick = int(vector.argmax())
                    values.append(dict(prediction(row, choices[pick]), pick=pick, logits=vector.tolist()))
            results[name], predictions[name] = report(task["validation"], values), values
    macro = sum(r["slices"]["all"]["accuracy"] for r in results.values())/len(results)
    if model is not None:
        model.train()
    return macro, results, predictions


def run_arm(arm, args, tasks, features, prepared, indices, batches, provenance):
    import torch

    from frontend.editor.model import acceptable, consistency_loss, text_loss
    from frontend.editor.residual_program import build
    out = args.out/arm; out.mkdir()
    torch.manual_seed(4); torch.cuda.manual_seed_all(4)
    model = build(features["hidden"].shape[1], rank=args.rank, labels=LABELS)
    initial = state_hash(model)
    config = dict(provenance, arm=arm, rank=args.rank, labels=LABELS, lr=args.lr, steps=args.steps,
        batch_pairs=args.batch_pairs, eval_every=args.eval_every, consistency_weight=.5 if arm == "consistency" else 0.,
        initial_trainable_sha256=initial, hidden_size=features["hidden"].shape[1],
        trainable_parameters=sum(p.numel() for p in model.parameters()), dropout=0., weight_decay=.01,
        seed=4, selection="equal_task_accuracy; includes_frozen_step_zero; earliest_on_tie",
        original_second_slot="duplicate_original" if arm == "original" else "counterfactual",
        supervised_rows_per_step=2*args.batch_pairs, backbone_updated=False)
    write_json(out/"config.json", config)
    targets = {r["id"]:acceptable(r, prepared[indices[r["id"]]]["plans"])
               for task in tasks.values() for p in task["train"] for r in (p["original"], p["mutation"])}
    if any(not x for x in targets.values()):
        raise ValueError("all mechanical targets must be inside the source lattice")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    warmup = max(1, args.steps//20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step+1)/warmup, max(0., (args.steps-step)/max(1, args.steps-warmup))))
    best, history = -1., []

    def checkpoint(step):
        nonlocal best
        macro, result, predictions = evaluate(model, tasks, features, prepared, indices)  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
        history.append({"step": step, "macro_accuracy": macro, "validation": result})
        if macro > best:
            best = macro
            torch.save(model.state_dict(), out/"head.pt")  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
            write_json(out/"best.json", {"step": step, "macro_accuracy": macro, "reports": result})
            for task, values in predictions.items():
                (out/(task+"_predictions.jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in values))
        print(json.dumps({"arm": arm, "step": step, "macro_accuracy": macro,
            "correct": {t:r["slices"]["all"]["complete_edit"] for t,r in result.items()}}), flush=True)

    checkpoint(0)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.perf_counter()
    model.train(); accumulated = []
    for step, pairs in enumerate(batches, 1):
        rows = [r for p in pairs for r in (p["original"], p["original"] if arm == "original" else p["mutation"])]
        ids = [indices[r["id"]] for r in rows]
        vectors = model(features["hidden"][ids], features["logits"][ids])
        inputs = [prepared[i] for i in ids]
        logits = [v[:len(p["plans"])] for v,p in zip(vectors, inputs)]
        ce = text_loss(logits, [targets[r["id"]] for r in rows])
        fact = operation = torch.tensor(0.,device="cuda")
        if arm == "consistency":
            fact, operation = consistency_loss(logits, inputs, pairs)
        loss = ce+config["consistency_weight"]*(fact+operation)/2
        if not torch.isfinite(loss):
            raise ValueError("finite learned-program objective required")
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step(); scheduler.step()
        accumulated.append([float(v.detach()) for v in (loss,ce,fact,operation)])
        if step % 50 == 0 or step == args.steps:
            history.append({"step": step, "loss_names": ["total","edit_CE","fact_JS","operation_JS"],
                "mean_losses": [sum(v[k] for v in accumulated)/len(accumulated) for k in range(4)]})
            accumulated=[]
        if step % args.eval_every == 0 or step == args.steps:
            checkpoint(step)
    torch.cuda.synchronize()
    metrics = {"seconds": time.perf_counter()-start, "peak_memory_bytes": torch.cuda.max_memory_allocated(),
                   "trainable_parameters": config["trainable_parameters"], "cached_training_only": True}
    write_json(out/"training_log.json", history); write_json(out/"metrics.json", metrics)
    # Saved-state inference must reproduce each selected prediction/logit.
    model.load_state_dict(torch.load(out/"head.pt",map_location="cuda",weights_only=True))
    _, _, actual = evaluate(model,tasks,features,prepared,indices)
    checks = {t:parity(read(out/(t+"_predictions.jsonl")),v) for t,v in actual.items()}
    write_json(out/"reload_parity.json",checks)
    files = [out/"config.json",out/"head.pt",out/"best.json",out/"reload_parity.json",
             *[out/(t+"_predictions.jsonl") for t in tasks]]
    write_json(out/"freeze.json",{"files": {p.name:sha(p) for p in files}})
    del model,optimizer,scheduler
    gc.collect();torch.cuda.empty_cache()
    return actual,config,metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--numeric-data-dir",type=Path,required=True)
    p.add_argument("--context-data-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--batch-pairs",type=int,default=16)
    p.add_argument("--eval-every",type=int,default=100)
    p.add_argument("--rank",type=int,default=4)
    p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--feature-batch",type=int,default=8)
    p.add_argument("--cap-train-per-cell",type=int,default=0)
    p.add_argument("--cap-validation-per-cell",type=int,default=0)
    a=p.parse_args()
    if (min(a.steps,a.batch_pairs,a.eval_every,a.rank,a.feature_batch)<1 or a.batch_pairs%2
            or not 0<a.lr<1 or min(a.cap_train_per_cell,a.cap_validation_per_cell)<0):
        p.error("positive sizes/rate, even matched task batch and nonnegative caps required")
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("new immutable program experiment required")
    tasks,sources=load_tasks(a.numeric_data_dir,a.context_data_dir,a.cap_train_per_cell,a.cap_validation_per_cell)
    a.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True);torch.manual_seed(4);torch.cuda.manual_seed_all(4)
    manifest=json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    prepared,features,feature_metrics=feature_cache(a,tasks,manifest)
    indices={r["id"]:i for i,r in enumerate(prepared)}
    schedules={t:schedule(len(v["train"]),a.steps,a.batch_pairs//2) for t,v in tasks.items()}
    batches=[[tasks[t]["train"][i] for t in tasks for i in schedules[t][step]] for step in range(a.steps)]
    schedule_ids=[[p["id"] for p in batch] for batch in batches]
    import hashlib
    provenance={"git_sha": manifest["git_sha"],"policy": POLICY,"sources": sources,
        "feature_manifest_sha256": sha(a.out/"feature_manifest.json"),
        "schedule_sha256": hashlib.sha256(json.dumps(schedule_ids).encode()).hexdigest(),
        "caps": {"train_per_cell": a.cap_train_per_cell,"validation_per_cell": a.cap_validation_per_cell},
        "task_pair_counts": {t:{s:len(p) for s,p in v.items()} for t,v in tasks.items()},
        "train_sources": "mechanical_targets_only; public_frozen_instruction_backbone",
        "confirmation_read": False, "versions": {k:metadata.version(k) for k in ("torch","transformers")}}
    write_json(a.out/"experiment.json",provenance)
    macro,_base_reports,baseline=evaluate(None,tasks,features,prepared,indices)
    predictions={"frozen_prefix":baseline};configs={};performance={}
    for t,values in baseline.items():write(a.out/(t+"_frozen_prefix.jsonl"),values)
    for arm in ARMS:
        predictions[arm],configs[arm],performance[arm]=run_arm(arm,a,tasks,features,prepared,indices,batches,provenance)
    if len({cfg["initial_trainable_sha256"] for cfg in configs.values()})!=1:
        raise ValueError("all residual arms must share the exact initial policy")
    contrasts=[("augmentation","original"),("consistency","augmentation")]+[(arm,"frozen_prefix") for arm in ARMS]
    result={}
    for task,values in tasks.items():
        values_by_system={name:pred[task] for name,pred in predictions.items()}
        interval=parent_interval if task=="context" else paired_interval
        result[task]={"reports": {name:report(values["validation"],v) for name,v in values_by_system.items()},
            "contrasts": {x+"_minus_"+y:interval(values["validation"],values_by_system[x],values_by_system[y]) for x,y in contrasts}}
        if task=="context":
            write_json(a.out/"context_order_report.json",summarize(values["validation"],values_by_system,contrasts))
    write_json(a.out/"comparison.json",{"tasks": result,"performance": performance,"feature_metrics": feature_metrics,
        "frozen_prefix_macro_accuracy": macro,"feature_manifest_sha256": sha(a.out/"feature_manifest.json"),
        "claims": "selected_development; frozen_backbone_with_trained_residual; no_audio_or_confirmation_claim"})
    print(json.dumps({"complete": True,"scores": {t:{s:r["slices"]["all"]["complete_edit"] for s,r in v["reports"].items()}
                                              for t,v in result.items()}}),flush=True)


if __name__=="__main__":
    main()
