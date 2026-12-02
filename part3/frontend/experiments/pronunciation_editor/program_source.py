"""Matched source-token and wide final-state heads over frozen Sarvam features."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.execution_equivalence import (
    analyze as execution_equivalence,
)
from eval.experiments.pronunciation_editor.order_report import summarize as order_report
from eval.experiments.pronunciation_editor.program_report import audit, source_fixes
from eval.experiments.pronunciation_editor.report import (
    paired_interval,
    prediction,
    report,
)
from frontend.editor.group_program import FEATURES
from frontend.editor.group_program import build as build_wide
from frontend.editor.source_program import VERSION
from frontend.editor.source_program import build as build_source
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .confirm import parity
from .program_group import checkpoint_predictions, evaluate, freeze
from .program_group_order import validate_group_run
from .program_residual import load_tasks
from .source_features import canonical_part, collect
from .train import ARMS, schedule, state_hash

ARCHITECTURES = ("wide", "source")
PARAMETERS = {"wide": 1313547, "source": 1312267}
RUNTIME_FILES = (
    "frontend/editor/source_program.py", "frontend/editor/group_program.py", "frontend/editor/facts.py",
    "frontend/editor/model.py", "frontend/retrieval/constraints.py",
    "frontend/common/reading/verbalisers/english.py", "frontend/common/reading/verbalisers/hindi.py",
    "frontend/common/reading/verbalisers/tamil.py",
    "frontend/experiments/pronunciation_editor/source_features.py",
    "frontend/experiments/pronunciation_editor/prefix_features.py",
    "frontend/experiments/pronunciation_editor/program_choice.py",
    "frontend/experiments/pronunciation_editor/program_source.py",
    "frontend/experiments/pronunciation_editor/program_group.py",
    "frontend/experiments/pronunciation_editor/program_residual.py",
    "frontend/experiments/pronunciation_editor/train.py",
    "eval/experiments/pronunciation_editor/report.py",
    "eval/experiments/pronunciation_editor/order_report.py",
    "eval/experiments/pronunciation_editor/execution_equivalence.py",
)


def build(architecture):
    if architecture == "wide":
        return build_wide(5120, rank=256)
    if architecture == "source":
        return build_source(5120, width=128)
    raise ValueError("preregistered source or wide architecture required")


def scorer(model, architecture, features):
    if architecture not in ARCHITECTURES:
        raise ValueError("unknown head architecture")
    def score(ids):
        common = (features["logits"][ids], features["descriptors"][ids])
        if architecture == "wide":
            return model(features["hidden"][ids], *common)
        return model(features["source_tokens"][ids], features["source_mask"][ids], *common)
    return score


def historical_parity(index_run, prepared, values, *, compatibility):
    """Full extraction must reproduce every old feature before any fitting."""
    import torch
    previous = json.loads((index_run / "feature_manifest.json").read_text())
    old_prepared = read(index_run / "source_features.jsonl")
    table = {r["id"]: r for r in old_prepared}
    if any(canonical_part(p) != table[p["id"]] for p in prepared):
        raise ValueError("historical canonical source encodings changed")
    result = {"rows": len(prepared), "canonical_encodings_identical": True,
                  "full_feature_parity_required": not compatibility,
                  "old_feature_manifest_sha256": sha(index_run / "feature_manifest.json")}
    if compatibility:
        return dict(result, historical_tensor_comparison="not_claimed_for_different_padding_batches")
    if [p["id"] for p in prepared] != [p["id"] for p in old_prepared]:
        raise ValueError("full historical extraction order must remain unchanged")
    cache = index_run / "cache/features.pt"
    if sha(cache) != previous["feature_sha256"]:
        raise ValueError("historical tensor cache changed")
    old = torch.load(cache, map_location="cpu", weights_only=True)
    if set(old) != {"hidden", "logits"} or any(not torch.equal(values[k], old[k]) for k in old):
        raise ValueError("full final-state features/logits differ from the historical cache")
    return dict(result, hidden_and_logits_identical=True, maximum_difference=0., old_cache_sha256=sha(cache))


def run_arm(architecture, arm, args, tasks, features, prepared, indices, batches, provenance, base):
    import torch

    from frontend.editor.model import acceptable, consistency_loss, text_loss
    out = args.out / (architecture + "_" + arm)
    out.mkdir()
    torch.manual_seed(4)
    torch.cuda.manual_seed_all(4)
    model = build(architecture)
    count = sum(p.numel() for p in model.parameters())
    if count != PARAMETERS[architecture]:
        raise ValueError("preregistered parameter count changed")
    score = scorer(model, architecture, features)
    config = dict(provenance, architecture=architecture, arm=arm, hidden_size=5120,
        width=128 if architecture == "source" else None, rank=256 if architecture == "wide" else None,
        features=list(FEATURES), lr=2e-4, steps=args.steps, batch_pairs=16, eval_every=args.eval_every,
        consistency_weight=.5 if arm == "consistency" else 0., initial_trainable_sha256=state_hash(model),
        trainable_parameters=count, dropout=0., weight_decay=.01, seed=4, backbone_updated=False,
        selection="equal_task_accuracy; includes_frozen_step_zero; earliest_on_tie",
        original_second_slot="duplicate_original" if arm == "original" else "counterfactual",
        supervised_rows_per_step=32, gradient_clip=1., warmup_steps=max(1, args.steps // 20))
    write_json(out / "config.json", config)
    targets = {r["id"]: acceptable(r, prepared[indices[r["id"]]]["plans"])
               for task in tasks.values() for p in task["train"] for r in (p["original"], p["mutation"])}
    if any(not target for target in targets.values()):
        raise ValueError("complete independently constructed supervision required")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=.01)
    warmup = config["warmup_steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step + 1) / warmup, max(0., (args.steps - step) / max(1, args.steps - warmup))))
    best, history = -1., []

    def checkpoint(step):
        nonlocal best
        model.eval()  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
        macro, result, predictions = evaluate(tasks, features, prepared, indices, score)  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
        if step == 0:
            checks = {t: parity(base[t], predictions[t], tolerance=0.) for t in tasks}
            write_json(out / "zero_parity.json", checks)
        history.append({"step": step, "macro_accuracy": macro, "validation": result})
        if macro > best:
            best = macro
            torch.save(model.state_dict(), out / "head.pt")  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
            write_json(out / "best.json", {"step": step, "macro_accuracy": macro, "reports": result})
            for task, values in predictions.items():
                checkpoint_predictions(out / (task + "_predictions.jsonl"), values)
        model.train()  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
        print(json.dumps({"architecture": architecture, "arm": arm, "step": step, "macro_accuracy": macro,
            "correct": {t: r["slices"]["all"]["complete_edit"] for t, r in result.items()}}), flush=True)

    checkpoint(0)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    accumulated = []
    for step, pairs in enumerate(batches, 1):
        rows = [r for p in pairs for r in (p["original"], p["original"] if arm == "original" else p["mutation"])]
        ids = [indices[r["id"]] for r in rows]
        inputs = [prepared[i] for i in ids]
        logits = [v[:len(p["plans"])] for v, p in zip(score(ids), inputs)]
        ce = text_loss(logits, [targets[r["id"]] for r in rows])
        fact = operation = torch.tensor(0., device="cuda")
        if arm == "consistency":
            fact, operation = consistency_loss(logits, inputs, pairs)
        loss = ce + config["consistency_weight"] * (fact + operation) / 2
        if not torch.isfinite(loss):
            raise ValueError("finite source-readout objective required")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        scheduler.step()
        accumulated.append([float(v.detach()) for v in (loss, ce, fact, operation)])
        if step % 50 == 0 or step == args.steps:
            history.append({"step": step, "loss_names": ["total", "edit_CE", "fact_JS", "operation_JS"],
                "mean_losses": [sum(v[k] for v in accumulated) / len(accumulated) for k in range(4)]})
            accumulated = []
        if step % args.eval_every == 0 or step == args.steps:
            checkpoint(step)
    torch.cuda.synchronize()
    metrics = {"seconds": time.perf_counter() - start, "peak_memory_bytes": torch.cuda.max_memory_allocated(),
                   "trainable_parameters": count, "cached_training_only": True}
    write_json(out / "training_log.json", history)
    write_json(out / "metrics.json", metrics)
    model.load_state_dict(torch.load(out / "head.pt", map_location="cuda", weights_only=True))
    model.eval()
    _, _, actual = evaluate(tasks, features, prepared, indices, score)
    write_json(out / "reload_parity.json",
               {t: parity(read(out / (t + "_predictions.jsonl")), values) for t, values in actual.items()})
    freeze(out)
    del model, optimizer, scheduler, score
    gc.collect()
    torch.cuda.empty_cache()
    return actual, config, metrics


def comparisons(tasks, predictions, out):
    contrasts = []
    for architecture in ARCHITECTURES:
        contrasts.extend([(architecture + "_augmentation", architecture + "_original"),
            (architecture + "_consistency", architecture + "_augmentation"),
            (architecture + "_augmentation", "group_augmentation")])
    contrasts += [("source_augmentation", "wide_augmentation"), ("source_consistency", "wide_consistency")]
    contrasts = [(a + suffix, b + suffix) for a, b in contrasts for suffix in ("", "_fixes")]
    results, evidence, errors = {}, [], []
    for task, parts in tasks.items():
        pairs = parts["validation"]
        rows = [r for p in pairs for r in (p["original"], p["mutation"])]
        values = {name: entries[task] for name, entries in predictions.items()}
        for name, entries in list(values.items()):
            table = {p["id"]: p for p in entries}
            values[name + "_fixes"] = [prediction(r, source_fixes(r, table[r["id"]]["plan"])) for r in rows]
        if task == "context":
            results[task] = order_report(pairs, values, contrasts)
        else:
            results[task] = {"reports": {n: report(pairs, v) for n, v in values.items()},
                "contrasts": {a + "_minus_" + b: paired_interval(pairs, values[a], values[b]) for a, b in contrasts}}
        counts, extra = execution_equivalence(pairs, values)
        results[task]["execution_equivalence"] = counts
        evidence.extend(dict(e, cohort=task) for e in extra)
        tables = {n: {p["id"]: p for p in v} for n, v in values.items()}
        for row in rows:
            failed = [n for n, table in tables.items() if n.startswith(ARCHITECTURES) and not table[row["id"]]["complete_edit"]]
            if failed:
                errors.append({"cohort": task, "source": row, "failed_policies": failed,
                                   "predictions": {n: table[row["id"]] for n, table in tables.items()}})
        for name, entries in values.items():
            write(out / "comparison_predictions" / task / (name + ".jsonl"), entries)
    write(out / "equivalent_outputs.jsonl", evidence)
    write(out / "errors.jsonl", errors)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index-run", "group-run", "numeric-data-dir", "context-data-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--compat", action="store_true", help="fixed 2/1 cell caps, 30 steps, validation every ten")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("new immutable source-head experiment required")
    args.steps, args.eval_every = (30, 10) if args.compat else (800, 100)
    train_cap, val_cap = (2, 1) if args.compat else (0, 0)
    full_tasks, full_sources = load_tasks(args.numeric_data_dir, args.context_data_dir, 0, 0)
    prior, _, prior_audit = audit(args.index_run, full_tasks)
    tasks, sources = load_tasks(args.numeric_data_dir, args.context_data_dir, train_cap, val_cap)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(4)
    torch.cuda.manual_seed_all(4)
    _, group_saved, group_experiment = validate_group_run(args.group_run, full_tasks, full_sources)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    old = json.loads((args.index_run / "feature_manifest.json").read_text())
    if old["versions"] != {k: metadata.version(k) for k in ("torch", "transformers")}:
        raise ValueError("frozen backbone libraries changed")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [r for task in tasks.values() for split in ("train", "validation")
            for p in task[split] for r in (p["original"], p["mutation"])]
    prepared, values, feature_manifest = collect(rows, manifest["models"]["baseline"], args.out,
        expected_model=old["model"], reference_prepared={p["id"]: p for p in read(args.index_run / "source_features.jsonl")})
    check = historical_parity(args.index_run, prepared, values, compatibility=args.compat)
    write_json(args.out / "historical_feature_parity.json", check)
    features = {k: v.to("cuda") for k, v in values.items()}
    del values
    gc.collect()
    indices = {p["id"]: i for i, p in enumerate(prepared)}
    schedules = {t: schedule(len(v["train"]), args.steps, 8) for t, v in tasks.items()}
    batches = [[tasks[t]["train"][i] for t in tasks for i in schedules[t][step]] for step in range(args.steps)]
    provenance = {"git_sha": manifest["git_sha"], "policy": VERSION, "sources": sources,
        "feature_manifest_sha256": sha(args.out / "feature_manifest.json"),
        "historical_parity_sha256": sha(args.out / "historical_feature_parity.json"),
        "schedule_sha256": hashlib.sha256(json.dumps([[p["id"] for p in b] for b in batches]).encode()).hexdigest(),
        "caps": {"train_per_cell": train_cap, "validation_per_cell": val_cap},
        "task_pair_counts": {t: {s: len(p) for s, p in v.items()} for t, v in tasks.items()},
        "runtime_sources": {p: sha(ROOT / p) for p in RUNTIME_FILES}, "prior_training_audit": prior_audit,
        "prior_group_experiment_sha256": sha(args.group_run / "experiment.json"),
        "confirmation_read": False, "original_corpus_holdout_read": False, "exposed_transfer_read": False,
        "train_sources": "same_mechanical_targets; frozen_canonical_instruction_backbone",
        "versions": {k: metadata.version(k) for k in ("torch", "transformers")}}
    if not args.compat and provenance["schedule_sha256"] != group_experiment["schedule_sha256"]:
        raise ValueError("full training must retain the original matched schedule")
    write_json(args.out / "experiment.json", provenance)
    _, _, baseline = evaluate(tasks, features, prepared, indices)
    references = {}
    for task, entries in baseline.items():
        ids = {p["id"] for p in entries}
        references[task] = [p for p in group_saved["augmentation"][task] if p["id"] in ids]
        if not args.compat:
            parity(prior[task]["frozen_prefix"], entries, tolerance=0.)
        write(args.out / (task + "_frozen_prefix.jsonl"), entries)
    predictions, configs, performance = {"frozen_prefix": baseline, "group_augmentation": references}, {}, {}
    for architecture in ARCHITECTURES:
        for arm in ARMS:
            name = architecture + "_" + arm
            predictions[name], configs[name], performance[name] = run_arm(
                architecture, arm, args, tasks, features, prepared, indices, batches, provenance, baseline)
        if len({configs[architecture + "_" + arm]["initial_trainable_sha256"] for arm in ARMS}) != 1:
            raise ValueError("each architecture must share one exact initialization across arms")
    result = comparisons(tasks, predictions, args.out)
    write_json(args.out / "comparison.json", {"tasks": result, "performance": performance,
        "feature_metrics": feature_manifest["metrics"], "pilot_only": args.compat,
        "confirmation_read": False, "original_corpus_holdout_read": False, "exposed_transfer_read": False,
        "claims": "selected_development_only; no_new_confirmation_or_audio"})
    write_json(args.out / "frozen_heads.json", {"policy": VERSION, "architectures": list(ARCHITECTURES), "arms": list(ARMS),
        "head_freezes": {n: sha(args.out / n / "freeze.json") for n in configs},
        "experiment_sha256": sha(args.out / "experiment.json"), "comparison_sha256": sha(args.out / "comparison.json"),
        "complete": True, "pilot_only": args.compat, "frozen_before_exposed_transfer": True})
    print(json.dumps({"complete": True, "pilot_only": args.compat, "scores": {t: {
        n: r["slices"]["all"]["complete_edit"] for n, r in v["reports"].items()}
        for t, v in result.items()}}), flush=True)


if __name__ == "__main__":
    main()
