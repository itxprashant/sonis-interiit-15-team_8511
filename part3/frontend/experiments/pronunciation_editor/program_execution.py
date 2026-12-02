"""Seven matched text arms with canonical or proven-positive edit supervision."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import time
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.execution_objective_report import comparisons
from eval.experiments.pronunciation_editor.execution_target_audit import audit_pairs
from eval.experiments.pronunciation_editor.program_report import audit
from frontend.editor.group_program import FEATURES, build
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .confirm import parity
from .execution_targets import ARMS, POLICY, loss_view, positive_statistics, supervision
from .program_group import cached_features, checkpoint_predictions, evaluate, freeze
from .program_group_order import validate_group_run
from .program_residual import load_tasks
from .train import schedule, state_hash

RUNTIME_FILES = (
    "frontend/editor/group_program.py", "frontend/editor/facts.py", "frontend/editor/model.py",
    "frontend/retrieval/constraints.py", "frontend/common/reading/verbalisers/english.py",
    "frontend/common/reading/verbalisers/hindi.py", "frontend/common/reading/verbalisers/tamil.py",
    "frontend/experiments/pronunciation_editor/execution_targets.py",
    "frontend/experiments/pronunciation_editor/program_execution.py",
    "frontend/experiments/pronunciation_editor/program_group.py",
    "frontend/experiments/pronunciation_editor/program_group_order.py",
    "frontend/experiments/pronunciation_editor/program_bias.py",
    "frontend/experiments/pronunciation_editor/program_residual.py",
    "frontend/experiments/pronunciation_editor/program_choice.py",
    "frontend/experiments/pronunciation_editor/prefix_features.py",
    "frontend/experiments/pronunciation_editor/train.py",
    "frontend/experiments/pronunciation_editor/confirm.py",
    "eval/experiments/pronunciation_editor/execution_objective_report.py",
    "eval/experiments/pronunciation_editor/execution_target_audit.py",
    "eval/experiments/pronunciation_editor/execution_equivalence.py",
    "eval/experiments/pronunciation_editor/program_report.py",
    "eval/experiments/pronunciation_editor/report.py",
    "eval/experiments/pronunciation_editor/order_report.py",
    "eval/experiments/pronunciation_editor/context_report.py",
    "eval/experiments/pronunciation_editor/group_confirmation_report.py",
    "dataset_generation/data/retrieval_research/supervision.py",
    "shared/rng.py",
)


def run_arm(name, args, tasks, features, prepared, indices, batches, targets, provenance, baseline):
    import torch

    from frontend.editor.model import consistency_loss, text_loss

    positive_kind, exposure, projection = ARMS[name]
    folder = args.out / name
    folder.mkdir()
    torch.manual_seed(4); torch.cuda.manual_seed_all(4)
    model = build(5120, rank=4)
    count = sum(p.numel() for p in model.parameters())
    if count != 20535:
        raise ValueError("fixed rank-four parameter count changed")
    config = dict(provenance, arm=name, positive_targets=positive_kind, exposure=exposure,
        consistency_projection=projection, rank=4, hidden_size=5120, features=list(FEATURES), trainable_parameters=count,
        lr=2e-4, steps=args.steps, eval_every=args.eval_every, batch_pairs=16,
        supervised_rows_per_step=32, consistency_weight=.5 if projection != "none" else 0.,
        dropout=0., weight_decay=.01, gradient_clip=1., warmup_steps=max(1, args.steps // 20),
        seed=4, backbone_updated=False, initial_trainable_sha256=state_hash(model),
        selection="equal_task_positive_execution_union; includes_step_zero; earliest_on_tie")
    write_json(folder / "config.json", config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.01)
    warmup = config["warmup_steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step + 1) / warmup, max(0., (args.steps - step) / max(1, args.steps - warmup))))
    projected = {r["id"]: loss_view(prepared[indices[r["id"]]], targets[r["id"]])
                 for task in tasks.values() for p in task["train"] for r in (p["original"], p["mutation"])}
    best, history = -1., []

    def scorer(ids):
        return model(features["hidden"][ids], features["logits"][ids], features["descriptors"][ids])  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)

    def checkpoint(step):
        nonlocal best
        model.eval()  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
        canonical_macro, results, predictions = evaluate(tasks, features, prepared, indices, scorer)  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
        positive = {t: positive_statistics(tasks[t]["validation"], p, targets) for t, p in predictions.items()}
        macro = sum(p["accuracy"] for p in positive.values()) / len(positive)
        history.append({"step": step, "macro_accuracy": macro, "canonical_macro_accuracy": canonical_macro,
                            "validation": results, "positive_validation": positive})
        if step == 0:
            write_json(folder / "zero_parity.json", {t: parity(baseline[t], p, tolerance=0.)
                                                     for t, p in predictions.items()})
        if macro > best:
            best = macro
            torch.save(model.state_dict(), folder / "head.pt")  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
            write_json(folder / "best.json", {"step": step, "macro_accuracy": macro,
                "canonical_macro_accuracy": canonical_macro, "reports": results, "positive_reports": positive})
            for task, rows in predictions.items():
                checkpoint_predictions(folder / (task + "_predictions.jsonl"), rows)
        model.train()  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
        print(json.dumps({"arm": name, "step": step, "macro_accuracy": macro,
            "positive_correct": {t: p["verified_execution_union"] for t, p in positive.items()},
            "canonical_correct": {t: p["slices"]["all"]["complete_edit"] for t, p in results.items()}}), flush=True)

    checkpoint(0)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    started = time.perf_counter(); accumulated = []
    for step, pairs in enumerate(batches, 1):
        rows = [r for p in pairs for r in (p["original"], p["original"] if exposure == "original" else p["mutation"])]
        ids = [indices[r["id"]] for r in rows]
        inputs = [prepared[i] for i in ids]
        logits = [v[:len(p["plans"])] for v, p in zip(scorer(ids), inputs)]
        ce = text_loss(logits, [targets[r["id"]][positive_kind] for r in rows])
        fact = operation = torch.tensor(0., device="cuda")
        if projection != "none":
            view = [projected[r["id"]] for r in rows] if projection == "quotient" else inputs
            fact, operation = consistency_loss(logits, view, pairs)
        loss = ce + config["consistency_weight"] * (fact + operation) / 2
        if not torch.isfinite(loss):
            raise ValueError("finite execution-supervision objective required")
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step(); scheduler.step()
        accumulated.append([float(v.detach()) for v in (loss, ce, fact, operation)])
        if step % 50 == 0 or step == args.steps:
            history.append({"step": step, "loss_names": ["total", "edit_CE", "fact_JS", "operation_JS"],
                "mean_losses": [sum(v[k] for v in accumulated) / len(accumulated) for k in range(4)]})
            accumulated = []
        if step % args.eval_every == 0 or step == args.steps:
            checkpoint(step)
    torch.cuda.synchronize()
    metrics = {"seconds": time.perf_counter() - started, "peak_memory_bytes": torch.cuda.max_memory_allocated(),
                   "trainable_parameters": count, "cached_training_only": True}
    write_json(folder / "training_log.json", history); write_json(folder / "metrics.json", metrics)
    model.load_state_dict(torch.load(folder / "head.pt", map_location="cuda", weights_only=True))
    model.eval()
    _, _, actual = evaluate(tasks, features, prepared, indices, scorer)
    write_json(folder / "reload_parity.json", {t: parity(read(folder / (t + "_predictions.jsonl")), rows)
                                              for t, rows in actual.items()})
    freeze(folder)
    del model, optimizer, scheduler, scorer
    gc.collect(); torch.cuda.empty_cache()
    return actual, config, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index-run", "group-run", "numeric-data-dir", "context-data-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--compat", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("new immutable seven-arm experiment required")
    args.steps, args.eval_every = (30, 10) if args.compat else (800, 100)
    train_cap, val_cap = (2, 1) if args.compat else (0, 0)
    full_tasks, full_sources = load_tasks(args.numeric_data_dir, args.context_data_dir, 0, 0)
    prior, _, checked = audit(args.index_run, full_tasks)
    _, group_predictions, group_experiment = validate_group_run(args.group_run, full_tasks, full_sources)
    tasks, sources = load_tasks(args.numeric_data_dir, args.context_data_dir, train_cap, val_cap)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True); torch.manual_seed(4); torch.cuda.manual_seed_all(4)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    if group_experiment["versions"] != {k: metadata.version(k) for k in ("torch", "transformers")}:
        raise ValueError("historical backbone/head libraries must remain unchanged")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    prepared, features, indices = cached_features(args.index_run, full_tasks, args.out)
    shutil.copyfile(args.index_run / "source_features.jsonl", args.out / "source_features.jsonl")
    rows = {r["id"]: r for task in tasks.values() for pairs in task.values()
            for p in pairs for r in (p["original"], p["mutation"])}
    targets = {key: supervision(row, prepared[indices[key]]["plans"]) for key, row in rows.items()}
    write(args.out / "loss_supervision.jsonl", list(targets.values()))
    sensitivity = {t + "_" + split: audit_pairs(pairs)[0]
                   for t, parts in tasks.items() for split, pairs in parts.items()}
    write_json(args.out / "positive_sensitivity.json", sensitivity)
    schedules = {t: schedule(len(v["train"]), args.steps, 8) for t, v in tasks.items()}
    batches = [[tasks[t]["train"][i] for t in tasks for i in schedules[t][step]] for step in range(args.steps)]
    provenance = {"policy": POLICY, "git_sha": manifest["git_sha"], "sources": sources,
        "caps": {"train_per_cell": train_cap, "validation_per_cell": val_cap},
        "task_pair_counts": {t: {s: len(p) for s, p in v.items()} for t, v in tasks.items()},
        "schedule_sha256": hashlib.sha256(json.dumps([[p["id"] for p in b] for b in batches]).encode()).hexdigest(),
        "feature_manifest_sha256": sha(args.out / "feature_manifest.json"),
        "source_features_sha256": sha(args.out / "source_features.jsonl"),
        "loss_supervision_sha256": sha(args.out / "loss_supervision.jsonl"),
        "positive_sensitivity_sha256": sha(args.out / "positive_sensitivity.json"),
        "prior_group_experiment_sha256": sha(args.group_run / "experiment.json"), "prior_training_audit": checked,
        "runtime_sources": {f: sha(ROOT / f) for f in RUNTIME_FILES},
        "versions": {k: metadata.version(k) for k in ("torch", "transformers")},
        "backbone_loaded": False, "backbone_updated": False, "confirmation_read": False,
        "original_corpus_holdout_read": False, "exposed_transfer_read": False,
        "train_sources": "same_mechanical_sources; canonical_or_positive_execution_supervision; loss_only_quotient"}
    if not args.compat and provenance["schedule_sha256"] != group_experiment["schedule_sha256"]:
        raise ValueError("full exposure must match the earlier rank-four schedule")
    write_json(args.out / "experiment.json", provenance)
    _, _, baseline = evaluate(tasks, features, prepared, indices)
    predictions = {"frozen_prefix": baseline, "historical_group_augmentation": {}}
    for task, values in baseline.items():
        ids = {v["id"] for v in values}
        parity([v for v in prior[task]["frozen_prefix"] if v["id"] in ids], values, tolerance=0.)
        write(args.out / (task + "_frozen_prefix.jsonl"), values)
        predictions["historical_group_augmentation"][task] = [v for v in group_predictions["augmentation"][task] if v["id"] in ids]
    preparation_seconds = time.perf_counter() - started
    configs, performance = {}, {}
    for name in ARMS:
        predictions[name], configs[name], performance[name] = run_arm(name, args, tasks, features,
            prepared, indices, batches, targets, provenance, baseline)
    if len({c["initial_trainable_sha256"] for c in configs.values()}) != 1:
        raise ValueError("all seven arms must start from identical parameters")
    reproduction = {"required": not args.compat, "pilot_only": args.compat, "arms": {}}
    if not args.compat:
        for arm in ("original", "augmentation", "consistency"):
            name = "canonical_" + arm
            previous = args.group_run / arm
            old_config = json.loads((previous / "config.json").read_text())
            old_history = json.loads((previous / "training_log.json").read_text())
            new_history = json.loads((args.out / name / "training_log.json").read_text())
            old_validation = {v["step"]: v["validation"] for v in old_history if "validation" in v}
            new_validation = {v["step"]: v["validation"] for v in new_history if "validation" in v}
            if (configs[name]["initial_trainable_sha256"] != old_config["initial_trainable_sha256"]
                    or old_validation != new_validation):
                raise ValueError("matched canonical control changed the historical training trajectory")
            old_best = json.loads((previous / "best.json").read_text())
            new_best = json.loads((args.out / name / "best.json").read_text())
            checks = {}
            if old_best["step"] == new_best["step"]:
                checks = {t: parity(group_predictions[arm][t], predictions[name][t]) for t in tasks}
            reproduction["arms"][name] = {"canonical_validation_trajectory_identical": True,
                "initialization_identical": True, "old_selected_step": old_best["step"],
                "positive_union_selected_step": new_best["step"], "same_step_prediction_parity": checks}
    write_json(args.out / "canonical_reproduction.json", reproduction)
    result = comparisons(tasks, predictions, args.out)
    for task, value in result.items():
        for name in ARMS:
            selected = json.loads((args.out / name / "best.json").read_text())
            if value["positive_score_statistics"][name] != selected["positive_reports"][task]:
                raise ValueError("independent positive execution statistics differ from checkpoint selection")
    write_json(args.out / "comparison.json", {"policy": POLICY, "tasks": result, "performance": performance,
        "preparation_seconds": preparation_seconds, "pilot_only": args.compat, "confirmation_read": False,
        "original_corpus_holdout_read": False, "exposed_transfer_read": False,
        "claim": "selected_exposed_development; sufficient_positive_execution_evidence_only"})
    write_json(args.out / "frozen_heads.json", {"policy": POLICY, "complete": True, "arms": list(ARMS),
        "head_freezes": {n: sha(args.out / n / "freeze.json") for n in ARMS},
        "experiment_sha256": sha(args.out / "experiment.json"), "comparison_sha256": sha(args.out / "comparison.json"),
        "canonical_reproduction_sha256": sha(args.out / "canonical_reproduction.json"),
        "pilot_only": args.compat, "frozen_before_exposed_transfer": True})
    print(json.dumps({"complete": True, "pilot_only": args.compat,
        "positive_scores": {t: {n: r["execution_equivalence"][n]["verified_execution_union"] for n in ARMS}
                         for t, r in result.items()}}), flush=True)


if __name__ == "__main__":
    main()
