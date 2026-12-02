"""Matched source-group readouts over the audited frozen instruction cache."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.order_report import summarize as order_report
from eval.experiments.pronunciation_editor.program_report import audit, source_fixes
from eval.experiments.pronunciation_editor.report import (
    paired_interval,
    prediction,
    report,
)
from frontend.editor.group_program import FEATURES, VERSION, build, descriptors
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .confirm import parity
from .program_bias import LANGS, multi_positive_ce
from .program_residual import load_tasks
from .train import ARMS, schedule, state_hash


def offset_design(candidates, languages):
    """One independent operation/boundary vector per requested language."""
    import torch
    if (candidates.ndim != 3 or candidates.shape[-1] != len(FEATURES)
            or languages.shape != (candidates.shape[0],)
            or (languages < 0).any() or (languages >= len(LANGS)).any()):
        raise ValueError("aligned source descriptors and supported languages required")
    one_hot = torch.nn.functional.one_hot(languages, len(LANGS)).to(candidates.dtype)
    return (candidates.unsqueeze(2) * one_hot[:, None, :, None]).flatten(2)


def cached_features(run, full_tasks, out):
    import torch
    manifest = json.loads((run / "feature_manifest.json").read_text())
    if (sha(run / "cache/features.pt") != manifest["feature_sha256"]
            or sha(run / "source_features.jsonl") != manifest["source_features_sha256"]):
        raise ValueError("unchanged audited frozen source features required")
    prepared = read(run / "source_features.jsonl")
    rows = {r["id"]: r for task in full_tasks.values() for pairs in task.values()
            for pair in pairs for r in (pair["original"], pair["mutation"])}
    values = torch.load(run / "cache/features.pt", map_location="cuda", weights_only=True)
    if (set(values) != {"hidden", "logits"} or values["logits"].shape != (len(prepared), 10)
            or values["hidden"].shape != (len(prepared), 5120)
            or any(not torch.isfinite(v).all() for v in values.values())):
        raise ValueError("complete finite 5120-dimensional source cache required")
    encoded, padded, languages, checked = [], [], [], set()
    for p in prepared:
        row = rows[p["id"]]
        vector = descriptors(row, p["plans"])
        if len(vector) > 10:
            raise ValueError("no candidate truncation allowed")
        encoded.append({"id": row["id"], "descriptors": vector,
                            "source_encoding_sha256": p["encoding_sha256"]})
        padded.append(vector + [[0.] * len(FEATURES)] * (10 - len(vector)))
        languages.append(LANGS.index(row["lang"]))
        cell = (row["provenance"]["spec"], row["lang"])
        if cell not in checked:
            poisoned = dict(row, id="poison", target_fact=None, target_span=[0, 0],
                            target_operation="COPY", context_template="poison", parent_id="poison")
            if descriptors(poisoned, p["plans"]) != vector:
                raise ValueError("supervision metadata changed candidate features")
            checked.add(cell)
        if descriptors(row, p["plans"][::-1]) != vector[::-1]:
            raise ValueError("candidate descriptors depend on their display indices")
    write(out / "group_descriptors.jsonl", encoded)
    values["descriptors"] = torch.tensor(padded, device="cuda")
    values["languages"] = torch.tensor(languages, device="cuda")
    bound = {"policy": VERSION, "features": list(FEATURES), "rows": len(prepared),
        "prior_feature_manifest_sha256": sha(run / "feature_manifest.json"),
        "prior_feature_sha256": manifest["feature_sha256"],
        "prior_source_features_sha256": manifest["source_features_sha256"],
        "descriptors_sha256": sha(out / "group_descriptors.jsonl"),
        "metadata_poisoning_cells": len(checked), "all_candidate_reversals_verified": True,
        "full_backbone_frozen": True, "backbone_loaded": False, "cached_training_only": True,
        "original_corpus_holdout_read": False, "confirmation_read": False}
    write_json(out / "feature_manifest.json", bound)
    return prepared, values, {p["id"]: i for i, p in enumerate(prepared)}


def evaluate(tasks, features, prepared, indices, scorer=None, *, batch_size=128):
    import torch
    results, predictions = {}, {}
    with torch.inference_mode():
        for name, task in tasks.items():
            rows = [r for p in task["validation"] for r in (p["original"], p["mutation"])]
            values = []
            for at in range(0, len(rows), batch_size):
                part = rows[at:at + batch_size]
                ids = [indices[r["id"]] for r in part]
                vectors = features["logits"][ids] if scorer is None else scorer(ids)
                for row, vector in zip(part, vectors):
                    choices = prepared[indices[row["id"]]]["plans"]
                    vector = vector[:len(choices)]
                    if not torch.isfinite(vector).all():
                        raise ValueError("finite legal candidate scores required")
                    pick = int(vector.argmax())
                    values.append(dict(prediction(row, choices[pick]), pick=pick, logits=vector.tolist()))
            results[name], predictions[name] = report(task["validation"], values), values
    macro = sum(v["slices"]["all"]["accuracy"] for v in results.values()) / len(results)
    return macro, results, predictions


def fit_offsets(tasks, features, prepared, indices, out):
    import torch

    from frontend.editor.model import acceptable
    rows, weights = [], []
    for task in tasks.values():
        part = [r for p in task["train"] for r in (p["original"], p["mutation"])]
        rows.extend(part)
        weights.extend([1 / (len(tasks) * len(part))] * len(part))
    ids = [indices[r["id"]] for r in rows]
    base = features["logits"][ids].double()
    design = offset_design(features["descriptors"][ids].double(), features["languages"][ids])
    choices = [prepared[i]["plans"] for i in ids]
    legal = torch.tensor([[i < len(p) for i in range(10)] for p in choices], device="cuda")
    targets = [acceptable(row, p) for row, p in zip(rows, choices)]
    good = torch.tensor([[i in target for i in range(10)] for target in targets], device="cuda")
    # Multiple acceptable realizations must have the same descriptor; otherwise
    # the claimed convex fitting objective need not be convex.
    for i, target in enumerate(targets):
        if not target or any(not torch.equal(design[i, j], design[i, target[0]]) for j in target):
            raise ValueError("identical descriptors for all legal positive alternatives required")
    weight = torch.tensor(weights, dtype=torch.float64, device="cuda")
    bias = torch.nn.Parameter(torch.zeros(len(LANGS) * len(FEATURES), dtype=torch.float64, device="cuda"))
    optimizer = torch.optim.LBFGS([bias], lr=1., max_iter=200, tolerance_grad=1e-7,
                                 tolerance_change=1e-12, history_size=30, line_search_fn="strong_wolfe")
    history = []

    def objective():
        ce = multi_positive_ce(base + design @ bias, legal, good, weight)
        return ce + 1e-4 * bias.square().mean(), ce

    def closure():
        optimizer.zero_grad(set_to_none=True)
        total, ce = objective()
        if not torch.isfinite(total):
            raise ValueError("finite descriptor-offset objective required")
        total.backward()
        history.append({"total": float(total.detach()), "edit_CE": float(ce.detach())})
        return total

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    optimizer.step(closure)
    total, ce = objective()
    maximum = float(torch.autograd.grad(total, bias)[0].abs().max())
    torch.cuda.synchronize()
    if not math.isfinite(maximum) or maximum > 1e-5:
        raise ValueError("descriptor offsets failed the fixed convergence criterion")
    result = {"offsets": bias.detach().cpu().tolist(), "features": list(FEATURES), "languages": list(LANGS),
        "trainable_parameters": bias.numel(), "training_rows": len(rows), "equal_task_weight": True,
        "regularization_mean_square": 1e-4, "optimizer": "float64_LBFGS_strong_wolfe",
        "maximum_iterations": 200, "iterations": optimizer.state[bias]["n_iter"],
        "closure_evaluations": len(history), "maximum_gradient": maximum,
        "final_edit_CE": float(ce.detach()), "final_objective": float(total.detach()), "history": history,
        "seconds": time.perf_counter() - start, "peak_memory_bytes": torch.cuda.max_memory_allocated(),
        "train_only": True, "hidden_states_used": False, "consistency_loss": False, "seed": 4}
    write_json(out / "offsets.json", result)
    return result


def offset_scorer(features, config):
    import torch
    bias = torch.tensor(config["offsets"], dtype=torch.float64, device="cuda")
    def score(ids):
        design = offset_design(features["descriptors"][ids].double(), features["languages"][ids])
        return features["logits"][ids].double() + design @ bias
    return score


def freeze(directory):
    files = {p.name: sha(p) for p in sorted(directory.iterdir()) if p.is_file() and p.name != "freeze.json"}
    write_json(directory / "freeze.json", {"files": files})


def checkpoint_predictions(path, values):
    """Advance a selected training checkpoint, never an already frozen run."""
    if (path.parent / "freeze.json").exists():
        raise ValueError("cannot replace predictions after the learned policy freezes")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n"
                                 for v in values), encoding="utf-8")
    temporary.replace(path)


def run_arm(arm, args, tasks, features, prepared, indices, batches, provenance):
    import torch

    from frontend.editor.model import acceptable, consistency_loss, text_loss
    out = args.out / arm
    out.mkdir()
    torch.manual_seed(4)
    torch.cuda.manual_seed_all(4)
    model = build(features["hidden"].shape[1], rank=args.rank)
    config = dict(provenance, arm=arm, rank=args.rank, hidden_size=features["hidden"].shape[1],
        features=list(FEATURES), lr=args.lr, steps=args.steps, batch_pairs=args.batch_pairs,
        eval_every=args.eval_every, consistency_weight=.5 if arm == "consistency" else 0.,
        initial_trainable_sha256=state_hash(model), trainable_parameters=sum(p.numel() for p in model.parameters()),
        dropout=0., weight_decay=.01, seed=4, backbone_updated=False,
        selection="equal_task_accuracy; includes_frozen_step_zero; earliest_on_tie",
        original_second_slot="duplicate_original" if arm == "original" else "counterfactual",
        supervised_rows_per_step=2 * args.batch_pairs)
    write_json(out / "config.json", config)
    targets = {r["id"]: acceptable(r, prepared[indices[r["id"]]]["plans"])
               for task in tasks.values() for p in task["train"] for r in (p["original"], p["mutation"])}
    if any(not v for v in targets.values()):
        raise ValueError("complete positive mechanical edit targets required")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    warmup = max(1, args.steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step + 1) / warmup, max(0., (args.steps - step) / max(1, args.steps - warmup))))
    best, history = -1., []

    def scorer(ids):
        return model(features["hidden"][ids], features["logits"][ids], features["descriptors"][ids])  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)

    def checkpoint(step):
        nonlocal best
        model.eval()  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
        macro, result, predictions = evaluate(tasks, features, prepared, indices, scorer)
        history.append({"step": step, "macro_accuracy": macro, "validation": result})
        if macro > best:
            best = macro
            torch.save(model.state_dict(), out / "head.pt")  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
            write_json(out / "best.json", {"step": step, "macro_accuracy": macro, "reports": result})
            for task, values in predictions.items():
                checkpoint_predictions(out / (task + "_predictions.jsonl"), values)
        model.train()  # noqa: F821 - false positive, bound in the enclosing function (a later del confuses ruff)
        print(json.dumps({"arm": arm, "step": step, "macro_accuracy": macro,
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
        logits = [v[:len(p["plans"])] for v, p in zip(scorer(ids), inputs)]
        ce = text_loss(logits, [targets[r["id"]] for r in rows])
        fact = operation = torch.tensor(0., device="cuda")
        if arm == "consistency":
            fact, operation = consistency_loss(logits, inputs, pairs)
        loss = ce + config["consistency_weight"] * (fact + operation) / 2
        if not torch.isfinite(loss):
            raise ValueError("finite group-readout objective required")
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
                   "trainable_parameters": config["trainable_parameters"], "cached_training_only": True}
    write_json(out / "training_log.json", history)
    write_json(out / "metrics.json", metrics)
    model.load_state_dict(torch.load(out / "head.pt", map_location="cuda", weights_only=True))
    model.eval()
    _, _, actual = evaluate(tasks, features, prepared, indices, scorer)
    write_json(out / "reload_parity.json",
               {t: parity(read(out / (t + "_predictions.jsonl")), v) for t, v in actual.items()})
    freeze(out)
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return actual, config, metrics


def comparisons(tasks, predictions, prior):
    results, systems = {}, {}
    raw_contrasts = [("augmentation", "original"), ("consistency", "augmentation"),
        ("augmentation", "index_augmentation"), ("consistency", "index_consistency"),
        ("augmentation", "descriptor_offsets"), ("consistency", "descriptor_offsets"),
        ("consistency", "frozen_prefix")]
    contrasts = [(a + s, b + s) for a, b in raw_contrasts for s in ("", "_fixes")]
    for task, parts in tasks.items():
        pairs = parts["validation"]
        rows = [r for p in pairs for r in (p["original"], p["mutation"])]
        ids = {r["id"] for r in rows}
        values = {n: p[task] for n, p in predictions.items()}
        values.update({"index_" + arm: [v for v in prior[task][arm] if v["id"] in ids] for arm in ARMS})
        for name, entries in list(values.items()):
            by_id = {v["id"]: v for v in entries}
            values[name + "_fixes"] = [prediction(r, source_fixes(r, by_id[r["id"]]["plan"])) for r in rows]
        if task == "context":
            results[task] = order_report(pairs, values, contrasts)
        else:
            results[task] = {"reports": {n: report(pairs, v) for n, v in values.items()},
                "contrasts": {a + "_minus_" + b: paired_interval(pairs, values[a], values[b]) for a, b in contrasts}}
        systems[task] = values
    return results, systems


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="completed immutable index-head training output")
    p.add_argument("--numeric-data-dir", type=Path, required=True)
    p.add_argument("--context-data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-pairs", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--cap-train-per-cell", type=int, default=0)
    p.add_argument("--cap-validation-per-cell", type=int, default=0)
    a = p.parse_args()
    if (min(a.steps, a.batch_pairs, a.eval_every, a.rank) < 1 or a.batch_pairs % 2
            or not 0 < a.lr < 1 or min(a.cap_train_per_cell, a.cap_validation_per_cell) < 0):
        p.error("positive sizes/rate, even task-balanced batch and nonnegative caps required")
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("new immutable candidate-group experiment required")
    full_tasks, _ = load_tasks(a.numeric_data_dir, a.context_data_dir, 0, 0)
    prior, _, checked = audit(a.run, full_tasks)
    tasks, sources = load_tasks(a.numeric_data_dir, a.context_data_dir,
                               a.cap_train_per_cell, a.cap_validation_per_cell)
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(4)
    torch.cuda.manual_seed_all(4)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    prepared, features, indices = cached_features(a.run, full_tasks, a.out)
    schedules = {t: schedule(len(v["train"]), a.steps, a.batch_pairs // 2) for t, v in tasks.items()}
    batches = [[tasks[t]["train"][i] for t in tasks for i in schedules[t][step]] for step in range(a.steps)]
    source_files = ("frontend/editor/group_program.py",
        "frontend/experiments/pronunciation_editor/program_group.py",
        "frontend/experiments/pronunciation_editor/program_bias.py",
        "frontend/editor/facts.py", "frontend/editor/model.py",
        "frontend/experiments/pronunciation_editor/program_residual.py",
        "frontend/experiments/pronunciation_editor/train.py")
    provenance = {"git_sha": manifest["git_sha"], "policy": VERSION, "sources": sources,
        "feature_manifest_sha256": sha(a.out / "feature_manifest.json"),
        "schedule_sha256": hashlib.sha256(json.dumps([[p["id"] for p in b] for b in batches]).encode()).hexdigest(),
        "caps": {"train_per_cell": a.cap_train_per_cell, "validation_per_cell": a.cap_validation_per_cell},
        "task_pair_counts": {t: {s: len(p) for s, p in v.items()} for t, v in tasks.items()},
        "runtime_sources": {f: sha(ROOT / f) for f in source_files}, "prior_training_audit": checked,
        "confirmation_read": False, "original_corpus_holdout_read": False, "backbone_loaded": False,
        "train_sources": "same_mechanical_targets; same_frozen_instruction_features",
        "versions": {k: metadata.version(k) for k in ("torch", "transformers")}}
    write_json(a.out / "experiment.json", provenance)
    _, base_reports, baseline = evaluate(tasks, features, prepared, indices)
    zero = {}
    for task, values in baseline.items():
        ids = {v["id"] for v in values}
        zero[task] = parity([v for v in prior[task]["frozen_prefix"] if v["id"] in ids], values)
        write(a.out / (task + "_frozen_prefix.jsonl"), values)
    write_json(a.out / "zero_parity.json", zero)
    control = a.out / "descriptor_offsets"
    control.mkdir()
    offsets = fit_offsets(tasks, features, prepared, indices, control)
    _, _, control_predictions = evaluate(tasks, features, prepared, indices, offset_scorer(features, offsets))
    for task, values in control_predictions.items():
        write(control / (task + "_predictions.jsonl"), values)
    reloaded = json.loads((control / "offsets.json").read_text())
    _, _, repeated = evaluate(tasks, features, prepared, indices, offset_scorer(features, reloaded))
    write_json(control / "reload_parity.json",
               {t: parity(control_predictions[t], v) for t, v in repeated.items()})
    freeze(control)
    predictions = {"frozen_prefix": baseline, "descriptor_offsets": control_predictions}
    configs, performance = {}, {}
    for arm in ARMS:
        predictions[arm], configs[arm], performance[arm] = run_arm(
            arm, a, tasks, features, prepared, indices, batches, provenance)
    if len({v["initial_trainable_sha256"] for v in configs.values()}) != 1:
        raise ValueError("all group-readout arms must share one exact initialization")
    for arm in ARMS:
        initial = json.loads((a.out / arm / "training_log.json").read_text())[0]
        if initial["validation"] != base_reports or initial["step"] != 0:
            raise ValueError("step zero must preserve the original frozen policy")
    result, systems = comparisons(tasks, predictions, prior)
    for task, values in systems.items():
        for name, entries in values.items():
            write(a.out / "comparison_predictions" / task / (name + ".jsonl"), entries)
    write_json(a.out / "comparison.json", {"tasks": result, "performance": performance,
        "descriptor_offset_seconds": offsets["seconds"], "original_corpus_holdout_read": False,
        "confirmation_read": False, "claims": "selected_development_only; no_new_confirmation_or_audio"})
    admission = {}
    for arm in ARMS:
        numeric = result["numeric"]["reports"][arm]["slices"]["all"]["complete_edit"]
        context = result["context"]["reports"][arm]["slices"]["all"]["complete_edit"]
        fixed = result["numeric"]["reports"][arm + "_fixes"]["slices"]["all"]["complete_edit"]
        offset = result["numeric"]["reports"]["descriptor_offsets"]["slices"]["all"]["complete_edit"]
        admission[arm] = {"raw_numeric": numeric, "context": context, "fixed_numeric": fixed,
            "descriptor_offset_numeric": offset,
            "pass_full_development_gate": not any(provenance["caps"].values())
                and numeric > max(689, offset) and context >= 1426 and fixed == 720}
    write_json(a.out / "admission.json", {"arms": admission, "confirmation_opened": False,
        "consistency_benefit_requires_separate_matched_evidence": True})
    print(json.dumps({"complete": True, "admission": admission, "scores": {t: {
        n: r["slices"]["all"]["complete_edit"] for n, r in v["reports"].items()}
        for t, v in result.items()}}), flush=True)


if __name__ == "__main__":
    main()
