"""Run original, augmented and consistency arms with matched initial states."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.report import (
    baseline,
    paired_interval,
    prediction,
    report,
)
from frontend.editor.facts import transform_operation, transform_record
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.rng import rng_for

ARMS = ("original", "augmentation", "consistency")


def dataset_identity(training, validation):
    versions = {r["provenance"]["spec"] for p in training+validation for r in (p["original"], p["mutation"])}
    if len(versions) != 1 or not next(iter(versions), ""):
        raise ValueError("one explicit dataset construction version required")
    return versions.pop()


def capped(pairs, maximum):
    if any("cluster_id" in p for p in pairs):
        from dataset_generation.data.pronunciation_editor.context_order import grouped
        parents = grouped(pairs)
        if not maximum:
            return pairs
        cells = defaultdict(list)
        for key, views in parents.items():
            row = views[0]["original"]
            cells[(row["lang"], row["kind"])].append(key)
        selected = set()
        for cell, keys in sorted(cells.items()):
            keys = sorted(keys)
            rng_for("editor_order_compat_cap", *cell).shuffle(keys)
            selected.update(keys[:maximum])
        return [p for p in pairs if p["cluster_id"] in selected]
    if not maximum:
        return pairs
    groups = defaultdict(list)
    for pair in pairs:
        row = pair["original"]
        groups[(row["lang"], row["kind"])].append(pair)
    result = []
    for group, rows in sorted(groups.items()):
        ordered = sorted(rows, key=lambda p: p["id"])
        rng_for("editor_compat_cap", *group).shuffle(ordered)
        result.extend(ordered[:maximum])
    return result


def validate_inputs(training, validation):
    all_ids, row_ids, stems = set(), set(), []
    for split, pairs in [("train", training), ("validation", validation)]:
        if not pairs:
            raise ValueError("nonempty training and validation pairs required")
        seen_stems = set()
        for p in pairs:
            if p["id"] in all_ids:
                raise ValueError("duplicated family or split leakage")
            all_ids.add(p["id"])
            a, b = p["original"], p["mutation"]
            if (a["split"] != split or b["split"] != split or a["family_id"] != p["id"]
                    or b["family_id"] != p["id"] or a["stem_id"] != b["stem_id"]
                    or a["lang"] != b["lang"] or a["kind"] != b["kind"]):
                raise ValueError("pair/split provenance mismatch")
            for row in (a, b):
                if row["id"] in row_ids:
                    raise ValueError("duplicate counterfactual row ID")
                row_ids.add(row["id"])
            if a["provenance"]["model_judge"] or b["provenance"]["model_judge"]:
                raise ValueError("this ablation requires mechanical supervision")
            if (transform_record(a["target_fact"], p["relation"]) != b["target_fact"]
                    or transform_operation(a["target_operation"], p["relation"]) != b["target_operation"]):
                raise ValueError("counterfactual relation contradicts its absolute targets")
            if p["relation"]["kind"] != "context":
                outside = lambda r: (r["text"][:r["target_span"][0]], r["text"][r["target_span"][1]:])
                if outside(a) != outside(b):
                    raise ValueError("numerical mutation changed surrounding content")
            seen_stems.add(a["stem_id"])
        stems.append(seen_stems)
    if stems[0] & stems[1]:
        raise ValueError("numerical stem leakage across splits")


def schedule(n, steps, batch_pairs):
    rng = rng_for("editor_matched_schedule")
    order, at, batches = list(range(n)), 0, []
    rng.shuffle(order)
    for _ in range(steps):
        batch = []
        while len(batch) < batch_pairs:
            count = min(batch_pairs-len(batch), n-at)
            batch.extend(order[at:at+count]); at += count
            if at == n:
                rng.shuffle(order); at = 0
        batches.append(batch)
    return batches


def state_hash(model):
    digest = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            digest.update(name.encode()); digest.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate(model, coder, pairs, cache, batch_size):
    import torch

    from frontend.editor.model import scores
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    predictions = []
    model.eval()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        for at in range(0, len(rows), batch_size):
            part = rows[at:at+batch_size]
            logits = scores(model, coder, [cache[r["id"]] for r in part])
            for row, sc in zip(part, logits):
                if not torch.isfinite(sc).all():
                    raise RuntimeError("nonfinite editor scores")
                pick = int(sc.argmax())
                predictions.append(dict(prediction(row, cache[row["id"]]["plans"][pick]),
                                        logits=sc.tolist(), pick=pick))
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    result = report(pairs, predictions)
    result["inference"] = {"seconds": elapsed, "rows": len(rows), "batch_size": batch_size,
                               "includes_python_execution": True, "audio_latency": False}
    model.train()
    return result, predictions


def run_arm(arm, args, training, validation, batches, encoder, provenance):
    import torch

    from frontend.editor.model import acceptable, consistency_loss, scores, text_loss
    if args.context_attention:
        from frontend.editor.context_model import build, heads
    else:
        from frontend.editor.model import build, heads
    out = args.out/arm
    out.mkdir()
    torch.manual_seed(4)
    torch.cuda.manual_seed_all(4)
    model, coder = build(encoder, rank=args.rank)
    if args.mask_number:
        from frontend.editor.value_mask import mask_coder
        coder = mask_coder(coder)
    initial = state_hash(model)
    all_rows = [r for p in training+validation for r in (p["original"], p["mutation"])]
    cache = {r["id"]: coder.prepare(r) for r in all_rows}
    targets = {r["id"]: acceptable(r, cache[r["id"]]["plans"]) for r in all_rows}
    if any(not t for t in targets.values()):
        raise ValueError("some constructed targets are outside the source lattice")
    evidence = {}
    if args.grounding_weight:
        from frontend.editor.context_model import scores_and_attention

        from .grounding import POLICY, evidence_positions, grounding_loss
        # No validation evidence is constructed or used in optimization.
        evidence = {r["id"]: evidence_positions(r, coder.tokenizer, cache[r["id"]])
                    for pair in training for r in (pair["original"], pair["mutation"])}
    cfg = dict(provenance, arm=arm, rank=args.rank, lr=args.lr, steps=args.steps,
               context_attention=args.context_attention,
               mask_number=args.mask_number,
               grounding_weight=args.grounding_weight,
               grounding_policy=POLICY if args.grounding_weight else None,
               batch_pairs=args.batch_pairs, eval_every=args.eval_every, seed=4,
               train_pairs=len(training), validation_pairs=len(validation),
               consistency_weight=args.consistency_weight if arm == "consistency" else 0.,
               initial_trainable_sha256=initial, encoder_origin="public_base_not_legacy_tagger",
               supervised_rows_per_step=2*args.batch_pairs,
               original_arm_second_slot="duplicate_original" if arm == "original" else "counterfactual",
               features=("language_and_full_source_with_numeral_masked; original_source_group_pointers"
                         if args.mask_number else "language_and_full_source_only; source_group_pointers"),
               attention_implementation="eager", deterministic_algorithms=True,
               selection="complete_edit_accuracy; earliest_checkpoint_on_tie",
               loss="multi_positive_edit_CE + weight*(fact_JS+operation_JS)/2"
                    + (" + grounding_weight*asserted_role_mass_NLL" if args.grounding_weight else ""))
    write_json(out/"config.json", cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    warmup = max(1, args.steps//20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step+1)/warmup, max(0., (args.steps-step)/max(1, args.steps-warmup))))
    best, log, accumulated = -1., [], []
    model.train(); optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    start = time.perf_counter()
    for step, indices in enumerate(batches, 1):
        selected = [training[i] for i in indices]
        rows = [r for p in selected for r in (p["original"], p["original"] if arm == "original" else p["mutation"])]
        prepared = [cache[r["id"]] for r in rows]
        if args.grounding_weight:
            logits, attention, allowed = scores_and_attention(model, coder, prepared)
            grounded = grounding_loss(attention, allowed, [targets[r["id"]] for r in rows],
                                      [evidence[r["id"]] for r in rows])
        else:
            logits = scores(model, coder, prepared)
            grounded = torch.tensor(0., device="cuda")
        supervised = text_loss(logits, [targets[r["id"]] for r in rows])
        fc = oc = torch.tensor(0., device="cuda")
        if arm == "consistency":
            fc, oc = consistency_loss(logits, prepared, selected)
        loss = supervised+cfg["consistency_weight"]*(fc+oc)/2+args.grounding_weight*grounded
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite editor loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        accumulated.append([float(v.detach()) for v in (loss, supervised, fc, oc, grounded)])
        if step % 50 == 0 or step == args.steps:
            item = {"arm": arm, "step": step,
                        "loss_names": ["total", "edit_CE", "fact_JS", "operation_JS", "role_mass_NLL"],
                        "mean_losses": [sum(v[i] for v in accumulated)/len(accumulated) for i in range(5)]}
            print(json.dumps(item), flush=True)
            log.append(item); accumulated = []
        if step % args.eval_every == 0 or step == args.steps:
            metrics, predictions = evaluate(model, coder, validation, cache, 2*args.batch_pairs)
            accuracy = metrics["slices"]["all"]["accuracy"]
            log.append({"step": step, "validation": metrics})
            print(json.dumps({"arm": arm, "step": step, "validation": metrics["slices"]["all"], "pairs": metrics["pairs"]}), flush=True)
            if accuracy > best:
                best = accuracy
                model.encoder.save_pretrained(out/"adapter")
                torch.save(heads(model), out/"heads.pt")
                write_json(out/"best.json", {"step": step, "report": metrics})
                # Best checkpoint is intentionally replaceable until its freeze.
                path = out/"validation_predictions.jsonl"
                path.write_text("".join(json.dumps(p, ensure_ascii=False, sort_keys=True)+"\n" for p in predictions))
            write_json(out/"training_log.json", log)
    torch.cuda.synchronize()
    metrics = {"seconds": time.perf_counter()-start, "peak_memory_bytes": torch.cuda.max_memory_allocated(),
                   "trainable_parameters": sum(p.numel() for p in params), "total_parameters": sum(p.numel() for p in model.parameters()),
                   "gpu": torch.cuda.get_device_name(), "steps": args.steps}
    write_json(out/"metrics.json", metrics)
    files = [out/"config.json", out/"best.json", out/"heads.pt", *sorted((out/"adapter").glob("*"))]
    write_json(out/"freeze.json", {"files": {str(p.relative_to(out)): sha(p) for p in files if p.is_file()},
                                       "validation_predictions_sha256": sha(out/"validation_predictions.jsonl")})
    del model, optimizer, scheduler, params
    gc.collect(); torch.cuda.empty_cache()
    return read(out/"validation_predictions.jsonl"), cfg, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-pairs", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--consistency-weight", type=float, default=.5)
    p.add_argument("--context-attention", action="store_true", help="fixed 128-dimensional source-context readout ablation")
    p.add_argument("--grounding-weight", type=float, default=0.,
                   help="training-only constructed role supervision; requires context attention")
    p.add_argument("--mask-number", action="store_true", help="hide the numeral from encoding; retain exact source execution")
    p.add_argument("--cap-train-per-cell", type=int, default=0)
    p.add_argument("--cap-validation-per-cell", type=int, default=0)
    a = p.parse_args()
    if (not all(math.isfinite(x) for x in (a.lr, a.consistency_weight, a.grounding_weight))
            or min(a.steps, a.batch_pairs, a.eval_every, a.rank) < 1 or a.lr <= 0
            or a.consistency_weight < 0 or a.grounding_weight < 0):
        p.error("finite positive optimizer sizes/rate and nonnegative loss weights required")
    if a.grounding_weight and not a.context_attention:
        p.error("role grounding requires the explicit context-attention architecture")
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("new immutable output directory required")
    a.out.mkdir(parents=True, exist_ok=True)
    training, validation = read(a.train), read(a.validation)
    validate_inputs(training, validation)
    dataset = dataset_identity(training, validation)
    training, validation = capped(training, a.cap_train_per_cell), capped(validation, a.cap_validation_per_cell)
    batches = schedule(len(training), a.steps, a.batch_pairs)
    batch_hash = hashlib.sha256(json.dumps(batches).encode()).hexdigest()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA device required")
    torch.use_deterministic_algorithms(True)
    m = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    encoder = Path(m["models"]["encoder"])
    files = [x for x in encoder.iterdir() if x.suffix in (".json", ".bin", ".safetensors") or x.name == "vocab.txt"]
    provenance = {"git_sha": m["git_sha"], "train_sha256": sha(a.train), "validation_sha256": sha(a.validation),
                      "encoder": str(encoder), "encoder_files": {x.name: sha(x) for x in sorted(files)},
                      "schedule_sha256": batch_hash, "dataset": dataset,
                      "versions": {k: metadata.version(k) for k in ("torch", "transformers", "peft")},
                      "caps": {"train_per_cell": a.cap_train_per_cell, "validation_per_cell": a.cap_validation_per_cell}}
    if any("cluster_id" in p for p in training+validation):
        provenance["cap_unit"] = "parent_family_with_both_order_views"
    write_json(a.out/"experiment.json", dict(provenance, arms=ARMS, confirmation_read=False))
    predictions = {"rule_current": baseline(validation, fixes=False), "rule_fixes": baseline(validation)}
    for name, values in predictions.items():
        write(a.out/(name+".jsonl"), values)
    initial = None
    configs, performance = {}, {}
    for arm in ARMS:
        predictions[arm], configs[arm], performance[arm] = run_arm(arm, a, training, validation, batches, encoder, provenance)
        value = configs[arm]["initial_trainable_sha256"]
        if initial is not None and initial != value:
            raise RuntimeError("unmatched initialization; quarantine ablation")
        initial = value
    interval = paired_interval
    if any("cluster_id" in p for p in validation):
        from eval.experiments.pronunciation_editor.order_report import (
            paired_interval as interval,
        )
    comparisons = {f"{x}_minus_{y}": interval(validation, predictions[x], predictions[y]) for x, y in
                   [("original", "rule_fixes"), ("augmentation", "original"),
                    ("consistency", "augmentation"), ("consistency", "rule_fixes")]}
    result = {"reports": {k: report(validation, v) for k, v in predictions.items()}, "contrasts": comparisons,
                  "initial_trainable_sha256": initial, "schedule_sha256": batch_hash, "performance": performance,
                  "claims": "synthetic numerical validation; no natural-reply, lexical-pronunciation or audio claim"}
    write_json(a.out/"comparison.json", result)
    print(json.dumps({"complete": True, "contrasts": comparisons}), flush=True)


if __name__ == "__main__":
    main()
