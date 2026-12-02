"""Matched evidence/no-evidence ranker training on open-model proxy judgments."""
from __future__ import annotations

import argparse
import json
import os
import time
from importlib import metadata
from pathlib import Path

from shared.rng import rng_for

from .campaign import write_json
from .llm import load_jsonl, sha


def summarize(rows, picks):
    out = {}
    keys = ["all"] + sorted({r["pair"] for r in rows}) + sorted({r["level"] for r in rows})
    for key in keys:
        indices = [i for i, r in enumerate(rows) if key == "all" or key in (r["pair"], r["level"])]
        if not indices:
            continue
        answered = sum(picks[i] < len(rows[i]["cands"]) for i in indices)
        hit = sum(picks[i] in rows[i]["acceptable"] for i in indices)
        wrong = answered - hit
        n = len(indices)
        out[key] = {"n": n, "correct": hit, "wrong": wrong, "abstained": n - answered,
                        "accuracy": hit / n, "precision": hit / answered if answered else None,
                        "utility": (hit - 2 * wrong) / n,
                        "top_candidate": sum(0 in rows[i]["acceptable"] for i in indices) / n,
                        "oracle": sum(bool(rows[i]["acceptable"]) for i in indices) / n}
    return out


def evaluate(model, coder, rows, bs):
    from frontend.retrieval.ranker import infer
    predictions = infer(model, coder, rows, bs)
    return summarize(rows, [r["pick"] for r in predictions]), predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-evidence", action="store_true")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    import torch

    from frontend.retrieval.ranker import build, multiple_answer_loss, scores
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    torch.manual_seed(4)
    m = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    encoder_files = sorted(p for p in Path(m["models"]["encoder"]).iterdir()
                           if p.suffix in (".json", ".bin", ".safetensors") or p.name == "vocab.txt")
    cfg = {"encoder": m["models"]["encoder"], "encoder_origin": "public_pretrained_base_not_legacy_tagger",
               "encoder_files": {p.name: sha(p) for p in encoder_files},
               "train_sha256": sha(a.train), "validation_sha256": sha(a.validation), "evidence": not a.no_evidence,
               "rank": a.rank, "lr": a.lr, "batch_size": a.batch_size, "steps": a.steps, "eval_every": a.eval_every,
               "seed": 4, "git_sha": m["git_sha"],
               "versions": {k: metadata.version(k) for k in ("torch", "transformers", "peft")},
               "objective": "multi-positive listwise log loss with abstention", "labels": "open_model_proxy"}
    a.out.mkdir(parents=True, exist_ok=True)
    config_path = a.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != cfg:
        raise SystemExit("output directory has incompatible training configuration")
    write_json(config_path, cfg)
    if (a.out / "checkpoint.pt").exists() and not a.resume:
        raise SystemExit("checkpoint exists; use --resume to preserve completed training")
    if min(a.steps, a.eval_every, a.batch_size, a.rank) < 1:
        raise SystemExit("steps, evaluation interval, batch size and rank must be positive")
    rows, validation = load_jsonl(a.train), load_jsonl(a.validation)
    if not rows or not validation:
        raise SystemExit("nonempty training and validation required")
    if {r["id"] for r in rows} & {r["id"] for r in validation}:
        raise SystemExit("train/validation ID overlap")
    model, coder = build(cfg["encoder"], a.rank, evidence=cfg["evidence"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, a.steps // 20),
                                 max(0.0, (a.steps - s) / max(1, a.steps - a.steps // 20))))
    rng = rng_for("retrieval_ranker", "training")
    order, cursor, start_step, best = list(range(len(rows))), 0, 0, -float("inf")
    rng.shuffle(order)
    checkpoint = a.out / "checkpoint.pt"
    if a.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"], strict=False)
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        order, cursor, start_step, best = saved["order"], saved["cursor"], saved["step"], saved["best"]
        rng.setstate(saved["rng_state"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    start, losses = time.monotonic(), []
    log_path = a.out / "training_log.json"
    log = json.loads(log_path.read_text()) if a.resume and log_path.exists() else []
    model.train()
    print(json.dumps({"config": cfg, "n_train": len(rows), "n_validation": len(validation),
                          "trainable_parameters": sum(p.numel() for p in params)}), flush=True)
    for step in range(start_step + 1, a.steps + 1):
        indices = []
        while len(indices) < a.batch_size:
            take = min(a.batch_size - len(indices), len(order) - cursor)
            indices.extend(order[cursor:cursor + take])
            cursor += take
            if cursor == len(order):
                rng.shuffle(order)
                cursor = 0
        part = [rows[i] for i in indices]
        logits, target = scores(model, coder, part)
        loss = multiple_answer_loss(logits, target)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        scheduler.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if step % 50 == 0:
            print(json.dumps({"step": step, "loss": sum(losses) / len(losses), "seconds": round(time.monotonic() - start)}), flush=True)
            losses = []
        if step % a.eval_every == 0 or step == a.steps:
            report, preds = evaluate(model, coder, validation, a.batch_size)
            log.append({"step": step, "validation": report})
            print(json.dumps(log[-1]), flush=True)
            if report["all"]["utility"] > best:
                best = report["all"]["utility"]
                model.encoder.save_pretrained(a.out / "adapter")
                torch.save({"head": model.head.state_dict(), "prior_weight": model.prior_weight.detach().cpu()}, a.out / "head.pt")
                write_json(a.out / "best.json", {"step": step, "validation": report})
                with (a.out / "validation_predictions.jsonl").open("w", encoding="utf-8") as f:
                    for r in preds:
                        f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            # Store only trainable tensors, not another copy of the base model.
            saved_model = {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}
            torch.save({"model": saved_model, "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
                            "order": order, "cursor": cursor, "step": step, "best": best, "rng_state": rng.getstate(),
                            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}, checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").replace(checkpoint)
            write_json(a.out / "training_log.json", log)
    write_json(a.out / "metrics.json", {"seconds": time.monotonic() - start, "steps": a.steps,
               "peak_memory_bytes": torch.cuda.max_memory_allocated(), "trainable_parameters": sum(p.numel() for p in params),
               "total_parameters": sum(p.numel() for p in model.parameters()), "gpu": torch.cuda.get_device_name()})


if __name__ == "__main__":
    main()
