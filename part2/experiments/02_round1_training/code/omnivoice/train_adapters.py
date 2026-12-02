"""Joint LoRA + per-language deep soft prompts on OmniVoice 0.2.1 (Track A); prompts only with "use_lora": false.

Upstream model loader and data pipeline (omnivoice.training.builder); our sample processor inserts the language
prompt (train/omnivoice/prompts.py). One adapter set for hi / ta / en: a shared LoRA on the Qwen3 backbone and one
deep prompt per language. Single GPU.

  python train/omnivoice/train_adapters.py --config train/configs/a_full.json [--steps N] [--output_dir D]
         [--data_config F] [--resume CKPT] [--check_init] [--max_minutes M] [--probe_batch_tokens 8192,16384,...]

--check_init   asserts that with the prompts disabled the LoRA model equals the base model at step 0
--probe_batch_tokens  measures audio-tokens/s and peak memory for each batch size (20 steps each) and exits
Config "prompt_weight_decay" (default 0): AdamW decoupled decay on the prompts (round 1: none, norm grew 16 -> 134).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import omnivoice.training.builder as builder  # noqa: E402
from omnivoice.data.processor import OmniVoiceSampleProcessor  # noqa: E402
from omnivoice.training.config import TrainingConfig  # noqa: E402

from common import MODELS  # noqa: E402
from train.omnivoice.prompts import LanguagePrompts, install, make_processor_class  # noqa: E402

OMNIVOICE = str(MODELS / "omnivoice")


def load_config(path, overrides):
    raw = json.loads(Path(path).read_text())
    raw.update({k: v for k, v in overrides.items() if v is not None})
    cfg = TrainingConfig.from_json(path)
    for k, v in raw.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg, raw


def save(out_dir, step, model, prompts, optimizer, scheduler, raw):
    d = Path(out_dir) / f"checkpoint-{step}"
    d.mkdir(parents=True, exist_ok=True)
    if raw.get("use_lora", True):
        model.llm.save_pretrained(str(d / "adapter"))
    if prompts is not None:
        prompts.save(d / "prompts")
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": step},
               d / "trainer_state.pt")
    (d / "train_config.json").write_text(json.dumps(raw, indent=2))
    print(f"saved {d}", flush=True)


def build(cfg, raw):
    proc_cls = make_processor_class(OmniVoiceSampleProcessor)
    builder.OmniVoiceSampleProcessor = proc_cls
    model, tokenizer = builder.build_model_and_tokenizer(cfg)
    if getattr(model, "text_tokenizer", None) is None:   # set by from_pretrained at inference, not by the builder
        model.text_tokenizer = tokenizer
    prompts = None
    if raw.get("use_prompts", True):
        prompts = LanguagePrompts.create(model, raw["prompt_langs"], raw["prompt_tokens"], seed=cfg.seed)
        proc_cls.placeholders = {lang: prompts.placeholder_ids(lang) for lang in prompts.langs}
    train_loader, _ = builder.build_dataloaders(cfg, tokenizer)

    model.requires_grad_(False)
    if raw.get("use_lora", True):
        from peft import LoraConfig, get_peft_model
        model.llm = get_peft_model(model.llm, LoraConfig(
            r=raw["lora_r"], lora_alpha=raw["lora_alpha"], lora_dropout=raw["lora_dropout"],
            target_modules=raw["lora_targets"], bias="none"))
    if prompts is not None:
        install(model, prompts)
        prompts.requires_grad_(True)
    return model, prompts, train_loader


def param_groups(model, prompts, raw, cfg):
    lora = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    groups = [{"params": lora, "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay}] if lora else []
    if prompts is not None:
        groups.append({"params": [prompts.P], "lr": raw["prompt_lr"], "weight_decay": raw.get("prompt_weight_decay", 0.0)})
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--output_dir")
    ap.add_argument("--data_config")
    ap.add_argument("--batch_tokens", type=int)
    ap.add_argument("--save_every", type=int)
    ap.add_argument("--log_every", type=int)
    ap.add_argument("--resume")
    ap.add_argument("--check_init", action="store_true")
    ap.add_argument("--max_minutes", type=float, default=0)
    ap.add_argument("--probe_batch_tokens", default="")
    a = ap.parse_args()
    cfg, raw = load_config(a.config, {"steps": a.steps, "output_dir": a.output_dir, "data_config": a.data_config,
                                      "batch_tokens": a.batch_tokens, "save_every": a.save_every,
                                      "log_every": a.log_every})
    cfg.init_from_checkpoint = OMNIVOICE
    os.makedirs(cfg.output_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    if a.probe_batch_tokens:
        probe(cfg, raw, [int(x) for x in a.probe_batch_tokens.replace(":", ",").split(",")])
        return

    model, prompts, train_loader = build(cfg, raw)
    model.to(dev).train()
    if prompts is not None:
        prompts.to(dev)
    groups = param_groups(model, prompts, raw, cfg)
    params = [p for g in groups for p in g["params"]]
    n_lora = sum(p.numel() for p in groups[0]["params"]) if raw.get("use_lora", True) else 0
    print(f"trainable: LoRA {n_lora / 1e6:.2f} M, prompts "
          f"{prompts.P.numel() / 1e6 if prompts is not None else 0:.2f} M", flush=True)

    from transformers import get_cosine_schedule_with_warmup
    optimizer = torch.optim.AdamW(groups)
    scheduler = get_cosine_schedule_with_warmup(optimizer, cfg.warmup_steps, cfg.steps)
    step = 0
    if a.resume:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        if raw.get("use_lora", True):
            set_peft_model_state_dict(model.llm, load_file(os.path.join(a.resume, "adapter",
                                                                        "adapter_model.safetensors")))
        if prompts is not None:
            prompts.P.data.copy_(torch.load(os.path.join(a.resume, "prompts", "prompts.pt"))["P"].to(dev))
        st = torch.load(os.path.join(a.resume, "trainer_state.pt"))
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        step = st["step"]
        print(f"resumed from {a.resume} at step {step} (data order is not restored)", flush=True)

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(os.path.join(cfg.output_dir, "tb"))
    log_f = open(os.path.join(cfg.output_dir, "train_log.jsonl"), "a")
    acc = {"loss": 0.0, "n": 0, "tokens": 0, "wait": 0.0}
    t_log = t_start = time.time()
    it = iter(train_loader)
    epoch = 0
    while step < cfg.steps:
        t0 = time.time()
        try:
            batch = next(it)
        except StopIteration:
            epoch += 1
            train_loader.dataset.set_epoch(epoch)
            it = iter(train_loader)
            batch = next(it)
        acc["wait"] += time.time() - t0
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}

        if a.check_init and step == 0:
            with torch.no_grad():
                if prompts is not None:
                    prompts.enabled = False
                lo = model(**batch).logits.float()
                ctx = model.llm.disable_adapter() if raw.get("use_lora", True) else torch.no_grad()
                with ctx:
                    lb = model(**batch).logits.float()
                if prompts is not None:
                    prompts.enabled = True
            diff = (lo - lb).abs().max().item()
            print(f"check_init: max |logits(LoRA, prompts off) - logits(base)| = {diff:.2e}", flush=True)
            assert diff < 1e-4, "LoRA is not a no-op at init"
            n_vp = int(sum(m.sum().item() for _, m, _ in prompts.locate(batch["input_ids"], batch["audio_mask"])))\
                if prompts is not None else 0
            print(f"check_init: {n_vp} virtual-prompt positions in the first batch", flush=True)
            assert prompts is None or n_vp > 0, "no prompt positions found in the batch"

        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        loss = out.loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm).item()
        optimizer.step()
        scheduler.step()
        step += 1
        acc["loss"] += loss.item()
        acc["n"] += 1
        acc["tokens"] += int(batch["audio_mask"].sum().item())

        if step % raw["log_every"] == 0 or step == 1:
            el = time.time() - t_log
            rec = {"step": step, "epoch": epoch, "lr": scheduler.get_last_lr()[0],
                   "prompt_lr": scheduler.get_last_lr()[-1], "audio_loss": acc["loss"] / acc["n"],
                   "grad_norm": gnorm, "steps_per_s": acc["n"] / el, "audio_tokens_per_s": acc["tokens"] / el,
                   "loader_wait_frac": acc["wait"] / el, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                   "elapsed_h": (time.time() - t_start) / 3600}
            if prompts is not None:
                rec["prompt_norm"] = prompts.P.detach().norm().item()
            print(json.dumps(rec), flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            for k, v in rec.items():
                if k != "step":
                    tb.add_scalar(f"train/{k}", v, step)
            if not math.isfinite(rec["audio_loss"]):
                raise RuntimeError(f"loss diverged at step {step}")
            acc = {k: 0 for k in acc}
            t_log = time.time()

        out_of_time = a.max_minutes and (time.time() - t_start) > a.max_minutes * 60
        if step % raw["save_every"] == 0 or step == cfg.steps or out_of_time:
            save(cfg.output_dir, step, model, prompts, optimizer, scheduler, raw)
        if out_of_time and step < cfg.steps:
            print(f"time budget reached at step {step}; resume from checkpoint-{step}", flush=True)
            break

    tb.close()
    log_f.close()
    with open(os.path.join(cfg.output_dir, "run_info.jsonl"), "a") as f:
        f.write(json.dumps({"resumed_from": a.resume, "end_step": step, "wall_h": (time.time() - t_start) / 3600,
                            "gpu": torch.cuda.get_device_name(0),
                            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}) + "\n")


def probe(cfg, raw, sizes, n=20):
    """Throughput (audio tokens/s) and peak memory per batch size; picks the knee (last size with >= 10 % gain)."""
    rows = []
    for bt in sizes:
        cfg.batch_tokens = bt
        model, prompts, loader = build(cfg, raw)
        model.cuda().train()
        if prompts is not None:
            prompts.cuda()
        groups = param_groups(model, prompts, raw, cfg)
        opt = torch.optim.AdamW(groups)
        torch.cuda.reset_peak_memory_stats()
        it = iter(loader)
        tok, t0 = 0, None
        for i in range(n + 3):
            if i == 3:
                torch.cuda.synchronize()
                t0, tok = time.time(), 0
            batch = {k: v.cuda() for k, v in next(it).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tok += int(batch["audio_mask"].sum().item())
        torch.cuda.synchronize()
        rows.append({"batch_tokens": bt, "audio_tokens_per_s": tok / (time.time() - t0),
                     "steps_per_s": n / (time.time() - t0), "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9})
        print(json.dumps(rows[-1]), flush=True)
        del model, prompts, loader, opt
        torch.cuda.empty_cache()
    best = rows[0]
    for r in rows[1:]:
        if r["audio_tokens_per_s"] > 1.10 * best["audio_tokens_per_s"] and r["peak_mem_gb"] < 70:
            best = r
    print("knee:", json.dumps(best), flush=True)
    Path(cfg.output_dir, "batch_probe.json").write_text(json.dumps({"rows": rows, "knee": best}, indent=1))


if __name__ == "__main__":
    main()
