"""LoRA + per-language deep soft prompts on OmniVoice 0.2.1, optionally with the token-domain GOP loss (OmniVoice
environment, 1 GPU).

  python -m src.training.omnivoice.train_adapters --config src/training/configs/a_gop.json [--resume CKPT]
         [--steps N] [--check_init] [--max_minutes M] [--probe_batch_tokens 8192,16384,...]

Upstream model loader and data pipeline (omnivoice.training.builder); our sample processor inserts the language
prompt (include.omnivoice_prompts). One adapter set for hi / ta / en / bho: a shared LoRA on the Qwen3
backbone and one deep prompt per language.
Config paths may use {WORK} (= <P2_WORK_DIR>/training), {REPO} and {LARGE} (= P2_LARGE_DIR) placeholders.
"init_from"   start from a checkpoint's WEIGHTS only (LoRA adapter + soft prompts), fresh optimizer and LR schedule;
              prompt rows copied by language name (a language not in the checkpoint keeps its fresh init).
--resume      continue a run (weights, optimizer, scheduler, step; the data order is not restored).
--check_init  asserts that with the prompts disabled the LoRA model equals the base model at step 0.
"prompt_weight_decay": AdamW decoupled decay on the prompts.
"gop": {"weight": w, "start": step, "k_letters": 6, "n_rivals": 4, "recognizer": dir} adds the token-domain GOP loss
(src.training.gop.gop_loss) with the frozen recogniser (default <P2_LARGE_DIR>/weights/gop_recognizer); "audio_loss" in the log
stays the cross-entropy alone.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

import omnivoice.training.builder as builder
from omnivoice.data.processor import OmniVoiceSampleProcessor
from omnivoice.training.config import TrainingConfig

from include.seeding import seed_everything
from src.training import settings as S
from include.omnivoice_prompts import LanguagePrompts, install, make_processor_class

OMNIVOICE = str(S.MODEL["omnivoice"])


def expand(v):
    """{WORK} / {REPO} / {LARGE} placeholders in config strings."""
    if isinstance(v, str):
        return v.replace("{WORK}", str(S.TRAINING)).replace("{REPO}", str(S.REPO)).replace("{LARGE}", str(S.LARGE_DIR))
    if isinstance(v, dict):
        return {k: expand(x) for k, x in v.items()}
    return v


def load_config(path, overrides):
    raw = {k: expand(v) for k, v in json.loads(Path(path).read_text()).items()}
    raw.update({k: v for k, v in overrides.items() if v is not None})
    tmp = Path(raw["output_dir"]) / "resolved_config.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(raw, indent=1))
    cfg = TrainingConfig.from_json(str(tmp))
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
    if raw.get("gop"):                                      # the letters travel with each sample
        from src.training.gop.gop_loss import patch_data_pipeline
        from src.training.gop.token_asr import Vocab
        rec = Path(raw["gop"].get("recognizer") or S.GOP_RECOGNIZER)
        patch_data_pipeline(builder, Vocab.load(rec / "vocab.json").chars)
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--output-dir", "--output_dir")
    ap.add_argument("--data-config", "--data_config")
    ap.add_argument("--batch-tokens", "--batch_tokens", type=int)
    ap.add_argument("--save-every", "--save_every", type=int)
    ap.add_argument("--log-every", "--log_every", type=int)
    ap.add_argument("--resume")
    ap.add_argument("--init-from", "--init_from")
    ap.add_argument("--check-init", "--check_init", action="store_true")
    ap.add_argument("--max-minutes", "--max_minutes", type=float, default=0)
    ap.add_argument("--probe-batch-tokens", "--probe_batch_tokens", default="")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's seed (42)")
    a = ap.parse_args()
    cfg, raw = load_config(a.config, {"steps": a.steps, "output_dir": a.output_dir, "data_config": a.data_config,
                                      "batch_tokens": a.batch_tokens, "save_every": a.save_every,
                                      "log_every": a.log_every, "seed": a.seed})
    cfg.init_from_checkpoint = OMNIVOICE
    os.makedirs(cfg.output_dir, exist_ok=True)
    seed_everything(cfg.seed)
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
    init_from = a.init_from or raw.get("init_from")
    if init_from and not a.resume:
        init_weights(init_from, model, prompts, raw, dev)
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

    gop_fn, gcfg = None, raw.get("gop")
    if gcfg:
        from src.training.gop.gop_loss import GopLoss
        from src.training.gop.token_asr import load_frozen
        asr, gvocab = load_frozen(dev, gcfg.get("recognizer") or S.GOP_RECOGNIZER)
        gop_fn = GopLoss(asr, gvocab, model.config.audio_mask_id, gcfg.get("k_letters", 6), gcfg.get("n_rivals", 4),
                         seed=cfg.seed)
        print(f"GOP loss on: weight {gcfg['weight']}, from step {gcfg['start']}, recogniser vocab {len(gvocab)}",
              flush=True)
    gacc = {"n": 0, "loss": 0.0, "ctc": 0.0, "rival": 0.0, "score": 0.0, "samples": 0}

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

        gb = {k: batch.pop(k) for k in ("gop_targets", "gop_lens") if k in batch}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        loss = out.loss
        audio_loss = loss.item()
        if gop_fn is not None and step >= gcfg["start"]:
            gl, gs = gop_fn({**batch, **gb}, out.logits)
            if gl is not None:
                loss = loss + gcfg["weight"] * gl
                gacc["n"] += 1
                gacc["loss"] += gl.item()
                gacc["ctc"] += gs["gop_ctc"]
                gacc["rival"] += gs["gop_rival"]
                gacc["score"] += gs["gop_score"] if gs["gop_score"] == gs["gop_score"] else 0.0
                gacc["samples"] += gs["gop_n"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm).item()
        optimizer.step()
        scheduler.step()
        step += 1
        acc["loss"] += audio_loss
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
            if gacc["n"]:
                rec.update(gop_loss=gacc["loss"] / gacc["n"], gop_ctc=gacc["ctc"] / gacc["n"],
                           gop_rival=gacc["rival"] / gacc["n"], gop_score=gacc["score"] / gacc["n"],
                           gop_samples_per_step=gacc["samples"] / gacc["n"])
                gacc = {k: 0 for k in gacc}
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
        f.write(json.dumps({"resumed_from": a.resume, "init_from": init_from, "end_step": step, "wall_h": (time.time() - t_start) / 3600,
                            "gpu": torch.cuda.get_device_name(0),
                            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}) + "\n")


def init_weights(ckpt, model, prompts, raw, dev):
    """Weights only from a checkpoint dir (adapter/, prompts/); prompt rows matched by language name."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    ckpt = Path(ckpt)
    if raw.get("use_lora", True):
        sd = load_file(str(ckpt / "adapter" / "adapter_model.safetensors"))
        res = set_peft_model_state_dict(model.llm, sd)
        unexpected = list(getattr(res, "unexpected_keys", []) or [])
        assert not unexpected, f"adapter keys not in the model: {unexpected[:5]}"
        nb = sum(p.detach().float().norm().item() for n, p in model.named_parameters() if "lora_B" in n)
        print(f"init_from {ckpt}: LoRA loaded ({len(sd)} tensors, sum |lora_B| = {nb:.2f}; 0 would mean not loaded)",
              flush=True)
        assert nb > 0, "LoRA B matrices are zero after loading"
    if prompts is not None:
        meta = json.loads((ckpt / "prompts" / "prompts.json").read_text())
        P0 = torch.load(ckpt / "prompts" / "prompts.pt", map_location="cpu")["P"]
        assert P0.shape[1:] == prompts.P.shape[1:], f"prompt shape {tuple(P0.shape)} vs {tuple(prompts.P.shape)}"
        copied, fresh = [], []
        with torch.no_grad():
            for lang in prompts.langs:
                if lang in meta["langs"]:
                    prompts.P[prompts.langs.index(lang)].copy_(P0[meta["langs"].index(lang)].to(prompts.P.device))
                    copied.append(lang)
                else:
                    fresh.append(lang)
        norms = {lang: round(prompts.P[i].norm().item(), 2) for i, lang in enumerate(prompts.langs)}
        print(f"init_from {ckpt}: prompts copied {copied}, fresh {fresh}; norms {norms}", flush=True)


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
