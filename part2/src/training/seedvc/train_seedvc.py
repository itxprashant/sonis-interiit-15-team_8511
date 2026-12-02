"""Fine-tune Seed-VC v1 (Seed-VC environment, 1 GPU). One YAML config per run (src/training/configs/b_*.yml):

  python -m src.training.seedvc.train_seedvc --config src/training/configs/b_ws_cbt.yml [--resume <ckpt-N.pt>]
  python -m src.training.seedvc.train_seedvc --config ... --bench 8,16,24,32     throughput / peak memory, then exit

The config's `run` block names the run folder (<work>/training/<system>/runs/<name>), the init checkpoint (weights +
EMA only, fresh optimizer and schedule), the training manifests ('path[:repeat]', comma-separated) and an optional
clean map (round 4: processed audio). Paths may use {WORK} (= <P2_WORK_DIR>/training) and {SEEDVC} placeholders.

Objective (upstream train.py): conditional flow matching on 80-band 22.05 kHz mel. The source is timbre-perturbed
by the OpenVoice V2 tone converter towards a random speaker embedding from se_db.pt; content features of the
perturbed audio (S_alt) condition the target region, features of the original (S_ori) the prompt region.
Change: with p = cross_prob, the sample is [another clip of the same speaker | target]: prompt = the reference
part, CAM++ style vector from the reference part only, loss on the target part (the inference layout).
Otherwise upstream's same-utterance random prefix (10 % no prompt), style from the whole clip.
Trainable: DiT (cfm) + length regulator. Frozen: content encoder, CAM++, OpenVoice. EMA of the trainable weights.
Outputs: ckpt-<step>.pt (full state), ema-<step>.pth (inference weights, upstream 'net' format), train_log.jsonl,
run_info.jsonl.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torchaudio
import yaml

from include.seeding import seed_everything
from src.training import settings as S

sys.path.insert(0, str(S.SEEDVC_CODE))
from modules.audio import mel_spectrogram  # noqa: E402
from modules.commons import build_model, recursive_munch  # noqa: E402

from include import seedvc_content as content  # noqa: E402
from src.training.seedvc.data import SR, ParquetClips, collate, load_manifests  # noqa: E402

PRETRAINED = S.SEEDVC_PRETRAINED
OPENVOICE = S.OPENVOICE
SE_DB = S.SEEDVC_SE_DB
CAMPPLUS = S.CAMPPLUS


def expand(v):
    """{WORK} / {SEEDVC} placeholders in config strings."""
    return str(v).replace("{WORK}", str(S.TRAINING)).replace("{SEEDVC}", str(S.SEEDVC_CODE))


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load((S.SEEDVC_CODE / cfg["base_config"]).read_text())
    for k, v in (cfg.get("model_overrides") or {}).items():          # dotted keys, e.g. length_regulator.in_channels
        d = base["model_params"]
        *head, last = k.split(".")
        for h in head:
            d = d[h]
        d[last] = v
    base["train"] = cfg["train"]
    base["run"] = {k: (expand(v) if v else v) for k, v in (cfg.get("run") or {}).items()}
    return base


def build_dit(cfg, content_dim, device):
    mp = copy.deepcopy(cfg["model_params"])
    mp["length_regulator"]["in_channels"] = content_dim
    model = build_model(recursive_munch(mp), stage="DiT")
    state = torch.load(PRETRAINED, map_location="cpu")["net"]
    for key in model:
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in state[key].items()}
        own = model[key].state_dict()
        ok = {k: v for k, v in sd.items() if k in own and v.shape == own[k].shape}
        skipped = sorted(set(sd) - set(ok))
        missing = sorted(set(own) - set(ok))
        model[key].load_state_dict(ok, strict=False)
        print(f"{key}: loaded {len(ok)} tensors; skipped (shape) {skipped}; new {missing}", flush=True)
    for key in model:
        model[key].to(device)
    return model


class Frozen:
    """CAM++, OpenVoice tone converter + se_db, mel, content encoder."""

    def __init__(self, cfg, device):
        from modules.campplus.DTDNN import CAMPPlus
        from modules.openvoice.api import ToneColorConverter
        self.device = device
        self.campplus = CAMPPlus(feat_dim=80, embedding_size=192)
        self.campplus.load_state_dict(torch.load(CAMPPLUS, map_location="cpu"))
        self.campplus.eval().to(device)
        self.tc = ToneColorConverter(str(OPENVOICE / "config.json"), device=str(device))
        self.tc.load_ckpt(str(OPENVOICE / "checkpoint.pth"))
        self.tc.model.eval()
        self.se_db = torch.load(SE_DB, map_location="cpu")
        sp = cfg["preprocess_params"]["spect_params"]
        self.hop = sp.get("hop_length", 256)
        self.mel_args = {"n_fft": sp["n_fft"], "win_size": sp.get("win_length", 1024), "hop_size": self.hop,
                         "num_mels": sp.get("n_mels", 80), "sampling_rate": SR, "fmin": sp.get("fmin", 0),
                         "fmax": None if sp.get("fmax", "None") == "None" else sp["fmax"], "center": False}
        t = cfg["train"]
        self.semantic_fn, self.content_dim = content.build(t["content"], device, t.get("it_layer", -1))

    def mel(self, waves):
        return mel_spectrogram(waves, **self.mel_args)

    @torch.no_grad()
    def style(self, waves_16k, starts, ends):
        ys = []
        for b in range(waves_16k.size(0)):
            seg = waves_16k[b:b + 1, int(starts[b]):int(ends[b])]
            f = torchaudio.compliance.kaldi.fbank(seg, num_mel_bins=80, dither=0, sample_frequency=16000)
            ys.append(self.campplus((f - f.mean(0, keepdim=True)).unsqueeze(0)))
        return torch.cat(ys, 0)

    @torch.no_grad()
    def perturb(self, waves, lens):
        se = self.tc.extract_se(waves, lens)
        ref = self.se_db[torch.randint(0, len(self.se_db), (waves.size(0),))].to(self.device)
        return self.tc.convert(waves, lens, se, ref).squeeze(1)


def step_loss(model, fz, waves, lens, n_ref, rng_gen=None):
    """One forward pass; returns the CFM loss (upstream train_one_step, with the cross-utterance layout)."""
    dev = fz.device
    B = waves.size(0)
    mels = fz.mel(waves)
    tlen = (lens // fz.hop).clamp(max=mels.size(2))
    pert = fz.perturb(waves, lens)
    if pert.size(-1) < waves.size(-1):
        pert = torch.nn.functional.pad(pert, (0, waves.size(-1) - pert.size(-1)))
    pert = pert[:, :waves.size(-1)]
    w16 = torchaudio.functional.resample(waves, SR, 16000)
    p16 = torchaudio.functional.resample(pert, SR, 16000)
    l16 = (lens.float() * 16000 / SR).long()
    S_ori = fz.semantic_fn(w16, l16)
    S_alt = fz.semantic_fn(p16, l16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        alt_cond = model.length_regulator(S_alt, ylens=tlen, f0=None)[0]
        ori_cond = model.length_regulator(S_ori, ylens=tlen, f0=None)[0]
    cross = n_ref > 0
    prompt_len = (torch.rand(B, device=dev) * (tlen - 1).float()).floor().long()
    prompt_len[torch.rand(B, device=dev) < 0.1] = 0
    prompt_len = torch.where(cross, (n_ref // fz.hop).clamp(max=tlen - 1), prompt_len)
    cond = alt_cond.clone()
    for b in range(B):
        cond[b, :prompt_len[b]] = ori_cond[b, :prompt_len[b]]
    n = min(mels.size(2), cond.size(1))
    x, cond = mels[:, :, :n], cond[:, :n]
    tlen = tlen.clamp(max=n)
    # style: reference part for cross samples, whole clip otherwise (upstream)
    starts = torch.zeros(B, dtype=torch.long)
    ends = torch.where(cross.cpu(), (n_ref.cpu().float() * 16000 / SR).long(), l16.cpu())
    y = fz.style(w16, starts, ends)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = model.cfm(x, tlen, prompt_len, cond.float(), y)
    return loss.float()


def lr_lambda(warmup, total):
    def f(s):
        if s < warmup:
            return (s + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup))))
    return f


def save(out, step, model, ema, opt, sched, cfg):
    state = {"net": {k: model[k].state_dict() for k in model}, "ema": ema, "optimizer": opt.state_dict(),
             "scheduler": sched.state_dict(), "step": step, "cfg": cfg}
    torch.save(state, out / f"ckpt-{step}.pt")
    torch.save({"net": ema, "cfg": cfg}, out / f"ema-{step}.pth")
    print(f"saved {out}/ckpt-{step}.pt and ema-{step}.pth", flush=True)


def bench(model, fz, sizes, sec_ref=10.0, sec_tgt=15.0):
    """Worst-case batches (10 s ref + 15 s target, all cross) for throughput and peak memory."""
    params = [p for k in model for p in model[k].parameters()]
    opt = torch.optim.AdamW(params, lr=1e-6)
    rows = []
    n = int((sec_ref + sec_tgt) * SR)
    for bs in sizes:
        try:
            model.cfm.estimator.setup_caches(max_batch_size=bs, max_seq_length=8192)
            torch.cuda.reset_peak_memory_stats()
            waves = (torch.randn(bs, n, device=fz.device) * 0.1).clamp(-1, 1)
            lens = torch.full((bs,), n, dtype=torch.long, device=fz.device)
            n_ref = torch.full((bs,), int(sec_ref * SR), dtype=torch.long, device=fz.device)
            times = []
            for i in range(8):
                torch.cuda.synchronize()
                t0 = time.time()
                loss = step_loss(model, fz, waves, lens, n_ref)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                torch.cuda.synchronize()
                if i >= 3:
                    times.append(time.time() - t0)
            s = sum(times) / len(times)
            rows.append({"batch": bs, "s_per_step": round(s, 3), "samples_per_s": round(bs / s, 2),
                         "audio_s_per_s": round(bs * (sec_ref + sec_tgt) / s, 1),
                         "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)})
        except torch.cuda.OutOfMemoryError:
            rows.append({"batch": bs, "oom": True})
            torch.cuda.empty_cache()
        print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch-size", "--batch_size", type=int)
    ap.add_argument("--resume")
    ap.add_argument("--limit-clips", "--limit_clips", type=int, default=0, help="smoke: at most this many clips per manifest")
    ap.add_argument("--bench", help="comma-separated batch sizes: measure and exit")
    ap.add_argument("--max-minutes", "--max_minutes", type=float, default=0, help="checkpoint and stop after this long")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's train.seed (0)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    t, run = cfg["train"], cfg["run"]
    if run.get("clean_map"):
        os.environ["CLEAN_MAP"] = run["clean_map"]
    steps = a.steps or t["steps"]
    bs = a.batch_size or t["batch_size"]
    dev = torch.device("cuda")
    seed = t.get("seed", 0) if a.seed is None else a.seed
    t["seed"] = seed
    seed_everything(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(run["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    init_from = run.get("init_from")

    fz = Frozen(cfg, dev)
    model = build_dit(cfg, fz.content_dim, dev)
    if a.bench:
        rows = bench(model, fz, [int(x) for x in a.bench.replace(":", ",").split(",")])
        (out / "bench.json").write_text(json.dumps({"content": t["content"], "rows": rows,
                                                    "gpu": torch.cuda.get_device_name(0)}, indent=1))
        return
    model.cfm.estimator.setup_caches(max_batch_size=bs, max_seq_length=8192)

    new = [p for n, p in model.length_regulator.named_parameters() if n.startswith("content_in_proj")] \
        if t["content"] == "it" else []
    new_ids = {id(p) for p in new}
    rest = [p for k in model for p in model[k].parameters() if id(p) not in new_ids]
    groups = [{"params": rest, "lr": t["lr"]}] + ([{"params": new, "lr": t["lr"] * 10}] if new else [])
    opt = torch.optim.AdamW(groups, lr=t["lr"], weight_decay=t["weight_decay"], betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(t["warmup"], steps))
    trainable = {f"{k}.{n}": p for k in model for n, p in model[k].named_parameters()}
    ema = {k: {n: p.detach().float().clone() for n, p in model[k].state_dict().items()} for k in model}
    step = 0
    if a.resume:
        st = torch.load(a.resume, map_location="cpu")
        for k in model:
            model[k].load_state_dict(st["net"][k])
        ema = {k: {n: v.to(dev) for n, v in d.items()} for k, d in st["ema"].items()}
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        step = st["step"]
        print(f"resumed {a.resume} at step {step} (data order not restored)", flush=True)
    elif init_from:
        st = torch.load(init_from, map_location="cpu")
        for k in model:
            model[k].load_state_dict(st["net"][k])
        ema = {k: {n: v.to(dev) for n, v in d.items()} for k, d in st["ema"].items()}
        print(f"init_from {init_from}: weights + EMA of step {st['step']}; fresh optimizer / schedule", flush=True)

    manifest = load_manifests(run["manifests"])
    if a.limit_clips:
        manifest = manifest.groupby("repeat", group_keys=False).apply(
            lambda d: d.sample(n=min(a.limit_clips, len(d)), random_state=0))
    ds = ParquetClips(manifest, cross_prob=t["cross_prob"], ref_sec=tuple(t["ref_sec"]),
                      max_target_sec=t["max_target_sec"], seed=t.get("seed", 0))
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=t["num_workers"], collate_fn=collate,
                                         persistent_workers=False, prefetch_factor=4 if t["num_workers"] else None)
    print(f"{ds.n_clips} clips in {len(ds.groups)} row groups; batch {bs}; {steps} steps; "
          f"trainable {sum(p.numel() for p in trainable.values()) / 1e6:.1f} M", flush=True)

    log = open(out / "train_log.jsonl", "a")
    acc = {"loss": 0.0, "n": 0, "wait": 0.0, "cross": 0, "samples": 0, "audio_s": 0.0}
    t_log = t_start = time.time()
    epoch = 0
    it = iter(loader)
    for k in model:
        model[k].train()
    while step < steps:
        t0 = time.time()
        try:
            waves, lens, n_ref = next(it)
        except StopIteration:
            epoch += 1
            ds.set_epoch(epoch)
            it = iter(loader)
            waves, lens, n_ref = next(it)
        acc["wait"] += time.time() - t0
        waves, lens, n_ref = waves.to(dev, non_blocking=True), lens.to(dev), n_ref.to(dev)
        loss = step_loss(model, fz, waves, lens, n_ref)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.cfm.parameters(), t["grad_clip"])
        torch.nn.utils.clip_grad_norm_(model.length_regulator.parameters(), t["grad_clip"])
        opt.step()
        sched.step()
        step += 1
        with torch.no_grad():
            d = t["ema"]
            for k in model:
                for n, v in model[k].state_dict().items():
                    if v.dtype.is_floating_point:
                        ema[k][n].mul_(d).add_(v.float(), alpha=1 - d)
                    else:
                        ema[k][n].copy_(v)
        acc["loss"] += loss.item()
        acc["n"] += 1
        acc["cross"] += int((n_ref > 0).sum())
        acc["samples"] += waves.size(0)
        acc["audio_s"] += float(lens.sum()) / SR
        if step % t["log_every"] == 0 or step == 1:
            el = time.time() - t_log
            rec = {"step": step, "epoch": epoch, "loss": acc["loss"] / acc["n"], "lr": sched.get_last_lr()[0],
                   "steps_per_s": acc["n"] / el, "audio_s_per_s": acc["audio_s"] / el,
                   "data_wait_frac": acc["wait"] / el, "cross_frac": acc["cross"] / max(acc["samples"], 1),
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                   "elapsed_h": (time.time() - t_start) / 3600, "data_stats": dict(ds.stats)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if not math.isfinite(rec["loss"]):
                raise RuntimeError(f"loss diverged at step {step}")
            acc = {k2: 0 if k2 != "wait" else 0.0 for k2 in acc}
            t_log = time.time()
        late = a.max_minutes and (time.time() - t_start) > a.max_minutes * 60
        if step % t["save_every"] == 0 or step == steps or late:
            save(out, step, model, ema, opt, sched, cfg)
        if late and step < steps:
            print(f"time budget reached at step {step}", flush=True)
            break
    log.close()
    with open(out / "run_info.jsonl", "a") as f:
        f.write(json.dumps({"resumed_from": a.resume, "init_from": init_from, "manifests": run["manifests"],
                            "end_step": step, "wall_h": (time.time() - t_start) / 3600,
                            "gpu": torch.cuda.get_device_name(0), "batch": bs,
                            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}) + "\n")


if __name__ == "__main__":
    main()
