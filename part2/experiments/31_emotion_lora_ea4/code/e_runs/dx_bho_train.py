"""Paired Expresso continuation of the final Joint checkpoint."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import timedelta
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel

from b1_joint_data import JointData, LABELS, TARGETS, read, supervised_loss, write
from b1_joint_model import JointB1, frame_plan, predict_plan
from b1_joint_train import digest, save_torch
import torch.nn.functional as F
from dx_speaker_loss import SpeakerLoss


SEED = 20261130
BATCH = 4
EPOCHS = 2
MARGIN = .05
CONTRAST = .5
PLAN_WEIGHT = .25
SPK_ON = os.environ.get("DX_SPK", "0") == "1"
SPK_E = float(os.environ.get("DX_SPK_E", "1.0"))
SPK_W = float(os.environ.get("DX_SPK_W", "4.0"))
SPK_P = float(os.environ.get("DX_SPK_P", "0.35"))
SPK_RATIO = .8
SPK_MAX_FRAMES = 330
TAG_ONLY_SHARE = .25
INIT_SHA = "df8f7d55838e765693f6cfb380da4566a21e0143e3b3618ceffbd15b6c82f7aa"
WRONG = {"happy": "angry", "angry": "sad", "sad": "happy"}
RATES = {"net": 6e-5, "ctrl": 3e-5, "planner": 3e-5}


class AddedData:
    def __init__(self, work, original):
        self.rows = {split: read(work / f"{split}.json") for split in ("train", "val")}
        self.arrays = {}
        self.bank = np.load(work / "bank.npy", mmap_mode="r", allow_pickle=False)
        self.original = original
        ix = {t: i for i, t in enumerate(read(work / "texts.json"))}
        if self.bank.shape != (len(ix), *original.bank.shape[1:]) or self.bank.dtype != np.float16:
            raise ValueError("Expresso Gemma bank format changed")
        for split, rows in self.rows.items():
            with np.load(work / f"{split}.npz", allow_pickle=False) as ar:
                a = {k: ar[k] for k in ("text_id", "labels", "regs_raw", *TARGETS)}
            if (any(len(x) != len(rows) for x in a.values()) or np.any(a["text_id"] != [ix[r["text"]] for r in rows])
                    or np.any(a["labels"] != [LABELS.index(r["emotion"]) for r in rows])):
                raise ValueError(f"Misaligned Expresso arrays: {split}")
            self.arrays[split] = a

    def batch(self, split, indices, device):
        a = self.arrays[split]
        regs = a["regs_raw"][indices].copy()
        regs[:, 0] = (regs[:, 0] - 7) / 8
        regs[:, 1:] = (regs[:, 1:] - self.original.norm[0]) / self.original.norm[1]
        x = dict(text=torch.as_tensor(self.bank[a["text_id"][indices]], device=device),
                 labels=torch.as_tensor(a["labels"][indices], dtype=torch.long, device=device),
                 regs=torch.as_tensor(regs, device=device))
        return x, {k: torch.as_tensor(a[k][indices], device=device) for k in TARGETS}


class ContrastJoint(JointB1):
    @lru_cache(maxsize=256)
    def _target(self, path, text):
        if path not in self.added_audio:
            return super()._target(path, text)
        key = hashlib.sha256((path + "\0" + text).encode()).hexdigest()
        cached = self.cache / f"target_{key}.pt"
        if cached.is_file():
            return torch.load(cached, weights_only=True, map_location="cpu")
        value = super()._target(path, text)
        tmp = cached.with_suffix(f".{os.environ.get('JOB_ID', 'local')}.{os.getpid()}.part")
        try:
            torch.save(value, tmp)
            tmp.replace(cached)
        finally:
            tmp.unlink(missing_ok=True)
        return value

    def forward(self, row, x, y, draw, use_plan):
        tokens = self._target(row["emotional"], row["text"]).to(self.net.device)
        prompt = self._prompt(row["ref"], row["ref_text"])
        count = tokens.shape[-1]
        rng = torch.Generator(device=self.net.device).manual_seed(20261129 + draw)
        ratio = random.Random(20261128 + draw * 13).uniform(.4, 1.)
        masked = torch.rand(count, generator=rng, device=self.net.device) < ratio
        masked[0] = True
        try:
            pred = predict_plan(self.planner, x)
            self.ctrl.provider = (lambda n: frame_plan(*pred, n, logits=True)) if use_plan else None
            emotion = row["emotion"]
            self.ctrl.emotion = LABELS.index(emotion)
            batch = self.net._prepare_inference_inputs(row["text"], count, prompt.ref_text,
                                                        prompt.ref_audio_tokens.to(self.net.device), row["lang"])
            ids = batch["input_ids"]
            ids[:, :, -count:][:, :, ~masked] = tokens[:, ~masked]
            labels = torch.full_like(ids, -100)
            labels[:, :, -count:][:, :, masked] = tokens[:, masked]
            length = ids.shape[-1]
            batch["attention_mask"] = torch.ones((1, 1, length, length), dtype=torch.bool, device=ids.device)
            # If the backbone uses dropout, pair its RNG as well as the mask.
            paired_rng = self.training and emotion in WRONG and self.net.llm.config.attention_dropout > 0
            if paired_rng:
                cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            out = self.net(**batch, labels=labels)
            right_ce = out.loss.float()
            spk = right_ce.new_zeros(())
            if (SPK_ON and self.training and ratio >= SPK_RATIO and count <= SPK_MAX_FRAMES
                    and random.Random(SEED + 91 * draw + 5).random() < SPK_P):
                spk = self.spk.loss(out.logits[0, :, -count:, :], tokens, masked, row["ref"], SPK_E, SPK_W)
            plan_loss = supervised_loss(*pred, y)
            if emotion in WRONG:
                # The provider has already constructed the curve. The second
                # forward only changes the tag in the conditioning hooks.
                self.ctrl.emotion = LABELS.index(WRONG[emotion])
                with torch.random.fork_rng(devices=[self.net.device]) if paired_rng else nullcontext():
                    if paired_rng:
                        torch.set_rng_state(cpu_rng)
                        torch.cuda.set_rng_state(gpu_rng)
                    wrong_ce = self.net(**batch, labels=labels).loss.float()
                hinge = (MARGIN - (wrong_ce - right_ce)).relu()
            else:
                wrong_ce = hinge = right_ce.new_zeros(())
                # DDP uses a static set of trainable parameters for each draw.
                right_ce = right_ce + .0 * (self.ctrl.label[0].sum() + self.ctrl.frame_tag[0].sum())
            loss = right_ce + PLAN_WEIGHT * plan_loss + CONTRAST * hinge + spk
            if not use_plan:
                # Keep each conditioner tensor in the DDP graph on tag-only draws.
                loss = loss + sum(.0 * p.reshape(-1)[0] for head in (self.ctrl.pitch, self.ctrl.loud) for p in head.parameters())
            return loss, torch.stack((loss, right_ce, wrong_ce, plan_loss, hinge, spk)).detach().double()
        finally:
            self._clear()


def initialize(checkpoint, source=None, added=None, cache=None):
    torch.manual_seed(SEED)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    model = ContrastJoint.load_export(checkpoint)
    model.source = source
    model.added_audio = {r["emotional"] for split in ("train", "val") for r in added.rows[split]} if added else set()
    model.cache = cache
    model.net.llm = get_peft_model(model.net.llm, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0., target_modules=["q_proj", "v_proj", "o_proj"], bias="none"))
    model.ctrl.requires_grad_(True)
    if SPK_ON:
        model.spk = SpeakerLoss(model.net)
    model.planner.requires_grad_(True)
    model.net.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def parameters(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def load_delta(model, state):
    named = parameters(model)
    if named.keys() != state.keys():
        raise ValueError("Continuation checkpoint parameter keys changed")
    with torch.no_grad():
        for key, parameter in named.items():
            if parameter.shape != state[key].shape:
                raise ValueError(f"Continuation checkpoint parameter shape changed: {key}")
            parameter.copy_(state[key])


def make_order(base, added, epoch, arm, global_batch):
    rng = np.random.default_rng(SEED + epoch)
    size, extra = len(base), len(added)
    all_positions = size + extra
    extra_positions = rng.choice(all_positions, size=extra, replace=False)
    original_slot = np.ones(all_positions, dtype=bool)
    original_slot[extra_positions] = False
    order = np.empty(all_positions, dtype=np.int64)
    order[original_slot] = rng.permutation(size)
    addon = rng.permutation(extra)
    strata = defaultdict(list)
    for i, row in enumerate(base):
        strata[row["lang"], row["emotion"]].append(i)
    placebo = np.empty(extra, dtype=np.int64)
    for lang, emotion in sorted({(r["lang"], r["emotion"]) for r in added}):
        wanted = [i for i, r in enumerate(added) if r["emotion"] == emotion and r["lang"] == lang]
        # Match the language and label exposure of the added rows without introducing new recordings.
        candidates = strata[lang, emotion]
        if len(candidates):
            placebo[wanted] = rng.choice(candidates, size=len(wanted), replace=len(wanted) > len(candidates))
    order[extra_positions] = size + addon if arm == "teacher" else placebo[addon]
    fill = rng.choice(size, size=(-all_positions) % global_batch, replace=False)
    return np.concatenate((order, fill)).reshape(-1, global_batch), original_slot


def monitors(original, added):
    rng = np.random.default_rng(SEED)
    groups = {}
    for name, dataset in (("original", original), ("teacher", added)):
        for split, rows in dataset.rows.items():
            strata = defaultdict(list)
            for i, row in enumerate(rows):
                strata[row["lang"], row["emotion"]].append(i)
            for (lang, emotion), ids in sorted(strata.items()):
                groups[f"{name}/{split}/{lang}/{emotion}"] = (dataset, split, rng.choice(ids, min(4, len(ids)), replace=False))
    return groups


@torch.no_grad()
def monitor(model, groups, rank, world):
    model.eval()
    sums = torch.zeros((len(groups), 2, 7), dtype=torch.float64, device="cuda")
    for totals, (dataset, split, order) in zip(sums, groups.values(), strict=True):
        for i in order[rank::world]:
            row = dataset.rows[split][i]
            x, y = dataset.batch(split, [i], "cuda")
            draw = int.from_bytes(hashlib.blake2s(row["id"].encode(), digest_size=4).digest(), "big")
            for mode, use_plan in enumerate((True, False)):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, values = model(row, x, y, draw, use_plan)
                totals[mode, :6] += values
                totals[mode, 6] += 1
    dist.all_reduce(sums)
    result = {}
    for label, modes in zip(groups, sums.tolist(), strict=True):
        result[label] = {}
        for mode, values in zip(("predicted", "tag_only"), modes, strict=True):
            loss, right, wrong, plan, hinge, spk = (v / values[6] for v in values[:6])
            contrast = not label.endswith("/neutral")
            result[label][mode] = dict(n=int(values[6]), speaker_loss=spk, loss=loss, right_ce=right, plan_loss=plan,
                                       wrong_ce=wrong if contrast else None, gap=wrong - right if contrast else None,
                                       contrast_hinge=hinge if contrast else None)
    model.train()
    return result


def train(args, rank, world):
    work, folder = args.work, args.work / args.arm
    folder.mkdir(exist_ok=True, parents=True)
    if rank == 0:
        (work / "target_cache").mkdir(exist_ok=True)
    checkpoint = args.joint / "stage2/model.pt"
    marker = read(args.joint / "stage2/done.json")
    if marker["artifact_sha256"] != INIT_SHA or marker["step"] != 21232:
        raise ValueError("Expected the final, matched Joint step 21232 export")
    extra = work / "data"
    prepared = read(extra / "done.json")
    if rank == 0:
        if digest(checkpoint) != INIT_SHA:
            raise ValueError("Final Joint checkpoint contents changed")
        if digest(args.joint / "data/joint_data.json") != marker["signature"]["data"]:
            raise ValueError("Original Joint feature provenance changed")
        if any(digest(extra / filename) != expected for filename, expected in prepared["files"].items()):
            raise ValueError("Expresso prepared feature contents changed")
    dist.barrier()
    original = JointData(args.original, args.joint / "data")
    added = AddedData(extra, original)
    batch = BATCH * world
    signature = dict(arm=args.arm, init_sha=INIT_SHA, original_data=marker["signature"]["data"],
                     added_data=digest(extra / "done.json"), leading_rows=len(original.rows["train"]),
                     added_rows=len(added.rows["train"]), world=world, batch_per_gpu=BATCH, epochs=EPOCHS,
                     margin=MARGIN, contrast=CONTRAST, plan_weight=PLAN_WEIGHT, tag_only_share=TAG_ONLY_SHARE,
                     rates=RATES, seed=SEED, speaker_loss=dict(on=SPK_ON, ecapa=SPK_E, wavlm=SPK_W, ratio=SPK_RATIO),
                     code=digest(Path(__file__).resolve()))
    if (folder / "done.json").is_file():
        if read(folder / "done.json")["signature"] != signature:
            raise ValueError("Existing completed experiment has different input provenance")
        return
    if not args.smoke and read(folder / "smoke.json")["signature"] != signature:
        raise ValueError("Preflight must verify these exact data, model and training settings")
    model = initialize(checkpoint, args.original, added, work / "target_cache")
    if not np.array_equal(model.enrollment_norm.numpy(), original.norm):
        raise ValueError("Final checkpoint and original Joint normalization differ")
    params = parameters(model)
    if any(not name.startswith("net.llm.") or ".lora_" not in name for name in params if name.startswith("net.")):
        raise ValueError("Expected only the new adapters to be trainable in the speech backbone")
    groups = [dict(params=[p for key, p in params.items() if key.startswith(part + ".")], lr=rate)
              for part, rate in RATES.items()]
    if any(not group["params"] for group in groups) or sum(len(g["params"]) for g in groups) != len(params):
        raise ValueError("Expected matching nonempty LoRA, planner and conditioner groups")
    opt = torch.optim.AdamW(groups, fused=True, weight_decay=.01)
    ddp = DistributedDataParallel(model, device_ids=[0], broadcast_buffers=False, gradient_as_bucket_view=True)
    base, new = original.rows["train"], added.rows["train"]
    orders = [make_order(base, new, epoch, args.arm, batch) for epoch in range(EPOCHS)]
    per_epoch = len(orders[0][0])
    total = EPOCHS * per_epoch
    subsets = monitors(original, added)
    state_path = folder / "resume.pt"
    step, history, elapsed = 0, [], 0.
    if state_path.is_file() and not args.smoke:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Requested run differs from its continuation signature")
        load_delta(model, state["delta"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"][rank][0])
        torch.cuda.set_rng_state(state["rng"][rank][1])
        step, history, elapsed = state["step"], state["history"], state["elapsed"]
        del state
    else:
        torch.manual_seed(SEED + rank)

    def evaluate():
        history.append(dict(step=step, strata=monitor(model, subsets, rank, world)))
        if rank == 0:
            write(folder / "curves.json", history)

    model.train()
    if not history and not args.smoke:
        evaluate()
    start, initial = time.monotonic(), step
    last_logged = step
    recent = torch.zeros(7, dtype=torch.float64, device="cuda")
    while step < total:
        epoch, update = divmod(step, per_epoch)
        ids = orders[epoch][0][update, rank::world]
        if args.smoke:
            rows, size = (new, len(base)) if args.arm == "teacher" else (base, 0)
            sides = ("neutral",) * 4 if size else ("angry", "happy", "sad", "neutral")
            ids = [size + next(i for i, row in enumerate(rows) if row["emotion"] == label) for label in sides]
        factor = min(1., (step + 1) / 150) * (.2 + .8 * (1 + math.cos(math.pi * step / total)) / 2)
        for group, rate in zip(opt.param_groups, RATES.values(), strict=True):
            group["lr"] = factor * rate
        opt.zero_grad(set_to_none=True)
        for micro, i in enumerate(ids):
            dataset, index = (original, i) if i < len(base) else (added, i - len(base))
            row = dataset.rows["train"][index]
            x, y = dataset.batch("train", [index], "cuda")
            draw = step * batch + rank + micro * world
            use_plan = micro % 2 == 0 if args.smoke else random.Random(SEED + 47 * draw).random() >= TAG_ONLY_SHARE
            with ddp.no_sync() if micro + 1 < len(ids) else nullcontext():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, metrics = ddp(row, x, y, draw, use_plan)
                (loss / len(ids)).backward()
            recent[:6] += metrics
            recent[6] += row["emotion"] in WRONG
        grad = nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        if args.smoke:
            witness = {part: torch.stack([p.grad.detach().float().square().sum() for p in g["params"]
                                         if p.grad is not None]).sum().sqrt().item()
                       for part, g in zip(RATES, groups, strict=True)}
            if any(not math.isfinite(v) or v <= 0 for v in witness.values()):
                raise ValueError(f"Missing trainable-group gradient: {witness}")
            opt.step()
            evidence = [None] * world
            dist.all_gather_object(evidence, dict(rank=rank, group_grad_norm=witness, loss=float(recent[0] / BATCH),
                                                  peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3))
            if rank == 0:
                write(folder / "smoke.json", dict(signature=signature, ranks=evidence))
            return
        opt.step()
        step += 1
        if step % 50 == 0 or step == initial + 1:
            dist.all_reduce(recent)
            if rank == 0:
                step_time = (time.monotonic() - start) / (step - initial)
                write(folder / "progress.json", dict(step=step, total=total, epoch=epoch + 1,
                                                     seconds_per_update=step_time, loss=float(recent[0]) / (batch * (step - last_logged)),
                                                     grad_norm=float(grad), eta_minutes=(total - step) * step_time / 60))
            recent.zero_()
            last_logged = step
        end_epoch = step % per_epoch == 0
        if end_epoch or step % 400 == 0:
            evaluate()
        pause = torch.tensor(int(time.monotonic() - start >= args.minutes * 60), device="cuda")
        dist.all_reduce(pause, op=dist.ReduceOp.MAX)
        if step % 300 == 0 or pause.item() or end_epoch:
            rng = [None] * world
            dist.all_gather_object(rng, (torch.get_rng_state(), torch.cuda.get_rng_state()))
            if rank == 0:
                weights = {k: p.detach().cpu() for k, p in params.items()}
                save_torch(state_path, dict(signature=signature, delta=weights, optimizer=opt.state_dict(), step=step,
                                            history=history, elapsed=elapsed + time.monotonic() - start, rng=rng))
                if end_epoch:
                    order, original_slot = orders[epoch]
                    order = order.reshape(-1)[:len(original_slot)]
                    old = order[original_slot].tolist()
                    extra_slots = order[~original_slot].tolist()
                    if len(set(old)) != len(base) or (args.arm == "teacher" and len(set(extra_slots)) != len(new)):
                        raise ValueError("Incomplete epoch coverage")
                    identity = [base[i]["id"] if i < len(base) else new[i - len(base)]["id"] for i in order]
                    write(folder / f"coverage_{epoch + 1}.json", dict(original=len(base), extra=len(new),
                          repeats=sum(i < len(base) for i in extra_slots), padding=batch * per_epoch - len(order),
                          original_order_sha=hashlib.sha256("\n".join(base[i]["id"] for i in old).encode()).hexdigest(),
                          all_order_sha=hashlib.sha256("\n".join(identity).encode()).hexdigest(),
                          labels=dict(Counter((base[i] if i < len(base) else new[i - len(base)])["emotion"] for i in order))))
            dist.barrier()
        if pause.item() and step < total:
            if rank == 0:
                write(folder / f"paused_{os.environ['JOB_ID']}.json", dict(step=step))
            return
    if rank == 0:
        artifact = folder / "delta.pt"
        save_torch(artifact, dict(delta={k: p.detach().cpu() for k, p in params.items()}, signature=signature))
        write(folder / "done.json", dict(step=step, signature=signature, artifact=artifact.name,
                                         sha256=digest(artifact), seconds=elapsed + time.monotonic() - start))
    dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("teacher", "placebo"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--joint", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=93)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != 4 or torch.cuda.device_count() != 1:
        raise ValueError("Expected four GPU ranks with precisely one CUDA device per rank")
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    try:
        train(args, rank, world)
    finally:
        dist.destroy_process_group()
