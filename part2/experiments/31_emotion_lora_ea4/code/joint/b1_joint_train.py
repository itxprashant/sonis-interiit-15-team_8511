"""Pretrain the multilingual planner, then jointly fine-tune it and the full B1 speech generator."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel

from b1_joint_data import JointData, supervised_loss
from b1_joint_model import JointB1, predict_plan
from prosody_planner import ProsodyTransformer


BATCH, EPOCHS = 4, 2
PLAN_WEIGHT = .25
SEED = 20261130
ORIGINAL = Path("<ROOT>/t1_bench/runs/pitch_semantic_v2_20261127/prosody_joint.pt")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def save_torch(path, obj):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def init_planner(data, path):
    model = ProsodyTransformer(data.text_width)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    # Preserve the pretrained affine response after switching to full-train reference statistics.
    mean, scale = (torch.as_tensor(x, dtype=torch.float32) for x in data.norm)
    old_mean, old_scale = (torch.as_tensor(x, dtype=torch.float32) for x in ckpt["norm"])
    with torch.no_grad():
        weight = model.register.weight[:, 1:].clone()
        model.register.bias.add_(weight @ ((mean - old_mean) / old_scale))
        model.register.weight[:, 1:].copy_(weight * (scale / old_scale))
    return model.cuda()


class SupervisedPlanner(nn.Module):
    def __init__(self, planner):
        super().__init__()
        self.planner = planner

    def forward(self, inputs, targets):
        pred = predict_plan(self.planner, inputs)
        return supervised_loss(*pred, targets)


def schedule(size, epoch):
    indices = np.random.default_rng(SEED + epoch).permutation(size)
    return np.concatenate([indices, indices[:(-size) % BATCH]]).reshape(-1, BATCH)


def monitor_ids(rows):
    # Fixed examples from every language/emotion cell that exists in the original split.
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault((row["lang"], row["emotion"]), []).append(i)
    rng = np.random.default_rng(SEED)
    return [int(i) for key in sorted(groups) for i in rng.choice(groups[key], min(4, len(groups[key])), replace=False)]


@torch.no_grad()
def evaluate(model, data, stage, subsets, rank, world):
    model.eval()
    result = {}
    for split, ids in subsets.items():
        sums = torch.zeros(5, device="cuda", dtype=torch.float64)
        for i in ids[rank::world]:
            x, y = data.batch(split, [i], "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if stage == "stage1":
                    sums[0] += model(x, y)
                else:
                    row = data.rows[split][i]
                    for k, mode in enumerate(("predicted", "recording", "tag"), start=1):
                        ce, pred = model(row, x, i, mode=mode, target=y)
                        sums[k] += ce
                        if mode == "predicted":
                            sums[0] += supervised_loss(*pred, y)
            sums[4] += 1
        dist.all_reduce(sums)
        means = (sums[:4] / sums[4]).tolist()
        result[split] = dict(n=int(sums[4]), plan_loss=means[0])
        if stage == "stage2":
            result[split].update(zip(("predicted_ce", "recording_ce", "tag_ce"), means[1:]))
    model.train()
    return result


def optimizer_groups(model, stage):
    if stage == "stage1":
        return [dict(params=list(model.planner.parameters()), lr=1e-4)]
    return [dict(params=[p for p in m.parameters() if p.requires_grad], lr=rate)
            for m, rate in ((model.net, 1e-5), (model.ctrl, 3e-5), (model.planner, 3e-5))]


def target_seconds(source, rows):
    lengths = {}
    for path in source.glob("track_status_*.json"):
        items = json.loads(path.read_text())
        if isinstance(items, dict):
            for key, value in items.items():
                if isinstance(value, dict) and "seconds" in value:
                    lengths[key] = value["seconds"]
    return [max(float(r.get("duration") or 0), float(lengths.get(r["emotional"], 0))) for r in rows]


def smoke(model, data, opts, folder, rank, world, signature):
    rows = data.rows["train"]
    examples = [next(i for i, row in enumerate(rows) if row["lang"] == lang and row["emotion"] == "happy")
                for lang in ("en", "hi", "ta")]
    largest = max(range(len(rows)), key=target_seconds(opts.source, rows).__getitem__)
    examples.append(largest)
    i = examples[rank % len(examples)]
    x, y = data.batch("train", [i], "cuda")
    ddp = DistributedDataParallel(model, device_ids=[0], broadcast_buffers=False, find_unused_parameters=True,
                                  gradient_as_bucket_view=True)
    groups = optimizer_groups(model, "stage2")
    optimizer = torch.optim.AdamW(groups, fused=True, weight_decay=0.)
    start = time.monotonic()
    # Retain the original tensors that feed the conditioner, before DDP wraps
    # the returned outputs for unused-parameter bookkeeping.
    predictions = []
    def capture(module, args, output):
        predictions.extend(output[1])
        for value in predictions:
            value.retain_grad()
    hook = model.register_forward_hook(capture)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ce, _ = ddp(rows[i], x, i)
    finally:
        hook.remove()
    # No auxiliary or reconstruction loss participates in this backward pass.
    ce.backward()
    channel_grad = {name: float(p.grad.float().norm()) if p.grad is not None else 0.
                    for name, p in zip(("pitch", "voicing", "loudness", "tilt"), predictions)}
    channels = torch.tensor(list(channel_grad.values()), device="cuda")
    dist.all_reduce(channels)
    if not torch.isfinite(channels).all() or not torch.all(channels > 0):
        raise ValueError(f"Speech CE failed to reach one or more plan channels: {channels}")
    modules = dict(generator=model.net, conditioner=model.ctrl, predictor=model.planner)
    witnesses = {}
    for part, module in modules.items():
        for name, p in module.named_parameters():
            if p.grad is None:
                continue
            flat = p.grad.detach().flatten()
            sample = flat[:min(65536, flat.numel())]
            slot = int(sample.abs().argmax())
            if torch.isfinite(sample[slot]) and sample[slot].abs() > 0:
                witnesses[part] = (name, p, slot, float(p.detach().flatten()[slot]))
                break
    if set(witnesses) != set(modules):
        raise ValueError(f"Missing speech-gradient witnesses: {witnesses.keys()}")
    optimizer.step()
    changed = {}
    for part, (name, p, slot, old) in witnesses.items():
        delta = float(p.detach().flatten()[slot]) - old
        if not math.isfinite(delta) or delta == 0:
            raise ValueError(f"Speech CE produced no parameter update for {part} / {name}")
        changed[part] = dict(parameter=name, index=slot, delta=delta)
    ev = dict(id=rows[i]["id"], lang=rows[i]["lang"], token_ce=float(ce.detach()), channel_gradient=channel_grad,
              speech_only_update=changed, peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3,
              seconds=time.monotonic()-start)
    all_ranks = [None]*world
    dist.all_gather_object(all_ranks, ev)
    if rank == 0:
        write_json(folder/"done.json", dict(signature=signature, examples=all_ranks,
                   longest_source_target=rows[largest]["id"], stage1_handoff=not opts.smoke_init,
                   production_steps=0))


def run(opts):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world not in (1, 2, 4) or torch.cuda.device_count() != 1:
        raise ValueError("Expose one GPU per rank and use 1, 2 or 4 ranks with global batch four")
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    try:
        train(opts, rank, world)
    finally:
        dist.destroy_process_group()


def train(opts, rank, world):
    torch.manual_seed(SEED)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    stage = opts.stage
    folder = opts.work / ("smoke_init" if opts.smoke_init else stage)
    folder.mkdir(exist_ok=True, parents=True)
    data = JointData(opts.source, opts.work/"data")
    count = len(data.rows["train"])
    if count != 42462 or len({r["id"] for r in data.rows["train"]}) != count:
        raise ValueError(f"Expected the full 42,462-recording training set, got {count}")
    signature = dict(train=digest(opts.source/"train3.json"), val=digest(opts.source/"val3.json"),
                     data=digest(opts.work/"data"/"joint_data.json"), count=count,
                     batch=BATCH, epochs=EPOCHS, init=digest(opts.planner_init), stage=folder.name)
    planner = init_planner(data, opts.planner_init)
    if stage == "stage1":
        model = SupervisedPlanner(planner)
    else:
        handoff = opts.work/"stage1"/"planner.pt"
        if not opts.smoke_init:
            marker = json.loads((handoff.parent/"done.json").read_text())
            if marker["signature"]["train"] != signature["train"] or marker["artifact_sha256"] != digest(handoff):
                raise ValueError("Stage 1 checkpoint does not match the full training run")
            saved = torch.load(handoff, map_location="cpu", weights_only=False)
            planner.load_state_dict(saved["model"])
            signature["stage1_sha256"] = marker["artifact_sha256"]
        b1_path = opts.source/"baseline"/"adapter_J3"
        signature.update(b1_adapter=digest(b1_path/"adapter_model.safetensors"), b1_condition=digest(b1_path/"condition.pt"))
        model = JointB1(opts.source, b1_path, planner)
    if (folder/"done.json").is_file():
        if json.loads((folder/"done.json").read_text())["signature"] != signature:
            raise ValueError("Finished run belongs to different training inputs")
        return
    if stage == "smoke":
        smoke(model, data, opts, folder, rank, world, signature)
        return
    if stage == "stage2":
        verified = json.loads((opts.work/"smoke"/"done.json").read_text())
        if verified["signature"] != dict(signature, stage="smoke"):
            raise ValueError("Speech-gradient check did not use this handoff")

    ddp = DistributedDataParallel(model, device_ids=[0], broadcast_buffers=False,
                                  find_unused_parameters=stage == "stage2", gradient_as_bucket_view=True)
    groups = optimizer_groups(model, stage)
    params = [p for g in groups for p in g["params"]]
    if len({id(p) for p in params}) != len(params) or {id(p) for p in params} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Trainable parameters and optimizer groups disagree")
    rates = [g["lr"] for g in groups]
    optimizer = torch.optim.AdamW(groups, fused=True, weight_decay=.01)
    orders = [schedule(count, epoch) for epoch in range(EPOCHS)]
    per_epoch = len(orders[0])
    total = EPOCHS*per_epoch
    subsets = {split: monitor_ids(data.rows[split]) for split in ("train", "val")}
    checkpoint = folder/"resume.pt"
    step, history, elapsed = 0, [], 0.
    if checkpoint.is_file():
        resume = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if resume["signature"] != signature or len(resume["rng"]) != world:
            raise ValueError("Checkpoint inputs or rank count changed")
        if stage == "stage1":
            model.planner.load_state_dict(resume["weights"])
        else:
            model.load_trainable_state_dict(resume["weights"])
        optimizer.load_state_dict(resume["optimizer"])
        step, history, elapsed = resume["step"], resume["history"], resume["elapsed"]
        cpu, gpu = resume["rng"][rank]
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        del resume
    else:
        torch.manual_seed(SEED + rank)
    start, initial = time.monotonic(), step
    def evaluate_step():
        values = evaluate(model, data, stage, subsets, rank, world)
        history.append(dict(step=step, **values))
        if rank == 0:
            write_json(folder/"curves.json", history)
    if not history:
        evaluate_step()
    model.train()
    while step < total:
        epoch, batch_i = divmod(step, per_epoch)
        batch = orders[epoch][batch_i].tolist()
        local_ids = batch[rank::world]
        factor = min(1., (step+1)/150) * (.2 + .8*(1+math.cos(math.pi*step/total))/2)
        for group, base in zip(optimizer.param_groups, rates):
            group["lr"] = base*factor
        optimizer.zero_grad(set_to_none=True)
        metric = torch.zeros((), device="cuda")
        if stage == "stage1":
            x, y = data.batch("train", local_ids, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = ddp(x, y)
            loss.backward()
            metric += loss.detach()
        else:
            for j, i in enumerate(local_ids):
                x, y = data.batch("train", [i], "cuda")
                scope = ddp.no_sync() if j+1 < len(local_ids) else nullcontext()
                with scope:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        ce, predicted = ddp(data.rows["train"][i], x, step*BATCH+rank+j*world)
                        loss = (ce + PLAN_WEIGHT*supervised_loss(*predicted, y)) / len(local_ids)
                    loss.backward()
                metric += loss.detach()
        nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step%50 == 0 or step == initial+1:
            dist.all_reduce(metric)
            if rank == 0:
                dt = time.monotonic()-start
                write_json(folder/"progress.json", dict(step=step, total=total, epoch=epoch+1,
                           seconds_per_update=dt/(step-initial), seconds=elapsed+dt, loss=float(metric/world),
                           estimated_minutes_remaining=(total-step)*dt/(step-initial)/60))
        end_epoch = step%per_epoch == 0
        if end_epoch or step%500 == 0:
            evaluate_step()
        pause = torch.tensor(int(time.monotonic()-start >= opts.minutes*60), device="cuda")
        dist.all_reduce(pause, op=dist.ReduceOp.MAX)
        if step%1000 == 0 or pause.item() or end_epoch:
            rngs = [None]*world
            dist.all_gather_object(rngs, (torch.get_rng_state(), torch.cuda.get_rng_state()))
            if rank == 0:
                weights = model.planner.state_dict() if stage == "stage1" else model.trainable_state_dict()
                save_torch(checkpoint, dict(signature=signature, weights=weights, step=step, history=history,
                               elapsed=elapsed+time.monotonic()-start, optimizer=optimizer.state_dict(), rng=rngs))
                if end_epoch:
                    visited = orders[epoch].reshape(-1)[:count]
                    if len(np.unique(visited)) != count:
                        raise RuntimeError("Incomplete epoch")
                    write_json(folder/f"coverage_epoch_{epoch+1}.json",
                               dict(unique=count, extra_fill=BATCH*per_epoch-count, epoch=epoch+1,
                                    ordered_ids_sha256=hashlib.sha256("\n".join(data.rows["train"][j]["id"]
                                                            for j in visited).encode()).hexdigest()))
            dist.barrier()
        if pause.item() and step < total:
            if rank == 0:
                write_json(folder/f"paused_{os.environ['JOB_ID']}.json", dict(step=step))
            return
    if rank == 0:
        artifact = folder/("planner.pt" if stage == "stage1" else "model.pt")
        weights = model.planner.state_dict() if stage == "stage1" else model.trainable_state_dict()
        save_torch(artifact, dict(model=weights, norm=data.norm, text_width=data.text_width, signature=signature,
                                  emotions=["neutral", "happy", "angry", "sad"]))
        write_json(folder/"done.json", dict(step=step, signature=signature, coverage=[count]*EPOCHS,
                   artifact=artifact.name, artifact_sha256=digest(artifact)))
    dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage1", "stage2", "smoke"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--planner-init", type=Path, default=ORIGINAL)
    parser.add_argument("--minutes", type=float, default=91)
    parser.add_argument("--smoke-init", action="store_true")
    args = parser.parse_args()
    if args.smoke_init and args.stage != "smoke":
        parser.error("--smoke-init requires smoke")
    run(args)
