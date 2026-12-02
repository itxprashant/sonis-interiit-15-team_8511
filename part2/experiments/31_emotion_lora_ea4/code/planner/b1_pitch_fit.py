"""Two complete shuffled epochs with four clips in each optimizer update."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prosody_planner import B1FrameTags, ProsodyTransformer, PS
from semantic_pitch import EMOTIONS, SEED, read
from semantic_pitch_large import objective

VARIANTS = ("direct", "residual", "slopes", "label", "speaker")
BATCH = 4
EPOCHS = 2
MONITOR_SIZE = 256
MONITOR_EVERY = 250
CHUNK_SECONDS = 100 * 60


def load_arrays(path):
    with np.load(path) as f:
        return [torch.from_numpy(f[f"x{i}"]).cuda() for i in range(6) if f"x{i}" in f]


def priors(train):
    level, curve = [], []
    for e in range(len(EMOTIONS)):
        select = train[1] == e
        if not select.any():
            raise ValueError(f"No training targets for {EMOTIONS[e]}")
        v = train[5][select]
        level.append(train[3][select].mean())
        curve.append((train[4][select]*v).sum(0)/v.sum(0).clamp_min(1))
    return torch.stack(level), torch.stack(curve)


def forward(net, bank, batch, prior):
    level, shape, voice = net(bank[batch[0]], batch[1], batch[2])[:3]
    if prior is not None:
        lev, curve = (v[batch[1]] for v in prior)
        level = level + lev
        shape = shape + curve - lev[:, None]
    return level, shape, voice


def slope_loss(shape, curve, voiced):
    # Adjacent and four-bin slopes, only across uninterrupted voiced intervals.
    terms = []
    for lag in (1, 4):
        valid = voiced.unfold(1, lag + 1, 1).amin(-1)
        error = F.smooth_l1_loss(shape[:,lag:] - shape[:,:-lag], curve[:,lag:] - curve[:,:-lag], reduction="none")
        terms.append((valid*error).sum()/valid.sum().clamp_min(1))
    return .5*(terms[0]+terms[1])


@torch.inference_mode()
def predict(net, bank, arrays, prior):
    net.eval()
    chunks = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0,len(arrays[0]),64):
            lev, shape, v = forward(net, bank, [x[start:start+64] for x in arrays], prior)
            chunks.append(((lev[:,None]+shape).float().cpu()*PS, (v>=0).cpu()))
    return tuple(torch.cat(v).numpy() for v in zip(*chunks))


def metrics(f0, v, target, voiced):
    n = voiced.sum(1).clip(min=1)
    signed = ((f0-target)*voiced).sum(1)/n
    return dict(pitch_mae_st=float(((abs(f0-target)*voiced).sum(1)/n).mean()),
                level_mae_st=float(abs(signed).mean()),
                voiced_f1=float((2*(v&voiced).sum(1)/(v.sum(1)+voiced.sum(1)).clip(min=1)).mean()))


def monitor_split(path, arrays, size):
    with np.load(path) as source:
        ids = source["ids"]
        indices = np.random.default_rng(SEED).choice(len(ids), size, replace=False)
        case_ids = ids[indices].tolist()
    index = torch.as_tensor(indices, device=arrays[0].device)
    return [field[index] for field in arrays], case_ids


@torch.inference_mode()
def evaluate_split(net, bank, arrays, prior):
    net.eval()
    loss, pitch, voicing = 0., [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in zip(*(field.split(64) for field in arrays)):
            level, shape, voice = forward(net, bank, batch, prior)
            loss += len(level)*float(objective(level, shape, voice, *batch[3:6]))
            pitch.append((level[:, None]+shape)*PS)
            voicing.append(voice >= 0)
    return dict(pitch_objective=loss/len(arrays[0]),
                **metrics(torch.cat(pitch).cpu().numpy(), torch.cat(voicing).cpu().numpy(),
                          arrays[4].cpu().numpy()*PS, arrays[5].cpu().bool().numpy()))


def record_curves(path, step, splits, net, bank, prior):
    row = dict(step=step, **{name: evaluate_split(net, bank, arrays, prior)
                            for name, arrays in splits.items()})
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(row, allow_nan=False)+"\n")


def trim_log(path, step):
    rows = [line for line in path.read_text(encoding="utf-8").splitlines(keepends=True)
            if line.endswith("\n") and json.loads(line)["step"] <= step] if path.is_file() else []
    path.write_text("".join(rows), encoding="utf-8")
    return [json.loads(line) for line in rows]


def save_resume(path, step, net, opt, signature, seconds):
    temporary = path.with_suffix(".part")
    torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), signature=signature, step=step,
                    cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(), seconds=seconds), temporary)
    temporary.replace(path)


def fit(work,b1,variant):
    out=work/variant
    out.mkdir(exist_ok=True)
    info=read(work/"inputs.json")
    if tuple(info["emotions"])!=tuple(EMOTIONS):
        raise ValueError("Emotion order mismatch")
    torch.manual_seed(SEED)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    bank=torch.from_numpy(np.load(work/"bank.npy")).cuda()
    train=load_arrays(work/"train.npz")
    dev=load_arrays(work/"dev.npz")
    held=load_arrays(work/"held.npz")
    net=ProsodyTransformer(bank.shape[-1])
    if variant!="label":
        net.emotion=B1FrameTags(b1/"adapter_J3/condition.pt")
        # Preserve relative lengths and angles while putting the initial signal on the trunk's scale.
        with torch.no_grad():
            rms = net.emotion.tags[1:].square().mean().sqrt()
            net.emotion.projection.weight.div_(rms.clamp_min(1e-6))
    net.cuda()
    prior=priors(train) if variant=="residual" else None
    if prior is not None:
        with torch.no_grad():
            net.level.weight[0].zero_()
            net.level.bias[0].zero_()
            net.frame.weight[0].zero_()
            net.frame.bias[0].zero_()
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.02,fused=True)
    n=len(train[0])
    with np.load(work/"train.npz") as source:
        train_ids_all = source["ids"].tolist()
    if len(set(train_ids_all)) != n:
        raise ValueError("Training IDs must be unique")
    rng = np.random.default_rng(SEED)
    per_epoch = math.ceil(n/BATCH)
    epochs, orders = [], []
    for epoch in range(1, EPOCHS+1):
        order = rng.permutation(n)
        orders.append(np.concatenate((order, order[:(-n)%BATCH])))
        covered_ids = "".join(json.dumps(train_ids_all[i], ensure_ascii=False)+"\n" for i in order)
        (out/f"epoch_{epoch}_planned_ids.jsonl").write_text(covered_ids, encoding="utf-8", newline="\n")
        epochs.append(dict(epoch=epoch, unique=n, padded_draws=(-n)%BATCH, optimizer_steps=per_epoch,
                           ids_sha256=hashlib.sha256(covered_ids.encode()).hexdigest()))
    batches=np.concatenate(orders).reshape(-1,BATCH)
    signature = dict(variant=variant, epochs=epochs, batch=BATCH, input_info=info,
                     frame_tags=getattr(net.emotion, "sha256", None))
    if (out/"result.json").is_file():
        completed = read(out/"result.json")
        if completed.get("epoch_coverage") != epochs or not all((out/f).is_file() for f in ("plans.json", "predictor.pt")):
            raise ValueError("Existing completed fit differs from the requested two-epoch setup")
        print("Training already completed", variant, flush=True)
        return True
    size = min(MONITOR_SIZE, len(train[0]), len(dev[0]))
    train_monitor, train_ids = monitor_split(work/"train.npz", train, size)
    validation, dev_ids = monitor_split(work/"dev.npz", dev, size)
    splits = dict(train=train_monitor, validation=validation)
    (out/"monitor_cases.json").write_text(json.dumps(dict(train=train_ids, validation=dev_ids,
                                                         every=MONITOR_EVERY)), encoding="utf-8")
    curves = out/"train_validation.jsonl"
    training_log = out/"training.jsonl"
    checkpoint = out/"training_resume.pt"
    start=time.monotonic()
    speaker = None
    if variant == "speaker":
        from b1_pitch_speaker import SpeakerLoss
        speaker = SpeakerLoss(work, b1, batches)
    speaker_steps = set(speaker.steps) if speaker is not None else set()
    first, previous_seconds = 0, 0.
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Resume checkpoint belongs to a different variant or training split")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        first, previous_seconds = state["step"], state["seconds"]
        del state
        print("Resuming after optimizer step", first, flush=True)
    last_logged = first if checkpoint.is_file() else -1
    trim_log(curves, last_logged)
    log = trim_log(training_log, last_logged)
    speaker_log = trim_log(speaker.log, last_logged) if speaker is not None else []
    nonzero_speaker_steps = sum(row["pitch_shape_gradient_norm"] > 0 for row in speaker_log)
    print(variant, "training", EPOCHS, "epochs of", n, "unique clips;",
          len(batches), "updates, batch", BATCH, flush=True)
    if first == 0:
        record_curves(curves, 0, splits, net, bank, prior)
    for step,b in enumerate(batches[first:],first+1):
        net.train()
        idx=torch.as_tensor(b,device="cuda")
        batch=[t[idx] for t in train]
        lr=3e-4*min(1,step/100)*(.2+.8*(1+math.cos(math.pi*(step-1)/len(batches)))/2)
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            lev,shape,v=forward(net,bank,batch,prior)
            loss=objective(lev,shape,v,*batch[3:6])
            if variant=="slopes":
                loss=loss+.5*slope_loss(shape,batch[4],batch[5])
        if step in speaker_steps:
            before = net.frame.weight[0].detach().clone()
            loss = loss + speaker.gradient(step, net, bank, train, forward)
            nonzero_speaker_steps += speaker.record["pitch_shape_gradient_norm"] > 0
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if step in speaker_steps:
            speaker.record_update(float((net.frame.weight[0].detach()-before).norm()))
        if step % per_epoch == 0:
            completed = epochs[:step//per_epoch]
            (out/f"epoch_{len(completed)}_planned_ids.jsonl").replace(out/f"epoch_{len(completed)}_covered_ids.jsonl")
            (out/"completed_epochs.json").write_text(json.dumps(completed, indent=2), encoding="utf-8")
            print("completed epoch", completed[-1], flush=True)
        if step%MONITOR_EVERY==0 or step==len(batches):
            record_curves(curves, step, splits, net, bank, prior)
        if step in (1,25) or step%250==0 or step==len(batches):
            elapsed=previous_seconds+time.monotonic()-start
            record=dict(step=step,total=len(batches),loss=float(loss.detach()),seconds=round(elapsed,1))
            log.append(record)
            with training_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, allow_nan=False)+"\n")
            (out/"progress.json").write_text(json.dumps(record))
            print(record,flush=True)
        if step%250==0 or step%per_epoch==0:
            elapsed = time.monotonic()-start
            save_resume(checkpoint, step, net, opt, signature, previous_seconds+elapsed)
            if elapsed >= CHUNK_SECONDS and step < len(batches):
                print("Resumable checkpoint before the batch time limit", step, flush=True)
                return False
    pred, voice=predict(net,bank,dev,prior)
    dev_scores=metrics(pred,voice,dev[4].cpu().numpy()*PS,dev[5].cpu().bool().numpy())
    pred, voice=predict(net,bank,held,prior)
    plans=read(b1/"plans.json")
    with np.load(work/"held.npz") as panel:
        ids=panel["ids"].tolist()
        target,voiced=panel["target"],panel["voiced"]
        old=np.float32([plans[i]["plan"]["pitch"] for i in ids])
        old_v=np.bool_([plans[i]["plan"]["voiced"] for i in ids])
        scores=metrics(pred,voice,target,voiced)
        previous=metrics(old,old_v,target,voiced)
    for ident,curve,mask in zip(ids,pred,voice):
        plans[ident]["plan"].update(pitch=curve.tolist(),voiced=mask.astype(int).tolist())
    (out/"plans.json").write_text(json.dumps(plans))
    torch.save(dict(model=net.state_dict(),variant=variant,prior=prior,emotions=list(EMOTIONS),
                    norm=info["norm"],b1_sha256=getattr(net.emotion,"sha256",None),step=len(batches)),out/"predictor.pt")
    (out/"training.json").write_text(json.dumps(log))
    result=dict(variant=variant,epochs=EPOCHS,epoch_coverage=epochs,batch=BATCH,unique=n,updates=len(batches),
                padded_draws=EPOCHS*((-n)%BATCH),
                dev=dev_scores,held=scores,original_held=previous)
    if speaker is not None:
        if not nonzero_speaker_steps:
            raise RuntimeError("The synthesized speaker loss supplied no nonzero pitch-shape gradients")
        result["speaker_updates"] = dict(attempted=len(speaker_steps), nonzero_pitch_shape=nonzero_speaker_steps)
    (out/"result.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("b1",type=Path)
    p.add_argument("variant",choices=VARIANTS)
    p.add_argument("--render",action="store_true")
    a=p.parse_args()
    if a.render:
        out=a.work/a.variant
        subprocess.run([sys.executable,str(Path(__file__).with_name("frame_plan_sweep.py")),str(a.b1),str(out/"audio"),
                        "--scale","1","--plan","full","--plans",str(out/"plans.json"),"--canonical",str(a.work/"code/canonical48.json")],check=True)
    else:
        out = a.work / a.variant
        out.mkdir(exist_ok=True)
        fields = "timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw"
        with (out/f"gpu_{os.environ.get('JOB_ID', 'local')}.csv").open("w", encoding="utf-8") as telemetry:
            command = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv", "--loop=2"]
            gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
            if gpu:
                command.extend(["--id", gpu])
            monitor = subprocess.Popen(command, stdout=telemetry, stderr=subprocess.STDOUT)
            try:
                finished = fit(a.work,a.b1,a.variant)
            finally:
                monitor.terminate()
                monitor.wait()
        sys.exit(0 if finished else 75)
