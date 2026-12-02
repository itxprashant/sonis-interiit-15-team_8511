"""Train the ByT5-small post-ASR corrector (any CUDA GPU; same recipe as the Colab notebook), then correct the
dev + test clips.

  pip install torch transformers pandas
  python train_byt5.py                                   # from scratch (google/byt5-small), 8 epochs
  python train_byt5.py --init byt5_best_5ep --epochs 3   # continue the 5-epoch model we already have

Inputs (next to this script): byt5_pairs.csv (source = 3a(core ASR output), target = cleaned reference;
split train / dev, dev used only for early stopping) and lb_clips.csv (dev + test clips to correct, column src3a).
Outputs: byt5_best/ (the model: send this folder back) and byt5_pred.csv (corrections for lb_clips).
Resumable: run again after a crash, it continues from byt5_best/ (delete byt5_best/DONE to train further).
"""
import argparse
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import ByT5Tokenizer, T5ForConditionalGeneration  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--init", default="google/byt5-small", help="starting model (folder or HF name)")
ap.add_argument("--work", default=HERE, help="folder with byt5_pairs.csv + lb_clips.csv; outputs go here too")
ap.add_argument("--out", help="model folder (default WORK/byt5_best)")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--byte-budget", type=int, default=2400,
                help="max padded bytes per batch; raise it on a big GPU (e.g. 8000 with --bs 32), lower on OOM")
ap.add_argument("--no-grad-ckpt", action="store_true", help="faster, more memory (fine on a 24 GB+ GPU)")
a = ap.parse_args()
a.out = a.out or os.path.join(a.work, "byt5_best")
MAXLEN = 768
random.seed(0); torch.manual_seed(0)

pairs = pd.read_csv(os.path.join(a.work, "byt5_pairs.csv"), keep_default_na=False, dtype={"key": str})
clips = pd.read_csv(os.path.join(a.work, "lb_clips.csv"), keep_default_na=False, dtype={"key": str})
tr, dv = pairs[pairs.split == "train"].reset_index(drop=True), pairs[pairs.split == "dev"].reset_index(drop=True)
btok = ByT5Tokenizer()
print(torch.cuda.get_device_name(0), "| train", len(tr), "dev", len(dv), "| to correct", len(clips))


def make_batches(d):
    # similar lengths together, at most byte_budget padded bytes per batch, so long sentences get smaller batches
    n = [max(len(s.encode()), len(t.encode())) for s, t in zip(d.source, d.target)]
    order = sorted(range(len(d)), key=lambda i: n[i])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * min(n[i], MAXLEN) > a.byte_budget or len(cur) == a.bs:
            out.append(cur); cur = []
        cur.append(i)
    return out + [cur] if cur else out


def batches(d, shuffle):
    bl = make_batches(d)
    if shuffle:
        random.shuffle(bl)
    for idx in bl:
        b = d.iloc[idx]
        x = btok(list(b.source), max_length=MAXLEN, truncation=True, padding=True, return_tensors="pt").to("cuda")
        y = btok(text_target=list(b.target), max_length=MAXLEN, truncation=True, padding=True,
                 return_tensors="pt")["input_ids"]
        yield x, y.masked_fill(y == btok.pad_token_id, -100).cuda()


def dev_loss(model):
    model.eval(); tot = 0.0
    with torch.no_grad():
        for x, y in batches(dv, False):
            tot += model(**x, labels=y).loss.item() * len(y)
    model.train(); return tot / len(dv)


if not os.path.exists(f"{a.out}/DONE"):
    start = a.out if os.path.exists(f"{a.out}/config.json") else a.init
    model = T5ForConditionalGeneration.from_pretrained(start).cuda()
    if not a.no_grad_ckpt:
        model.gradient_checkpointing_enable(); model.config.use_cache = False
    spe = len(make_batches(tr))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / (0.05 * a.epochs * spe)) * max(0.0, 1 - s / (a.epochs * spe)))
    best, bad, t0 = dev_loss(model), 0, time.time()
    print(f"dev loss at start {best:.4f} (from {start})", flush=True)
    for ep in range(a.epochs):
        model.train()
        for i, (x, y) in enumerate(batches(tr, True)):
            loss = model(**x, labels=y).loss; loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
            if i % 200 == 0:
                print(f"  epoch {ep + 1} step {i}/{spe} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        dl = dev_loss(model); print(f"epoch {ep + 1} dev loss {dl:.4f}", flush=True)
        if dl < best - 1e-4:
            best, bad = dl, 0; model.save_pretrained(a.out); print("  saved", flush=True)
        else:
            bad += 1
            if bad >= 2:
                print("early stop"); break
    if not os.path.exists(f"{a.out}/config.json"):
        model.save_pretrained(a.out)
    open(f"{a.out}/DONE", "w").write(f"best dev loss {best:.4f}\n")
print(open(f"{a.out}/DONE").read())

# correct every dev + test clip (input = 3a of core output) -> byt5_pred.csv
model = T5ForConditionalGeneration.from_pretrained(a.out).cuda().eval()
src = list(clips.src3a); res = [None] * len(src)
order = np.argsort([len(s) for s in src])
for i in range(0, len(order), 32):
    idx = order[i:i + 32]
    x = btok([src[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to("cuda")
    with torch.no_grad():
        y = model.generate(**x, max_new_tokens=int(x["input_ids"].shape[1] * 1.3) + 16, num_beams=1)
    for j, t in zip(idx, btok.batch_decode(y, skip_special_tokens=True)):
        res[j] = t
out = clips[["key", "split"]].assign(byt5=res)
out.to_csv(os.path.join(a.work, "byt5_pred.csv"), index=False, encoding="utf-8")
print(out.split.value_counts().to_dict(), "| changed:", float(np.mean([s != r for s, r in zip(src, res)])))
