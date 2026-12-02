"""Sprint E1/E2 trainer: MuRIL + CRF word tagger under four label schemes, one GPU (tagger v5 sprint, 2026-11-19).

  python -m tagger.experiments.two_level.train --arm NAME --scheme v16 --train FILE[:N][,FILE[:N]] --dev FILE \
         --items W/holy_out/v5_val_base/items.json --out W/tagger_v5/runs/NAME [--steps 4000] [--alpha 1.0] [--seed 4]

Rows (JSONL): {id, pair, split, tokens, tags, langs} with one FINE tag per token: prompt v5a's 16 tags
(dataset_generation/data/tagging_v5/prompt.py) or v3e's 14 (gemma_v1). A span = consecutive tokens with the same tag and lang.
Schemes (what the CRF predicts; every scheme is projected back to v16 labels, then to the renderer's labels):
  v14   the 14 TAGGER_CLASSES (TITLE/SHORT -> ABBREVIATION, SCORE -> CARDINAL): the reference recipe
  v16   the 16 v5a classes, flat
  comp  v16 with RANGE as composition: endpoint tokens carry the range's kind (MONEY/DATETIME/MEASURE/CARDINAL), the
        connector word is JOIN; a maximal KIND (JOIN KIND)+ run becomes RANGE again (one token with digit-dash-digit too)
  two   root CRF over the families NUM / CODE / ABBR / NAME + a per-token sub-class head (16-way, masked to the family);
        a root span's class = the family member with the highest mean sub-logit over the span
Output in --out: model.pt, meta.json (+ tokenizer, flat schemes load in tagger.muril.MurilTagger), dev.json (span P/R/F1 per class on
the dev rows, exact extent), labels_tagger.json (eval items, renderer labels: v16 classes, or v14 with --emit v14), train_log.txt.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from shared.rng import rng_for
from tagger.crf import CRF

from .schemes import (
    LANGS,
    TO14,
    V16,
    decode_to_v16,
    fine_of,
    label_set,
    renderer_labels,
    runs,
    to_scheme,
)

MAX_WORDS, MAX_LEN = 60, 192


# --------------------------------------------------------------------------------------------------------------- model
class Net(nn.Module):
    """the same layer names as tagger.muril._Net (enc, head, crf) so flat schemes load there; 'sub' only for scheme two"""
    def __init__(self, enc, n_joint, n_sub=0):
        super().__init__()
        self.enc, self.head, self.crf = enc, nn.Linear(enc.config.hidden_size, n_joint), CRF(n_joint)
        self.sub = nn.Linear(enc.config.hidden_size, n_sub) if n_sub else None

    def word_states(self, input_ids, attention_mask, starts, wmask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return h.gather(1, starts.unsqueeze(-1).expand(-1, -1, h.size(-1))) * wmask.unsqueeze(-1)


def batchify(tok, rows, lab_index, device, with_y=True):
    words = [r["tokens"][:MAX_WORDS] for r in rows]
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    starts, nk = [], []
    for b in range(len(words)):
        seen, st = set(), []
        for pos, w in enumerate(enc.word_ids(b)):
            if w is not None and w not in seen: seen.add(w); st.append(pos)
        starts.append(st); nk.append(len(st))
    W = max(max(nk), 1)
    st = torch.tensor([s + [0] * (W - len(s)) for s in starts])
    wm = torch.tensor([[1] * n + [0] * (W - n) for n in nk]).bool()
    out = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device), "starts": st.to(device),
               "wmask": wm.to(device), "nk": nk}
    if with_y:
        out["y"] = torch.tensor([[lab_index[l] for l in r["lab"][:n]] + [0] * (W - n) for r, n in zip(rows, nk)], device=device)
        out["sub"] = torch.tensor([[(V16.index(s) if s in V16 else -100) for s in r["sub"][:n]] + [-100] * (W - n) for r, n in zip(rows, nk)], device=device)
    return out


# ---------------------------------------------------------------------------------------------------------------- data
def load_rows(spec, scheme, rng, split=None):
    """FILE[:N][,FILE[:N]]: rows with status ok (if present), first N after a seeded shuffle"""
    rows = []
    for part in spec.split(","):
        path, _, n = part.partition(":")
        rs = []
        op = __import__("gzip").open if path.endswith(".gz") else open
        with op(path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("status", "ok") != "ok" or not r.get("tokens") or r.get("source", "").startswith("claude_synth"): continue
                if any(t is None for t in r["tags"]) or any(l not in LANGS for l in r["langs"]): continue
                if split and r.get("split", split) != split: continue
                rs.append(r)
        rng.shuffle(rs)
        if n: rs = rs[:int(n)]
        rows += rs
    for r in rows:
        r["tags"] = [fine_of(t) for t in r["tags"]]
        r["lab"], r["sub"] = to_scheme(r["tokens"], r["tags"], r["langs"], scheme)
    return rows


def sampler_weights(rows, alpha):
    """class-temperature sampling: a row's weight = max over its classes of (freq_c / total)^(alpha-1)"""
    if alpha >= 1: return None
    cnt = collections.Counter(t for r in rows for t in set(r["tags"]) if t != "PLAIN")
    tot = sum(cnt.values())
    return [max([(cnt[t] / tot) ** (alpha - 1) for t in set(r["tags"]) if t != "PLAIN"] or [1.0]) for r in rows]


# ------------------------------------------------------------------------------------------------------------- predict
@torch.no_grad()
def predict(net, tok, labels, word_lists, pairs, scheme, device, bs=64):
    net.eval(); out = []
    idx = {l: i for i, l in enumerate(labels)}
    for i in range(0, len(word_lists), bs):
        chunk = [{"tokens": w} for w in word_lists[i:i + bs]]
        b = batchify(tok, chunk, idx, device, with_y=False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            g = net.word_states(b["input_ids"], b["attention_mask"], b["starts"], b["wmask"])
        g = g.float(); em = net.head(g).float()
        for bi, pr in enumerate(pairs[i:i + bs]):                    # the pair masks the impossible language
            bad = "ta" if pr.startswith("hi") else "hi"
            for k, l in enumerate(labels):
                if l.lower() == bad or l.endswith("." + bad): em[bi, :, k] = -1e4
        m0 = b["wmask"].clone(); m0[:, 0] = True
        paths = net.crf.decode(em, m0)
        subl = net.sub(g).float() if net.sub is not None else None
        for bi, (p, n) in enumerate(zip(paths, b["nk"])):
            words = chunk[bi]["tokens"]
            labs = [labels[k] for k in p[:n]]
            tags, langs = decode_to_v16(words[:n], labs, subl[bi, :n].tolist() if subl is not None else None, scheme)
            tags += ["PLAIN"] * (len(words) - n); langs += [("hi" if pairs[i + bi].startswith("hi") else "ta")] * (len(words) - n)
            out.append((tags, langs))
    net.train()
    return out


def predict_long(net, tok, labels, word_lists, pairs, scheme, device):
    """replies longer than MAX_WORDS: tag in windows (cut after a sentence end), then join"""
    jobs = []
    for r, words in enumerate(word_lists):
        s = 0
        while s < len(words):
            e = min(len(words), s + MAX_WORDS)
            if e < len(words):
                e = max((i + 1 for i in range(s + MAX_WORDS // 2, e) if re.search(r"[.!?।]$", words[i])), default=e)
            jobs.append((r, s, e)); s = e
    got = predict(net, tok, labels, [word_lists[r][s:e] for r, s, e in jobs], [pairs[r] for r, _, _ in jobs], scheme, device)
    out = [([None] * len(w), [None] * len(w)) for w in word_lists]
    for (r, s, e), (t, l) in zip(jobs, got):
        out[r][0][s:e] = t; out[r][1][s:e] = l
    return out


def span_prf(gold_rows, preds, proj14=False):
    """exact-extent span P/R/F1 per v16 class (lang ignored) + overall"""
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    for r, (pt, pl) in zip(gold_rows, preds):
        gt = [fine_of(x) for x in r["tags"]]
        if proj14: gt = [TO14.get(x, x) for x in gt]
        g = {(s, e, t) for s, e, t, _ in runs(gt, r["langs"])}
        p = {(s, e, t) for s, e, t, _ in runs(pt, pl)}
        for x in g & p: tp[x[2]] += 1
        for x in p - g: fp[x[2]] += 1
        for x in g - p: fn[x[2]] += 1
    res = {}
    for c in sorted(set(tp) | set(fp) | set(fn)) + ["ALL"]:
        a = sum(tp.values()) if c == "ALL" else tp[c]; b = sum(fp.values()) if c == "ALL" else fp[c]; d = sum(fn.values()) if c == "ALL" else fn[c]
        P = a / (a + b) if a + b else 0.0; R = a / (a + d) if a + d else 0.0
        res[c] = {"p": round(P, 4), "r": round(R, 4), "f1": round(2 * P * R / (P + R), 4) if P + R else 0.0, "n": a + d}
    return res


# --------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--scheme", choices=["v14", "v16", "comp", "two"], default="v16")
    ap.add_argument("--train", default=""); ap.add_argument("--dev", default="")
    ap.add_argument("--load", default="", help="predict only: a finished arm's dir (model.pt, meta.json); writes labels for --items")
    ap.add_argument("--items", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default=os.environ.get("ENCODER", "google/muril-base-cased"))
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr-enc", type=float, default=5e-5); ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--lambda-sub", type=float, default=1.0)
    ap.add_argument("--emit", choices=["v16", "v14"], default="v16"); ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train_log.txt", "a", encoding="utf-8")  # noqa: SIM115 - the handle is kept open or the call shares its statement
    def log(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    torch.manual_seed(a.seed); random.seed(a.seed)
    rng = rng_for("tagger_v5_train", a.arm)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.load:                                   # predict only: scheme from the arm's meta, no training, nothing saved
        with open(Path(a.load) / "meta.json") as _fh5:
            a.scheme = json.load(_fh5)["scheme"]
    rows = load_rows(a.train, a.scheme, rng, split="train") if a.train else []
    dev = load_rows(a.dev, a.scheme, rng_for("tagger_v5_train", "dev")) if a.dev else []
    if a.smoke: rows, dev, a.steps = rows[:256], dev[:64], 20
    if a.load: a.steps = 0
    labels = label_set(a.scheme); idx = {l: i for i, l in enumerate(labels)}
    bad = [l for r in rows for l in r["lab"] if l not in idx]
    assert not bad, f"labels outside the scheme: {collections.Counter(bad).most_common(5)}"
    log(f"arm {a.arm} scheme {a.scheme} train {len(rows)} dev {len(dev)} labels {len(labels)} steps {a.steps} bs {a.bs} alpha {a.alpha} "
        f"classes {dict(collections.Counter(t for r in rows for s, e, t, _ in runs(r['tags'], r['langs'])).most_common())}")
    tok = AutoTokenizer.from_pretrained(a.encoder, use_fast=True)
    enc = AutoModel.from_pretrained(a.encoder)
    net = Net(enc, len(labels), len(V16) if a.scheme == "two" else 0).to(device)
    if a.load: net.load_state_dict(torch.load(Path(a.load) / "model.pt", map_location=device))
    enc_p = list(net.enc.parameters()); head_p = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr_enc}, {"params": head_p, "lr": a.lr_head}], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * a.steps), a.steps)
    w = sampler_weights(rows, a.alpha)
    order = []
    def next_batch():
        nonlocal order
        if w is not None: return rng.choices(rows, weights=w, k=a.bs)
        if len(order) < a.bs: order = list(range(len(rows))); rng.shuffle(order)
        take, order = order[:a.bs], order[a.bs:]
        return [rows[i] for i in take]
    t0 = time.time(); net.train()
    for step in range(1, a.steps + 1):
        b = batchify(tok, next_batch(), idx, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            g = net.word_states(b["input_ids"], b["attention_mask"], b["starts"], b["wmask"])
        g = g.float(); em = net.head(g)
        m0 = b["wmask"].clone(); m0[:, 0] = True
        loss = net.crf.nll(em, b["y"], m0)
        if net.sub is not None:
            loss = loss + a.lambda_sub * F.cross_entropy(net.sub(g).reshape(-1, len(V16)), b["sub"].reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if step % 200 == 0 or step == a.steps:
            log(f"step {step}/{a.steps} loss {loss.item():.4f} {(time.time() - t0) / step:.3f}s/step")
    res = {"arm": a.arm, "scheme": a.scheme, "train": a.train, "n_train": len(rows), "steps": a.steps, "alpha": a.alpha, "seed": a.seed, "lr_enc": a.lr_enc, "bs": a.bs,
               "minutes": round((time.time() - t0) / 60, 1)}
    if dev:
        preds = predict_long(net, tok, labels, [r["tokens"] for r in dev], [r["pair"] for r in dev], a.scheme, device)
        res["dev"] = span_prf(dev, preds, proj14=a.scheme == "v14")
        log("dev span F1", json.dumps({k: v["f1"] for k, v in res["dev"].items()}))
    if a.items:
        with open(a.items, encoding="utf-8") as _fh4:
            its = json.load(_fh4)["items"]
        preds = predict_long(net, tok, labels, [it["words"] for it in its], [it["pair"] for it in its], a.scheme, device)
        lab = {it["id"]: renderer_labels(t, l, a.emit) for it, (t, l) in zip(its, preds)}
        with open(out / "labels_tagger.json", "w", encoding="utf-8") as _fh3:
            json.dump({"labels": lab, "model": a.arm, "scheme": a.scheme, "emit": a.emit}, _fh3, ensure_ascii=False)
        with open(out / "pred_v16.json", "w", encoding="utf-8") as _fh2:
            json.dump({it["id"]: {"tags": t, "langs": l} for it, (t, l) in zip(its, preds)}, _fh2, ensure_ascii=False)
    with open(out / "dev.json", "w") as _fh1:
        json.dump(res, _fh1, indent=1, sort_keys=True)
    if not a.smoke and not a.load:
        torch.save(net.state_dict(), out / "model.pt"); tok.save_pretrained(out)
        with open(out / "meta.json", "w") as _fh:
            json.dump({"variant": "V2" if a.scheme in ("v14", "v16") else f"v5_{a.scheme}", "joint": labels, "encoder": a.encoder, "scheme": a.scheme,
                           "arm": a.arm}, _fh, indent=1)
    log("done", json.dumps({k: v for k, v in res.items() if k != "dev"}))


if __name__ == "__main__":
    main()
