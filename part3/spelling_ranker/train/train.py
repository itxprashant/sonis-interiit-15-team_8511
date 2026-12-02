"""Ranker head on the tagger's MuRIL: a LoRA adapter + one scoring layer; the tagger's weights stay frozen.

    python train.py train <tagger_dir> <out_dir> --train a.jsonl [b.jsonl ...] --dev d.jsonl [--steps N --bs 32 --lr 2e-4 --rank 16]
    python train.py eval  <tagger_dir> <out_dir> --dev d.jsonl [--group lang] [--pll <muril dir>]

A decision is one place in a reply and several candidate texts for it (spellings of a word, or readings of a span):
{left: [words], right: [words], orig: the written form, cands: [text], feat: [score per candidate] or absent, answer: index}.
Type-choice rows (type_choice/build.py: tokens, start, end, cands [{reading}]) are read as the same thing.

Each candidate is scored in place:   [CLS] left  CANDIDATE  right [SEP] orig [SEP]
score = w . mean(hidden states of the candidate's pieces) + a * feat.   Loss: cross-entropy over a decision's candidates.
Saved: <out_dir>/adapter (peft), head.pt (w, a), config.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import time
from pathlib import Path

import torch
from torch import nn

LEFT, RIGHT, CAND, ORIG = 56, 40, 40, 24                        # piece budgets


def load_rows(paths, cap=0):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as _fh1:
            for l in _fh1:
                if not l.strip(): continue
                r = json.loads(l)
                if "tokens" in r:                                    # a type-choice row
                    r = {"left": r["left"][-24:], "right": r["right"][:24], "orig": " ".join(r["tokens"][r["start"]:r["end"]]),
                             "cands": [c["reading"] for c in r["cands"]], "answer": r["answer"], "group": "+".join(r["gold_types"]),
                             "via": [c["via"] for c in r["cands"]], "conf": r.get("conf"), "split": r["split"], "pair": r["pair"]}
                if r["answer"] < 0 or len(r["cands"]) < 2: continue
                rows.append(r)
    if cap and len(rows) > cap: random.Random(0).shuffle(rows); rows = rows[:cap]
    return rows


class Ranker(nn.Module):
    def __init__(self, enc, hidden):
        super().__init__()
        self.enc, self.w, self.a = enc, nn.Linear(hidden, 1), nn.Parameter(torch.tensor(1.0))

    def forward(self, ids, att, tt, cmask, feat):
        h = self.enc(input_ids=ids, attention_mask=att, token_type_ids=tt).last_hidden_state.float()
        pooled = (h * cmask.unsqueeze(-1)).sum(1) / cmask.sum(1, keepdim=True).clamp(min=1)
        return self.w(pooled).squeeze(-1) + self.a * feat


class Coder:
    def __init__(self, tok):
        self.tok, self.memo = tok, {}

    def pieces(self, w):
        if w not in self.memo:
            if len(self.memo) > 2_000_000: self.memo.clear()
            self.memo[w] = self.tok.convert_tokens_to_ids(self.tok.tokenize(w)) or [self.tok.unk_token_id]
        return self.memo[w]

    def words(self, ws): return [x for w in ws for x in self.pieces(w)]

    def batch(self, rows, device):
        t, seqs, owner = self.tok, [], []
        for n, r in enumerate(rows):
            L, R, O = self.words(r["left"])[-LEFT:], self.words(r["right"])[:RIGHT], self.words(r["orig"].split())[:ORIG]
            feat = r.get("feat") or [0.0] * len(r["cands"])
            for c, f in zip(r["cands"], feat):
                C = self.words(c.split())[:CAND]
                a = [t.cls_token_id] + L; b = a + C + R + [t.sep_token_id]
                seqs.append((b + O + [t.sep_token_id], len(b), len(a), len(a) + len(C), f)); owner.append(n)
        T = max(len(s[0]) for s in seqs)
        ids = torch.full((len(seqs), T), t.pad_token_id); att = torch.zeros((len(seqs), T), dtype=torch.long)
        tt = torch.zeros((len(seqs), T), dtype=torch.long); cm = torch.zeros((len(seqs), T))
        for i, (s, first, a, b, _) in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; tt[i, first:len(s)] = 1; cm[i, a:b] = 1
        feat = torch.tensor([s[4] for s in seqs], dtype=torch.float)
        K = max(len(r["cands"]) for r in rows)
        slot = torch.full((len(rows), K), -1, dtype=torch.long); at = collections.Counter()
        for i, n in enumerate(owner): slot[n, at[n]] = i; at[n] += 1
        return [x.to(device) for x in (ids, att, tt, cm, feat)], slot.to(device), torch.tensor([r["answer"] for r in rows], device=device)


def scores(model, coder, rows, device, amp):
    xs, slot, gold = coder.batch(rows, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        s = model(*xs)
    s = s.float()
    table = torch.where(slot >= 0, s[slot.clamp(min=0)], torch.full_like(slot, -1e4, dtype=torch.float))
    return table, gold


def build(tagger_dir, rank, device, adapter=None):
    from peft import LoraConfig, PeftModel, get_peft_model

    if str(tagger_dir).endswith(".pt"):                          # a final_v7 checkpoint (C8: MuRIL-base, C8L: MuRIL-large): its own encoder
        from tagger.v7 import V7Tagger
        t = V7Tagger(tagger_dir, device="cpu")
        enc, tok = t.net.enc, t.tok
    elif (Path(tagger_dir) / "config.json").exists() and not (Path(tagger_dir) / "model.pt").exists():   # a public encoder folder
        from transformers import AutoModel                       # (raw MuRIL-large: one frozen base shared with the tagger's adapter)
        from tagger.v7 import load_tokenizer
        enc, tok = AutoModel.from_pretrained(tagger_dir), load_tokenizer(str(tagger_dir))
    else:
        from tagger.muril import MurilTagger
        t = MurilTagger(tagger_dir, encoder=os.environ.get("ENCODER") or None, device="cpu")   # ENCODER: a local MuRIL folder (config only) when offline
        enc, tok = t.net.enc, t.tok
    hidden = enc.config.hidden_size
    for p in enc.parameters(): p.requires_grad = False
    if adapter: enc = PeftModel.from_pretrained(enc, adapter)
    else: enc = get_peft_model(enc, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=["query", "value"]))
    return Ranker(enc, hidden).to(device), Coder(tok)


@torch.no_grad()
def evaluate(model, coder, rows, device, amp, bs=64, group=None, pll=None):
    model.eval(); hit = collections.Counter(); tot = collections.Counter()
    rr = None
    if pll:
        from frontend.common.mlm_scorer import MaskedLMScorer
        rr = MaskedLMScorer.load(pll, device)
    order = sorted(range(len(rows)), key=lambda i: sum(len(w) for w in rows[i]["left"] + rows[i]["right"]))
    for i in range(0, len(order), bs):
        part = [rows[j] for j in order[i:i + bs]]
        table, _gold = scores(model, coder, part, device, amp)
        pick = table.argmax(-1).tolist()
        for r, p in zip(part, pick):
            keys = ["all"] + ([str(r.get(group))] if group else [])
            feat = r.get("feat"); first = max(range(len(feat)), key=lambda k: feat[k]) if feat else None
            if "via" in r: first = next((k for k, v in enumerate(r["via"]) if "tagger" in v), None)
            if rr is not None:
                pl = rr.pll(r["left"], r["right"], r["cands"]); f = feat or [0.0] * len(pl)
                base = max(range(len(pl)), key=lambda k: f[k] + 0.2 * pl[k])
            for k in keys:
                tot[k] += 1; hit[k, "ranker"] += p == r["answer"]; hit[k, "chance"] += 1 / len(r["cands"])
                if first is not None: hit[k, "first"] += first == r["answer"]; tot[k, "first"] += 1
                if rr is not None: hit[k, "pll"] += base == r["answer"]
    model.train()
    out = {}
    for k in [x for x in tot if isinstance(x, str)]:
        out[k] = {"n": tot[k], "ranker": round(100 * hit[k, "ranker"] / tot[k], 2), "chance": round(100 * hit[k, "chance"] / tot[k], 2)}
        if tot[k, "first"]: out[k]["first"] = round(100 * hit[k, "first"] / tot[k], 2); out[k]["n_first"] = tot[k, "first"]
        if rr is not None: out[k]["pll"] = round(100 * hit[k, "pll"] / tot[k], 2)
    return out


def save(model, a, log, t0):
    model.enc.save_pretrained(a.out_dir + "/adapter")
    torch.save({"w": model.w.state_dict(), "a": model.a.data.cpu()}, a.out_dir + "/head.pt")
    with open(a.out_dir + "/config.json", "w") as _fh:
        json.dump(dict(vars(a), log=log, seconds=round(time.time() - t0)), _fh, indent=1)


def main():
    torch.manual_seed(0)                      # the head's starting weights (data order: random.Random(0) below)
    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("tagger_dir"); ap.add_argument("out_dir")
    ap.add_argument("--train", nargs="*", default=[]); ap.add_argument("--dev", nargs="*", default=[])
    ap.add_argument("--steps", type=int, default=0); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--cap", type=int, default=0); ap.add_argument("--dev_cap", type=int, default=5000)
    ap.add_argument("--group", default=None); ap.add_argument("--pll", default=None); ap.add_argument("--eval_every", type=int, default=2000)
    a = ap.parse_args()
    import os
    device = "cuda" if torch.cuda.is_available() else "cpu"; amp = device == "cuda"
    os.makedirs(a.out_dir, exist_ok=True)
    dev = load_rows(a.dev, a.dev_cap)
    if a.mode == "eval":
        model, coder = build(a.tagger_dir, a.rank, device, adapter=a.out_dir + "/adapter")
        head = torch.load(a.out_dir + "/head.pt", map_location=device); model.w.load_state_dict(head["w"]); model.a.data = head["a"].to(device)
        res = evaluate(model, coder, dev, device, amp, group=a.group, pll=a.pll)
        print(json.dumps(res, indent=1, ensure_ascii=False)); json.dump(res, open(a.out_dir + "/eval_" + os.path.basename(a.dev[0]) + ".json", "w"), indent=1)  # noqa: SIM115 - the handle is kept open or the call shares its statement
        return
    rows = load_rows(a.train, a.cap); model, coder = build(a.tagger_dir, a.rank, device)
    steps = a.steps or len(rows) // a.bs
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"train {len(rows)} dev {len(dev)} steps {steps} trainable {sum(p.numel() for p in params)} device {device}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, steps // 20), max(0.0, (steps - s) / max(1, steps - steps // 20))))
    rng, t0, run, log = random.Random(0), time.time(), 0.0, []
    order = list(range(len(rows))); rng.shuffle(order); at = 0
    for step in range(1, steps + 1):
        if at + a.bs > len(order): rng.shuffle(order); at = 0
        part = [rows[j] for j in order[at:at + a.bs]]; at += a.bs
        table, gold = scores(model, coder, part, device, amp)
        loss = nn.functional.cross_entropy(table, gold)
        loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        run += loss.item()
        if step % 100 == 0: print(step, round(run / 100, 4), round(time.time() - t0), flush=True); run = 0.0
        if dev and (step % a.eval_every == 0 or step == steps):
            res = evaluate(model, coder, dev, device, amp, group=a.group); log.append(dict(step=step, **res["all"])); print("dev", step, res["all"], flush=True)
            save(model, a, log, t0)                              # every evaluation: a job cut by walltime keeps its last state
    save(model, a, log, t0)


if __name__ == "__main__":
    main()
