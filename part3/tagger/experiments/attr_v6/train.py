"""Tagger v6 trainer (goal 2, 2026-11-19): MuRIL + parent BIO CRF (NUM / CODE / ABBR / NAME + reading language) + level-2 subclass head.

  python -m tagger.experiments.attr_v6.train --arm NAME --head ind|mask|fact|tok|flat16 --train FILE[:N][,FILE[:N]] --dev FILE \
         --items W/holy_out/v5_val_base/items.json --out W/tagger_v6/runs/NAME [--steps 6000] [--lambda-sub 1.0] [--seed 4]

Rows (JSONL): {id, pair, tokens, tags (v16 leaves, prompt v5a / rule16), langs, spans?}. `spans` = the attribute pass output
(dataset_generation/data/tagging_v6/attr.py): [{i, j, leaf, s: "LEAF.value" | "LEAF.*"}]. A row without `spans` (or a span with
`LEAF.*`) gives a PARTIAL level-2 label: the loss is -log of the summed probability of that leaf's subclasses.
Subclasses: shared.tags_v6.all_subclasses() (leaf.default + ASK values; 18).
Heads (level 2, on gold spans at train time, on CRF spans at decode):
  ind     one MLP per parent over its own subclasses (NUM 10, CODE 5, ABBR 2, NAME 1); span vector = [start, end, mean, context mean ±3]
  mask    one shared linear over all 18 subclasses, masked to the parent's subclasses
  fact    leaf head (masked to the parent's leaves) x context head per ASK leaf: p(sub) = p(leaf) p(value | leaf)
  tok     per-token subclass logits (shared, masked) summed over the span (goal-1 `two` way), no span vector
  flat16  reference: the goal-1 flat v16 CRF (no parents, no level 2; attrs never emitted)
Decode: parent spans from the CRF; level-2 argmax among the parent's subclasses -> v16 leaf (renderer labels) + attribute with its
probability. labels_tagger.json gets {labels, attrs (value if p >= --tau, else None), attr_p}. pred_v6.json keeps every span.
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
import torch.nn.functional as F
from torch import nn

from shared.rng import rng_for
from shared.tags_v6 import (
    ASK,
    LEAVES,
    PARENT,
    PARENTS,
    all_subclasses,
    attr_of,
    attr_ok,
    leaf_of,
    parent_subclasses,
)
from tagger.experiments.two_level.schemes import (
    LANGS,
    fine_of,
    label_set,
    renderer_labels,
    runs,
    to_scheme,
)
from tagger.experiments.two_level.train import CRF, MAX_LEN, MAX_WORDS, span_prf

SUBS = all_subclasses()
SUB_I = {s: k for k, s in enumerate(SUBS)}
PAR_SUBS = {p: [SUB_I[s] for s in parent_subclasses(p)] for p in PARENTS}
LEAF_SUBS = {leaf: [SUB_I[s] for s in SUBS if leaf_of(s) == leaf] for leaf in LEAVES}
GROUPS = {**PAR_SUBS, **LEAF_SUBS}       # level-1 class -> its subclasses (parent under scheme two, leaf under --level1 v16; NAME is both)
CTX_W = 3


# --------------------------------------------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, enc, n_joint, head):
        super().__init__()
        H = enc.config.hidden_size
        self.enc, self.head, self.crf, self.kind = enc, nn.Linear(H, n_joint), CRF(n_joint), head
        if head == "ind":
            self.l2 = nn.ModuleDict({p: nn.Sequential(nn.Linear(4 * H, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, len(GROUPS[p])))
                                     for p in GROUPS if len(GROUPS[p]) > 1})
        elif head == "mask":
            self.l2 = nn.Sequential(nn.Linear(4 * H, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, len(SUBS)))
        elif head == "fact":
            self.leaf = nn.Sequential(nn.Linear(4 * H, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, len(LEAVES)))
            self.ctx = nn.ModuleDict({l: nn.Sequential(nn.Linear(4 * H, 128), nn.GELU(), nn.Linear(128, len(LEAF_SUBS[l]))) for l in ASK})
        elif head == "tok":
            self.l2 = nn.Linear(H, len(SUBS))

    def word_states(self, input_ids, attention_mask, starts, wmask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return h.gather(1, starts.unsqueeze(-1).expand(-1, -1, h.size(-1))) * wmask.unsqueeze(-1)

    def span_vec(self, g, b, i, j, n):
        x = g[b]
        lo, hi = max(0, i - CTX_W), min(n, j + CTX_W)
        ctx = [k for k in range(lo, hi) if not (i <= k < j)]
        c = x[ctx].mean(0) if ctx else torch.zeros_like(x[0])
        return torch.cat([x[i], x[j - 1], x[i:j].mean(0), c])

    def sub_logprobs(self, g, b, i, j, n, parent):
        """log p over ALL subclasses (-inf outside the level-1 class's group): [len(SUBS)]"""
        out = torch.full((len(SUBS),), -1e4, device=g.device)
        idx = GROUPS[parent]
        if len(idx) == 1:
            out[idx[0]] = 0.0
            return out
        if self.kind == "ind":
            out[idx] = F.log_softmax(self.l2[parent](self.span_vec(g, b, i, j, n)), -1)
        elif self.kind == "mask":
            lg = self.l2(self.span_vec(g, b, i, j, n))
            out[idx] = F.log_softmax(lg[idx], -1)
        elif self.kind == "tok":
            lg = self.l2(g[b, i:j]).sum(0)
            out[idx] = F.log_softmax(lg[idx], -1)
        elif self.kind == "fact":
            v = self.span_vec(g, b, i, j, n)
            leaves = [l for l in LEAVES if PARENT[l] == parent] if parent in PAR_SUBS else [parent]
            li = [LEAVES.index(l) for l in leaves]
            lp = F.log_softmax(self.leaf(v)[li], -1)
            for k, l in enumerate(leaves):
                if l in ASK:
                    out[LEAF_SUBS[l]] = lp[k] + F.log_softmax(self.ctx[l](v), -1)
                else:
                    out[LEAF_SUBS[l][0]] = lp[k]
        return out


# ---------------------------------------------------------------------------------------------------------------- data
def load_rows(spec, scheme, rng, split=None):
    import gzip
    """FILE[:N][,FILE[:N]] (globs allowed): ok rows, first N after a seeded shuffle. Adds lab (CRF labels) and l2 targets."""
    import glob as G
    rows = []
    for part in spec.split(","):
        path, _, n = part.partition(":")
        rs = []
        fps = sorted(G.glob(path)) or ([] if "*" in path else [path])
        if not fps: print(f"warning: no file matches {path}; skipped", flush=True)
        for fp in fps:
            with (gzip.open if fp.endswith(".gz") else open)(fp, "rt", encoding="utf-8") as f:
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
        r["lab"], _ = to_scheme(r["tokens"], r["tags"], r["langs"], scheme)
        given = {(s["i"], s["j"]): s["s"] for s in r.get("spans") or [] if s.get("s")}
        for (i, j), v in list(given.items()):                      # targets the renderer would decline -> default (attr_ok)
            if not attr_ok(v, r["tokens"][i:j]): given[(i, j)] = leaf_of(v) + ".default"
        tgt = []
        for i, j, t, _l in runs(r["tags"], r["langs"]):
            if t not in PARENT or j > MAX_WORDS: continue
            s = given.get((i, j))
            allowed = [SUB_I[s]] if s in SUB_I and leaf_of(s) == t else LEAF_SUBS[t]
            tgt.append((i, j, PARENT[t] if scheme == "two" else t, allowed))
        r["l2"] = tgt
    return rows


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
    out = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device),
               "starts": torch.tensor([s + [0] * (W - len(s)) for s in starts]).to(device),
               "wmask": torch.tensor([[1] * n + [0] * (W - n) for n in nk]).bool().to(device), "nk": nk}
    if with_y:
        out["y"] = torch.tensor([[lab_index[l] for l in r["lab"][:n]] + [0] * (W - n) for r, n in zip(rows, nk)], device=device)
    return out


# ------------------------------------------------------------------------------------------------------------- predict
def crf_spans(labs):
    """CRF label strings (scheme two / v16) -> [(i, j, CLASS, lang)]"""
    spans = []
    for k, l in enumerate(labs):
        if "-" not in l: continue
        bi, rest = l.split("-", 1); c, lg = rest.rsplit(".", 1)
        if bi == "B" or not spans or spans[-1][1] != k or spans[-1][2] != c or spans[-1][3] != lg: spans.append([k, k + 1, c, lg])
        else: spans[-1][1] = k + 1
    return spans


@torch.no_grad()
def predict(net, tok, labels, word_lists, pairs, device, flat, bs=64):
    """-> per reply (v16 tags, langs, spans [(i, j, sub, p)])"""
    net.eval(); out = []
    idx = {l: i for i, l in enumerate(labels)}
    for s0 in range(0, len(word_lists), bs):
        chunk = [{"tokens": w} for w in word_lists[s0:s0 + bs]]
        b = batchify(tok, chunk, idx, device, with_y=False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            g = net.word_states(b["input_ids"], b["attention_mask"], b["starts"], b["wmask"])
        g = g.float(); em = net.head(g).float()
        for bi, pr in enumerate(pairs[s0:s0 + bs]):
            bad = "ta" if pr.startswith("hi") else "hi"
            for k, l in enumerate(labels):
                if l.lower() == bad or l.endswith("." + bad): em[bi, :, k] = -1e4
        m0 = b["wmask"].clone(); m0[:, 0] = True
        paths = net.crf.decode(em, m0)
        for bi, (p, n) in enumerate(zip(paths, b["nk"])):
            words = chunk[bi]["tokens"]
            labs = [labels[k] for k in p[:n]]
            tags, langs = ["PLAIN"] * len(words), [("hi" if pairs[s0 + bi].startswith("hi") else "ta")] * len(words)
            for k, l in enumerate(labs):
                if "-" not in l: langs[k] = l.lower()
            spans = []
            for i, j, c, lg in crf_spans(labs):
                if flat:
                    sub, pp = f"{c}.default", 1.0
                else:
                    lp = net.sub_logprobs(g, bi, i, j, n, c)            # leaf = argmax of summed subclass mass (F3 #1)
                    leaves = list(dict.fromkeys(leaf_of(SUBS[q]) for q in GROUPS[c]))
                    ll = torch.stack([lp[LEAF_SUBS[l]].logsumexp(0) for l in leaves])
                    leaf = leaves[int(ll.argmax())]; cond = (lp[LEAF_SUBS[leaf]] - ll.max()).exp()
                    k = int(cond.argmax()); sub, pp = SUBS[LEAF_SUBS[leaf][k]], float(cond[k])
                for x in range(i, j): tags[x], langs[x] = leaf_of(sub), lg
                spans.append((i, j, sub, round(pp, 4)))
            out.append((tags, langs, spans))
    net.train()
    return out


def predict_long(net, tok, labels, word_lists, pairs, device, flat):
    import re
    jobs = []
    for r, words in enumerate(word_lists):
        s = 0
        while s < len(words):
            e = min(len(words), s + MAX_WORDS)
            if e < len(words):
                e = max((i + 1 for i in range(s + MAX_WORDS // 2, e) if re.search(r"[.!?।]$", words[i])), default=e)
            jobs.append((r, s, e)); s = e
    got = predict(net, tok, labels, [word_lists[r][s:e] for r, s, e in jobs], [pairs[r] for r, _, _ in jobs], device, flat)
    out = [([None] * len(w), [None] * len(w), []) for w in word_lists]
    for (r, s, e), (t, l, sp) in zip(jobs, got):
        out[r][0][s:e] = t; out[r][1][s:e] = l; out[r][2].extend((i + s, j + s, sub, p) for i, j, sub, p in sp)
    return out


def l2_eval(rows, preds):
    """subclass accuracy on dev spans with a FULL level-2 label whose extent the tagger got right; per ASK leaf"""
    c = collections.Counter()
    for r, (_, _, sp) in zip(rows, preds):
        pm = {(i, j): s for i, j, s, _ in sp}
        for i, j, par, allowed in r["l2"]:
            if len(allowed) != 1 or (i, j) not in pm: continue
            gold = SUBS[allowed[0]]; leaf = leaf_of(gold)
            if leaf not in ASK: continue
            c[(leaf, "n")] += 1; c[(leaf, "ok")] += pm[(i, j)] == gold
            if attr_of(gold): c[(leaf, "pos")] += 1; c[(leaf, "tp")] += pm[(i, j)] == gold
            if attr_of(pm[(i, j)]): c[(leaf, "pred_pos")] += 1
    return {l: {"n": c[(l, "n")], "acc": round(c[(l, "ok")] / max(c[(l, "n")], 1), 4), "pos": c[(l, "pos")],
                    "recall": round(c[(l, "tp")] / max(c[(l, "pos")], 1), 4), "prec": round(c[(l, "tp")] / max(c[(l, "pred_pos")], 1), 4)} for l in ASK}


# --------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--head", choices=["ind", "mask", "fact", "tok", "flat16"], default="ind")
    ap.add_argument("--train", default=""); ap.add_argument("--dev", default="")
    ap.add_argument("--items", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default=os.environ.get("ENCODER", "google/muril-base-cased"))
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr-enc", type=float, default=5e-5); ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lambda-sub", type=float, default=1.0); ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--emit", choices=["v16", "v14"], default="v16"); ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--level1", choices=["two", "v16"], default="two", help="v16: flat v16 CRF, level 2 = the leaf's own subclasses")
    ap.add_argument("--init", default="", help="model.pt to start from (strict=False; e.g. goal-1 e2_v5_plus_v1 with --level1 v16)")
    ap.add_argument("--freeze", action="store_true", help="freeze encoder + CRF emissions/transitions (only level 2 trains)")
    ap.add_argument("--load", default="", help="skip training: load this run's model.pt and only decode")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train_log.txt", "a", encoding="utf-8")  # noqa: SIM115 - the handle is kept open or the call shares its statement
    def log(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    torch.manual_seed(a.seed); random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    flat = a.head == "flat16"; scheme = "v16" if flat or a.level1 == "v16" else "two"
    rows = load_rows(a.train, scheme, rng_for("tagger_v6_train", "rows"), split="train") if a.train and not a.load else []   # same rows for every arm
    rng = rng_for("tagger_v6_train", "order", str(a.seed))
    dev = load_rows(a.dev, scheme, rng_for("tagger_v6_train", "dev")) if a.dev else []
    if a.smoke: rows, dev, a.steps = rows[:256], dev[:64], 20
    labels = label_set(scheme); idx = {l: i for i, l in enumerate(labels)}
    bad = [l for r in rows for l in r["lab"] if l not in idx]
    assert not bad, f"labels outside the scheme: {collections.Counter(bad).most_common(5)}"
    full = collections.Counter(SUBS[t[3][0]] for r in rows for t in r["l2"] if len(t[3]) == 1)
    part = collections.Counter(leaf_of(SUBS[t[3][0]]) for r in rows for t in r["l2"] if len(t[3]) > 1)
    log(f"arm {a.arm} scheme {scheme} train {len(rows)} dev {len(dev)} labels {len(labels)} steps {a.steps} bs {a.bs} alpha 1.0 "
        f"head {a.head} lambda {a.lambda_sub} l2_full {dict(full.most_common())} l2_partial {dict(part.most_common())}")
    tok = AutoTokenizer.from_pretrained(a.encoder, use_fast=True)
    net = Net(AutoModel.from_pretrained(a.encoder), len(labels), a.head).to(device)
    for src in (a.init, a.load):
        if src:
            miss = net.load_state_dict(torch.load(src, map_location=device), strict=False)
            log(f"loaded {src}: missing {len(miss.missing_keys)} unexpected {len(miss.unexpected_keys)}")
    if a.freeze:
        for m in (net.enc, net.head, net.crf):
            for p_ in m.parameters(): p_.requires_grad = False
    if a.load: a.steps = 0
    enc_p = [p for p in net.enc.parameters() if p.requires_grad]
    head_p = [p for n, p in net.named_parameters() if not n.startswith("enc.") and p.requires_grad]
    opt = torch.optim.AdamW([g_ for g_ in ({"params": enc_p, "lr": a.lr_enc}, {"params": head_p, "lr": a.lr_head}) if g_["params"]], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * a.steps), max(a.steps, 1))
    order = []
    def next_batch():
        nonlocal order
        if len(order) < a.bs: order = list(range(len(rows))); rng.shuffle(order)
        take, order = order[:a.bs], order[a.bs:]
        return [rows[i] for i in take]
    t0 = time.time(); net.train()
    for step in range(1, a.steps + 1):
        batch = next_batch()
        b = batchify(tok, batch, idx, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            g = net.word_states(b["input_ids"], b["attention_mask"], b["starts"], b["wmask"])
        g = g.float(); em = net.head(g)
        m0 = b["wmask"].clone(); m0[:, 0] = True
        crf_loss = net.crf.nll(em, b["y"], m0)
        loss = crf_loss if not a.freeze else crf_loss.detach() * 0
        l2 = []
        if not flat:
            for bi, r in enumerate(batch):
                n = b["nk"][bi]
                for i, j, par, allowed in r["l2"]:
                    if j > n or len(GROUPS[par]) == 1 or set(allowed) == set(GROUPS[par]): continue   # nothing to learn
                    lp = net.sub_logprobs(g, bi, i, j, n, par)
                    l2.append(-torch.logsumexp(lp[allowed], 0))
            if l2: loss = loss + a.lambda_sub * torch.stack(l2).mean()
        if not loss.requires_grad: continue                            # frozen level 1 and no level-2 span in this batch
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if step % 200 == 0 or step == a.steps:
            log(f"step {step}/{a.steps} loss {loss.item():.4f} crf {crf_loss.item():.4f} l2 {(torch.stack(l2).mean().item() if l2 else 0):.4f} "
                f"{(time.time() - t0) / step:.3f}s/step")
    if not a.smoke and not a.load:                                     # save first: a decode bug must not lose the run (F3 #3)
        torch.save(net.state_dict(), out / "model.pt"); tok.save_pretrained(out)
        with open(out / "meta.json", "w") as _fh4:
            json.dump({"variant": f"v6_{a.head}", "joint": labels, "encoder": a.encoder, "scheme": scheme, "head": a.head, "subclasses": SUBS, "arm": a.arm,
                           "level1": a.level1}, _fh4, indent=1)
    res = {"arm": a.arm, "head": a.head, "level1": a.level1, "init": a.init, "freeze": a.freeze, "train": a.train, "n_train": len(rows), "steps": a.steps, "seed": a.seed, "lambda_sub": a.lambda_sub, "tau": a.tau,
               "minutes": round((time.time() - t0) / 60, 1)}
    if dev:
        preds = predict_long(net, tok, labels, [r["tokens"] for r in dev], [r["pair"] for r in dev], device, flat)
        res["dev"] = span_prf(dev, [(t, l) for t, l, _ in preds])
        res["dev_l2"] = l2_eval(dev, preds)
        log("dev span F1", json.dumps({k: v["f1"] for k, v in res["dev"].items()}))
        log("dev l2", json.dumps(res["dev_l2"]))
    if a.items:
        with open(a.items, encoding="utf-8") as _fh3:
            its = json.load(_fh3)["items"]
        preds = predict_long(net, tok, labels, [it["words"] for it in its], [it["pair"] for it in its], device, flat)
        lab, attrs, attr_p = {}, {}, {}
        for it, (t, l, sp) in zip(its, preds):
            lab[it["id"]] = renderer_labels(t, l, a.emit)
            av, ap_ = [None] * len(t), [None] * len(t)
            for i, j, sub, p in sp:
                v = attr_of(sub)
                if v:
                    for x in range(i, j): ap_[x] = p; av[x] = v if p >= a.tau else None
            attrs[it["id"]], attr_p[it["id"]] = av, ap_
        with open(out / "labels_tagger.json", "w", encoding="utf-8") as _fh2:
            json.dump({"labels": lab, "attrs": attrs, "attr_p": attr_p, "model": a.arm, "scheme": f"v6_{a.head}", "emit": a.emit},
                      _fh2, ensure_ascii=False)
        with open(out / "pred_v6.json", "w", encoding="utf-8") as _fh1:
            json.dump({it["id"]: {"tags": t, "langs": l, "spans": sp} for it, (t, l, sp) in zip(its, preds)},
                      _fh1, ensure_ascii=False)
    with open(out / "dev.json", "w") as _fh:
        json.dump(res, _fh, indent=1, sort_keys=True)
    log("done", json.dumps({k: v for k, v in res.items() if k not in ("dev", "dev_l2")}))


if __name__ == "__main__":
    main()
