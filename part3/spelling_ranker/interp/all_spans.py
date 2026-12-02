"""Linear probes on every held-out span and word, against the tagger's own output, for the trained tagger and stock MuRIL.

    python all_spans.py <tagger_dir> <corpus.jsonl.gz> <tagged_heldout.jsonl> <out.json>

Span probe: the type of a labelled span from the mean hidden state of its words (the span's edges are given).
Word probe: the type of every word, plain words included (nothing is given): the job the tagger's own output layer does.
Probes are trained on training-split sentences and tested on the held-out splits. sure = the tagger's lowest word
confidence in the span (or the word's confidence) >= 0.98.
"""
import collections
import gzip
import json
import random
import sys

import torch
from transformers import AutoModel

from tagger.muril import MurilTagger

TAG, CORPUS, TAGGED, OUT = sys.argv[1:5]
N_TRAIN, LAYERS, TAU = 9000, (8, 12), 0.98
torch.set_num_threads(4); torch.manual_seed(0); rng = random.Random(0)


def typ(l): return l[2:].split(".")[0] if l[1:2] == "-" else "PLAIN"


tagged = {}
with open(TAGGED, encoding="utf-8") as _fh3:
    for l in _fh3:
        r = json.loads(l); tagged[r["id"]] = r
held, pool_span, pool_any = [], [], []
with gzip.open(CORPUS, "rt", encoding="utf-8") as _fh2:
    for l in _fh2:
        r = json.loads(l)
        if not all(r["mask"]) or not 2 <= len(r["tokens"]) <= 120: continue
        if r["id"] in tagged: held.append(r)
        elif r["split"] == "train" and rng.random() < 0.08: (pool_span if any(t != "PLAIN" for t in r["tags"]) else pool_any).append(r)
rng.shuffle(pool_span); rng.shuffle(pool_any)
train = pool_span[:N_TRAIN * 2 // 3] + pool_any[:N_TRAIN // 3]
types = sorted({t for r in train for t in r["tags"]})
print("train sentences", len(train), "held-out sentences", len(held), "types", len(types), flush=True)


def spans(r):
    out, i, T, G = [], 0, r["tags"], r["langs"]
    while i < len(T):
        j = i + 1
        while j < len(T) and T[j] == T[i] and G[j] == G[i]: j += 1
        if T[i] != "PLAIN": out.append((i, j, T[i]))
        i = j
    return out


@torch.no_grad()
def encode(enc, tok, rows):
    """-> {layer: words x 768 (float16)}, and the first word row of each sentence (-1: cut by the length limit)"""
    feats, first, n = {L: [] for L in LAYERS}, {}, 0
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["tokens"]))
    for a in range(0, len(order), 48):
        part = [rows[i] for i in order[a:a + 48]]
        e = tok([r["tokens"] for r in part], is_split_into_words=True, truncation=True, max_length=256, padding=True, return_tensors="pt")
        hs = enc(input_ids=e["input_ids"], attention_mask=e["attention_mask"], output_hidden_states=True).hidden_states
        for b, r in enumerate(part):
            seen, pos = set(), []
            for p, w in enumerate(e.word_ids(b)):
                if w is not None and w not in seen: seen.add(w); pos.append(p)
            if len(pos) != len(r["tokens"]): first[r["id"]] = -1; continue
            first[r["id"]] = n; n += len(pos)
            for L in LAYERS: feats[L].append(hs[L][b, pos].half())
        if (a // 48) % 60 == 0: print("  encoded", a, len(order), flush=True)
    return {L: torch.cat(v) for L, v in feats.items()}, first


def fit(X, y, Xt, epochs):
    X, Xt = X.float(), Xt.float(); mu, sd = X.mean(0), X.std(0) + 1e-6; X, Xt = (X - mu) / sd, (Xt - mu) / sd
    lin = torch.nn.Linear(X.shape[1], len(types)); opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 512):
            j = perm[i:i + 512]; loss = torch.nn.functional.cross_entropy(lin(X[j]), y[j]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return lin(Xt).argmax(-1)


def table(rows, keys):
    """rows: [(group flags, {method: right})] -> {group: {n, method: %}}"""
    out = {}
    for g in keys:
        sel = [m for flags, m in rows if g in flags]
        if sel: out[g] = dict(n=len(sel), **{k: round(100 * sum(m[k] for m in sel) / len(sel), 2) for k in sel[0]})
    return out


def run(name, enc, tok):
    Ftr, first_tr = encode(enc, tok, train); Fte, first_te = encode(enc, tok, held)
    res = {}
    for L in LAYERS:
        # ---- spans
        Xs, ys, Xt, meta = [], [], [], []
        for r in train:
            f = first_tr[r["id"]]
            if f < 0: continue
            for a, b, T in spans(r): Xs.append(Ftr[L][f + a:f + b].float().mean(0)); ys.append(types.index(T))
        for r in held:
            f = first_te[r["id"]]
            if f < 0: continue
            tg = tagged[r["id"]]
            if len(tg["labels"]) != len(r["tokens"]): continue
            for a, b, T in spans(r):
                if T not in types: continue
                lab = tg["labels"][a:b]; ty = [typ(x) for x in lab]
                vote = collections.Counter()
                for top in tg["top"][a:b]:
                    for t3, p in top: vote[t3] += p
                nxt = tg["labels"][b] if b < len(tg["labels"]) else "O"
                exact = all(x == T for x in ty) and lab[0][:2] == "B-" and all(x[:2] == "I-" for x in lab[1:]) and not (nxt[:2] == "I-" and typ(nxt) == T)
                sure = min(tg["conf"][a:b]) >= TAU
                Xt.append(Fte[L][f + a:f + b].float().mean(0))
                meta.append({"T": T, "sure": sure, "exact": exact, "all_words": all(x == T for x in ty), "vote": vote.most_common(1)[0][0] == T})
        pred = fit(torch.stack(Xs), torch.tensor(ys), torch.stack(Xt), 60)
        rows = [(("all", "sure" if m["sure"] else "unsure", m["T"]), {"probe": types[int(p)] == m["T"], "tagger exact span": m["exact"],
                 "tagger all words typed right": m["all_words"], "tagger vote over the span": m["vote"]}) for m, p in zip(meta, pred)]
        res[f"spans L{L}"] = dict(n_train=len(Xs), **table(rows, ["all", "sure", "unsure"] + types))
        print(name, "spans layer", L, {k: res[f"spans L{L}"][k] for k in ("all", "sure", "unsure")}, flush=True)
        # ---- words
        Xs, ys, Xt, meta = [], [], [], []
        for r in train:
            f = first_tr[r["id"]]
            if f >= 0: Xs.append(Ftr[L][f:f + len(r["tokens"])]); ys += [types.index(t) for t in r["tags"]]
        for r in held:
            f = first_te[r["id"]]; tg = tagged[r["id"]]
            if f < 0 or len(tg["labels"]) != len(r["tokens"]): continue
            Xt.append(Fte[L][f:f + len(r["tokens"])])
            meta += [{"T": t, "sure": c >= TAU, "tag": typ(l) == t} for t, l, c in zip(r["tags"], tg["labels"], tg["conf"]) ]
        pred = fit(torch.cat(Xs), torch.tensor(ys), torch.cat(Xt), 12)
        rows = [(("all", "sure" if m["sure"] else "unsure", "span words" if m["T"] != "PLAIN" else "plain words"),
                 {"probe": types[int(p)] == m["T"] if m["T"] in types else False, "tagger": m["tag"]}) for m, p in zip(meta, pred)]
        res[f"words L{L}"] = dict(n_train=len(ys), **table(rows, ["all", "sure", "unsure", "span words", "plain words"]))
        print(name, "words layer", L, res[f"words L{L}"], flush=True)
    return res


t = MurilTagger(TAG, device="cpu")
out = {"tagger": run("tagger", t.net.enc, t.tok)}
with open(OUT, "w") as _fh1:
    json.dump(out, _fh1, indent=1)
base = AutoModel.from_pretrained("google/muril-base-cased").eval()
out["stock MuRIL"] = run("stock", base, t.tok)
with open(OUT, "w") as _fh:
    json.dump(out, _fh, indent=1)
