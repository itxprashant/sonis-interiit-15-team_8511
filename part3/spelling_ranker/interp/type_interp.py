"""What does the type-choice ranker use, and does the frozen tagger already hold the answer?

    python type_interp.py <tagger_dir> <adapter_out_dir> <choices_heldout.jsonl> <choices_train.jsonl> <out.json> [steps: probe,ablate,layers,attr]

probe   linear probe per layer of the frozen tagger (no adapter): span type from the mean hidden state of the span's words
ablate  ranker accuracy with parts of the input removed (written form, context, both) and with the adapter switched off
layers  LoRA update size per layer, and accuracy with one layer's LoRA switched off
attr    gradient x input share of each input part (left, candidate, right, written form), right vs wrong decisions
"""
import collections
import json
import random
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/train")
import train as T

TAG, AD, HELD, TRAIN, OUT = sys.argv[1:6]
STEPS = (sys.argv[6] if len(sys.argv) > 6 else "probe,ablate,layers,attr").split(",")
torch.set_num_threads(4); torch.manual_seed(0)
res = {}


def dump():
    with open(OUT, "w") as _fh1:
        json.dump(res, _fh1, indent=1, ensure_ascii=False)


def raw(path, cap=0, single=False):
    with open(path, encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh if l.strip()]
    if single: rows = [r for r in rows if len(r["gold_types"]) == 1]
    if cap and len(rows) > cap: random.Random(0).shuffle(rows); rows = rows[:cap]
    return rows


# ---------------------------------------------------------------- probe
if "probe" in STEPS:
    import os

    from tagger.muril import MurilTagger
    t = MurilTagger(TAG, encoder=os.environ.get("ENCODER") or None, device="cpu")
    tr, te = raw(TRAIN, 6000, single=True), raw(HELD, single=True)
    types = sorted({r["gold_types"][0] for r in tr})
    te = [r for r in te if r["gold_types"][0] in types]

    @torch.no_grad()
    def reps(rows):
        out = []
        rows = sorted(rows, key=lambda r: len(r["tokens"]))
        for i in range(0, len(rows), 32):
            part = rows[i:i + 32]
            enc = t.tok([r["tokens"] for r in part], is_split_into_words=True, truncation=True, max_length=256, padding=True, return_tensors="pt")
            hs = t.net.enc(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True).hidden_states
            for b, r in enumerate(part):
                seen, pos = set(), []
                for p, w in enumerate(enc.word_ids(b)):
                    if w is not None and w not in seen:
                        seen.add(w)
                        if r["start"] <= w < r["end"]: pos.append(p)
                if not pos: continue
                out.append((r, torch.stack([h[b, pos].mean(0) for h in hs])))
        return out

    R_tr, R_te = reps(tr), reps(te)
    y_tr = torch.tensor([types.index(r["gold_types"][0]) for r, _ in R_tr]); y_te = torch.tensor([types.index(r["gold_types"][0]) for r, _ in R_te])
    res["probe"] = {"n_train": len(R_tr), "n_test": len(R_te), "types": types,
                        "tagger_reading_right": round(100 * sum(r["tagger_right"] for r, _ in R_te) / len(R_te), 1), "layers": {}}
    for L in range(13):
        X, Xt = torch.stack([h[L] for _, h in R_tr]), torch.stack([h[L] for _, h in R_te])
        mu, sd = X.mean(0), X.std(0) + 1e-6; X, Xt = (X - mu) / sd, (Xt - mu) / sd
        lin = torch.nn.Linear(768, len(types)); opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-2)
        for ep in range(60):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), 256):
                j = perm[i:i + 256]; loss = torch.nn.functional.cross_entropy(lin(X[j]), y_tr[j]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pred = lin(Xt).argmax(-1); acc_tr = (lin(X).argmax(-1) == y_tr).float().mean().item()
        per = {}
        for k, ty in enumerate(types):
            m = y_te == k
            if m.sum() >= 8: per[ty] = [int(m.sum()), round(100 * (pred[m] == k).float().mean().item(), 1)]
        res["probe"]["layers"][L] = {"train": round(100 * acc_tr, 1), "test": round(100 * (pred == y_te).float().mean().item(), 1), "per": per}
        print("probe layer", L, res["probe"]["layers"][L]["train"], res["probe"]["layers"][L]["test"], flush=True)
    del t; dump()

# ---------------------------------------------------------------- the ranker
if set(STEPS) & {"ablate", "layers", "attr"}:
    model, coder = T.build(TAG, 16, "cpu", adapter=AD + "/adapter")
    head = torch.load(AD + "/head.pt", map_location="cpu"); model.w.load_state_dict(head["w"]); model.a.data = head["a"]
    model.eval()
    rows = T.load_rows([HELD])
    lora = [(n, m) for n, m in model.enc.named_modules() if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {})]
    base_scale = {n: m.scaling["default"] for n, m in lora}

    @torch.no_grad()
    def acc(rs):
        hit = collections.Counter(); tot = collections.Counter(); picks = []
        order = sorted(range(len(rs)), key=lambda i: len(rs[i]["left"]) + len(rs[i]["right"]))
        for i in range(0, len(order), 48):
            part = [rs[j] for j in order[i:i + 48]]
            table, _gold = T.scores(model, coder, part, "cpu", False)
            for j, r, p in zip(order[i:i + 48], part, table.argmax(-1).tolist()):
                g = "plain" if not r["group"] else "typed"
                for k in ("all", g, r["group"] if r["group"] in ("LETTERS", "CARDINAL", "DATETIME", "ID", "MEASURE") else None):
                    if k: tot[k] += 1; hit[k] += p == r["answer"]
                picks.append((j, p))
        return {k: round(100 * hit[k] / tot[k], 1) for k in tot}, dict(picks)

if "ablate" in STEPS:
    A = {}
    A["full"], picks = acc(rows)
    A["no written form"], _ = acc([dict(r, orig="") for r in rows])
    A["no context"], _ = acc([dict(r, left=[], right=[]) for r in rows])
    A["candidate only"], _ = acc([dict(r, left=[], right=[], orig="") for r in rows])
    A["context window 4"], _ = acc([dict(r, left=r["left"][-4:], right=r["right"][:4]) for r in rows])
    for n, m in lora: m.scaling["default"] = 0.0
    A["adapter off"], _ = acc(rows)
    for n, m in lora: m.scaling["default"] = base_scale[n]
    res["ablate"] = A; res["n"] = len(rows)
    for k, v in A.items(): print("ablate", k, v, flush=True)
    # what it picks when wrong
    conf = collections.Counter(); ex = []
    for j, p in picks.items():
        r = rows[j]
        if p != r["answer"]:
            conf[r["group"] or "plain", "+".join(v for v in r["via"][p] if v != "gold")] += 1
            if r["split"] == "dev" and len(ex) < 40:
                ex.append({"written": r["orig"], "gold_types": r["group"], "picked": r["cands"][p], "picked_via": r["via"][p], "right": r["cands"][r["answer"]],
                               "left": " ".join(r["left"][-6:]), "right_ctx": " ".join(r["right"][:6])})
    res["wrong_picks"] = [[a, b, n] for (a, b), n in conf.most_common(30)]; res["dev_examples"] = ex
    for k, n in conf.most_common(15): print("wrong", k, n, flush=True)
    dump()

if "layers" in STEPS:
    Ls = {}
    for L in range(12):
        mine = [(n, m) for n, m in lora if f".layer.{L}." in n]
        norm = sum(float((m.lora_B["default"].weight @ m.lora_A["default"].weight).norm()) * base_scale[n] for n, m in mine)
        for n, m in mine: m.scaling["default"] = 0.0
        a, _ = acc(rows)
        for n, m in mine: m.scaling["default"] = base_scale[n]
        Ls[L] = {"update_norm": round(norm, 3), "acc_without": a["all"], "typed_without": a.get("typed")}
        print("layer", L, Ls[L], flush=True)
    res["layers"] = Ls; dump()

if "attr" in STEPS:
    emb = next(m for n, m in model.enc.named_modules() if n.endswith("embeddings.word_embeddings"))
    keep = {}
    hk = emb.register_forward_hook(lambda m, i, o: (o.retain_grad(), keep.__setitem__("e", o))[1] if o.requires_grad else keep.__setitem__("e", o))
    for p in emb.parameters(): p.requires_grad = True              # so the embedding output carries a gradient
    share = collections.defaultdict(lambda: collections.Counter()); cnt = collections.Counter()
    sample = rows if len(rows) <= 550 else rows[:550]
    for r in sample:
        xs, slot, gold = coder.batch([r], "cpu")
        s = model(*xs); p = int(s.argmax()); g = r["answer"]
        kind = "right" if p == g else "wrong"
        target = s[p] - (s[g] if p != g else s[[k for k in range(len(s)) if k != p]].max())
        model.zero_grad(); keep["e"].retain_grad(); target.backward()
        gi = (keep["e"].grad * keep["e"]).sum(-1).abs().detach()    # sequences x positions
        ids, att, tt, cm, _ = xs
        for q in range(len(s)):
            c = cm[q].bool(); o = tt[q].bool() & att[q].bool()
            if not c.any(): continue
            first, last = int(c.nonzero()[0]), int(c.nonzero()[-1])
            pos = torch.arange(len(c))
            parts = {"left": (pos > 0) & (pos < first), "candidate": c, "right": (pos > last) & ~o & att[q].bool(), "written": o, "cls": pos == 0}
            tot = float(gi[q][att[q].bool()].sum()) or 1.0
            for k, m in parts.items(): share[kind][k] += float(gi[q][m].sum()) / tot
            cnt[kind] += 1
    hk.remove()
    res["attr"] = {k: dict(n_sequences=cnt[k], **{p: round(100 * v / cnt[k], 1) for p, v in share[k].items()}) for k in share}
    for k, v in res["attr"].items(): print("attr", k, v, flush=True)
    dump()
