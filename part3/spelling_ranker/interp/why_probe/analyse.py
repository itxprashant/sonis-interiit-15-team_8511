"""Why does a span probe beat the tagger on the spans the tagger is unsure about? Uses the cache of encode.py.

    python analyse.py <cache_dir> <out.json>

Every method names a type for a gold span. Ladder, from the tagger alone to the probe:
  tagger exact            the tagger's own output: right type AND right edges
  tagger words typed      every word of the span has the right type (edges ignored)
  tagger vote             type with the most probability over the span's words, plain allowed
  tagger told span        the same vote, plain not allowed            (told: these words are a span)
  tagger forced           the type whose forced labelling of exactly these words is most probable under the CRF
  own head, pooled        the tagger's output layer applied to the span's mean hidden state, plain not allowed (nothing trained)
  word probe, vote        a linear probe per word (plain included in training), summed over the span, plain not allowed
  span probe first/last   a linear probe on the first / last word's state only
  span probe mean L12/L8  a linear probe on the span's mean state (the probe of ../all_spans.py)
  fair probe              the span probe trained with plain word groups as a 14th answer: it may say "not a span"
"""
import collections
import json
import random
import sys

import numpy as np
import torch

CACHE, OUT = sys.argv[1:3]
TAU = 0.98
torch.set_num_threads(4); torch.manual_seed(0); rng = random.Random(0)
crf = torch.load(f"{CACHE}/crf.pt")
LAB = crf["labels"]
ltype = [l[2:].split(".")[0] if l[1:2] == "-" else "PLAIN" for l in LAB]
TYPES = sorted(set(ltype)); PL = TYPES.index("PLAIN")
l2t = torch.tensor([TYPES.index(t) for t in ltype])
M = torch.zeros(len(LAB), len(TYPES)); M[torch.arange(len(LAB)), l2t] = 1          # label -> type
trans, start, end = (crf[k].double().numpy() for k in ("trans", "start", "end"))
isB = np.array([l.startswith("B-") for l in LAB]); isI = np.array([l.startswith("I-") for l in LAB])
lt = l2t.numpy()


def lse(x, axis):
    m = x.max(axis=axis, keepdims=True); return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def crf_all(em):
    """em [n, K] -> viterbi path, marginals [n, K]"""
    n, _K = em.shape
    sc = start + em[0]; back = []
    for t in range(1, n):
        m = sc[:, None] + trans; back.append(m.argmax(0)); sc = m.max(0) + em[t]
    best = int((sc + end).argmax()); path = [best]
    for b in reversed(back): best = int(b[best]); path.append(best)
    path.reverse()
    al = [start + em[0]]
    for t in range(1, n): al.append(lse(al[-1][:, None] + trans, 0) + em[t])
    be = [end]
    for t in range(n - 2, -1, -1): be.append(lse(trans + (em[t + 1] + be[-1])[None, :], 1))
    be.reverse(); lp = np.stack(al) + np.stack(be); lp -= lse(lp, 1)[:, None]
    return path, np.exp(lp)


def forced(em, a, b):
    """log-probability mass of the labellings where words a..b-1 are one span of type T (B- then I-, any language), per type"""
    n, _K = em.shape; T = len(TYPES)
    E = np.repeat(em[None], T, 0)                                   # [T, n, K]
    for ti in range(T):
        if ti == PL: E[ti, a:b] = -1e9; continue
        E[ti, a, ~((lt == ti) & isB)] = -1e9
        if b - a > 1: E[ti, a + 1:b][:, ~((lt == ti) & isI)] = -1e9
        if b < n: E[ti, b, (lt == ti) & isI] = -1e9                 # the span ends here
    al = start[None] + E[:, 0]
    for t in range(1, n): al = lse(al[:, :, None] + trans[None], 1) + E[:, t]
    z = lse(al + end[None], 1); z[PL] = -1e18
    return z


def spans(r):
    out, i, T, G = [], 0, r["tags"], r["langs"]
    while i < len(T):
        j = i + 1
        while j < len(T) and T[j] == T[i] and G[j] == G[i]: j += 1
        if T[i] != "PLAIN": out.append((i, j, T[i]))
        i = j
    return out


def plain_groups(r, k):
    """k random runs of 1-2 plain words (not touching a span): the 'not a span' examples"""
    T = r["tags"]; ok = [i for i in range(len(T)) if T[i] == "PLAIN"]
    out = []
    for i in rng.sample(ok, min(k, len(ok))):
        j = i + (2 if i + 1 < len(T) and T[i + 1] == "PLAIN" and rng.random() < 0.25 else 1)
        out.append((i, j, "PLAIN"))
    return out


def fit(X, y, n_out, epochs, wd=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    lin = torch.nn.Linear(X.shape[1], n_out); opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=wd)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 512):
            j = perm[i:i + 512]; loss = torch.nn.functional.cross_entropy(lin((X[j] - mu) / sd), y[j]); opt.zero_grad(); loss.backward(); opt.step()
    return lambda Z: lin((Z.float() - mu) / sd).detach()


tr, he = torch.load(f"{CACHE}/train.pt"), torch.load(f"{CACHE}/held.pt")
TI = {t: i for i, t in enumerate(TYPES)}
print("types", TYPES, flush=True)

# ---------------------------------------------------------------- the tagger on the held-out sentences
S = []                                                              # one record per gold span
P_words = []                                                        # per held sentence: type probabilities per word
for r in he["rows"]:
    f, n = r["first"], len(r["tokens"])
    em = he["em"][f:f + n].double().numpy()
    path, marg = crf_all(em)
    ptype = marg @ M.double().numpy()                               # [n, types]
    conf = marg[np.arange(n), path]
    lab = [LAB[k] for k in path]; ty = [ltype[k] for k in path]
    r["_lab"], r["_ty"], r["_conf"], r["_ptype"] = lab, ty, conf, ptype
    for a, b, T in spans(r):
        nxt = lab[b] if b < n else "O"
        allw = all(x == T for x in ty[a:b])
        exact = allw and lab[a][:2] == "B-" and all(x[:2] == "I-" for x in lab[a + 1:b]) and not (nxt[:2] == "I-" and ltype[path[b]] == T)
        mode = ("exact" if exact else "edges") if allw else "all plain" if all(x == "PLAIN" for x in ty[a:b]) else \
            "part plain" if set(ty[a:b]) <= {T, "PLAIN"} else "wrong type"
        v = ptype[a:b].sum(0); v2 = v.copy(); v2[PL] = -1
        S.append({"r": r, "a": a, "b": b, "T": T, "sure": bool(conf[a:b].min() >= TAU), "mode": mode, "src": r["source"],
                      "res": {"tagger exact": exact, "tagger words typed": allw, "tagger vote": TYPES[int(v.argmax())] == T,
                           "tagger told span": TYPES[int(v2.argmax())] == T},
                      "pred": {"tagger told span": TYPES[int(v2.argmax())]}})
print("held spans", len(S), "unsure", sum(not s["sure"] for s in S), flush=True)
for s in S:
    if s["sure"] and rng.random() > 0.15: continue                  # forced decode: every unsure span, a sample of the sure ones
    r = s["r"]; z = forced(he["em"][r["first"]:r["first"] + len(r["tokens"])].double().numpy(), s["a"], s["b"])
    s["res"]["tagger forced"] = TYPES[int(z.argmax())] == s["T"]; s["pred"]["tagger forced"] = TYPES[int(z.argmax())]
print("forced done", flush=True)


def span_x(pack, rows_spans, layer, how="mean"):
    F = pack[layer]
    if how == "mean": return torch.stack([F[r["first"] + a:r["first"] + b].float().mean(0) for r, a, b in rows_spans])
    return torch.stack([F[r["first"] + (a if how == "first" else b - 1)].float() for r, a, b in rows_spans])


tr_sp = [(r, a, b, T) for r in tr["rows"] for a, b, T in spans(r)]
he_sp = [(s["r"], s["a"], s["b"]) for s in S]
ytr = torch.tensor([TI[T] for *_, T in tr_sp])
head_w = None
# own head on the pooled state (nothing trained): the tagger's emissions are linear in h12, so the mean of emissions = head(mean state)
for s in S:
    f = s["r"]["first"]; e = he["em"][f + s["a"]:f + s["b"]].float().mean(0)
    tl = torch.stack([torch.logsumexp(e[l2t == ti], 0) if (l2t == ti).any() else torch.tensor(-1e9) for ti in range(len(TYPES))]); tl[PL] = -1e9
    s["res"]["own head, pooled"] = TYPES[int(tl.argmax())] == s["T"]
for name, layer, how in (("span probe mean L12", "L12", "mean"), ("span probe mean L8", "L8", "mean"),
                         ("span probe first word", "L12", "first"), ("span probe last word", "L12", "last")):
    g = fit(span_x(tr, [(r, a, b) for r, a, b, _ in tr_sp], layer, how), ytr, len(TYPES), 60)
    pr = g(span_x(he, he_sp, layer, how)).argmax(-1)
    for s, p in zip(S, pr): s["res"][name] = TYPES[int(p)] == s["T"]; s["pred"][name] = TYPES[int(p)]
    print(name, "done", flush=True)
# word probe
yw = torch.tensor([TI[t] for r in tr["rows"] for t in r["tags"]])
Xw = torch.cat([tr["L12"][r["first"]:r["first"] + len(r["tokens"])] for r in tr["rows"]]).float()
gw = fit(Xw, yw, len(TYPES), 12); del Xw
for s in S:
    f = s["r"]["first"]; lp = torch.log_softmax(gw(he["L12"][f + s["a"]:f + s["b"]]), -1).sum(0); lp[PL] = -1e9
    s["res"]["word probe, vote"] = TYPES[int(lp.argmax())] == s["T"]
print("word probe done", flush=True)
# fair probe: may answer "not a span"
tr_neg = [(r, a, b) for r in tr["rows"] for a, b, _ in plain_groups(r, 2)]
he_neg = [(r, a, b) for r in he["rows"] for a, b, _ in plain_groups(r, 2)]
Xf = torch.cat([span_x(tr, [(r, a, b) for r, a, b, _ in tr_sp], "L12"), span_x(tr, tr_neg, "L12")])
yf = torch.cat([ytr, torch.full((len(tr_neg),), PL)])
gf = fit(Xf, yf, len(TYPES), 60)
pf = torch.softmax(gf(span_x(he, he_sp, "L12")), -1)
for s, p in zip(S, pf): s["res"]["fair probe"] = TYPES[int(p.argmax())] == s["T"]; s["pred"]["fair probe"] = TYPES[int(p.argmax())]; s["fair_p"] = p
pn = gf(span_x(he, he_neg, "L12")).argmax(-1)
neg_tagger = sum(all(x == "PLAIN" for x in r["_ty"][a:b]) for r, a, b in he_neg)
fair_neg = {"n": len(he_neg), "probe_says_plain": round(100 * float((pn == PL).float().mean()), 2), "tagger_says_plain": round(100 * neg_tagger / len(he_neg), 2)}
print("fair probe done", fair_neg, flush=True)

# ---------------------------------------------------------------- tables
METHODS = ["tagger exact", "tagger words typed", "tagger vote", "tagger told span", "tagger forced", "own head, pooled", "word probe, vote",
           "span probe first word", "span probe last word", "span probe mean L8", "span probe mean L12", "fair probe"]


def acc(sel):
    out = {"n": len(sel)}
    for m in METHODS:
        v = [s["res"][m] for s in sel if m in s["res"]]
        if v: out[m] = round(100 * sum(v) / len(v), 1)
    return out


G = {"all": S, "sure": [s for s in S if s["sure"]], "unsure": [s for s in S if not s["sure"]]}
U = G["unsure"]
G["unsure, names"] = [s for s in U if s["T"] == "NAME"]; G["unsure, not names"] = [s for s in U if s["T"] != "NAME"]
for m in ("exact", "edges", "part plain", "all plain", "wrong type"): G[f"unsure, tagger: {m}"] = [s for s in U if s["mode"] == m]
for T in TYPES:
    if T != "PLAIN": G[f"unsure, {T}"] = [s for s in U if s["T"] == T]
res = {k: acc(v) for k, v in G.items() if v}
res["plain word groups (not spans)"] = fair_neg
print("\n| group | n | " + " | ".join(METHODS) + " |"); print("|---|---|" + "---|" * len(METHODS))
for k, v in res.items():
    if "n" in v and "tagger exact" in v: print(f"| {k} | {v['n']} | " + " | ".join(str(v.get(m, "-")) for m in METHODS) + " |")

# ---------------------------------------------------------------- the second opinion as it would run (no gold edges)
# the tagger's own spans; where it is unsure of one, the fair probe names the type (or says "not a span")
def pred_spans(r):
    out, i, lab, ty = [], 0, r["_lab"], r["_ty"]
    while i < len(lab):
        if ty[i] == "PLAIN": i += 1; continue
        j = i + 1
        while j < len(lab) and lab[j][:2] == "I-" and ty[j] == ty[i]: j += 1
        out.append((i, j, ty[i])); i = j
    return out


gold = {(id(r), a, b): T for r in he["rows"] for a, b, T in spans(r)}
cand, plain_cand = [], []
for r in he["rows"]:
    ps = pred_spans(r); covered = set()
    for a, b, T in ps:
        covered.update(range(a, b)); cand.append((r, a, b, T, bool(r["_conf"][a:b].min() >= TAU)))
    for i in range(len(r["tokens"])):                                # single words the tagger calls plain but is unsure about
        if i not in covered and r["_conf"][i] < TAU: plain_cand.append((r, i, i + 1))
pc = torch.softmax(gf(span_x(he, [(r, a, b) for r, a, b, _, _ in cand], "L12")), -1)
tp = fp = 0; tp2 = fp2 = 0; flips = collections.Counter()
for (r, a, b, T, sure), p in zip(cand, pc):
    g = gold.get((id(r), a, b)); ok = g == T
    tp += ok; fp += not ok
    T2 = T if sure else TYPES[int(p.argmax())]
    if T2 == "PLAIN": flips["dropped", "was right" if ok else "was wrong"] += 1; continue
    ok2 = g == T2; tp2 += ok2; fp2 += not ok2
    if T2 != T: flips["retyped", ("right->wrong" if ok else "wrong->right" if ok2 else "wrong->wrong")] += 1
add = collections.Counter()
if plain_cand:
    pp = torch.softmax(gf(span_x(he, plain_cand, "L12")), -1)
    for (r, a, b), p in zip(plain_cand, pp):
        T2 = TYPES[int(p.argmax())]
        if T2 == "PLAIN" or float(p.max()) < 0.9: continue
        g = gold.get((id(r), a, b)); add["added right" if g == T2 else "added wrong"] += 1
ng = len(gold)
f1 = lambda tp, fp: round(100 * 2 * tp / (2 * tp + fp + (ng - tp)), 2)
res["as it would run"] = {"gold_spans": ng, "tagger": {"right": tp, "wrong": fp, "f1": f1(tp, fp)},
                              "with_probe_on_unsure_spans": {"right": tp2, "wrong": fp2, "f1": f1(tp2, fp2), "changes": {" ".join(k): v for k, v in flips.items()}},
                              "plus_unsure_plain_words": dict(candidates=len(plain_cand), **add, f1=f1(tp2 + add["added right"], fp2 + add["added wrong"]))}
print("\nas it would run:", json.dumps(res["as it would run"], indent=1))

# ---------------------------------------------------------------- examples to read: unsure, not a name, tagger not exact
ex = [s for s in U if s["T"] != "NAME" and s["mode"] != "exact"]; rng.shuffle(ex)
res["examples"] = []
for s in ex[:120]:
    r = s["r"]; a, b = s["a"], s["b"]
    res["examples"].append({"src": r["source"], "gold": s["T"], "mode": s["mode"], "tagger": " ".join(r["_lab"][a:b]), "conf": round(float(r["_conf"][a:b].min()), 2),
                                "told": s["pred"]["tagger told span"], "forced": s["pred"].get("tagger forced"), "probe": s["pred"]["span probe mean L12"], "fair": s["pred"]["fair probe"],
                                "text": " ".join(r["tokens"][max(0, a - 6):a]) + " [[" + " ".join(r["tokens"][a:b]) + "]] " + " ".join(r["tokens"][b:b + 5])})
with open(OUT, "w", encoding="utf-8") as _fh:
    json.dump(res, _fh, ensure_ascii=False, indent=1)
