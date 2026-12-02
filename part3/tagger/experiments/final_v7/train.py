"""Final tagger trainer (m_ind, schema v7), variants A / B (docs/plans/final_tagger_run.md §2).

  python -m tagger.experiments.final_v7.train --variant A|B --train FILE[:N][,FILE[:N]] --dev FILE --out DIR [--steps 30000] [--seed 4]
  python -m tagger.experiments.final_v7.train --load DIR/ckpt_30000.pt --items items.json --out DIR2        # decode only

Rows (JSONL, .gz ok): {id, pair, tokens, tags (v16 leaf | PLAIN), langs (hi/ta/en), spans [{i, j, leaf, s}], source, split, status?}.
Schema: shared/tags_v7.py (leaves, subheads, gates, relative language). Model: MuRIL + level-1 CRF + level-2a leaf head per family + five
independent level-2b subheads (+ a language head in variant B).
  A  CRF over 18 labels: O.{native,en}, {B,I}-{NUM,CODE,ABBR,NAME}.{native,en}
  B  CRF over 9 labels: O, {B,I}-{NUM,CODE,ABBR,NAME}; language head: plain word -> Linear(H,2), fact span -> Linear(4H,2)
Outputs in --out: meta.json, tokenizer, loss.jsonl, dev.jsonl, ckpt_<step>.pt, (decode) labels_tagger.json + pred_v7.json.
"""
from __future__ import annotations

import argparse
import collections
import glob as globmod
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from shared import tags_v7 as T
from shared.rng import rng_for
from tagger.muril import MAX_LEN  # noqa: F401
from tagger.v7 import (  # noqa: F401  (the runtime owns the model and the decode)
    CTX_W,
    MAX_WORDS,
    NEG,
    REL,
    Net,
    add_lora,
    batchify,
    label_info,
    label_set,
    load_tokenizer,
    mlp,
    predict,
    predict_long,
)

SYNTH_PREFIXES = ("gemma", "qwen", "sarvam", "synth", "cucom", "v7gen")   # model-written rows (CuCom: synthetic, generator unnamed)


# ------------------------------------------------------------------------------------------------------------------ labels
def is_real(source):
    return not (source or "").lower().startswith(SYNTH_PREFIXES)


def prepare_row(row):
    """raw row -> training row (raises on an invalid row): rel langs, spans with legal / target values"""
    T.check_row(row)
    toks, pair = row["tokens"], row["pair"]
    rels = [T.relative(l, pair) for l in row["langs"]]
    spans = []
    for i, j, leaf, lang, s in T.row_spans(row):
        words = toks[i:j]
        legal = T.allowed(leaf, words, lang)
        targets = T.targets(leaf, s, words, lang)
        nondef = [v for v in legal if v != "default"]
        spans.append({"i": i, "j": j, "leaf": leaf, "fam": T.PARENT[leaf], "lang": lang, "rel": rels[i], "legal": legal, "targets": targets,
                          "amb": leaf == "MEASURE" and len(nondef) > 1})
    return {"id": row.get("id"), "tokens": toks, "pair": pair, "rels": rels, "spans": spans, "source": row.get("source", ""),
                "real": is_real(row.get("source", ""))}


def crf_labels(r, variant):
    """per-token CRF label strings of a prepared row; a B opens every span (adjacent spans stay apart)"""
    n = len(r["tokens"])
    lab = [f"O.{r['rels'][k]}" if variant == "A" else "O" for k in range(n)]
    for sp in r["spans"]:
        for k in range(sp["i"], sp["j"]):
            lab[k] = f"{'B' if k == sp['i'] else 'I'}-{sp['fam']}" + (f".{sp['rel']}" if variant == "A" else "")
    return lab


def trivial(sp):
    return len(sp["legal"]) <= 1


def load_rows(spec, rng, split=None, stats=None):
    """FILE[:N][,FILE[:N]] (globs allowed): prepared rows; first N after a seeded shuffle. Counts every drop in `stats`."""
    stats = stats if stats is not None else collections.Counter()
    rows = []
    for part in spec.split(","):
        path, _, n = part.partition(":")
        rs = []
        fps = sorted(globmod.glob(path)) or ([] if "*" in path else [path])
        if not fps: print(f"warning: no file matches {path}; skipped", flush=True)
        for fp in fps:
            with (gzip.open if fp.endswith(".gz") else open)(fp, "rt", encoding="utf-8") as f:
                for line in f:
                    if not line.strip(): continue
                    r = json.loads(line)
                    if r.get("status", "ok") != "ok": stats["status"] += 1; continue
                    if (r.get("source") or "").startswith("claude_synth"): stats["claude_synth"] += 1; continue
                    if not r.get("tokens") or r.get("tags") is None or any(t is None for t in r["tags"]): stats["none_tags"] += 1; continue
                    if any(l not in ("hi", "ta", "en") for l in r.get("langs") or [None]): stats["bad_lang"] += 1; continue
                    if split and r.get("split", split) != split: stats["split"] += 1; continue
                    try: rs.append(prepare_row(r))
                    except Exception: stats["check_row"] += 1  # noqa: BLE001 - a failing item is recorded, the run goes on
        rng.shuffle(rs)
        if n: rs = rs[:int(n)]
        rows += rs
    return rows


# --------------------------------------------------------------------------------------------------------- weights / sampling
def sqrt_inv_weights(counts):
    """counts list -> sqrt inverse-frequency weights, mean 1 over classes seen, clipped to [0.2, 5]; unseen classes get 1"""
    raw = [(1.0 / c) ** 0.5 if c > 0 else None for c in counts]
    seen = [w for w in raw if w is not None]
    if not seen: return [1.0] * len(counts)
    m = sum(seen) / len(seen)
    return [1.0 if w is None else min(5.0, max(0.2, w / m)) for w in raw]


def class_weights(rows):
    """per head: leaf (by family), sub (by leaf), lang_plain, lang_span -> list of floats"""
    leaf_c = {p: collections.Counter() for p in T.PARENTS}
    sub_c = {l: collections.Counter() for l in T.SUBHEADS}
    lp, ls = collections.Counter(), collections.Counter()
    for r in rows:
        inside = set()
        for sp in r["spans"]:
            leaf_c[sp["fam"]][sp["leaf"]] += 1
            ls[sp["rel"]] += 1
            inside.update(range(sp["i"], sp["j"]))
            if sp["leaf"] in T.SUBHEADS and not trivial(sp) and len(sp["targets"]) == 1: sub_c[sp["leaf"]][sp["targets"][0]] += 1
        for k, rel in enumerate(r["rels"]):
            if k not in inside: lp[rel] += 1
    return {"leaf": {p: sqrt_inv_weights([leaf_c[p][l] for l in T.FAMILY_LEAVES[p]]) for p in T.PARENTS if len(T.FAMILY_LEAVES[p]) > 1},
                "sub": {l: sqrt_inv_weights([sub_c[l][v] for v in T.SUBHEADS[l][1]]) for l in T.SUBHEADS},
                "lang_plain": sqrt_inv_weights([lp[x] for x in REL]), "lang_span": sqrt_inv_weights([ls[x] for x in REL])}


def row_keys(r):
    keys = set()
    for sp in r["spans"]:
        keys.add(f"leaf:{sp['leaf']}")
        if sp["leaf"] in T.SUBHEADS and not trivial(sp) and len(sp["targets"]) == 1: keys.add(f"val:{sp['leaf']}.{sp['targets'][0]}")
    return keys


def sampling_weights(rows, real_share=0.4, cap=5.0):
    """w = (1/freq of the rarest leaf-or-value in the row)^0.5, capped at `cap` x the minimum; then real rows scaled up to at least
    `real_share` of the expected batch mass. A row without a span uses the PLAIN frequency (= the most common class)."""
    keys = [row_keys(r) for r in rows]
    freq = collections.Counter(k for ks in keys for k in ks)
    plain = max(list(freq.values()) + [sum(1 for ks in keys if not ks), 1])
    w = [(1.0 / min(freq[k] for k in ks)) ** 0.5 if ks else (1.0 / plain) ** 0.5 for ks in keys]
    wmin = min(w)
    w = [min(x, cap * wmin) for x in w]
    real = [r["real"] for r in rows]
    wr = sum(x for x, f in zip(w, real) if f); ws = sum(w) - wr
    scale = 1.0
    if wr > 0 and ws > 0 and wr / (wr + ws) < real_share:
        scale = real_share * ws / ((1 - real_share) * wr)
        w = [x * scale if f else x for x, f in zip(w, real)]
    return w, {"freq": dict(freq), "plain": plain, "real_scale": scale}


def effective_shares(rows, w):
    tot = sum(w)
    leaf = collections.Counter()
    for r, x in zip(rows, w):
        for sp in r["spans"]: leaf[sp["leaf"]] += x / tot
    s = sum(leaf.values()) or 1.0
    return ({l: round(leaf[l] / s, 4) for l in T.LEAVES}, round(sum(x for x, r in zip(w, rows) if r["real"]) / tot, 4),
            round(sum(x for x, r in zip(w, rows) if not r["spans"]) / tot, 4))


# ------------------------------------------------------------------------------------------------------------------- losses
def ce_terms(logits, legal, allowed, y, cw, eps, extra=None):
    """masked cross-entropy per row, mean over rows. logits [S,V]; legal / allowed bool [S,V] (allowed within legal); y [S] = the single
    allowed index (rows with >1 allowed are PARTIAL: -(lse(allowed) - lse(legal)), no smoothing, class weight 1)."""
    lg = logits.float().masked_fill(~legal, NEG)
    logp = F.log_softmax(lg, -1)
    nll = -logp.gather(1, y.clamp(min=0).unsqueeze(1)).squeeze(1)
    smooth = -(logp.masked_fill(~legal, 0.0)).sum(1) / legal.sum(1)
    full = (1 - eps) * nll + eps * smooth
    part = -(torch.logsumexp(lg.masked_fill(~allowed, NEG), 1) - torch.logsumexp(lg, 1))
    partial = allowed.sum(1) > 1
    loss = torch.where(partial, part, full)
    w = torch.where(partial, torch.ones_like(loss), cw[y.clamp(min=0)])
    if extra is not None: w = w * extra
    return (loss * w).mean()


def _t(x, device, dtype=torch.float):
    return torch.tensor(x, device=device, dtype=dtype)


def compute_losses(net, batch, b, g, cw, a):
    """-> dict(crf, leaf, sub {leaf: loss}, lang, total). `batch` = prepared rows, `b` = batchify output, `g` = word states (float)."""
    dev = g.device
    em = net.head(g).float()
    m0 = b["wmask"].clone(); m0[:, 0] = True
    crf = net.crf.nll(em, b["y"], m0)
    spans = [(bi, sp) for bi, r in enumerate(batch) for sp in r["spans"] if sp["j"] <= b["nk"][bi]]
    V = net.span_vecs(g, [(bi, sp["i"], sp["j"], b["nk"][bi]) for bi, sp in spans])
    total, out = crf, {"crf": crf, "leaf": None, "sub": {}, "lang": None}
    eps = a.smooth
    # level 2a: leaf head per family with > 1 leaf; mean over the batch's spans that have one
    parts, cnt = [], 0
    for fam, head in net.leaf.items():
        idx = [s for s, (_, sp) in enumerate(spans) if sp["fam"] == fam]
        if not idx: continue
        leaves = T.FAMILY_LEAVES[fam]
        y = _t([leaves.index(spans[s][1]["leaf"]) for s in idx], dev, torch.long)
        ones = torch.ones(len(idx), len(leaves), dtype=torch.bool, device=dev)
        allowed = F.one_hot(y, len(leaves)).bool()
        n = len(idx)
        parts.append(ce_terms(head(V[idx]), ones, allowed, y, _t(cw["leaf"][fam], dev), eps) * n); cnt += n
    if parts:
        out["leaf"] = sum(parts) / cnt
        total = total + a.lambda_leaf * out["leaf"]
    # level 2b: independent subheads, each averaged over its own spans
    subtot = None
    for leaf, head in net.sub.items():
        vals = T.SUBHEADS[leaf][1]
        idx = [s for s, (_, sp) in enumerate(spans) if sp["leaf"] == leaf and not trivial(sp)]
        if not idx: continue
        sps = [spans[s][1] for s in idx]
        legal = _t([[v in sp["legal"] for v in vals] for sp in sps], dev, torch.bool)
        allowed = _t([[v in sp["targets"] for v in vals] for sp in sps], dev, torch.bool)
        y = _t([vals.index(sp["targets"][0]) if len(sp["targets"]) == 1 else -1 for sp in sps], dev, torch.long)
        extra = _t([a.amb_weight if sp["amb"] else 1.0 for sp in sps], dev) if leaf == "MEASURE" else None
        l = ce_terms(head(V[idx]), legal, allowed, y, _t(cw["sub"][leaf], dev), eps, extra)
        out["sub"][leaf] = l
        subtot = l if subtot is None else subtot + l
    if subtot is not None: total = total + a.lambda_sub * subtot
    # variant B: language head
    if net.variant == "B":
        lang = None
        pl_s, pl_y = [], []
        for bi, r in enumerate(batch):
            inside = set()
            for sp in r["spans"]: inside.update(range(sp["i"], sp["j"]))
            for k in range(b["nk"][bi]):
                if k not in inside: pl_s.append((bi, k)); pl_y.append(REL.index(r["rels"][k]))
        if pl_s:
            x = g[_t([s[0] for s in pl_s], dev, torch.long), _t([s[1] for s in pl_s], dev, torch.long)]
            y = _t(pl_y, dev, torch.long); ones = torch.ones(len(y), 2, dtype=torch.bool, device=dev)
            lang = ce_terms(net.lang_plain(x), ones, F.one_hot(y, 2).bool(), y, _t(cw["lang_plain"], dev), eps)
        if spans:
            y = _t([REL.index(sp["rel"]) for _, sp in spans], dev, torch.long); ones = torch.ones(len(y), 2, dtype=torch.bool, device=dev)
            ls = ce_terms(net.lang_span(V), ones, F.one_hot(y, 2).bool(), y, _t(cw["lang_span"], dev), eps)
            lang = ls if lang is None else lang + ls
        if lang is not None:
            out["lang"] = lang
            total = total + a.lambda_lang * lang
    out["total"] = total
    return out


def distill(net, teacher, b, g, temp):
    """KL(teacher || student) of the per-word CRF emission distributions (and, variant B, the plain-word language head), averaged
    over real words, scaled by temp^2. The teacher reads the same batch (same tokenizer); no gradient flows into it."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=g.is_cuda):
        gt = teacher.word_states(b["input_ids"], b["attention_mask"], b["starts"], b["wmask"])
    gt = gt.float(); m = b["wmask"].float()

    def kl(s_logits, t_logits):
        k = F.kl_div(F.log_softmax(s_logits / temp, -1), F.log_softmax(t_logits / temp, -1), log_target=True, reduction="none").sum(-1)
        return (k * m).sum() / m.sum().clamp(min=1) * temp * temp
    out = kl(net.head(g).float(), teacher.head(gt).float())
    if getattr(net, "variant", "") == "B" and hasattr(net, "lang_plain"):
        out = out + kl(net.lang_plain(g).float(), teacher.lang_plain(gt).float())
    return out


# --------------------------------------------------------------------------------------------------------------------- dev
def _prf(tp, fp, fn):
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    return 2 * P * R / (P + R) if P + R else 0.0


def dev_scores(dev_rows, preds):
    """the dev.jsonl metrics for prepared gold rows and predictions (predict_long output)"""
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    ptp, pfp, pfn = 0, 0, 0
    sub_gold = {l: [] for l in T.SUBHEADS}                    # (gold value, predicted value) on right-edge right-leaf full-label spans
    lp_ok = lp_n = ls_ok = ls_n = 0
    for r, p in zip(dev_rows, preds):
        gold = {(sp["i"], sp["j"]): sp for sp in r["spans"]}
        pred = {(i, j): (leaf, v, rel) for i, j, leaf, v, _pv, rel in p["spans"]}
        for (i, j), sp in gold.items():
            if (i, j) in pred and pred[(i, j)][0] == sp["leaf"]:
                tp[sp["leaf"]] += 1
                if sp["leaf"] in T.SUBHEADS and not trivial(sp) and len(sp["targets"]) == 1:
                    sub_gold[sp["leaf"]].append((sp["targets"][0], pred[(i, j)][1]))
            else:
                fn[sp["leaf"]] += 1
            if (i, j) in pred and T.PARENT[pred[(i, j)][0]] == sp["fam"]: ptp += 1
            else: pfn += 1
            if (i, j) in pred:
                ls_n += 1; ls_ok += pred[(i, j)][2] == sp["rel"]
        for (i, j), (leaf, v, rel) in pred.items():
            if not ((i, j) in gold and gold[(i, j)]["leaf"] == leaf): fp[leaf] += 1
            if not ((i, j) in gold and gold[(i, j)]["fam"] == T.PARENT[leaf]): pfp += 1
        inside = set()
        for sp in r["spans"]: inside.update(range(sp["i"], sp["j"]))
        for k, rel in enumerate(r["rels"]):
            if k not in inside:
                lp_n += 1; lp_ok += p["rel"][k] == rel
    span_f1 = {l: round(_prf(tp[l], fp[l], fn[l]), 4) for l in T.LEAVES if tp[l] + fn[l] > 0}
    sub = {}
    for l, pairs_ in sub_gold.items():
        vals = T.SUBHEADS[l][1]
        f1s = []
        for v in vals:
            t_ = sum(1 for g_, p_ in pairs_ if g_ == v and p_ == v); f_ = sum(1 for g_, p_ in pairs_ if g_ != v and p_ == v)
            n_ = sum(1 for g_, p_ in pairs_ if g_ == v and p_ != v)
            if t_ + n_ > 0: f1s.append(_prf(t_, f_, n_))
        sub[l] = {"acc": round(sum(1 for g_, p_ in pairs_ if g_ == p_) / max(len(pairs_), 1), 4),
                      "macro_f1": round(sum(f1s) / max(len(f1s), 1), 4), "n": len(pairs_)}
    return {"span_f1": span_f1, "macro_f1": round(sum(span_f1.values()) / max(len(span_f1), 1), 4),
                "micro_f1": round(_prf(sum(tp.values()), sum(fp.values()), sum(fn.values())), 4), "parent_f1": round(_prf(ptp, pfp, pfn), 4),
                "sub": sub, "lang_acc_plain": round(lp_ok / max(lp_n, 1), 4), "lang_acc_span": round(ls_ok / max(ls_n, 1), 4), "n_dev": len(dev_rows)}


def evaluate(net, tok, dev_rows, device):
    preds = predict_long(net, tok, [r["tokens"] for r in dev_rows], [r["pair"] for r in dev_rows], device)
    return dev_scores(dev_rows, preds)


# -------------------------------------------------------------------------------------------------------------------- emit
def emit(net, tok, items, out, device, tau=0.5, tau_map=None, name="final_v7"):
    """decode items -> labels_tagger.json + pred_v7.json in `out`. attrs: the value only when it is not default and p >= its tau;
    attr_p: p of the predicted non-default value (also when below tau), else None."""
    tau_map = tau_map or {}
    preds = predict_long(net, tok, [it["words"] for it in items], [it["pair"] for it in items], device)
    lab, attrs, attr_p, v7 = {}, {}, {}, {}
    for it, p in zip(items, preds):
        n, pair = len(it["words"]), it["pair"]
        labs = [T.absolute(p["rel"][k], pair).upper() for k in range(n)]
        labs7 = ["O"] * n; av, ap_ = [None] * n, [None] * n
        for i, j, leaf, v, pv, rel in sorted(p["spans"]):
            for k in range(i, j):
                labs[k] = f"{'B' if k == i else 'I'}-{leaf}.{T.absolute(rel, pair)}"
                labs7[k] = T.label(leaf, v, "B" if k == i else "I")
            if v != "default":
                for k in range(i, j):
                    ap_[k] = pv
                    av[k] = v if pv is not None and pv >= tau_map.get(f"{leaf}.{v}", tau) else None
        lab[it["id"]], attrs[it["id"]], attr_p[it["id"]] = labs, av, ap_
        v7[it["id"]] = {"labels_v7": labs7, "langs": [T.absolute(x, pair) for x in p["rel"]],
                            "spans": [[i, j, leaf, v, pv, T.absolute(rel, pair)] for i, j, leaf, v, pv, rel in sorted(p["spans"])]}
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "labels_tagger.json", "w", encoding="utf-8") as _fh6:
        json.dump({"labels": lab, "attrs": attrs, "attr_p": attr_p, "model": name, "variant": net.variant},
                  _fh6, ensure_ascii=False, sort_keys=True)
    with open(out / "pred_v7.json", "w", encoding="utf-8") as _fh5:
        json.dump(v7, _fh5, ensure_ascii=False, sort_keys=True)


# ------------------------------------------------------------------------------------------------------------------ main
def get_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["A", "B"], default="A")
    ap.add_argument("--train", default=""); ap.add_argument("--dev", default="")
    ap.add_argument("--items", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default=os.environ.get("ENCODER", "google/muril-base-cased"))
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr-enc", type=float, default=5e-5); ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--lambda-leaf", type=float, default=1.0); ap.add_argument("--lambda-sub", type=float, default=1.0)
    ap.add_argument("--lambda-lang", type=float, default=1.0)
    ap.add_argument("--smooth", type=float, default=0.05); ap.add_argument("--amb-weight", type=float, default=3.0)
    ap.add_argument("--real-share", type=float, default=0.4)
    ap.add_argument("--tau", type=float, default=0.5); ap.add_argument("--tau-file", default="")
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=2000); ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--lora", type=int, default=0, help="LoRA rank on the encoder's query/key/value/dense layers (0 = full fine-tune); the encoder is frozen")
    ap.add_argument("--lora-alpha", type=float, default=0.0, help="LoRA alpha (default 2 x rank)")
    ap.add_argument("--lora-train-norms", action="store_true", help="with --lora: also train the encoder's LayerNorms, biases and "
                    "position / type embeddings (a LoRA that matches a full fine-tune needs them: tagger/experiments/lora_extract)")
    ap.add_argument("--teacher", default="", help="distillation: a final_v7 ckpt (same vocabulary) whose per-word label distributions "
                    "(CRF emissions, plain-word language head) the student also matches")
    ap.add_argument("--kd-weight", type=float, default=0.0, help="weight of the distillation KL term (0 = off)")
    ap.add_argument("--kd-temp", type=float, default=1.0, help="softmax temperature of the distillation term")
    ap.add_argument("--init-lora", default="", help="with --lora: start from this LoRA-structured state (adapters + base + heads; "
                    "tagger/experiments/lora_extract writes one by SVD of a full fine-tune's delta)")
    ap.add_argument("--resume", type=int, default=0, help="continue this --out run from its ckpt_<STEP>.pt: weights loaded, LR schedule and batch order fast-forwarded (optimizer moments restart)")
    ap.add_argument("--keep-all-ckpts", action="store_true", help="keep every checkpoint (default: only the latest and the best by dev macro-F1)")
    ap.add_argument("--subset", type=float, default=1.0, help="train on this share of the training rows, drawn by --seed (bagging for an ensemble)")
    ap.add_argument("--load", default="", help="skip training: this ckpt_<step>.pt (meta.json beside it gives variant and encoder); decode --items")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--init", default="", help="start every layer from this ckpt_<step>.pt (warm start; same variant and schema)")
    ap.add_argument("--freeze-enc", action="store_true", help="train the heads only (encoder frozen)")
    return ap


def schema_hash():
    return hashlib.sha1(Path(T.__file__).read_bytes()).hexdigest()


def run(a, enc=None, tok=None, device=None):
    """train (or decode with --load). `enc` / `tok`: an injected encoder and tokenizer (tests; no download)."""
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train_log.txt", "a", encoding="utf-8")  # noqa: SIM115 - the handle is kept open or the call shares its statement
    def log(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.load:
        mp = Path(a.load).parent / "meta.json"
        if mp.exists():
            m = json.load(open(mp, encoding="utf-8")); a.variant, a.encoder = m["variant"], m.get("encoder", a.encoder)  # noqa: SIM115 - the handle is kept open or the call shares its statement
        src = str(Path(a.load).parent) if (Path(a.load).parent / "tokenizer_config.json").exists() else a.encoder
        tok = tok or load_tokenizer(src, config_src=a.encoder)
        enc = enc or AutoModel.from_config(AutoConfig.from_pretrained(a.encoder))
        net = Net(enc, a.variant, len(label_set(a.variant))).to(device)
        net.load_state_dict(torch.load(a.load, map_location=device)); net.eval()
        if not a.items: raise SystemExit("--load needs --items")
        with open(a.items, encoding="utf-8") as _fh4:
            items = json.load(_fh4)["items"]
        tm = json.load(open(a.tau_file, encoding="utf-8")) if a.tau_file else {}  # noqa: SIM115 - opened only when the condition holds
        emit(net, tok, items, out, device, a.tau, tm, name=out.name)
        log(f"decoded {len(items)} items with {a.load} (variant {a.variant})")
        return net
    torch.manual_seed(a.seed)
    if a.smoke: a.steps, a.ckpt_every = 40, 20
    stats = collections.Counter()
    rows = load_rows(a.train, rng_for("final_v7_train", "rows"), split="train", stats=stats)
    dev = load_rows(a.dev, rng_for("final_v7_train", "dev"), stats=collections.Counter()) if a.dev else []
    if a.subset < 1.0:                                           # a random share of the rows, its own draw per seed (ensemble members)
        sub = rng_for("final_v7_train", "subset", str(a.seed)); rows = sub.sample(rows, max(1, int(len(rows) * a.subset)))
    if a.smoke: rows, dev = rows[:256], dev[:64]
    if not rows: raise SystemExit("no training rows")
    labels = label_set(a.variant); idx = {l: i for i, l in enumerate(labels)}
    cw = class_weights(rows)
    w, winfo = sampling_weights(rows, a.real_share)
    share, real_share, plain_share = effective_shares(rows, w)
    log(f"variant {a.variant} train {len(rows)} dev {len(dev)} dropped {dict(stats)} labels {len(labels)} steps {a.steps} bs {a.bs} seed {a.seed}")
    log(f"sampling: real share {real_share} (real_scale {winfo['real_scale']:.3f}) plain-row share {plain_share} effective leaf share {json.dumps(share)}")
    tok = tok or load_tokenizer(a.encoder)
    net = Net(enc or AutoModel.from_pretrained(a.encoder), a.variant, len(labels)).to(device)
    if a.init:                                                   # warm start: every layer from a trained checkpoint (same variant and schema)
        net.load_state_dict(torch.load(a.init, map_location=device))
        log(f"init from {a.init}")
    if a.lora:
        if not a.lora_alpha: a.lora_alpha = 2.0 * a.lora
        nw = add_lora(net.enc, a.lora, a.lora_alpha); net.to(device)
        log(f"LoRA r={a.lora} alpha={a.lora_alpha}: {nw} layers wrapped, {sum(p.numel() for p in net.enc.parameters() if p.requires_grad):,} encoder params trained")
        if getattr(a, "lora_train_norms", False):
            for n_, p_ in net.enc.named_parameters():
                if "LayerNorm" in n_ or n_.endswith(".bias") or "position_embeddings" in n_ or "token_type_embeddings" in n_: p_.requires_grad_(True)
            log(f"LoRA + norms: {sum(p.numel() for p in net.enc.parameters() if p.requires_grad):,} encoder params trained")
        if getattr(a, "init_lora", ""):
            missing, unexpected = net.load_state_dict(torch.load(a.init_lora, map_location=device), strict=False)   # an adapter-only
            assert not unexpected and all(k.startswith("enc.") and "lora_" not in k for k in missing), (missing[:5], unexpected[:5])   # ckpt keeps --encoder's base
            log(f"LoRA init from {a.init_lora} ({len(missing)} base tensors from --encoder)")
    if a.freeze_enc:                                             # heads only: the encoder keeps its weights and runs without dropout
        for p in net.enc.parameters(): p.requires_grad_(False)
        log("encoder frozen: training the CRF, leaf, subhead and language heads only")
    tok.save_pretrained(out)
    with open(out / "meta.json", "w", encoding="utf-8") as _fh2:
        json.dump({"variant": a.variant, "labels": labels, "encoder": a.encoder, "args": vars(a), "schema_sha1": schema_hash(), "n_train": len(rows), "n_dev": len(dev),
                       "dropped": dict(stats)}, _fh2, indent=1, sort_keys=True, default=str)
    enc_p = [] if a.freeze_enc else [p for p in net.enc.parameters() if p.requires_grad]
    head_p = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr_enc}, {"params": head_p, "lr": a.lr_head}], weight_decay=a.wd)
    sch = get_linear_schedule_with_warmup(opt, int(a.warmup * a.steps), a.steps)
    gen = torch.Generator().manual_seed(rng_for("final_v7_train", "order", str(a.seed)).getrandbits(62))
    wt = torch.tensor(w, dtype=torch.double)
    lossf = open(out / "loss.jsonl", "a", encoding="utf-8"); devf = open(out / "dev.jsonl", "a", encoding="utf-8")  # noqa: SIM115 - the handle is kept open or the call shares its statement
    skipped, t0 = 0, time.time(); net.train()
    if a.freeze_enc: net.enc.eval()
    num = lambda x: None if x is None else round(float(x), 5)
    start = 1
    if a.resume:                                                 # same weights, schedule and batch stream as the uninterrupted run
        state = torch.load(out / f"ckpt_{a.resume}.pt", map_location=device)
        missing, unexpected = net.load_state_dict(state, strict=False)
        assert not unexpected and all(k.startswith("enc.") and "lora_" not in k for k in missing), (missing[:5], unexpected[:5])
        for _ in range(a.resume):
            sch.step(); torch.multinomial(wt, a.bs, replacement=True, generator=gen)
        start = a.resume + 1; log(f"resumed from ckpt_{a.resume}.pt")
    best = {}
    for p_ in out.glob("ckpt_*.pt"): best.setdefault("files", set()).add(p_.name)
    if (out / "dev.jsonl").exists():
        rows_ = [json.loads(l) for l in open(out / "dev.jsonl", encoding="utf-8") if l.strip()]
        if rows_: best["dev"] = max(rows_, key=lambda r: r["macro_f1"])
    teacher = None
    if getattr(a, "teacher", "") and getattr(a, "kd_weight", 0.0):
        from tagger.v7 import V7Tagger
        teacher = V7Tagger(a.teacher, device=device).net.eval()
        for p_ in teacher.parameters(): p_.requires_grad_(False)
        log(f"distillation from {a.teacher}: weight {a.kd_weight}, temperature {a.kd_temp}")
    for step in range(start, a.steps + 1):
        pick = torch.multinomial(wt, a.bs, replacement=True, generator=gen).tolist()
        batch = [rows[i] for i in pick]
        b = batchify(tok, [r["tokens"] for r in batch], device, [crf_labels(r, a.variant) for r in batch], idx)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            g = net.word_states(b["input_ids"], b["attention_mask"], b["starts"], b["wmask"])
        L = compute_losses(net, batch, b, g.float(), cw, a)
        if teacher is not None:
            L["kd"] = distill(net, teacher, b, g.float(), a.kd_temp)
            L["total"] = L["total"] + a.kd_weight * L["kd"]
        if not torch.isfinite(L["total"]):
            skipped += 1; sch.step(); log(f"step {step}: non-finite loss, skipped ({skipped} so far)"); continue
        opt.zero_grad(); L["total"].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if step % a.log_every == 0 or step == a.steps:
            rec = {"step": step, "total": num(L["total"]), "crf": num(L["crf"]), "leaf": num(L["leaf"]), "sub": {k: num(v) for k, v in L["sub"].items()},
                       "lang": num(L["lang"]), "kd": num(L.get("kd")), "lr": sch.get_last_lr()[1], "lr_enc": sch.get_last_lr()[0], "sec_per_step": round((time.time() - t0) / step, 4),
                       "skipped": skipped}
            lossf.write(json.dumps(rec, sort_keys=True) + "\n"); lossf.flush()
            if step % (a.log_every * 4) == 0 or step == a.steps:
                log(f"step {step}/{a.steps} total {rec['total']} crf {rec['crf']} leaf {rec['leaf']} lang {rec['lang']} {rec['sec_per_step']}s/step")
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save(save_state(net, a), out / f"ckpt_{step}.pt")
            if dev:
                line = dict(step=step, **evaluate(net, tok, dev, device))
                devf.write(json.dumps(line, sort_keys=True, ensure_ascii=False) + "\n"); devf.flush()
                log(f"dev step {step} macro_f1 {line['macro_f1']} micro_f1 {line['micro_f1']} lang plain {line['lang_acc_plain']} span {line['lang_acc_span']}")
                if "dev" not in best or line["macro_f1"] > best["dev"]["macro_f1"]: best["dev"] = line
            if not a.keep_all_ckpts:                             # disk: keep the latest and the best-by-dev checkpoint only
                keep = {f"ckpt_{step}.pt"} | ({f"ckpt_{best['dev']['step']}.pt"} if "dev" in best else set())
                for p_ in out.glob("ckpt_*.pt"):
                    if p_.name not in keep: p_.unlink()
            net.train()
            if a.freeze_enc: net.enc.eval()
    log(f"done: {a.steps} steps, {skipped} non-finite batches skipped, {(time.time() - t0) / 60:.1f} min")
    if a.items:
        with open(a.items, encoding="utf-8") as _fh1:
            its = json.load(_fh1)["items"]
        tm = json.load(open(a.tau_file, encoding="utf-8")) if a.tau_file else {}  # noqa: SIM115 - opened only when the condition holds
        net.eval(); emit(net, tok, its, out, device, a.tau, tm, name=out.name)
    return net


def save_state(net, a):
    """the checkpoint: the whole state, or for a LoRA run only what trains (adapters + heads; the frozen base reloads from --encoder).
    A LoRA run warm-started with --init keeps the whole state: its frozen base is the init checkpoint's encoder, not --encoder."""
    st = net.state_dict()
    if not a.lora or getattr(a, "init", "") or getattr(a, "init_lora", "") or getattr(a, "lora_train_norms", False): return st
    train = {n for n, p in net.named_parameters() if p.requires_grad}
    return {k: v for k, v in st.items() if k in train or not k.startswith("enc.")}


def main():
    run(get_parser().parse_args())


if __name__ == "__main__":
    main()
