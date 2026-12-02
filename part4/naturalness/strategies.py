"""Strategies for a naturalness head that transfers to TTS systems it never saw.

Protocol (mirrors Part 4: other teams' TTS systems plus real recordings):
  * each TTS system (FS2, VITS, ST2) is held out in turn, in both languages; the
    head trains on the other four versions (REF, ANC and two TTS systems);
  * REF and ANC clips are scored by 5-fold sentence-grouped heads (their
    systems are seen, their sentences are not).
Headline measures, per language:
  agree_tts   Spearman with listeners over the 300 TTS clips (all unseen-system)
  pair_tts    accuracy on same-sentence TTS-vs-TTS pairs both rater halves agree on
  ref_vs_tts  share of same-sentence pairs where the real recording is ranked
              above a TTS clip (listeners almost always prefer it)
  within_tts  mean Spearman inside each held-out TTS system
  agree_all   Spearman over all 500 clips (adds REF and ANC)
Hyper-parameters (feature layer, ridge strength) are always chosen by an inner
leave-one-TTS-system-out inside the training data, never on the held-out data.

Strategies (each a way to stop the head from just recognising systems):
  raw        plain ridge (the earlier method)
  sentctr    centre features and labels per sentence: learn from how versions of
             the SAME sentence differ, removing sentence content
  sysctr     centre per (language, system): learn only from variation WITHIN a system
  bothctr    both: only what is specific to one version of one sentence
  nap        remove the directions that separate the training systems from the features
  stack      two weights on [UTMOS, IndicMOS] only (3 parameters per language)

Usage: python -m naturalness.strategies
"""

from __future__ import annotations

import csv
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from naturalness.common import bootstrap_draws, ci_from_replicates, sha_int, spearman
from naturalness.mango import N_FOLDS, build_table

CACHE, RESULTS = Path("data/cache"), Path("results")
TTS = ("FS2", "VITS", "ST2")
ALPHAS = (10.0, 100.0, 1_000.0, 10_000.0, 100_000.0)
MMS_LAYERS = (2, 3, 4, 6, -1)  # -1 = mean over all layers


# ------------------------------------------------------------------ data
def load():
    table = build_table()
    ids = [r["clip_id"] for r in table]
    mms = np.load(CACHE / "features_mms-300m.npz")
    assert list(mms["clip_ids"]) == ids
    ind = np.load(CACHE / "indicmos_embeddings.npz")
    with open(CACHE / "utmos_mango.csv", encoding="utf-8") as h:
        ut = {r["clip_id"]: float(r["utmos"]) for r in csv.DictReader(h)}
    data = {
        "mms": mms["features"][:, list(MMS_LAYERS[:-1])],
        "mms_avg": mms["features"].mean(axis=1, keepdims=True),
        "indic": np.stack([ind[i] for i in ids])[:, None, :],
        "utmos": np.array([ut[i] for i in ids]),
    }
    data["mms"] = np.concatenate([data["mms"], data["mms_avg"]], axis=1)  # layers 2,3,4,6,avg
    meta = {
        "lang": np.array([r["language"] for r in table]),
        "system": np.array([r["system"] for r in table]),
        "sent": np.array([f'{r["language"]}|{r["sentence_id"]}' for r in table]),
        "fold": np.array([r["fold"] for r in table]),
        "mos": np.array([r["mos"] for r in table]),
        "mos_a": np.array([r["mos_a"] for r in table]),
        "mos_b": np.array([r["mos_b"] for r in table]),
        "table": table,
    }
    return data, meta


# ------------------------------------------------------------------ ridge
def _centre(arr, keys):
    out = arr.astype(np.float64).copy()
    for key in np.unique(keys):
        sel = keys == key
        out[sel] -= out[sel].mean(axis=0)
    return out


class Fit:
    """Dual ridge on (optionally centred / projected) features; many alphas at once."""

    def __init__(self, x, y, meta_tr, mode):
        x = x.astype(np.float64)
        self.mu, self.sd = x.mean(axis=0), x.std(axis=0) + 1e-6
        xs = (x - self.mu) / self.sd
        sys_key = np.array([f"{l}|{s}" for l, s in zip(meta_tr["lang"], meta_tr["system"])])
        yc = y.astype(np.float64)
        self.ybar = yc.mean()
        self.P = None
        if mode == "sysctr":
            xs, yc = _centre(xs, sys_key), _centre(yc, sys_key)
        elif mode == "sentctr":
            xs, yc = _centre(xs, meta_tr["sent"]), _centre(yc, meta_tr["sent"])
        elif mode == "bothctr":
            for _ in range(2):
                xs, yc = _centre(xs, sys_key), _centre(yc, sys_key)
                xs, yc = _centre(xs, meta_tr["sent"]), _centre(yc, meta_tr["sent"])
        elif mode == "nap":
            groups = np.unique(sys_key)
            means = np.stack([xs[sys_key == g].mean(axis=0) for g in groups])
            _, _, vt = np.linalg.svd(means - means.mean(axis=0), full_matrices=False)
            v = vt[: min(len(groups) - 1, 4)]
            self.P = np.eye(xs.shape[1]) - v.T @ v
            xs = xs @ self.P
            yc = yc - self.ybar
        else:
            yc = yc - self.ybar
        self.xs, self.yc = xs, yc - (yc.mean() if mode in ("sysctr", "sentctr", "bothctr") else 0)
        lam, u = np.linalg.eigh(self.xs @ self.xs.T)
        self.lam, self.u = np.clip(lam, 0, None), u
        self.uty = u.T @ self.yc

    def predict(self, x, alpha):
        coef = self.u @ (self.uty / (self.lam + alpha))
        w = self.xs.T @ coef
        xt = (x.astype(np.float64) - self.mu) / self.sd
        if self.P is not None:
            xt = xt @ self.P
        return xt @ w + self.ybar


def sub(meta, idx):
    return {k: v[idx] for k, v in meta.items() if k != "table"}


def inner_choice(feats, y, meta, tr, mode):
    """Layer and alpha by leave-one-TTS-system-out inside the training clips."""
    systems = [s for s in TTS if (meta["system"][tr] == s).any()]
    best, best_score = (0, ALPHAS[2]), -np.inf
    for layer in range(feats.shape[1]):
        scores = {a: [] for a in ALPHAS}
        for s in systems:
            itr = tr[meta["system"][tr] != s]
            ite = tr[meta["system"][tr] == s]
            fit = Fit(feats[itr, layer], y[itr], sub(meta, itr), mode)
            for a in ALPHAS:
                p = fit.predict(feats[ite, layer], a)
                scores[a].append(np.mean([spearman(p[meta["lang"][ite] == l], y[ite][meta["lang"][ite] == l]) for l in ("hi", "ta")]))
        for a in ALPHAS:
            m = float(np.mean(scores[a]))
            if m > best_score:
                best, best_score = (layer, a), m
    return best


def head_predictions(feats, meta, mode, drop_hi_anc=False):
    n = len(meta["mos"])
    y = meta["mos"]
    pred = np.empty(n)
    folds = []
    for s in TTS:  # unseen TTS system
        folds.append((np.where(meta["system"] != s)[0], np.where(meta["system"] == s)[0]))
    for k in range(N_FOLDS):  # seen systems REF/ANC, unseen sentences
        te = np.where((meta["fold"] == k) & np.isin(meta["system"], ("REF", "ANC")))[0]
        folds.append((np.where(meta["fold"] != k)[0], te))
    chosen = []
    for tr, te in folds:
        if drop_hi_anc:
            tr = tr[~((meta["lang"][tr] == "hi") & (meta["system"][tr] == "ANC"))]
        layer, alpha = inner_choice(feats, y, meta, tr, mode)
        fit = Fit(feats[tr, layer], y[tr], sub(meta, tr), mode)
        pred[te] = fit.predict(feats[te, layer], alpha)
        chosen.append((layer, alpha))
    return pred, chosen


def stack_predictions(data, meta):
    """OLS on standardised [UTMOS, IndicMOS(zero-shot)]: 3 parameters per language."""
    from naturalness.indicmos import IndicMosScorer
    scorer = IndicMosScorer()
    ind = data["indic"][:, 0] @ scorer.weight.numpy().astype(np.float64) + float(scorer.bias)
    raw = np.stack([data["utmos"], ind], axis=1)
    y, n = meta["mos"], len(meta["mos"])
    pred = np.empty(n)
    folds = [(np.where(meta["system"] != s)[0], np.where(meta["system"] == s)[0]) for s in TTS]
    for k in range(N_FOLDS):
        folds.append((np.where(meta["fold"] != k)[0],
                      np.where((meta["fold"] == k) & np.isin(meta["system"], ("REF", "ANC")))[0]))
    for tr, te in folds:
        for lang in ("hi", "ta"):
            a, b = tr[meta["lang"][tr] == lang], te[meta["lang"][te] == lang]
            mu, sd = raw[a].mean(axis=0), raw[a].std(axis=0)
            design = np.c_[np.ones(len(a)), (raw[a] - mu) / sd]
            coef = np.linalg.lstsq(design, y[a], rcond=None)[0]
            pred[b] = np.c_[np.ones(len(b)), (raw[b] - mu) / sd] @ coef
    return pred, ind


# ------------------------------------------------------------------ measures
def strict_pairs(meta):
    by = {}
    for i, s in enumerate(meta["sent"]):
        by.setdefault(s, []).append(i)
    tts_pairs, ref_pairs = [], []
    for members in by.values():
        for i, j in combinations(sorted(members, key=lambda m: meta["table"][m]["clip_id"]), 2):
            a = np.sign(meta["mos_a"][i] - meta["mos_a"][j])
            b = np.sign(meta["mos_b"][i] - meta["mos_b"][j])
            if a == 0 or a != b:
                continue
            si, sj = meta["system"][i], meta["system"][j]
            if si in TTS and sj in TTS:
                tts_pairs.append((i, j, int(a)))
            elif {si, sj} <= set(TTS) | {"REF"} and "REF" in (si, sj):
                ref_pairs.append((i, j, int(a)))
    return tts_pairs, ref_pairs


def acc(p, pairs):
    return float(np.mean([np.sign(p[i] - p[j]) == s for i, j, s in pairs])) if pairs else float("nan")


def evaluate(p, meta, pairs, lang):
    tts_pairs, ref_pairs = pairs
    in_l = meta["lang"] == lang
    tts = np.where(in_l & np.isin(meta["system"], TTS))[0]
    allc = np.where(in_l)[0]
    mos = meta["mos"]
    keep = lambda prs: [t for t in prs if in_l[t[0]]]
    tp, rp = keep(tts_pairs), keep(ref_pairs)
    within = np.mean([spearman(p[tts][meta["system"][tts] == s], mos[tts][meta["system"][tts] == s]) for s in TTS])
    n = len(tts)
    draws = bootstrap_draws(0, f"strategies_agree_tts/{lang}", n)
    ci = ci_from_replicates([spearman(p[tts][d], mos[tts][d]) for d in draws])
    pdraws = bootstrap_draws(0, f"strategies_pair_tts/{lang}", len(tp))
    pci = ci_from_replicates([acc(p, [tp[k] for k in d]) for d in pdraws])
    return {"agree_tts": spearman(p[tts], mos[tts]), "agree_tts_lo": ci[0], "agree_tts_hi": ci[1],
            "pair_tts": acc(p, tp), "pair_lo": pci[0], "pair_hi": pci[1],
            "ref_vs_tts": acc(p, rp), "within_tts": float(within),
            "agree_all": spearman(p[allc], mos[allc]), "n_tts_pairs": len(tp)}


# ------------------------------------------------------------------ main
def main() -> None:
    started = time.time()
    data, meta = load()
    pairs = strict_pairs(meta)
    results, chosen_log = [], {}

    methods = [("utmos (baseline)", None), ("indicmos zero-shot", None)]
    heads = [
        ("mms ridge, raw (earlier method)", "mms", "raw", False),
        ("mms ridge, sentence-centred", "mms", "sentctr", False),
        ("mms ridge, system-centred", "mms", "sysctr", False),
        ("mms ridge, sentence+system-centred", "mms", "bothctr", False),
        ("mms ridge, system directions removed", "mms", "nap", False),
        ("mms ridge, system-centred, no Hindi anchor", "mms", "sysctr", True),
        ("indicmos embedding ridge, raw", "indic", "raw", False),
        ("indicmos embedding ridge, system-centred", "indic", "sysctr", False),
    ]
    preds = {}
    stack, ind_zero = stack_predictions(data, meta)
    preds["utmos (baseline)"], preds["indicmos zero-shot"], preds["stack: utmos + indicmos (3 params)"] = data["utmos"], ind_zero, stack
    for name, feat, mode, drop in heads:
        t = time.time()
        p, ch = head_predictions(data[feat], meta, mode, drop)
        preds[name], chosen_log[name] = p, ch
        print(f"{name}: {time.time() - t:.0f}s", flush=True)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "naturalness_strategies_loso.csv", "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        w.writerow(["language", "method", "agree_tts", "agree_tts_lo", "agree_tts_hi", "pair_tts", "pair_lo", "pair_hi",
                    "ref_vs_tts", "within_tts", "agree_all", "n_tts_pairs"])
        for lang in ("hi", "ta"):
            for name, p in preds.items():
                r = evaluate(p, meta, pairs, lang)
                w.writerow([lang, name, *(f"{r[k]:.4f}" if k != "n_tts_pairs" else r[k] for k in
                           ("agree_tts", "agree_tts_lo", "agree_tts_hi", "pair_tts", "pair_lo", "pair_hi",
                            "ref_vs_tts", "within_tts", "agree_all", "n_tts_pairs"))])
    with open(RESULTS / "naturalness_strategies_predictions.csv", "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        w.writerow(["clip_id", "language", "system", *preds])
        for i, r in enumerate(meta["table"]):
            w.writerow([r["clip_id"], r["language"], r["system"], *(f"{p[i]:.4f}" for p in preds.values())])
    import json
    (RESULTS / "naturalness_strategies_choices.json").write_text(json.dumps(
        {k: [list(map(float, c)) for c in v] for k, v in chosen_log.items()}))
    print("done", f"{(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
