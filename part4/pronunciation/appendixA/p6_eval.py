"""Evaluation helpers for P6 (light): clip scores from per-edit GOP tables, across-clip AUC, paired win
rate, word-ID accuracy, speaker-cluster bootstrap CIs and the exact McNemar test.

Splits (project rule): DEV = the first 90 clips per language of data/manifest.csv (every setting is chosen
there), TEST = the other 210, ALL = 300. AUC = P(score of a random correctly read clip > score of a random
clip read against a text with 1 (or 3) PS-contrast errors), ties count 1/2.
"""
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE / "data"
LANG_OF = {"hi": "Hindi", "ta": "Tamil"}


# ------------------------------------------------------------------ data
def clip_meta(tag):
    man = pd.read_csv(D / "manifest.csv", dtype=str)
    m = man[man.language == LANG_OF[tag]].reset_index(drop=True)
    m["split"] = np.where(m.index < 90, "dev", "test")
    return m.rename(columns={"clip_id": "src"})[["src", "speaker_id", "gender", "split", "text"]]


def kb_rows(tag, aug=False):
    """Rows of the table's scoring manifest (seed 0); aug=True adds the DEV-only extra error texts (seed 1)."""
    sm = pd.read_csv(D / "scoring_manifest.csv", dtype=str, keep_default_na=False)
    if aug:
        sm = pd.concat([sm, pd.read_csv(D / "dev_aug_manifest.csv", dtype=str, keep_default_na=False)])
    sm = sm[sm.language == LANG_OF[tag]].rename(columns={"clip_id": "row_id"})
    return sm.merge(clip_meta(tag).drop(columns="text"), on="src")


def load_tab(model, rows):
    return pd.read_pickle(D / "gop" / f"{model}__{rows}.pkl")


def load_both(model, tag):
    """GOP table of the table's rows (kb_<tag>) plus the DEV augmentation rows (dev_<tag>) if computed."""
    t = load_tab(model, f"kb_{tag}")
    f = D / "gop" / f"{model}__dev_{tag}.pkl"
    if f.exists():
        u = pd.read_pickle(f)
        t = {k: pd.concat([t[k], u[k]], ignore_index=True) for k in ("rows", "edits")}
    return t


def combine(tabs, weights=None, need_all=False):
    """Ensemble GOP per edit: weighted mean of the models' GOPs over the models that score that edit
    (an edit a model cannot see, e.g. one its symbols do not write, is skipped for that model)."""
    weights = weights or [1.0] * len(tabs)
    parts = []
    for k, (t, w) in enumerate(zip(tabs, weights)):
        e = t["edits"][["row_id", "anchor", "key", "type", "gop"]].copy()
        e["wg"], e["w"] = e.gop * w, w
        parts.append(e)
    e = pd.concat(parts)
    g = e.groupby(["row_id", "anchor", "key", "type"], sort=False)
    out = g[["wg", "w"]].sum().reset_index()
    out["gop"] = out.wg / out.w
    if need_all:
        out = out[g.size().values == len(tabs)]
    return out[["row_id", "anchor", "key", "type", "gop"]]


# ------------------------------------------------------------------ clip score
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def position_gop(edits, shift=None, how="min"):
    e = edits
    if shift:
        e = e.assign(gop=e.gop + e.type.map(shift).fillna(0.0))
    if how == "min":
        return e.groupby(["row_id", "anchor"], sort=False).gop.min().reset_index()
    # 'lse': posterior of the intended text among {intended} U rivals at that position
    g = e.assign(neg=-e.gop).groupby(["row_id", "anchor"], sort=False).neg
    m = g.max()
    s = g.apply(lambda x: np.log(np.exp(x - x.max()).sum()))
    return (-(m + s)).rename("gop").reset_index()


def clip_scores(edits, T=1.0, frac=0.10, kmin=3, shift=None, trim=0, nchars=None, how="min", agg="tail",
                norm=None):
    """Score per row_id. agg: 'tail' mean of the k lowest q (k = max(kmin, ceil(frac N))), 'mean',
    'sumlog' (mean log q of the k lowest). norm='scale': every GOP of a clip divided by that clip's median
    edit GOP (floored at 1) and multiplied by the median of those over all rows (per-sentence scale)."""
    if norm == "scale":
        med = edits.groupby("row_id").gop.median().clip(lower=1.0)
        edits = edits.assign(gop=edits.gop / edits.row_id.map(med) * float(med.median()))
    p = position_gop(edits, shift, how)
    if trim and nchars is not None:
        n = p.row_id.map(nchars)
        p = p[(p.anchor >= trim) & (p.anchor < n - trim)]
    p["q"] = sigmoid(p.gop / T)
    if agg == "mean":
        return p.groupby("row_id").q.mean()
    p = p.sort_values(["row_id", "q"], kind="stable")
    p["r"] = p.groupby("row_id", sort=False).cumcount()
    N = p.groupby("row_id", sort=False).q.transform("size")
    k = np.maximum(kmin, np.ceil(frac * N))
    sel = p[p.r < k]
    if agg == "sumlog":
        return np.log(sel.q.clip(lower=1e-12)).groupby(sel.row_id).mean()
    return sel.groupby("row_id").q.mean()


# ------------------------------------------------------------------ metrics
def wauc(a, b, wa=None, wb=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    wa = np.ones(len(a)) if wa is None else np.asarray(wa, float)
    wb = np.ones(len(b)) if wb is None else np.asarray(wb, float)
    o = np.argsort(a, kind="stable")
    a, wa = a[o], wa[o]
    c = np.r_[0.0, np.cumsum(wa)]
    lo, hi = np.searchsorted(a, b, "left"), np.searchsorted(a, b, "right")
    greater = c[-1] - c[hi]
    ties = c[hi] - c[lo]
    den = c[-1] * wb.sum()
    return float(((greater + 0.5 * ties) * wb).sum() / den) if den > 0 else np.nan


def kb_frame(tag, scores, aug=False):
    """scores: {name: Series row_id -> score}. Returns rows (k0/k1/k3) with one column per scorer."""
    r = kb_rows(tag, aug)
    r = r[r.variant.isin(["k0", "k1", "k3"])].copy()
    for n, s in scores.items():
        r[n] = r.row_id.map(s)
    return r


def auc_table(fr, names, split=None, w=None):
    """{name: {'k1': AUC, 'k3': AUC, 'pk1': paired win k1}} on the rows of a split ('dev', 'test', None = all)."""
    x = fr if split is None else fr[fr.split == split]
    out = {}
    for n in names:
        res = {}
        for v in ("k1", "k3"):
            a = x[x.variant == "k0"]
            b = x[x.variant == v]
            wa = None if w is None else a.speaker_id.map(w).values
            wb = None if w is None else b.speaker_id.map(w).values
            res[v] = wauc(a[n].values, b[n].values, wa, wb)
            pw = a.set_index("src")[n]
            bb = b.assign(t=b.src.map(pw))
            win = (bb.t > bb[n]) + 0.5 * (bb.t == bb[n])
            ww = np.ones(len(bb)) if w is None else bb.speaker_id.map(w).values
            res["p" + v] = float((win * ww).sum() / ww.sum())
        out[n] = res
    return out


def boot(fr, names, split=None, n=2000, seed=0, ref=None):
    """Point estimates and speaker-bootstrap 95% CIs of each AUC / paired win rate and of (name - ref).
    A bootstrap draw resamples the speakers with replacement; a speaker drawn c times weighs c (= its
    clips repeated c times, as in the earlier reports)."""
    x = fr if split is None else fr[fr.split == split]
    spk = np.array(sorted(x.speaker_id.unique()))
    sidx = {s: i for i, s in enumerate(spk)}
    a = x[x.variant == "k0"]
    pre = {"a_spk": a.speaker_id.map(sidx).values}
    for v in ("k1", "k3"):
        b = x[x.variant == v]
        pre[v] = (b, b.speaker_id.map(sidx).values)
    est = auc_table(x, names)
    win = {}
    for nm in names:
        pw = dict(zip(a.src.values, a[nm].values))
        for v in ("k1", "k3"):
            b = pre[v][0]
            t = np.array([pw.get(s_, np.nan) for s_ in b.src.values])
            win[(nm, v)] = (t > b[nm].values) + 0.5 * (t == b[nm].values)

    def metrics(cnt):
        wa = cnt[pre["a_spk"]]
        out = {}
        for nm in names:
            r = {}
            for v in ("k1", "k3"):
                b, bs = pre[v]
                wb = cnt[bs]
                r[v] = wauc(a[nm].values, b[nm].values, wa, wb)
                r["p" + v] = float((win[(nm, v)] * wb).sum() / wb.sum()) if wb.sum() else np.nan
            out[nm] = r
        return out

    rng = np.random.default_rng(seed)
    draws = [metrics(np.bincount(rng.integers(0, len(spk), len(spk)), minlength=len(spk)).astype(float))
             for _ in range(n)]
    out = {}
    for nm in names:
        out[nm] = {}
        for m in ("k1", "k3", "pk1", "pk3"):
            v = np.array([d[nm][m] for d in draws])
            res = {"est": est[nm][m], "lo": np.nanpercentile(v, 2.5), "hi": np.nanpercentile(v, 97.5)}
            if ref and nm != ref:
                dv = v - np.array([d[ref][m] for d in draws])
                res.update(d=est[nm][m] - est[ref][m], dlo=np.nanpercentile(dv, 2.5), dhi=np.nanpercentile(dv, 97.5))
            out[nm][m] = res
    return out


def mcnemar(x, y):
    """Exact two-sided McNemar on paired booleans: (x right & y wrong, x wrong & y right, p)."""
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return b, c, p


def boot_acc(df, cols, ref=None, n=2000, seed=0):
    """Accuracy of boolean columns with speaker-bootstrap CIs (column 'speaker'); and differences vs ref."""
    spk = np.array(sorted(df.speaker.unique()))
    idx = {s: np.where(df.speaker.values == s)[0] for s in spk}
    vals = {c: df[c].values.astype(float) for c in cols}
    rng = np.random.default_rng(seed)
    bs = {c: [] for c in cols}
    for _ in range(n):
        pick = np.concatenate([idx[s] for s in rng.choice(spk, len(spk))])
        for c in cols:
            bs[c].append(vals[c][pick].mean())
    out = {}
    for c in cols:
        v = np.array(bs[c])
        r = {"est": vals[c].mean(), "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5)}
        if ref and c != ref:
            dv = v - np.array(bs[ref])
            r.update(d=vals[c].mean() - vals[ref].mean(), dlo=np.percentile(dv, 2.5), dhi=np.percentile(dv, 97.5))
            r["b"], r["c"], r["p"] = mcnemar(df[c].values, df[ref].values)
        out[c] = r
    return out
