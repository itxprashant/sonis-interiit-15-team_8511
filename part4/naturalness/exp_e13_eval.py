"""Evaluation stage of Experiment E13 (see exp_e13_prosody_distance.py for the rationale)."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from naturalness import exp_e10_hindi_native as e10
from naturalness import exp_e15_consensus_bandwidth as e15
from naturalness.exp_e7_unified import z_by_lang
from naturalness.strategies import strict_pairs

CACHE, RESULTS, LOGS = Path("data/cache"), Path("results"), Path("logs")
STORE = CACHE / "prosody_vq.npz"
P_ALPHA = 10.0
BETAS = (0.0, 0.25, 0.5, 1.0)


def gauss(arr):
    """(clips, 4, 2048) cached [mean | std] per layer -> mean, std arrays of shape (clips, 4, 1024)."""
    return arr[..., :1024], arr[..., 1024:]


def ref_gaussian(arr):
    mu, sd = gauss(arr)
    m = mu.mean(axis=0)
    s = np.sqrt(np.maximum((sd ** 2 + mu ** 2).mean(axis=0) - m ** 2, 1e-12))
    return m, s


def w2(arr, ref):
    mu, sd = gauss(arr)
    return np.log1p(((mu - ref[0]) ** 2).sum(axis=-1) + ((sd - ref[1]) ** 2).sum(axis=-1))  # (clips, 4)


def ridge(X, y, alpha=P_ALPHA):
    med = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), med, X)
    mu, sd = Xf.mean(axis=0), Xf.std(axis=0) + 1e-9
    Z = (Xf - mu) / sd
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Q: (np.where(np.isnan(Q), med, Q) - mu) / sd @ w + y.mean()


def stage_eval(anc0: bool = False, families=("P", "D", "PD"), betas=BETAS,
               out_name: str = "exp_e13_prosody_distance.csv", run_name: str = "exp_e13_prosody_distance") -> None:
    """anc0=True applies E12's finding everywhere: MANGO Hindi ANC rows are dropped from training of both
    the E10b heads and the prosody/distance head (they are still scored, as before)."""
    started = time.time()
    d = e10.Data()
    meta, bench, n = d.meta, d.bench, d.n
    ids = [r["clip_id"] for r in meta["table"]]
    own_lang = np.array([r["lang"] for r in bench.own])
    store = np.load(STORE)

    def P(keys):
        return np.stack([store[k] if k in store.files else np.full(15, np.nan) for k in keys])

    P_clean = P(ids)
    P_noisy = P_clean.copy()
    P_noisy[bench.noisy_idx] = P([f"noisy/{ids[i]}" for i in bench.noisy_idx])
    P_aug = P([f"aug/{ids[i]}" for i in d.aug_idx])
    P_own = P(bench.own_keys)
    xt_means = e15.xtts_items()
    xt_store = np.load(CACHE / "early_mango_xtts.npz")
    xt_sents = sorted(s for s in xt_means if f"xtts/{s}" in xt_store.files)
    xtts_X = np.stack([xt_store[f"xtts/{s}"][list(e10.MMS_LAYERS)] for s in xt_sents]).astype(np.float64)
    P_xt = P([f"xtts/{s}" for s in xt_sents])
    fold_of = {r["sentence_id"]: r["fold"] for r in meta["table"] if r["language"] == "hi"}
    xtts_fold = np.array([fold_of[s] for s in xt_sents])
    missing = np.isnan(P_clean).all(axis=1).sum()
    print(f"prosody cached for {len(store.files)} keys; MANGO clips missing: {missing}", flush=True)

    # label-free distances to native everyday speech (fixed) -- the REF-studio distances are per fold
    nat_ref = {"hi": ref_gaussian(d.hi_nat), "ta": ref_gaussian(d.ta_nat)}

    def nat_dist(arr, langs):
        out = np.empty((len(arr), 4))
        for L in ("hi", "ta"):
            k = langs == L
            if k.any():
                out[k] = w2(arr[k], nat_ref[L])
        return out

    pool_layers = np.concatenate([d.clean, d.aug])
    pool_P = np.concatenate([P_clean, P_aug])

    def prosody_head(cols):
        """Per-language ridge on the chosen feature families, honest LOSO; returns clean/noisy/own/xtts preds."""
        out = {"clean": np.empty(n), "noisy": np.empty(n), "own": None, "xtts": np.empty(len(xt_sents))}

        def build(arr_layers, Pm, langs, ref_by_lang):
            parts = []
            if "P" in cols:
                parts.append(Pm)
            if "D" in cols:
                parts.append(nat_dist(arr_layers, langs))
                rd = np.empty((len(arr_layers), 4))
                for L in ("hi", "ta"):
                    k = langs == L
                    if k.any():
                        rd[k] = w2(arr_layers[k], ref_by_lang[L])
                parts.append(rd)
            return np.concatenate(parts, axis=1)

        def fit_fold(tr):
            if anc0:
                tr = tr[~((d.pool_lang[tr] == "hi") & (d.pool_sys[tr] == "ANC"))]
            mango_tr = tr[tr < n]
            refs = {L: ref_gaussian(d.clean[mango_tr[(meta["lang"][mango_tr] == L) & (meta["system"][mango_tr] == "REF")]])
                    for L in ("hi", "ta")}
            X = build(pool_layers[tr], pool_P[tr], d.pool_lang[tr], refs)
            models = {L: ridge(X[d.pool_lang[tr] == L], d.pool_y[tr][d.pool_lang[tr] == L]) for L in ("hi", "ta")}

            def pred(arr_layers, Pm, langs):
                Xq = build(arr_layers, Pm, langs, refs)
                res = np.empty(len(Xq))
                for L in ("hi", "ta"):
                    k = langs == L
                    if k.any():
                        res[k] = models[L](Xq[k])
                return res
            return pred

        for tr, te, k in e15.fold_list(d):
            pred = fit_fold(tr)
            out["clean"][te] = pred(d.clean[te], P_clean[te], meta["lang"][te])
            out["noisy"][te] = pred(d.noisy[te], P_noisy[te], meta["lang"][te])
            if k is not None:
                sel = xtts_fold == k
                if sel.any():
                    out["xtts"][sel] = pred(xtts_X[sel], P_xt[sel], np.array(["hi"] * int(sel.sum())))
        pred = fit_fold(np.arange(len(d.pool_y)))
        out["own"] = pred(d.own, P_own, own_lang)
        return out

    # E10b reference heads (Tamil-only head; Hindi = z(joint) + 0.5 z(Hindi-only)), as in E15 "base"
    e15.rebuild_pool(d)
    base = dict(e10.VARIANTS["V3 pairs + rows"])
    if anc0:
        base["drop_hi_anc"] = True
    heads = {}
    for hname, v in (("joint", base), ("per", {**base, "per_lang": True, "native_w": e15.NATIVE_W})):
        c, nz, o, x = e15.run_heads(d, v, xtts_X, xtts_fold)
        heads[hname] = {"clean": c, "noisy": nz, "own": o, "xtts": x}
    e10b = e15.combine(heads["joint"], heads["per"], meta["lang"], own_lang)
    print(f"E10b heads done ({time.time() - started:.0f}s)", flush=True)

    _, ref_pairs = strict_pairs(meta)
    hm = meta["lang"] == "hi"
    rows = []
    for fam in families:
        ph = prosody_head(fam)
        for beta in betas:
            comb = {}
            for key, lang in (("clean", meta["lang"]), ("noisy", meta["lang"]), ("own", own_lang)):
                comb[key] = e10b[key] + beta * z_by_lang(ph[key], lang)
            zx = (ph["xtts"] - ph["clean"][hm].mean()) / (ph["clean"][hm].std() + 1e-9)
            comb["xtts"] = e10b["xtts"] + beta * zx
            name = f"{fam} beta={beta}"
            xm = e15.xtts_metrics(meta, comb, xt_sents, xt_means)
            for row in bench.evaluate_method(name, comb["clean"], comb["noisy"], comb["own"]):
                lo, hi = e10.ref_ci(comb["clean"], meta, ref_pairs, row["language"])
                row.update({"family": fam, "beta": beta, "ref_lo": round(lo, 4), "ref_hi": round(hi, 4),
                            **(xm if row["language"] == "hi" else {kk: "" for kk in xm})})
                rows.append(row)
        # the prosody head on its own, for reference
        alone = {k: ph[k] for k in ("clean", "noisy", "own")}
        for row in bench.evaluate_method(f"{fam} alone", alone["clean"], alone["noisy"], alone["own"]):
            row.update({"family": fam, "beta": "alone", "ref_lo": "", "ref_hi": "", **{kk: "" for kk in xm}})
            rows.append(row)
        print(f"[{fam}] done ({time.time() - started:.0f}s)", flush=True)
        for row in rows[-10:]:
            print(f"  {row['method']:12s} {row['language']} clean={row['clean_agree_tts']:+.3f} pair={row['clean_pair_tts']:.3f} "
                  f"noisy={row['noisy_agree_tts']:+.3f} ref>tts={row['mango_ref_above_tts']:.3f} human>tts={row['own_human_above_tts']}"
                  + (f" | XTTS within={row['xtts_within_srcc']} ref>xtts={row['ref_vs_xtts_acc']} xtts-vs-tts={row['xtts_vs_tts_acc']}"
                     if row["language"] == "hi" and row["beta"] != "alone" else ""), flush=True)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / out_name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M"), run_name, "CPU", 0, round((time.time() - started) / 60, 2), "ok"])
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)
