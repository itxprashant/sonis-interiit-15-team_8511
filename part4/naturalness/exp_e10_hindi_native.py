"""Experiment E10: lift Hindi real>TTS with more, and better-used, Hindi native speech.

E9 gives Hindi real>TTS 0.757 vs Tamil 0.843. Tamil has 108 text-matched human-vs-TTS
pairs (our own recordings); Hindi had only one averaged direction (mean of 100
IndicVoices-R clips minus mean Hindi TTS). E10 tests, under honest leave-one-TTS-system-out:

  V0   E9's head, but the NAP basis and Hindi direction are rebuilt per fold from training
       rows only (E9 built them once from all of MANGO, held-out system included)
  V1   + per-clip Hindi pairs: each native clip vs 3 Hindi TTS clips from the training fold
  V2   + native clips as extra training rows, labelled with the fold's mean Hindi REF MOS
  V3   V1 + V2
  V4   V3 with separate Hindi and Tamil heads
  V5   V3 plus the same treatment for Tamil native speech (pairs + rows)
Each variant is reported alone and blended with bandwidth/SNR-gated UTMOS (as E9).

Stages (each well under the 1-hour run cap):
    python -m naturalness.exp_e10_hindi_native extract   # MMS early features, cached
    python -m naturalness.exp_e10_hindi_native eval
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from naturalness.common import bootstrap_draws, ci_from_replicates, load_audio_16k, sha_int
from naturalness.exp_e2_mms_channel_nap import get_nap_basis, project_nap
from naturalness.exp_e7_unified import z_by_lang
from naturalness.exp_e9_final_ensemble import gate_bw, gate_snr
from naturalness.extract_early import cached_early
from naturalness.fast_bench import FastBench, get_baseline_predictions
from naturalness.robust import aug_subset
from naturalness.strategies import TTS, acc, strict_pairs

CACHE, RESULTS, LOGS = Path("data/cache"), Path("results"), Path("logs")
MMS_LAYERS = (0, 1, 2, 3)  # early-cache indices -> MMS hidden states 2, 3, 4, 6
NAP_K, ALPHA, PAIR_WEIGHT = 2, 10_000.0, 0.2
TARGET_GAP_TA = 17.9
N_TAMIL_NATIVE = 300
PAIRS_PER_NATIVE = 3


# ------------------------------------------------------------------ native speech
def native_rows(language: str, split: str) -> list[dict]:
    rows = [r for r in csv.DictReader(open("data/native_derived/subset.csv", encoding="utf-8"))
            if r["language"] == language and r["passed"] == "1" and r["split"] == split]
    return sorted(rows, key=lambda r: sha_int(f"e10_native|{r['clip_id']}"))


def native_sets():
    hi_train = native_rows("Hindi", "train")                       # all 687
    ta_train = native_rows("Tamil", "train")[:N_TAMIL_NATIVE]
    hi_dev = [r for r in csv.DictReader(open("data/native_derived/subset.csv", encoding="utf-8"))
              if r["language"] == "Hindi" and r["passed"] == "1" and r["split"] == "dev"]
    hi_dev = sorted(hi_dev, key=lambda r: sha_int(f"e7_hindi_dev|{r['clip_id']}"))[:40]  # E7's sanity set
    return hi_train, ta_train, hi_dev


def stage_extract() -> None:
    started = time.time()
    hi_train, ta_train, hi_dev = native_sets()
    old = np.load(CACHE / "early_hindi_native.npz")  # E7's 140 clips, keyed by clip_id
    items = [(r["clip_id"], r["path"]) for r in hi_train + ta_train + hi_dev if r["clip_id"] not in old.files]
    print(f"{len(items)} clips to extract (Hindi train {len(hi_train)}, Tamil train {len(ta_train)}, "
          f"Hindi dev {len(hi_dev)}; {len(old.files)} reused from E7's cache)", flush=True)
    cached_early("native_e10", items, load_audio_16k)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


def load_native(rows: list[dict]) -> np.ndarray:
    old, new = np.load(CACHE / "early_hindi_native.npz"), np.load(CACHE / "early_native_e10.npz")
    return np.stack([(old if r["clip_id"] in old.files else new)[r["clip_id"]] for r in rows]).astype(np.float64)


# ------------------------------------------------------------------ fitting
def fit(X, y, diffs_list, gaps, w, row_w=None):
    """Dual ridge with any number of pair blocks; each block pushes (x_a - x_b) @ w toward its gap.
    row_w (optional): per-row weights for the regression rows (weighted least squares)."""
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z = (X - mu) / sd
    bias = float(y.mean() if row_w is None else np.average(y, weights=row_w))
    yc = y - bias
    if row_w is not None:
        s = np.sqrt(row_w)
        Z, yc = Z * s[:, None], yc * s
    blocks = [(d, g) for d, g in zip(diffs_list, gaps) if d is not None and len(d)]
    if blocks:
        diffs = np.concatenate([d / sd for d, _ in blocks])
        gap = np.concatenate([np.full(len(d), g) for d, g in blocks])
        k = np.sqrt(w * len(Z) / len(diffs))
        Z, yc = np.concatenate([Z, k * diffs]), np.concatenate([yc, k * gap])
    dual = np.linalg.solve(Z @ Z.T + ALPHA * np.eye(len(Z)), yc)
    return Z.T @ dual, mu, sd, bias


def predict(X, model):
    weights, mu, sd, bias = model
    return (X - mu) / sd @ weights + bias


class Data:
    def __init__(self):
        self.bench = bench = FastBench()
        self.meta = meta = bench.meta
        ids = [r["clip_id"] for r in meta["table"]]
        self.n = len(ids)
        self.clean = bench.data["mms"][:, list(MMS_LAYERS)].astype(np.float64)
        e_aug, e_own, e_noisy = (np.load(CACHE / f"early_{k}.npz") for k in ("aug", "own", "noisy"))
        self.aug_idx = aug_subset(meta)
        self.aug = np.stack([e_aug[f"aug/{ids[i]}"][list(MMS_LAYERS)] for i in self.aug_idx]).astype(np.float64)
        self.own = np.stack([e_own[k][list(MMS_LAYERS)] for k in bench.own_keys]).astype(np.float64)
        self.noisy = self.clean.copy()
        for i in bench.noisy_idx:
            self.noisy[i] = e_noisy[f"noisy/{ids[i]}"][list(MMS_LAYERS)]
        hi_train, ta_train, hi_dev = native_sets()
        self.hi_nat, self.ta_nat, self.hi_dev = load_native(hi_train), load_native(ta_train), load_native(hi_dev)
        self.hi_nat_ids, self.ta_nat_ids = [r["clip_id"] for r in hi_train], [r["clip_id"] for r in ta_train]
        self.ta_human = [i for i, r in enumerate(bench.own) if r["system"] == "human"]
        self.ta_own_pairs = [(bench.by_own[(t, "human")], bench.by_own[(t, s)]) for t in bench.ta_texts
                             for s in ("mms", "indic_parler", "sarvam_bulbul_v3")
                             if (t, "human") in bench.by_own and (t, s) in bench.by_own]
        # pool = MANGO clean (0..n-1) + aug copies (n..)
        self.pool_sys = np.concatenate([meta["system"], meta["system"][self.aug_idx]])
        self.pool_fold = np.concatenate([meta["fold"], meta["fold"][self.aug_idx]])
        self.train_y = meta["mos"].astype(np.float64)
        self.pool_y = np.concatenate([self.train_y, self.train_y[self.aug_idx]])
        self.pool_lang = np.concatenate([meta["lang"], meta["lang"][self.aug_idx]])
        self.pool_src = np.concatenate([np.arange(self.n), self.aug_idx])  # source MANGO clip of each pool row
        # listener-agreement weight: down-weight clips whose two rater halves disagree
        half_gap = np.abs(meta["mos_a"] - meta["mos_b"])
        self.pool_w = (1.0 / (1.0 + (half_gap / np.median(half_gap)) ** 2))[self.pool_src]


def bases_for(d: Data, tr: np.ndarray, use_ta_native: bool):
    """Per-layer NAP basis from training rows only."""
    meta = d.meta
    mango_tr = tr[tr < d.n]
    aug_pos = np.where(np.isin(d.aug_idx, mango_tr))[0]  # aug copies whose source is a training clip
    out = {}
    for l in MMS_LAYERS:
        cl = d.clean[:, l]
        diff = cl[d.aug_idx[aug_pos]] - d.aug[aug_pos, l]
        ref = lambda lang: cl[mango_tr[(meta["lang"][mango_tr] == lang) & (meta["system"][mango_tr] == "REF")]].mean(axis=0)
        shifts = [d.own[d.ta_human, l].mean(axis=0) - ref("ta"), d.hi_nat[:, l].mean(axis=0) - ref("hi")]
        if use_ta_native:
            shifts.append(d.ta_nat[:, l].mean(axis=0) - ref("ta"))
        tr_sys = meta["system"][mango_tr]
        sys_means = np.stack([cl[mango_tr[tr_sys == s]].mean(axis=0) - cl[mango_tr].mean(axis=0) for s in np.unique(tr_sys)])
        out[l] = get_nap_basis(diff, np.mean(shifts, axis=0), sys_means, NAP_K)
    return out


def feats(arr, bases):
    return np.concatenate([np.sqrt(0.25) * project_nap(arr[:, l], bases[l]) for l in MMS_LAYERS], axis=1)


def native_pairs(nat_X, nat_ids, tts_X, tts_rows, tag):
    """Each native clip vs PAIRS_PER_NATIVE hash-chosen training-fold TTS clips of its language."""
    if not len(tts_rows):
        return None
    diffs = []
    for i, cid in enumerate(nat_ids):
        order = sorted(range(len(tts_rows)), key=lambda j: sha_int(f"{tag}|{cid}|{tts_rows[j]}"))[:PAIRS_PER_NATIVE]
        diffs += [nat_X[i] - tts_X[j] for j in order]
    return np.stack(diffs)


def run_variant(d: Data, v: dict, tr: np.ndarray, te: np.ndarray | None):
    """Fit one fold (te=None: fit on everything for own-set/dev scoring). Returns (predictor, bases)."""
    meta, n = d.meta, d.n
    if v.get("drop_hi_anc"):  # MANGO Hindi ANC: band-limited REF copies rated 70.8, above Hindi TTS
        tr = tr[~((d.pool_lang[tr] == "hi") & (d.pool_sys[tr] == "ANC"))]
    B = bases_for(d, tr, v.get("ta_native", False))
    pool_X = feats(np.concatenate([d.clean, d.aug]), B)
    mango_tr = tr[tr < n]
    hi_X, ta_X, own_X = feats(d.hi_nat, B), feats(d.ta_nat, B), feats(d.own, B)
    hi_tts = mango_tr[(meta["lang"][mango_tr] == "hi") & np.isin(meta["system"][mango_tr], TTS)]
    ta_tts = mango_tr[(meta["lang"][mango_tr] == "ta") & np.isin(meta["system"][mango_tr], TTS)]
    ty = d.train_y  # training target (standard MUSHRA mos unless an experiment swaps it); eval always uses mos
    gap_hi = float(ty[mango_tr][(meta["lang"][mango_tr] == "hi") & (meta["system"][mango_tr] == "REF")].mean()
                   - ty[hi_tts].mean())
    ref_hi = float(ty[mango_tr][(meta["lang"][mango_tr] == "hi") & (meta["system"][mango_tr] == "REF")].mean())
    ref_ta = float(ty[mango_tr][(meta["lang"][mango_tr] == "ta") & (meta["system"][mango_tr] == "REF")].mean())

    ta_pairs = np.stack([own_X[a] - own_X[b] for a, b in d.ta_own_pairs])
    if v.get("hi_pairs"):
        hi_block = native_pairs(hi_X, d.hi_nat_ids, pool_X[hi_tts], [int(i) for i in hi_tts], "e10hi")
    else:
        hi_block = (hi_X.mean(axis=0) - pool_X[hi_tts].mean(axis=0))[None, :]  # E9's single direction
    ta_block = native_pairs(ta_X, d.ta_nat_ids, pool_X[ta_tts], [int(i) for i in ta_tts], "e10ta") if v.get("ta_native") else None

    nat_w = float(v.get("native_w", 1.0))  # weight of pseudo-labelled native rows vs MANGO rows
    X, y, lang = pool_X[tr], d.pool_y[tr], d.pool_lang[tr]
    rw = d.pool_w[tr] if v.get("agree_weight") else np.ones(len(tr))
    if v.get("hi_rows"):
        X, y, lang = np.concatenate([X, hi_X]), np.concatenate([y, np.full(len(hi_X), ref_hi)]), np.concatenate([lang, ["hi"] * len(hi_X)])
        rw = np.concatenate([rw, np.full(len(hi_X), nat_w)])
    if v.get("ta_native"):
        X, y, lang = np.concatenate([X, ta_X]), np.concatenate([y, np.full(len(ta_X), ref_ta)]), np.concatenate([lang, ["ta"] * len(ta_X)])
        rw = np.concatenate([rw, np.full(len(ta_X), nat_w)])
    if np.all(rw == 1.0):
        rw = None

    blocks = [(ta_pairs, TARGET_GAP_TA, "ta"), (hi_block, gap_hi, "hi"), (ta_block, TARGET_GAP_TA, "ta")]
    if v.get("extra_pairs"):  # later experiments add pair blocks: f(bases) -> [(diffs, gap, lang)]
        blocks += [(dd, gap_hi if g is None else g, L) for dd, g, L in v["extra_pairs"](B)]
    if v.get("per_lang"):
        models = {}
        for L in ("hi", "ta"):
            m = lang == L
            bl = [(b, g) for b, g, bl_lang in blocks if bl_lang == L and b is not None]
            models[L] = fit(X[m], y[m], [b for b, _ in bl], [g for _, g in bl], PAIR_WEIGHT, None if rw is None else rw[m])

        def pred(Xq, lq):
            out = np.empty(len(Xq))
            for L in ("hi", "ta"):
                k = lq == L
                if k.any():
                    out[k] = predict(Xq[k], models[L])
            return out
    else:
        model = fit(X, y, [b for b, _, _ in blocks], [g for _, g, _ in blocks], PAIR_WEIGHT, rw)
        pred = lambda Xq, lq: predict(Xq, model)
    return pred, B


def evaluate_variant(d: Data, v: dict) -> dict:
    meta, n, bench = d.meta, d.n, d.bench
    loso = [(np.where(d.pool_sys != s)[0], np.where(meta["system"] == s)[0]) for s in TTS]
    for k in range(5):
        loso.append((np.where(d.pool_fold != k)[0], np.where((meta["fold"] == k) & np.isin(meta["system"], ("REF", "ANC")))[0]))
    clean_p, noisy_p = np.empty(n), np.empty(n)
    for tr, te in loso:
        pred, B = run_variant(d, v, tr, te)
        clean_p[te] = pred(feats(d.clean[te], B), meta["lang"][te])
        noisy_p[te] = pred(feats(d.noisy[te], B), meta["lang"][te])
    pred, B = run_variant(d, v, np.arange(len(d.pool_y)), None)  # own-set + Hindi dev: full-data fit (as E9)
    own_lang = np.array([r["lang"] for r in bench.own])
    own_p = pred(feats(d.own, B), own_lang)
    dev_p = pred(feats(d.hi_dev, B), np.array(["hi"] * len(d.hi_dev)))
    return {"clean": clean_p, "noisy": noisy_p, "own": own_p, "hi_dev_minus_tts": float(dev_p.mean() - clean_p[(meta["lang"] == "hi") & np.isin(meta["system"], TTS)].mean())}


def ref_ci(p, meta, pairs_ref, lang):
    rp = [t for t in pairs_ref if meta["lang"][t[0]] == lang]
    draws = bootstrap_draws(0, f"e10_ref_vs_tts/{lang}", len(rp))
    return ci_from_replicates([acc(p, [rp[k] for k in dr]) for dr in draws])


VARIANTS = {
    "V0 E9 head, per-fold basis": {},
    "V1 + Hindi per-clip pairs": {"hi_pairs": True},
    "V2 + Hindi native rows": {"hi_rows": True},
    "V3 pairs + rows": {"hi_pairs": True, "hi_rows": True},
    "V4 V3, per-language heads": {"hi_pairs": True, "hi_rows": True, "per_lang": True},
    "V5 V3 + Tamil native": {"hi_pairs": True, "hi_rows": True, "ta_native": True},
}


def stage_eval(only: list[str] | None, out_name: str | None = None, run_name: str = "exp_e10_hindi_native") -> None:
    started = time.time()
    d = Data()
    meta, bench = d.meta, d.bench
    ids = [r["clip_id"] for r in meta["table"]]
    _, ut_clean, ut_noisy_sub, ut_own = get_baseline_predictions()
    snr, bw = np.load(CACHE / "signal_stats.npz"), np.load(CACHE / "bandwidth_stats.npz")
    g_clean = np.minimum(gate_snr([snr[i][0] for i in ids]), gate_bw([bw[i][0] for i in ids]))
    g_own = np.minimum(gate_snr([snr[f"own/{r['clip_id']}"][0] for r in bench.own]), gate_bw([bw[f"own/{r['clip_id']}"][0] for r in bench.own]))
    g_noisy = np.minimum(gate_snr([snr[f"noisy/{ids[i]}"][0] for i in bench.noisy_idx]), gate_bw([bw[f"noisy/{ids[i]}"][0] for i in bench.noisy_idx]))
    own_lang, sub_lang = np.array([r["lang"] for r in bench.own]), meta["lang"][bench.noisy_idx]
    _, ref_pairs = strict_pairs(meta)

    rows, extra = [], {}
    for name, v in VARIANTS.items():
        if only and not any(name.startswith(o) for o in only):
            continue
        t0 = time.time()
        r = evaluate_variant(d, v)
        z_clean = 0.5 * z_by_lang(r["clean"], meta["lang"]) + 0.5 * z_by_lang(ut_clean, meta["lang"]) * g_clean
        z_own = 0.5 * z_by_lang(r["own"], own_lang) + 0.5 * z_by_lang(ut_own, own_lang) * g_own
        z_noisy = r["clean"].copy()
        z_noisy[bench.noisy_idx] = 0.5 * z_by_lang(r["noisy"][bench.noisy_idx], sub_lang) + 0.5 * z_by_lang(ut_noisy_sub, sub_lang) * g_noisy
        for tag, (c, nz, o) in {"alone": (r["clean"], r["noisy"], r["own"]), "+utmos": (z_clean, z_noisy, z_own)}.items():
            for row in bench.evaluate_method(f"{name} [{tag}]", c, nz, o):
                lo, hi = ref_ci(c, meta, ref_pairs, row["language"])
                row.update({"ref_lo": round(lo, 4), "ref_hi": round(hi, 4)})
                rows.append(row)
        extra[name] = {"hi_dev_minus_tts": round(r["hi_dev_minus_tts"], 3), "seconds": round(time.time() - t0, 1)}
        for row in rows[-4:]:
            print(f"{row['method']:44s} {row['language']} clean={row['clean_agree_tts']:+.3f} pair={row['clean_pair_tts']:.3f} "
                  f"noisy={row['noisy_agree_tts']:+.3f} ref>tts={row['mango_ref_above_tts']:.3f} [{row['ref_lo']:.3f},{row['ref_hi']:.3f}] "
                  f"human>tts={row['own_human_above_tts']}", flush=True)
        print(f"   ({extra[name]['seconds']}s, Hindi dev native - TTS = {extra[name]['hi_dev_minus_tts']})", flush=True)

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / (out_name or ("exp_e10_hindi_native.csv" if not only
                                  else f"exp_e10_hindi_native_{'_'.join(o.split()[0] for o in only)}.csv"))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (RESULTS / f"{out.stem}_extra.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M"), run_name, "CPU", 0, round((time.time() - started) / 60, 2), "ok"])
    print(f"done in {(time.time() - started) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "eval"])
    ap.add_argument("--only", nargs="*", help="variant name prefixes, e.g. V0 V3")
    a = ap.parse_args()
    stage_extract() if a.stage == "extract" else stage_eval(a.only)
