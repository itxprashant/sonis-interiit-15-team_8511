"""Experiment E15: research-driven fixes for label bias and bandwidth, plus an unseen-system test.

Motivation (literature review in DECISIONS.md, 2026-10-30):
  * MANGO's own paper reports reference-matching bias in standard MUSHRA and ships three more
    protocols (no-reference NMR, detailed-guideline DG -- rating spread down 43-53%, DG-NMR), all
    already on disk with per-rater ids but never used for training.
  * MANGO's Hindi anchor is real speech band-limited to 3.5 kHz and listeners still rated it above
    Hindi TTS: bandwidth does not cost naturalness. Our human test clips are phone-band-limited.
  * MANGO's extended Hindi test rates a 4th TTS system, XTTS (modern, near-human), on the same 100
    sentences; it has never been used -- a held-out test on an unseen system.

Builds on the E10b selection (Tamil: Tamil-only head; Hindi: z(joint) + 0.5 z(Hindi-only head),
native rows weighted 0.1). Variants (each honest leave-one-TTS-system-out, as E10):
  base         E10b pick, standard MUSHRA mean as target
  rn           target = rater-normalised MUSHRA (each rater z-scored, then averaged)
  cons         target = consensus of MUSHRA, NMR, DG, DG-NMR (rater-normalised, protocol-standardised)
  bwref        + 3.5 kHz band-limited copies of REF clips as extra training rows with REF labels
  cons+bwref   both
Targets are rescaled to the MUSHRA mean/std per language so margins and pseudo-labels keep their
meaning; every metric is still computed against the standard MUSHRA labels, plus agreement with
the NMR and DG-NMR labels as a protocol-robustness check, plus the XTTS tests.

Stages:
    python -m naturalness.exp_e15_consensus_bandwidth extract   # XTTS + band-limited REF features
    python -m naturalness.exp_e15_consensus_bandwidth eval
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from naturalness import exp_e10_hindi_native as e10
from naturalness.common import load_audio_16k, spearman
from naturalness.exp_e7_unified import z_by_lang
from naturalness.extract_early import cached_early
from naturalness.strategies import TTS, strict_pairs

CACHE, RESULTS, LOGS = Path("data/cache"), Path("results"), Path("logs")
MANGO = Path("data/mango")
PROTOCOLS = ("mushra", "mushra_nmr", "mushra_dg", "mushra_dg_nmr")
LANG_NAME = {"hi": "hindi", "ta": "tamil"}
G_HINDI, NATIVE_W = 0.5, 0.1


# ------------------------------------------------------------------ labels
def rater_normalised(csv_path: Path) -> dict[str, float]:
    """audio path -> mean over raters of that rater's z-scored rating (rater bias/scale removed)."""
    per_rater = defaultdict(list)
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    for row in rows:
        for col, val in row.items():
            if col.endswith("_Score") and val not in ("", None) and f"{col[:-6]}_Audio" in row:
                per_rater[row["Rater_ID"]].append(float(val))
    stats = {r: (np.mean(v), np.std(v) + 1e-6) for r, v in per_rater.items()}
    clip = defaultdict(list)
    for row in rows:
        mu, sd = stats[row["Rater_ID"]]
        for col, val in row.items():
            if col.endswith("_Score") and val not in ("", None) and f"{col[:-6]}_Audio" in row:
                clip[row[f"{col[:-6]}_Audio"]].append((float(val) - mu) / sd)
    return {a: float(np.mean(v)) for a, v in clip.items()}


def clip_audio_key(r: dict) -> str:
    return f"audios/{'Hindi' if r['language'] == 'hi' else 'Tamil'}/{r['system']}/{r['sentence_id']}.wav"


def targets(meta) -> dict[str, np.ndarray]:
    """Alternative training/evaluation targets aligned with meta['table'], on the MUSHRA scale per language."""
    table = meta["table"]
    keys = [clip_audio_key(r) for r in table]
    out = {}
    per_proto = {}
    for p in PROTOCOLS:
        vals = np.full(len(table), np.nan)
        for L in ("hi", "ta"):
            d = rater_normalised(MANGO / "csvs" / f"{LANG_NAME[L]}_{p}.csv")
            for i, r in enumerate(table):
                if r["language"] == L and keys[i] in d:
                    vals[i] = d[keys[i]]
        per_proto[p] = vals

    def to_mos_scale(z):
        res = np.empty(len(table))
        for L in ("hi", "ta"):
            m = meta["lang"] == L
            zz = (z[m] - np.nanmean(z[m])) / np.nanstd(z[m])
            res[m] = meta["mos"][m].mean() + meta["mos"][m].std() * zz
        return res

    out["rn"] = to_mos_scale(per_proto["mushra"])
    stacked = np.stack([to_mos_scale(per_proto[p]) for p in PROTOCOLS])
    out["cons"] = np.nanmean(stacked, axis=0)
    out["nmr_eval"] = per_proto["mushra_nmr"]
    out["dgnmr_eval"] = per_proto["mushra_dg_nmr"]
    return out


def xtts_items():
    """Hindi XTTS clips and the extended test's per-sentence means (20 raters) for XTTS and REF/TTS."""
    rows = list(csv.DictReader(open(MANGO / "csvs" / "hindi_extended.csv", encoding="utf-8")))
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        sent = r["REF_Audio"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        for sysn in ("XTTS", "REF", "FS2", "VITS", "ST2"):
            if r.get(f"{sysn}_Score") not in ("", None):
                by[sent][sysn].append(float(r[f"{sysn}_Score"]))
    return {s: {k: float(np.mean(v)) for k, v in d.items()} for s, d in by.items()}


# ------------------------------------------------------------------ audio-derived features
def bandlimit(wave: np.ndarray) -> np.ndarray:
    """3.5 kHz band limit the way MANGO built its Hindi anchor: down to 7 kHz rate and back."""
    return resample_poly(resample_poly(wave, 7, 16), 16, 7).astype(np.float32)


def stage_extract() -> None:
    started = time.time()
    from naturalness.strategies import load
    _, meta = load()
    table = meta["table"]
    xt = sorted(xtts_items())
    items = [(f"xtts/{s}", str(MANGO / "audios" / "Hindi" / "XTTS" / f"{s}.wav")) for s in xt]
    cached_early("mango_xtts", items, load_audio_16k)
    refs = [r for r in table if r["system"] == "REF"]
    items = [(f"bw/{r['clip_id']}", bandlimit(load_audio_16k(r["audio_path"]))) for r in refs]
    cached_early("mango_bwref", items, None)
    print(f"done in {(time.time() - started) / 60:.1f} min ({len(xt)} XTTS, {len(refs)} band-limited REF)", flush=True)


# ------------------------------------------------------------------ evaluation
def add_bwref_rows(d) -> None:
    """Append band-limited REF copies as extra 'aug' rows (source = their REF clip, same label/fold)."""
    store = np.load(CACHE / "early_mango_bwref.npz")
    ids = [r["clip_id"] for r in d.meta["table"]]
    idx = np.array([i for i, cid in enumerate(ids) if f"bw/{cid}" in store.files])
    feats = np.stack([store[f"bw/{ids[i]}"][list(e10.MMS_LAYERS)] for i in idx]).astype(np.float64)
    d.aug_idx = np.concatenate([d.aug_idx, idx])
    d.aug = np.concatenate([d.aug, feats])
    rebuild_pool(d)


def rebuild_pool(d) -> None:
    meta = d.meta
    d.pool_sys = np.concatenate([meta["system"], meta["system"][d.aug_idx]])
    d.pool_fold = np.concatenate([meta["fold"], meta["fold"][d.aug_idx]])
    d.pool_y = np.concatenate([d.train_y, d.train_y[d.aug_idx]])
    d.pool_lang = np.concatenate([meta["lang"], meta["lang"][d.aug_idx]])
    d.pool_src = np.concatenate([np.arange(d.n), d.aug_idx])
    half_gap = np.abs(meta["mos_a"] - meta["mos_b"])
    d.pool_w = (1.0 / (1.0 + (half_gap / np.median(half_gap)) ** 2))[d.pool_src]


def fold_list(d):
    meta = d.meta
    out = [(np.where(d.pool_sys != s)[0], np.where(meta["system"] == s)[0], None) for s in TTS]
    for k in range(5):
        out.append((np.where(d.pool_fold != k)[0],
                    np.where((meta["fold"] == k) & np.isin(meta["system"], ("REF", "ANC")))[0], k))
    return out


def run_heads(d, v, xtts_X, xtts_fold):
    """Honest predictions for MANGO clean/noisy, own set, and XTTS (scored by the sentence-fold model
    that never saw its sentence; XTTS is never in training)."""
    meta, n = d.meta, d.n
    clean, noisy, xt = np.empty(n), np.empty(n), np.empty(len(xtts_X))
    for tr, te, k in fold_list(d):
        pred, B = e10.run_variant(d, v, tr, te)
        clean[te] = pred(e10.feats(d.clean[te], B), meta["lang"][te])
        noisy[te] = pred(e10.feats(d.noisy[te], B), meta["lang"][te])
        if k is not None:
            sel = xtts_fold == k
            if sel.any():
                xt[sel] = pred(e10.feats(xtts_X[sel], B), np.array(["hi"] * int(sel.sum())))
    pred, B = e10.run_variant(d, v, np.arange(len(d.pool_y)), None)
    own = pred(e10.feats(d.own, B), np.array([r["lang"] for r in d.bench.own]))
    return clean, noisy, own, xt


def combine(joint, per, meta_lang, own_lang):
    """E10b rule: Tamil from the Tamil-only head; Hindi = z(joint) + G * z(Hindi-only head).
    XTTS (Hindi) is z-scored with the Hindi MANGO clean predictions of the same head so it stays comparable."""
    out = {}
    for key, lang in (("clean", meta_lang), ("noisy", meta_lang), ("own", own_lang)):
        z_per, z_joint = z_by_lang(per[key], lang), z_by_lang(joint[key], lang)
        comb = z_per.copy()
        hi = lang == "hi"
        comb[hi] = z_joint[hi] + G_HINDI * z_per[hi]
        out[key] = comb
    hm = meta_lang == "hi"
    zx = lambda heads, k: (heads["xtts"] - heads["clean"][hm].mean()) / (heads["clean"][hm].std() + 1e-9)
    out["xtts"] = zx(joint, "clean") + G_HINDI * zx(per, "clean")
    return out


def xtts_metrics(meta, comb, xt_sents, xt_means):
    """Within-XTTS ranking, REF>XTTS and XTTS-vs-other-TTS same-sentence ordering, against the extended test."""
    pos = {(r["system"], r["sentence_id"]): i for i, r in enumerate(meta["table"]) if r["language"] == "hi"}
    x = comb["xtts"]
    within = spearman(x, [xt_means[s]["XTTS"] for s in xt_sents])
    ref_ok, ref_n, tts_ok, tts_n = 0, 0, 0, 0
    for j, s in enumerate(xt_sents):
        m = xt_means[s]
        if ("REF", s) in pos and "REF" in m and m["REF"] != m["XTTS"]:
            ref_n += 1
            ref_ok += np.sign(comb["clean"][pos[("REF", s)]] - x[j]) == np.sign(m["REF"] - m["XTTS"])
        for sysn in TTS:
            if (sysn, s) in pos and sysn in m and m[sysn] != m["XTTS"]:
                tts_n += 1
                tts_ok += np.sign(x[j] - comb["clean"][pos[(sysn, s)]]) == np.sign(m["XTTS"] - m[sysn])
    return {"xtts_within_srcc": round(within, 4), "ref_vs_xtts_acc": round(ref_ok / max(ref_n, 1), 4),
            "xtts_vs_tts_acc": round(tts_ok / max(tts_n, 1), 4), "ref_vs_xtts_n": ref_n, "xtts_vs_tts_n": tts_n}


def stage_eval() -> None:
    started = time.time()
    d = e10.Data()
    meta, bench = d.meta, d.bench
    own_lang = np.array([r["lang"] for r in bench.own])
    alt = targets(meta)
    xt_means = xtts_items()
    xt_store = np.load(CACHE / "early_mango_xtts.npz")
    xt_sents = sorted(s for s in xt_means if f"xtts/{s}" in xt_store.files)
    xtts_X = np.stack([xt_store[f"xtts/{s}"][list(e10.MMS_LAYERS)] for s in xt_sents]).astype(np.float64)
    fold_of = {r["sentence_id"]: r["fold"] for r in meta["table"] if r["language"] == "hi"}
    xtts_fold = np.array([fold_of[s] for s in xt_sents])
    _, ref_pairs = strict_pairs(meta)
    tts_mask = np.isin(meta["system"], TTS)

    base = e10.VARIANTS["V3 pairs + rows"]
    variants = {"base": ("mos", False), "rn": ("rn", False), "cons": ("cons", False),
                "bwref": ("mos", True), "cons+bwref": ("cons", True)}
    rows = []
    orig_aug_idx, orig_aug = d.aug_idx.copy(), d.aug.copy()
    for name, (target, bw) in variants.items():
        t0 = time.time()
        d.train_y = meta["mos"].astype(np.float64) if target == "mos" else alt[target]
        d.aug_idx, d.aug = orig_aug_idx.copy(), orig_aug.copy()
        if bw:
            add_bwref_rows(d)
        else:
            rebuild_pool(d)
        heads = {}
        for hname, v in (("joint", base), ("per", {**base, "per_lang": True, "native_w": NATIVE_W})):
            c, nz, o, x = run_heads(d, v, xtts_X, xtts_fold)
            heads[hname] = {"clean": c, "noisy": nz, "own": o, "xtts": x}
        comb = combine(heads["joint"], heads["per"], meta["lang"], own_lang)
        xm = xtts_metrics(meta, comb, xt_sents, xt_means)
        for row in bench.evaluate_method(name, comb["clean"], comb["noisy"], comb["own"]):
            L = row["language"]
            lo, hi = e10.ref_ci(comb["clean"], meta, ref_pairs, L)
            k = (meta["lang"] == L) & tts_mask
            row.update({"ref_lo": round(lo, 4), "ref_hi": round(hi, 4),
                        "nmr_agree_tts": round(spearman(comb["clean"][k], alt["nmr_eval"][k]), 4),
                        "dgnmr_agree_tts": round(spearman(comb["clean"][k], alt["dgnmr_eval"][k]), 4),
                        **(xm if L == "hi" else {kk: "" for kk in xm})})
            rows.append(row)
        print(f"[{name}] {time.time() - t0:.0f}s", flush=True)
        for row in rows[-2:]:
            print(f"  {row['language']} clean={row['clean_agree_tts']:+.3f} pair={row['clean_pair_tts']:.3f} noisy={row['noisy_agree_tts']:+.3f} "
                  f"ref>tts={row['mango_ref_above_tts']:.3f} [{row['ref_lo']:.3f},{row['ref_hi']:.3f}] human>tts={row['own_human_above_tts']} "
                  f"| nmr={row['nmr_agree_tts']:+.3f} dgnmr={row['dgnmr_agree_tts']:+.3f}"
                  + (f" | XTTS within={row['xtts_within_srcc']:+.3f} ref>xtts={row['ref_vs_xtts_acc']:.3f} xtts-vs-tts={row['xtts_vs_tts_acc']:.3f}"
                     if row["language"] == "hi" else ""), flush=True)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp_e15_consensus_bandwidth.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e15_consensus_bandwidth", "CPU", 0, round((time.time() - started) / 60, 2), "ok"])
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "eval"])
    a = ap.parse_args()
    stage_extract() if a.stage == "extract" else stage_eval()
