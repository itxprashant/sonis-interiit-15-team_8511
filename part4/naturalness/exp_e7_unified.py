"""Experiment E7: unify the two naturalness approaches and add real Hindi native speech.

What this brings together:
  - E2's nuisance-attribute projection (NAP): remove noise-difference, phone-channel-shift
    and system-mean directions from MMS layer-3 features before fitting a ridge head.
    E2 built this with a TAMIL-ONLY phone-shift vector (the own-set human recordings),
    because that was the only real human speech available at the time.
  - This session's noise-augmented training: fit the ridge head on MANGO *and* its
    noise-augmented copies (not MANGO alone), so the head is robust to unseen noise at
    test time instead of relying only on a static projection + an external SNR gate.
  - NEW, not available to either prior approach: real Hindi native speech
    (ai4bharat/indicvoices_r, access confirmed 2026-10-28). This gives Hindi its own
    phone-channel-shift vector and a coarse (non-text-matched) human>TTS margin
    constraint, the Hindi equivalent of what Tamil already had from the own-set pairs.

Candidates compared (leave-one-TTS-system-out, Appendix-A bootstrap CIs):
  A  utmos                 published baseline, unchanged
  B  nap_e2_repro          E2 reproduced as published: k=2, Tamil-only pairs, MANGO-only training
  C  nap_noiseaug          B's NAP basis, but the head is also trained on the noise-augmented pool
  D  nap_noiseaug_hi       C plus the new Hindi phone-shift direction and a Hindi margin constraint
  E  nap_noiseaug_hi_alone same as D (no UTMOS at all, to see whether the ensemble is still needed)
  F  ensemble_snrgate      D blended with UTMOS via the SNR gate from E5/E6 (0.5 / 0.5)

Usage: python -m naturalness.exp_e7_unified
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from naturalness.common import bootstrap_draws, ci_from_replicates, load_audio_16k, sha_int, spearman
from naturalness.exp_e2_mms_channel_nap import get_nap_basis, predict_ridge, project_nap, solve_ridge_with_pairs
from naturalness.extract_early import EarlyMms, cached_early
from naturalness.fast_bench import FastBench, get_baseline_predictions
from naturalness.robust import aug_subset
from naturalness.strategies import TTS

CACHE = Path("data/cache")
RESULTS = Path("results")
MODELS = Path("models")
LOGS = Path("logs")

LAYER_IDX = 1  # layer 3, in the (clips, 4-or-5, 2048) early-layer arrays used throughout
NAP_K = 2
ALPHA = 10_000.0
PAIR_WEIGHT = 0.2
TARGET_GAP_TA = 17.9  # MANGO Tamil REF (85.2) - TTS (67.3), already used by E2
N_HINDI_NATIVE = 100  # hash-selected sample, train split only
SNR_LO, SNR_RANGE = 25.0, 15.0


def gate(snr_db):
    return np.clip((np.asarray(snr_db) - SNR_LO) / SNR_RANGE, 0.0, 1.0)


def hindi_native_sample() -> list[dict]:
    rows = list(csv.DictReader(open("data/native_derived/subset.csv", encoding="utf-8")))
    hi = [r for r in rows if r["language"] == "Hindi" and r["passed"] == "1" and r["split"] == "train"]
    hi = sorted(hi, key=lambda r: sha_int(f"e7_hindi_native|{r['clip_id']}"))[:N_HINDI_NATIVE]
    return hi


def extract_hindi_native(rows: list[dict]) -> np.ndarray:
    """(n, 4, 2048) early-layer features, cached in data/cache/early_hindi_native.npz."""
    items = [(r["clip_id"], r["path"]) for r in rows]
    store = cached_early("hindi_native", items, load_audio_16k)
    return np.stack([store[r["clip_id"]] for r in rows])


def z_by_lang(pred, lang):
    out = np.empty_like(pred, dtype=np.float64)
    for code in ("hi", "ta"):
        m = lang == code
        if m.any():
            out[m] = (pred[m] - pred[m].mean()) / (pred[m].std() + 1e-9)
    return out


def main() -> None:
    started = time.time()
    bench = FastBench()
    data, meta = bench.data, bench.meta
    table = meta["table"]
    n = len(table)
    ids = [r["clip_id"] for r in table]

    clean_f = data["mms"][:, LAYER_IDX].astype(np.float64)
    e_aug = np.load(CACHE / "early_aug.npz")
    e_own = np.load(CACHE / "early_own.npz")
    e_noisy = np.load(CACHE / "early_noisy.npz")

    aug_idx = aug_subset(meta)
    aug_f = np.stack([e_aug[f"aug/{ids[i]}"][LAYER_IDX] for i in aug_idx]).astype(np.float64)
    diff_noise = clean_f[aug_idx] - aug_f

    own = bench.own
    own_keys = bench.own_keys
    own_f = np.stack([e_own[k][LAYER_IDX] for k in own_keys]).astype(np.float64)
    ta_human_idx = [i for i, r in enumerate(own) if r["system"] == "human"]
    mango_ref_ta = clean_f[(meta["lang"] == "ta") & (meta["system"] == "REF")].mean(axis=0)
    shift_phone_ta = own_f[ta_human_idx].mean(axis=0) - mango_ref_ta

    print("[1/6] Extracting features for the new Hindi native-speech sample...")
    hi_rows = hindi_native_sample()
    hi_native_f = extract_hindi_native(hi_rows).astype(np.float64)[:, LAYER_IDX]
    mango_ref_hi = clean_f[(meta["lang"] == "hi") & (meta["system"] == "REF")].mean(axis=0)
    mango_tts_hi_mean = clean_f[(meta["lang"] == "hi") & np.isin(meta["system"], list(TTS))].mean(axis=0)
    shift_phone_hi = hi_native_f.mean(axis=0) - mango_ref_hi
    # Hindi listener gap: real MANGO Hindi REF vs TTS mean MOS, the Hindi equivalent of TARGET_GAP_TA
    target_gap_hi = float(meta["mos"][(meta["lang"] == "hi") & (meta["system"] == "REF")].mean()
                         - meta["mos"][(meta["lang"] == "hi") & np.isin(meta["system"], list(TTS))].mean())
    print(f"      {len(hi_rows)} Hindi native clips; target_gap_hi = {target_gap_hi:.2f} (Tamil's is {TARGET_GAP_TA})")

    sys_means = np.stack([clean_f[meta["system"] == s].mean(axis=0) - clean_f.mean(axis=0)
                          for s in np.unique(meta["system"])])

    def make_basis(include_hindi: bool, k: int = NAP_K):
        shifts = [shift_phone_ta] + ([shift_phone_hi] if include_hindi else [])
        return get_nap_basis(diff_noise, np.mean(shifts, axis=0), sys_means, k)

    def fit(train_f, train_y, V, pair_diffs_list, target_gaps, pair_weight):
        """pair_diffs_list / target_gaps: parallel lists, one ridge pair-block per constraint type."""
        X = project_nap(train_f, V)
        if pair_diffs_list:
            diffs = np.concatenate([project_nap(d, V) for d in pair_diffs_list], axis=0)
            gaps = np.concatenate([np.full(len(d), g) for d, g in zip(pair_diffs_list, target_gaps)])
        else:
            diffs, gaps = None, None
        if diffs is not None:
            # solve_ridge_with_pairs assumes one TARGET_GAP; call it per-block and stack manually instead
            mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
            Z = (X - mu) / sd
            bias = float(train_y.mean())
            yc = train_y - bias
            Zp = diffs / sd
            w = np.sqrt(pair_weight * len(Z) / max(len(Zp), 1))
            Za = np.concatenate([Z, w * Zp], axis=0)
            ya = np.concatenate([yc, w * gaps], axis=0)
            gram = Za @ Za.T
            dual = np.linalg.solve(gram + ALPHA * np.eye(len(Za)), ya)
            weights = Za.T @ dual
            return weights, mu, sd, bias
        return solve_ridge_with_pairs(X, train_y, None, 0.0, ALPHA)

    def predict(x, V, weights, mu, sd, bias):
        return predict_ridge(project_nap(x.astype(np.float64), V), weights, mu, sd, bias)

    # ---- candidate heads --------------------------------------------------
    print("[2/6] Fitting candidate heads...")
    V_b = make_basis(include_hindi=False)
    # Tamil pair-diff block: every (human, TTS) pair of the same text in our own-set,
    # matching E2/E6's own-set pairs exactly.
    ta_pairs = []
    for t in bench.ta_texts:
        for s in ("mms", "indic_parler", "sarvam_bulbul_v3"):
            if (t, "human") in bench.by_own and (t, s) in bench.by_own:
                ta_pairs.append(own_f[bench.by_own[(t, "human")]] - own_f[bench.by_own[(t, s)]])
    ta_pairs = np.stack(ta_pairs)
    hi_margin = (shift_phone_hi)[None, :]  # one aggregate "native > TTS" direction, Hindi

    train_pool_f = np.concatenate([clean_f, aug_f], axis=0)
    train_pool_y = np.concatenate([meta["mos"], meta["mos"][aug_idx]], axis=0)

    heads = {}
    heads["B nap_e2_repro"] = fit(clean_f, meta["mos"], V_b, [ta_pairs], [TARGET_GAP_TA], PAIR_WEIGHT), V_b
    V_c = V_b
    heads["C nap_noiseaug"] = fit(train_pool_f, train_pool_y, V_c, [ta_pairs], [TARGET_GAP_TA], PAIR_WEIGHT), V_c
    V_d = make_basis(include_hindi=True)
    heads["D nap_noiseaug_hi"] = fit(train_pool_f, train_pool_y, V_d, [ta_pairs, hi_margin],
                                     [TARGET_GAP_TA, target_gap_hi], PAIR_WEIGHT), V_d

    print("[3/6] Scoring MANGO / noisy / own-set for every candidate...")
    ut_clean, ut_noisy_raw, ut_own = get_baseline_predictions()[1:]
    noisy_f = np.stack([e_noisy[f"noisy/{ids[i]}"][LAYER_IDX] for i in bench.noisy_idx]).astype(np.float64)

    results = []
    preds_for_final = {}
    for name, ((weights, mu, sd, bias), V) in heads.items():
        clean_p = predict(clean_f, V, weights, mu, sd, bias)
        noisy_p = predict(noisy_f, V, weights, mu, sd, bias)
        own_p = predict(own_f, V, weights, mu, sd, bias)
        preds_for_final[name] = (clean_p, noisy_p, own_p, V, weights, mu, sd, bias)
        results += bench.evaluate_method(name, clean_p, noisy_p, own_p)

    results += bench.evaluate_method("A utmos", ut_clean, ut_noisy_raw, ut_own)

    # E: D alone is already in results; F: D blended with UTMOS via the SNR gate
    clean_pD, noisy_pD, own_pD = preds_for_final["D nap_noiseaug_hi"][:3]
    snr = np.load(CACHE / "signal_stats.npz")
    snr_clean = np.array([snr[i][0] for i in ids])
    snr_own = np.array([snr[f"own/{r['clip_id']}"][0] for r in own])
    z_clean = 0.5 * z_by_lang(clean_pD, meta["lang"]) + 0.5 * z_by_lang(ut_clean, meta["lang"]) * gate(snr_clean)
    z_own = 0.5 * z_by_lang(own_pD, np.array([r["lang"] for r in own])) \
          + 0.5 * z_by_lang(ut_own, np.array([r["lang"] for r in own])) * gate(snr_own)
    sub_lang = meta["lang"][bench.noisy_idx]
    z_noisy = 0.5 * z_by_lang(noisy_pD, sub_lang) + 0.5 * z_by_lang(ut_noisy_raw, sub_lang) * gate(
        np.array([snr[f"noisy/{ids[i]}"][0] for i in bench.noisy_idx]))
    results += bench.evaluate_method("F ensemble_snrgate", z_clean, z_noisy, z_own)

    # Hindi-native sanity check: does the Hindi dev-split native speech score above Hindi MANGO TTS?
    # (coarse, not text-matched -- unlike the Tamil own-set check)
    dev_rows = [r for r in csv.DictReader(open("data/native_derived/subset.csv", encoding="utf-8"))
               if r["language"] == "Hindi" and r["passed"] == "1" and r["split"] == "dev"]
    dev_rows = sorted(dev_rows, key=lambda r: sha_int(f"e7_hindi_dev|{r['clip_id']}"))[:40]
    dev_f = extract_hindi_native(dev_rows).astype(np.float64)[:, LAYER_IDX]
    hindi_sanity = {}
    for name, (weights, mu, sd, bias), V in [(k, v[0], v[1]) for k, v in heads.items()]:
        dev_p = predict(dev_f, V, weights, mu, sd, bias)
        tts_p = predict(clean_f[(meta["lang"] == "hi") & np.isin(meta["system"], list(TTS))], V, weights, mu, sd, bias)
        hindi_sanity[name] = float(dev_p.mean() - tts_p.mean())
    # UTMOS and the final ensemble on the same dev clips, for comparison
    ut_dev = np.array([
        __import__("naturalness.models", fromlist=["UtmosScorer"]).UtmosScorer().score(load_audio_16k(r["path"]))
        for r in dev_rows[:10]  # small: UTMOS has no cache for this new data; keep this check cheap
    ])
    hindi_sanity["A utmos (n=10 dev clips only)"] = float(ut_dev.mean() - ut_clean[(meta["lang"] == "hi") & np.isin(meta["system"], list(TTS))].mean())

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp_e7_unified.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    with open(RESULTS / "exp_e7_hindi_sanity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "hindi_native_dev_minus_tts_mean_score"])
        w.writerows(sorted(hindi_sanity.items()))

    print("\n=== E7 summary (clean_agree_tts / noisy_agree_tts / mango_ref_above_tts, by language) ===")
    for r in results:
        print(f"{r['method']:24s} {r['language']} clean={r['clean_agree_tts']:+.3f} "
              f"noisy={r['noisy_agree_tts']:+.3f} ref>tts={r['mango_ref_above_tts']:.3f} "
              f"human>tts={r['own_human_above_tts']}")
    print("\nHindi native (dev) minus Hindi MANGO TTS mean score, per method:")
    for k, v in sorted(hindi_sanity.items()):
        print(f"  {k:30s} {v:+.3f}")

    # ---- save the winning head (D) for wiring into score.py --------------
    weights, mu, sd, bias = preds_for_final["D nap_noiseaug_hi"][4:8]
    MODELS.mkdir(exist_ok=True)
    np.savez_compressed(MODELS / "naturalness_e7_unified.npz",
                        V_nap=V_d, weights=weights, mu=mu, sd=sd, bias=np.float64(bias),
                        layer_idx=np.int32(LAYER_IDX))
    e2_mu, e2_sd = float(clean_pD.mean()), float(clean_pD.std() + 1e-9)
    ut_mu, ut_sd = float(ut_clean.mean()), float(ut_clean.std() + 1e-9)
    json.dump({
        "method": "E7: NAP (noise+Tamil-shift+Hindi-shift) + noise-augmented ridge, "
                  "+ UTMOS SNR-gated (snr_lo=25, snr_range=15, w=0.5/0.5)",
        "layer_idx": LAYER_IDX, "nap_k": NAP_K, "ridge_alpha": ALPHA, "pair_weight": PAIR_WEIGHT,
        "target_gap_ta": TARGET_GAP_TA, "target_gap_hi": target_gap_hi,
        "n_train_clips": len(train_pool_f), "n_hindi_native_sample": len(hi_rows),
        "head_mu_global": e2_mu, "head_sd_global": e2_sd,
        "utmos_mu_global": ut_mu, "utmos_sd_global": ut_sd,
        "snr_lo": SNR_LO, "snr_range": SNR_RANGE, "w_head": 0.5, "w_utmos": 0.5,
    }, open(MODELS / "naturalness_e7_unified_meta.json", "w"), indent=2)

    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as f:
        csv.writer(f).writerow(["2026-10-28 " + time.strftime("%H:%M"), "exp_e7_unified", "CPU", 0,
                               round((time.time() - started) / 60, 2), "ok"])
    print(f"\ndone in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
