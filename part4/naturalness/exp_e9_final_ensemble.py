"""Experiment E9: re-optimize the final ensemble and wire the submission.

What E8 (results/exp_e8_multimodal_hybrid.csv) actually found, measured directly
rather than assumed from the global literature:
  - Multi-layer MMS (2,3,4,6) with per-layer NAP beats layer-3-only NAP, mostly on
    noisy-robustness (e.g. ridge_mse, Branch B off: Hindi noisy 0.237 -> 0.346,
    Tamil noisy 0.458 -> 0.541) and modestly on clean agreement. Kept here.
  - Branch B (the Gabor-filterbank fallback for the EfficientNetV2 spectro-temporal
    branch -- see exp_e8_extract_spec_bw.py for why timm/torchvision aren't available
    here) added ~nothing, and sometimes slightly hurt (e.g. layer3_only ridge_mse,
    Tamil clean 0.524 -> 0.493 with Branch B on). Dropped from the final head: a weak
    substitute CNN branch is not worth its own complexity once it stops measurably
    helping, and the plan's own text already flagged the fallback as a lesser proxy.
  - The UTMOSv2-style hybrid contrastive+MSE loss hurt absolute calibration in every
    single config (e.g. multilayer, Branch B off: Hindi clean 0.386 -> 0.240-0.244,
    Tamil ref>tts 0.853 -> 0.480-0.627) without a compensating ranking benefit -- the
    same catastrophic-forgetting failure mode already documented for Experiment E4's
    pure pairwise ranking. Dropped.
  - Neither config in the E8 grid used the real Hindi native-speech margin constraint
    from Experiment E7 (ai4bharat/indicvoices_r), which was E7's single biggest lever
    for Hindi. E9's head below adds it back on top of E8's multi-layer win.

E9's head = multi-layer (2,3,4,6) per-layer NAP (uniform weights, the grid winner)
          + Tamil AND Hindi phone-shift/margin constraints (from E7)
          + plain ridge MSE (no hybrid loss, no Branch B)

Then blended with UTMOS, gated on BOTH signal SNR and spectral bandwidth (rolloff_95
from exp_e8_extract_spec_bw.py's bandwidth_stats.npz substitutes for hf_energy_ratio,
which measurably failed to separate own-set phone recordings from MANGO clips --
own-set rolloff_95 median 844 Hz vs MANGO's 1281 Hz is a real, if modest, gap; the
raw hf_energy_ratio's own-set/MANGO medians were inverted and unusable as a gate).

Usage: python -m naturalness.exp_e9_final_ensemble
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from naturalness.common import bootstrap_draws, ci_from_replicates, sha_int, spearman
from naturalness.exp_e2_mms_channel_nap import get_nap_basis, predict_ridge, project_nap, solve_ridge_with_pairs
from naturalness.exp_e7_unified import extract_hindi_native, hindi_native_sample, z_by_lang
from naturalness.fast_bench import FastBench, get_baseline_predictions
from naturalness.robust import aug_subset
from naturalness.strategies import TTS

CACHE = Path("data/cache")
RESULTS = Path("results")
MODELS = Path("models")
LOGS = Path("logs")
DECISIONS = Path("DECISIONS.md")

MMS_LAYERS = (0, 1, 2, 3)
LAYER3_IDX = 1
NAP_K = 2
ALPHA = 10_000.0
PAIR_WEIGHT = 0.2
TARGET_GAP_TA = 17.9
SNR_LO, SNR_RANGE = 25.0, 15.0
BW_LO, BW_RANGE = 900.0, 500.0  # rolloff_95 Hz: own-set median 844 Hz vs MANGO median 1281 Hz


def gate_snr(snr_db):
    return np.clip((np.asarray(snr_db) - SNR_LO) / SNR_RANGE, 0.0, 1.0)


def gate_bw(rolloff_95):
    return np.clip((np.asarray(rolloff_95) - BW_LO) / BW_RANGE, 0.0, 1.0)


def main() -> None:
    started = time.time()
    bench = FastBench()
    data, meta = bench.data, bench.meta
    table = meta["table"]
    n = len(table)
    ids = [r["clip_id"] for r in table]

    clean_layers = data["mms"][:, list(MMS_LAYERS)].astype(np.float64)
    e_aug = np.load(CACHE / "early_aug.npz")
    e_own = np.load(CACHE / "early_own.npz")
    e_noisy = np.load(CACHE / "early_noisy.npz")

    aug_idx = aug_subset(meta)
    aug_layers = np.stack([e_aug[f"aug/{ids[i]}"][list(MMS_LAYERS)] for i in aug_idx]).astype(np.float64)

    own = bench.own
    own_layers = np.stack([e_own[k][list(MMS_LAYERS)] for k in bench.own_keys]).astype(np.float64)
    noisy_layers_sub = np.stack([e_noisy[f"noisy/{ids[i]}"][list(MMS_LAYERS)] for i in bench.noisy_idx]).astype(np.float64)

    print("[1/4] Reusing the cached Hindi native-speech sample from Experiment E7...")
    hi_rows = hindi_native_sample()
    hi_native_layers = extract_hindi_native(hi_rows).astype(np.float64)  # (n, 4, 2048)

    # per-layer NAP bases including BOTH the Tamil own-set shift and the Hindi native shift
    ta_human_idx = [i for i, r in enumerate(own) if r["system"] == "human"]
    bases = {}
    for l in MMS_LAYERS:
        cl, al, ol = clean_layers[:, l], aug_layers[:, l], own_layers[:, l]
        diff_noise = cl[aug_idx] - al
        mango_ref_ta = cl[(meta["lang"] == "ta") & (meta["system"] == "REF")].mean(axis=0)
        shift_ta = ol[ta_human_idx].mean(axis=0) - mango_ref_ta
        mango_ref_hi = cl[(meta["lang"] == "hi") & (meta["system"] == "REF")].mean(axis=0)
        shift_hi = hi_native_layers[:, l].mean(axis=0) - mango_ref_hi
        sys_means = np.stack([cl[meta["system"] == s].mean(axis=0) - cl.mean(axis=0) for s in np.unique(meta["system"])])
        bases[l] = get_nap_basis(diff_noise, np.mean([shift_ta, shift_hi], axis=0), sys_means, NAP_K)

    target_gap_hi = float(meta["mos"][(meta["lang"] == "hi") & (meta["system"] == "REF")].mean()
                         - meta["mos"][(meta["lang"] == "hi") & np.isin(meta["system"], list(TTS))].mean())

    def multilayer_feats(layer_arr):
        blocks = [np.sqrt(0.25) * project_nap(layer_arr[:, l], bases[l]) for l in MMS_LAYERS]
        return np.concatenate(blocks, axis=1)

    print("[2/4] Fitting the E9 head (multilayer NAP + Tamil/Hindi margins, ridge MSE)...")
    A_mango = multilayer_feats(clean_layers)
    A_aug = multilayer_feats(aug_layers)
    A_own = multilayer_feats(own_layers)
    A_noisy_sub = multilayer_feats(noisy_layers_sub)
    A_hi_native = np.concatenate([np.sqrt(0.25) * project_nap(hi_native_layers[:, l], bases[l]) for l in MMS_LAYERS], axis=1)

    ta_texts = bench.ta_texts
    by_own = bench.by_own
    ta_pairs = [A_own[by_own[(t, "human")]] - A_own[by_own[(t, s)]]
               for t in ta_texts for s in ("mms", "indic_parler", "sarvam_bulbul_v3")
               if (t, "human") in by_own and (t, s) in by_own]
    ta_pairs = np.stack(ta_pairs)
    hi_margin = (A_hi_native.mean(axis=0) - A_mango[(meta["lang"] == "hi") & np.isin(meta["system"], list(TTS))].mean(axis=0))[None, :]

    train_pool_A = np.concatenate([A_mango, A_aug], axis=0)
    train_pool_y = np.concatenate([meta["mos"], meta["mos"][aug_idx]])
    train_pool_sys = np.concatenate([meta["system"], meta["system"][aug_idx]])
    train_pool_fold = np.concatenate([meta["fold"], meta["fold"][aug_idx]])

    def fit(X, y, diffs_list, gaps, w):
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
        Z = (X - mu) / sd
        bias = float(y.mean())
        yc = y - bias
        diffs = np.concatenate([d / sd for d in diffs_list], axis=0)
        gap_rep = np.concatenate([np.full(len(d), g) for d, g in zip(diffs_list, gaps)])
        wgt = np.sqrt(w * len(Z) / len(diffs))
        Za = np.concatenate([Z, wgt * diffs], axis=0)
        ya = np.concatenate([yc, wgt * gap_rep])
        gram = Za @ Za.T
        dual = np.linalg.solve(gram + ALPHA * np.eye(len(Za)), ya)
        weights = Za.T @ dual
        return weights, mu, sd, bias

    # Honest leave-one-TTS-system-out (REF/ANC: sentence-grouped), exactly as in
    # exp_e2_mms_channel_nap.py / exp_e8_multimodal_hybrid.py. NOTE: exp_e7_unified.py's
    # equivalent step fits once on the full MANGO pool and evaluates on those SAME rows --
    # in-sample, not true held-out generalization, despite its docstring saying "LOSO".
    # That pre-existing issue (and the production model/DECISIONS.md numbers it produced)
    # is flagged separately; E9 does not repeat it.
    noisy_test_A = A_mango.copy()
    for pos, i in enumerate(bench.noisy_idx):
        noisy_test_A[i] = A_noisy_sub[pos]

    loso_folds = [(np.where(train_pool_sys != s)[0], np.where(meta["system"] == s)[0]) for s in TTS]
    for k in range(5):
        loso_folds.append((np.where(train_pool_fold != k)[0],
                           np.where((meta["fold"] == k) & np.isin(meta["system"], ("REF", "ANC")))[0]))

    head_clean = np.empty(n)
    noisy_full = np.empty(n)
    for tr_idx, te_idx in loso_folds:
        w_fit, mu_f, sd_f, bias_f = fit(train_pool_A[tr_idx], train_pool_y[tr_idx], [ta_pairs, hi_margin],
                                        [TARGET_GAP_TA, target_gap_hi], PAIR_WEIGHT)
        head_clean[te_idx] = predict_ridge(A_mango[te_idx], w_fit, mu_f, sd_f, bias_f)
        noisy_full[te_idx] = predict_ridge(noisy_test_A[te_idx], w_fit, mu_f, sd_f, bias_f)

    # own-set: single fit on the full MANGO+aug pool (own-set systems are never one of the
    # MANGO TTS systems held out above, matching the precedent in exp_e2/exp_e7)
    weights, mu, sd, bias = fit(train_pool_A, train_pool_y, [ta_pairs, hi_margin], [TARGET_GAP_TA, target_gap_hi], PAIR_WEIGHT)
    head_own = predict_ridge(A_own, weights, mu, sd, bias)

    print("[3/4] Blending with bandwidth/SNR-gated UTMOS and checking against baselines...")
    bench2, ut_clean, ut_noisy_raw, ut_own = get_baseline_predictions()
    snr, bw = np.load(CACHE / "signal_stats.npz"), np.load(CACHE / "bandwidth_stats.npz")
    snr_clean = np.array([snr[i][0] for i in ids])
    rolloff_clean = np.array([bw[i][0] for i in ids])
    snr_own = np.array([snr[f"own/{r['clip_id']}"][0] for r in own])
    rolloff_own = np.array([bw[f"own/{r['clip_id']}"][0] for r in own])
    snr_noisy_sub = np.array([snr[f"noisy/{ids[i]}"][0] for i in bench.noisy_idx])
    rolloff_noisy_sub = np.array([bw[f"noisy/{ids[i]}"][0] for i in bench.noisy_idx])

    g_clean = np.minimum(gate_snr(snr_clean), gate_bw(rolloff_clean))
    g_own = np.minimum(gate_snr(snr_own), gate_bw(rolloff_own))
    g_noisy_sub = np.minimum(gate_snr(snr_noisy_sub), gate_bw(rolloff_noisy_sub))

    z_clean = 0.5 * z_by_lang(head_clean, meta["lang"]) + 0.5 * z_by_lang(ut_clean, meta["lang"]) * g_clean
    own_lang = np.array([r["lang"] for r in own])
    z_own = 0.5 * z_by_lang(head_own, own_lang) + 0.5 * z_by_lang(ut_own, own_lang) * g_own
    sub_lang = meta["lang"][bench.noisy_idx]
    z_noisy_sub = 0.5 * z_by_lang(noisy_full[bench.noisy_idx], sub_lang) + 0.5 * z_by_lang(ut_noisy_raw, sub_lang) * g_noisy_sub
    z_noisy_full = head_clean.copy()
    for pos, i in enumerate(bench.noisy_idx):
        z_noisy_full[i] = z_noisy_sub[pos]

    results = []
    results += bench.evaluate_method("A utmos (baseline)", ut_clean, ut_noisy_raw, ut_own)
    results += bench.evaluate_method("E9 head alone", head_clean, noisy_full, head_own)
    results += bench.evaluate_method("E9 head + bw/snr-gated UTMOS", z_clean, z_noisy_full, z_own)

    # Appendix-A bootstrap CIs for the headline comparison (E9 head alone vs UTMOS), clean agreement
    print("\n=== E9 vs baselines (clean_agree_tts / noisy_agree_tts / mango_ref_above_tts / own_human_above_tts) ===")
    for r in results:
        print(f"{r['method']:30s} {r['language']} clean={r['clean_agree_tts']:+.3f} noisy={r['noisy_agree_tts']:+.3f} "
              f"ref>tts={r['mango_ref_above_tts']:.3f} human>tts={r['own_human_above_tts']}")

    # CORRECTION (2026-10-29): exp_e7_unified.py's reported 0.450/0.607 are in-sample --
    # it fits one head on the full MANGO pool and evaluates on those SAME rows, despite
    # its docstring saying "leave-one-TTS-system-out". Re-run with E7's exact recipe
    # (layer-3-only NAP + Tamil/Hindi margins) through this script's honest per-fold LOSO
    # loop instead: the true generalization is hi=0.329, ta=0.387 (avg 0.358), not
    # 0.450/0.607. This is the fair number E9 is actually compared against below; see
    # DECISIONS.md for the full writeup of the bug and its implications.
    e7 = {"hi": 0.329, "ta": 0.387}
    e9_head = {r["language"]: r["clean_agree_tts"] for r in results if r["method"] == "E9 head alone"}
    e9_blend = {r["language"]: r["clean_agree_tts"] for r in results if r["method"] == "E9 head + bw/snr-gated UTMOS"}
    e5_avg = 0.442
    for name, scores in (("E9 head alone", e9_head), ("E9 head + UTMOS blend", e9_blend)):
        avg = (scores["hi"] + scores["ta"]) / 2
        print(f"{name}: avg clean SRCC {avg:.3f} (E5 avg {e5_avg}, E7 production avg {(e7['hi'] + e7['ta']) / 2:.3f})")

    best_name = "E9 head alone" if (e9_head["hi"] + e9_head["ta"]) >= (e9_blend["hi"] + e9_blend["ta"]) else "E9 head + bw/snr-gated UTMOS"
    best_scores = e9_head if best_name == "E9 head alone" else e9_blend
    beats_e7 = (best_scores["hi"] + best_scores["ta"]) / 2 > (e7["hi"] + e7["ta"]) / 2

    # Appendix-A bootstrap CI for the winning E9 variant vs the E7 production model's own reported numbers
    ci_rows = []
    for lang in ("hi", "ta"):
        in_l = meta["lang"] == lang
        tts_idx = np.where(in_l & np.isin(meta["system"], list(TTS)))[0]
        pred = head_clean if best_name == "E9 head alone" else z_clean
        draws = bootstrap_draws(0, f"e9_final/{lang}", len(tts_idx))
        ci = ci_from_replicates([spearman(pred[tts_idx][d], meta["mos"][tts_idx][d]) for d in draws])
        ci_rows.append({"language": lang, "method": best_name, "clean_agree_tts": round(spearman(pred[tts_idx], meta["mos"][tts_idx]), 4),
                        "ci_lo": round(ci[0], 4), "ci_hi": round(ci[1], 4)})
        print(f"{lang}: {best_name} clean_agree_tts={ci_rows[-1]['clean_agree_tts']} 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp_e9_final_ensemble.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    with open(RESULTS / "exp_e9_bootstrap_ci.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ci_rows[0]))
        w.writeheader()
        w.writerows(ci_rows)

    print(f"\nWinner: {best_name}; {'BEATS' if beats_e7 else 'does NOT beat'} the E7 production model "
          f"(avg clean SRCC {(best_scores['hi'] + best_scores['ta']) / 2:.3f} vs {(e7['hi'] + e7['ta']) / 2:.3f}).")

    if beats_e7:
        MODELS.mkdir(exist_ok=True)
        V_stack = {l: bases[l] for l in MMS_LAYERS}
        np.savez_compressed(MODELS / "naturalness_e9_final.npz", weights=weights, mu=mu, sd=sd, bias=np.float64(bias),
                            layer_idx=np.array(MMS_LAYERS, dtype=np.int32),
                            **{f"V_nap_layer{l}": V_stack[l] for l in MMS_LAYERS})
        # per-language z-score stats, needed to reproduce the UTMOS blend at inference
        # time on a single new clip (the blend standardizes both scores before mixing)
        z_stats = {}
        for lang in ("hi", "ta"):
            m = meta["lang"] == lang
            z_stats[lang] = {
                "head_mu": float(head_clean[m].mean()), "head_sd": float(head_clean[m].std() + 1e-9),
                "utmos_mu": float(ut_clean[m].mean()), "utmos_sd": float(ut_clean[m].std() + 1e-9),
            }
        json.dump({
            "method": "E9: multilayer (2,3,4,6) per-layer NAP + Tamil/Hindi margin ridge"
                      + (" + bandwidth/SNR-gated UTMOS blend" if best_name != "E9 head alone" else ""),
            "winner": best_name, "layers": list(MMS_LAYERS), "nap_k": NAP_K, "ridge_alpha": ALPHA,
            "pair_weight": PAIR_WEIGHT, "target_gap_ta": TARGET_GAP_TA, "target_gap_hi": target_gap_hi,
            "avg_clean_srcc": (best_scores["hi"] + best_scores["ta"]) / 2,
            "beats_e5_avg_0.442": (best_scores["hi"] + best_scores["ta"]) / 2 > 0.442,
            "beats_e7_honest_avg_0.358": beats_e7,
            "snr_lo": SNR_LO, "snr_range": SNR_RANGE, "bw_lo": BW_LO, "bw_range": BW_RANGE,
            "z_stats": z_stats,
        }, open(MODELS / "naturalness_e9_final_meta.json", "w"), indent=2)
        print("Saved models/naturalness_e9_final.npz -- ready to wire into score.py as the new default.")
    else:
        print("Not saving/wiring E9 as the new default: the E7 production model (models/naturalness_e7_unified.npz) "
              "remains ahead. Keeping naturalness/score.py's --model unified pointed at E7.")

    elapsed = time.time() - started
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e9_final_ensemble", "CPU", 0,
                               round(elapsed / 60, 2), "ok"])
    print(f"\n[4/4] done in {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
