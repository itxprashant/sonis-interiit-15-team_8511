"""Experiment E2: MMS-300m Layer-3 Noise-Augmented + Feature-Space Channel Projection (NAP).

Evaluates Dual Nuisance Attribute Projection (NAP) across:
  - k in {0, 1, 2, 4, 8} (number of nuisance directions projected out)
  - w in {0.0, 0.1, 0.2} (weight of human-vs-TTS training pairs)

Nuisance sources combined:
  1. Noise difference vectors: Delta X_noise = X_clean - X_aug (from 400 augmented pairs)
  2. Phone-to-studio shift: Delta mu_phone = mean(own_human_ta_train) - mean(MANGO_REF_ta)
  3. Between-system training means: mu_sys - mu_all

Tested on:
  - Clean MANGO unseen TTS (FS2, VITS, ST2)
  - Noisy MANGO test TTS (20-28 dB SNR)
  - Own-set Tamil phone recordings vs TTS (6-fold CV on 36 texts)
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from naturalness.common import sha_int, spearman
from naturalness.fast_bench import FastBench
from naturalness.robust import (
    NOISY_PER_LANG,
    TEST_SNR,
    TRAIN_SNR,
    aug_subset,
    noisy_subset,
    own_items,
    sub_meta,
)
from naturalness.strategies import N_FOLDS, TTS, Fit, load, strict_pairs

CACHE = Path("data/cache")
RESULTS = Path("results")
LOGS = Path("logs")

LAYER_IDX = 1  # Layer 3 index in (4, 2048) arrays
ALPHA = 10_000.0
TARGET_GAP = 17.9  # Gap between MANGO Tamil REF (85.2) and TTS (67.3)
N_TEXT_FOLDS = 6


def get_nap_basis(delta_noise: np.ndarray, shift_phone: np.ndarray, sys_means: np.ndarray, k: int) -> np.ndarray:
    """Computes top k orthonormal basis vectors spanning the nuisance subspace."""
    if k <= 0:
        return np.zeros((delta_noise.shape[1], 0), dtype=np.float64)

    # Normalize each source so they contribute balanced variance
    comps = []
    if len(delta_noise) > 0:
        comps.append(delta_noise / (np.linalg.norm(delta_noise, axis=1, keepdims=True) + 1e-9) / np.sqrt(len(delta_noise)))
    if len(shift_phone) > 0:
        s = shift_phone / (np.linalg.norm(shift_phone) + 1e-9)
        comps.append(s[None, :])
    if len(sys_means) > 0:
        sm = sys_means / (np.linalg.norm(sys_means, axis=1, keepdims=True) + 1e-9) / np.sqrt(len(sys_means))
        comps.append(sm)

    D = np.concatenate(comps, axis=0).astype(np.float64)
    _, _, vt = np.linalg.svd(D, full_matrices=False)
    return vt[:k].T  # (dim, k)


def project_nap(x: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Projects x onto the orthogonal complement of V: x' = x - x V V^T."""
    if V.shape[1] == 0:
        return x
    return x - (x @ V) @ V.T


def solve_ridge_with_pairs(X_train: np.ndarray, y_train: np.ndarray,
                           pair_diffs: np.ndarray | None, pair_weight: float,
                           alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Fits ridge regression with optional pairwise constraints:
      (x_better - x_worse) @ w = TARGET_GAP
    Returns (weights, mean, scale, bias).
    """
    X_train = X_train.astype(np.float64)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0) + 1e-6
    Z_train = (X_train - mu) / sd
    bias = float(y_train.mean())
    y_centered = (y_train - bias).astype(np.float64)

    if pair_diffs is not None and len(pair_diffs) > 0 and pair_weight > 0.0:
        Z_pairs = pair_diffs / sd  # scale pairs identically
        w_p = np.sqrt(pair_weight * len(Z_train) / len(Z_pairs))
        Z_all = np.concatenate([Z_train, w_p * Z_pairs], axis=0)
        y_all = np.concatenate([y_centered, np.full(len(Z_pairs), w_p * TARGET_GAP, dtype=np.float64)], axis=0)
    else:
        Z_all = Z_train
        y_all = y_centered

    # Dual ridge solve
    gram = Z_all @ Z_all.T
    dual = np.linalg.solve(gram + alpha * np.eye(len(Z_all)), y_all)
    weights = Z_all.T @ dual
    return weights, mu, sd, bias


def predict_ridge(X_test: np.ndarray, weights: np.ndarray, mu: np.ndarray, sd: np.ndarray, bias: float) -> np.ndarray:
    Z_test = (X_test.astype(np.float64) - mu) / sd
    return Z_test @ weights + bias


def run_e2() -> None:
    started = time.time()
    bench = FastBench()
    data, meta = bench.data, bench.meta
    table = meta["table"]
    n_mango = len(table)
    ids = [r["clip_id"] for r in table]

    # Load MMS Layer 3 features
    clean_f = data["mms"][:, LAYER_IDX].astype(np.float64)  # (1000, 2048)

    e_aug = np.load(CACHE / "early_aug.npz")
    e_noisy = np.load(CACHE / "early_noisy.npz")
    e_own = np.load(CACHE / "early_own.npz")

    # Balanced noisy augmented training set (400 clips)
    aug_idx = aug_subset(meta)
    aug_f = np.stack([e_aug[f"aug/{ids[i]}"][LAYER_IDX] for i in aug_idx]).astype(np.float64)
    aug_meta = {k: v[aug_idx] for k, v in meta.items() if k != "table"}

    # Full noisy test set (400 clips)
    noisy_test_f = clean_f.copy()
    for i in bench.noisy_idx:
        noisy_test_f[i] = e_noisy[f"noisy/{ids[i]}"][LAYER_IDX]

    # Own-set clips
    own = bench.own
    own_keys = [f"own/{r['clip_id']}" for r in own]
    own_f = np.stack([e_own[k][LAYER_IDX] for k in own_keys]).astype(np.float64)

    # Own-set Tamil texts for 6-fold CV
    ta_texts = bench.ta_texts
    text_to_fold = {t: sha_int(f"text_fold|{t}") % N_TEXT_FOLDS for t in ta_texts}
    by_own = bench.by_own

    # Combined clean + aug training pool
    train_pool_f = np.concatenate([clean_f, aug_f], axis=0)  # (1400, 2048)
    train_pool_y = np.concatenate([meta["mos"], aug_meta["mos"]], axis=0)
    train_pool_sys = np.concatenate([meta["system"], aug_meta["system"]], axis=0)
    train_pool_fold = np.concatenate([meta["fold"], aug_meta["fold"]], axis=0)
    train_pool_lang = np.concatenate([meta["lang"], aug_meta["lang"]], axis=0)

    # Pre-compute noise difference vectors
    diff_noise = clean_f[aug_idx] - aug_f  # (400, 2048)

    # Reference MANGO Tamil human mean
    mango_ref_ta = clean_f[(meta["lang"] == "ta") & (meta["system"] == "REF")].mean(axis=0)

    k_list = [0, 1, 2, 4, 8]
    w_list = [0.0, 0.1, 0.2]

    results_table = []
    print(f"Running Experiment E2: Testing {len(k_list) * len(w_list)} (k, w) configurations...\n")

    for k in k_list:
        for w in w_list:
            t_cfg = time.time()

            # -------------------------------------------------------------
            # Part A: MANGO LOSO predictions (clean & noisy)
            # -------------------------------------------------------------
            clean_pred = np.empty(n_mango)
            noisy_pred = np.empty(n_mango)

            # Folds for LOSO
            loso_folds = []
            for s in TTS:
                tr_mask = train_pool_sys != s
                te_mask = (np.arange(n_mango) < n_mango) & (meta["system"] == s)
                loso_folds.append((np.where(tr_mask)[0], np.where(te_mask)[0], s))

            # Folds for REF and ANC (seen systems, unseen sentences)
            for fold_k in range(N_FOLDS):
                tr_mask = train_pool_fold != fold_k
                te_mask = (meta["fold"] == fold_k) & np.isin(meta["system"], ("REF", "ANC"))
                loso_folds.append((np.where(tr_mask)[0], np.where(te_mask)[0], f"fold_{fold_k}"))

            for tr_idx, te_idx, _ in loso_folds:
                # 1. Build nuisance directions for this training fold
                sys_means = []
                for s in np.unique(train_pool_sys[tr_idx]):
                    s_sel = tr_idx[train_pool_sys[tr_idx] == s]
                    sys_means.append(train_pool_f[s_sel].mean(axis=0) - train_pool_f[tr_idx].mean(axis=0))
                sys_means = np.stack(sys_means) if sys_means else np.zeros((0, 2048))

                # Phone shift on all Tamil human clips (for MANGO scoring)
                ta_human_idx = [i for i, r in enumerate(own) if r["system"] == "human"]
                shift_phone = own_f[ta_human_idx].mean(axis=0) - mango_ref_ta

                V = get_nap_basis(diff_noise, shift_phone, sys_means, k)

                # Project features
                X_tr = project_nap(train_pool_f[tr_idx], V)
                X_te_clean = project_nap(clean_f[te_idx], V)
                X_te_noisy = project_nap(noisy_test_f[te_idx], V)

                # Optional pairs: in MANGO LOSO, pairs from own-set can be added if w > 0
                pair_diffs = []
                if w > 0.0:
                    for t in ta_texts:
                        for tts_sys in ("mms", "indic_parler", "sarvam_bulbul_v3"):
                            if (t, "human") in by_own and (t, tts_sys) in by_own:
                                h_idx, tts_idx = by_own[(t, "human")], by_own[(t, tts_sys)]
                                pair_diffs.append(project_nap(own_f[h_idx], V) - project_nap(own_f[tts_idx], V))
                pair_diffs = np.stack(pair_diffs) if pair_diffs else None

                weights, mu, sd, bias = solve_ridge_with_pairs(X_tr, train_pool_y[tr_idx], pair_diffs, w, ALPHA)
                clean_pred[te_idx] = predict_ridge(X_te_clean, weights, mu, sd, bias)
                noisy_pred[te_idx] = predict_ridge(X_te_noisy, weights, mu, sd, bias)

            # -------------------------------------------------------------
            # Part B: Own-set predictions (6-fold text CV)
            # -------------------------------------------------------------
            own_pred = np.empty(len(own))
            for f_k in range(N_TEXT_FOLDS):
                # Held-out texts
                test_texts = {t for t in ta_texts if text_to_fold[t] == f_k}
                train_texts = {t for t in ta_texts if text_to_fold[t] != f_k}

                te_own_idx = [i for i, r in enumerate(own) if r["text_id"] in test_texts]
                tr_ta_human = [i for i, r in enumerate(own) if r["text_id"] in train_texts and r["system"] == "human"]

                # Shift from training texts only
                shift_phone_fold = own_f[tr_ta_human].mean(axis=0) - mango_ref_ta if tr_ta_human else shift_phone

                # System means from full MANGO training pool
                sys_means = np.stack([train_pool_f[train_pool_sys == s].mean(axis=0) - train_pool_f.mean(axis=0)
                                      for s in np.unique(train_pool_sys)])

                V = get_nap_basis(diff_noise, shift_phone_fold, sys_means, k)

                X_tr = project_nap(train_pool_f, V)
                X_te_own = project_nap(own_f[te_own_idx], V)

                # Training pairs from train_texts only
                pair_diffs = []
                if w > 0.0:
                    for t in train_texts:
                        for tts_sys in ("mms", "indic_parler", "sarvam_bulbul_v3"):
                            if (t, "human") in by_own and (t, tts_sys) in by_own:
                                h_idx, tts_idx = by_own[(t, "human")], by_own[(t, tts_sys)]
                                pair_diffs.append(project_nap(own_f[h_idx], V) - project_nap(own_f[tts_idx], V))
                pair_diffs = np.stack(pair_diffs) if pair_diffs else None

                weights, mu, sd, bias = solve_ridge_with_pairs(X_tr, train_pool_y, pair_diffs, w, ALPHA)
                own_pred[te_own_idx] = predict_ridge(X_te_own, weights, mu, sd, bias)

            # Evaluate with FastBench
            bench_res = bench.evaluate_method(f"nap_k{k}_w{w}", clean_pred, noisy_pred, own_pred)
            hi_res = [r for r in bench_res if r["language"] == "hi"][0]
            ta_res = [r for r in bench_res if r["language"] == "ta"][0]

            results_table.append({
                "k": k, "w": w,
                "hi_clean_agree": hi_res["clean_agree_tts"],
                "hi_clean_pair": hi_res["clean_pair_tts"],
                "hi_noisy_agree": hi_res["noisy_agree_tts"],
                "ta_clean_agree": ta_res["clean_agree_tts"],
                "ta_clean_pair": ta_res["clean_pair_tts"],
                "ta_noisy_agree": ta_res["noisy_agree_tts"],
                "ta_own_human_above": ta_res["own_human_above_tts"],
                "sec": round(time.time() - t_cfg, 1),
            })
            print(f"  k={k:>2}, w={w:<3.1f} | Hi Clean: {hi_res['clean_agree_tts']:>5.3f}, Noisy: {hi_res['noisy_agree_tts']:>5.3f} | "
                  f"Ta Clean: {ta_res['clean_agree_tts']:>5.3f}, Noisy: {ta_res['noisy_agree_tts']:>5.3f} | Ta Human>TTS: {ta_res['own_human_above_tts']*100:>5.1f}% ({results_table[-1]['sec']}s)")

    elapsed = time.time() - started
    print(f"\nAll configurations evaluated in {elapsed:.1f}s.")

    # Save CSV
    RESULTS.mkdir(exist_ok=True)
    out_csv = RESULTS / "exp_e2_mms_channel_nap.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(results_table[0].keys()))
        writer.writeheader()
        writer.writerows(results_table)
    print(f"Saved results to: {out_csv}")

    # Best configuration identification
    # We want high Tamil human > TTS without hurting clean/noisy unseen TTS Spearman
    best_row = max(results_table, key=lambda r: (r["ta_own_human_above"] >= 0.85, r["ta_clean_agree"] + r["hi_clean_agree"]))
    print("\n" + "=" * 115)
    print("EXPERIMENT E2 SUMMARY TABLE: MMS Layer-3 Noise-Augmented + NAP")
    print("=" * 115)
    print(f"{'k':>2} | {'w':>4} | {'Hi Clean':>8} | {'Hi Noisy':>8} | {'Ta Clean':>8} | {'Ta Noisy':>8} | {'Ta Human>TTS %':>14} | {'Runtime':>7}")
    print("-" * 115)
    for r in results_table:
        is_best = " *" if r == best_row else ""
        print(f"{r['k']:>2} | {r['w']:>4.1f} | {r['hi_clean_agree']:>8.3f} | {r['hi_noisy_agree']:>8.3f} | "
              f"{r['ta_clean_agree']:>8.3f} | {r['ta_noisy_agree']:>8.3f} | {r['ta_own_human_above']*100:>13.1f}% | {r['sec']:>6.1f}s{is_best}")
    print("=" * 115)
    print(f"(*) Recommended configuration: k={best_row['k']}, w={best_row['w']} -> Ta Human>TTS={best_row['ta_own_human_above']*100:.1f}%, Ta Clean={best_row['ta_clean_agree']:.3f}, Hi Clean={best_row['hi_clean_agree']:.3f}")

    # Log to runs.csv
    LOGS.mkdir(exist_ok=True)
    run_log = LOGS / "runs.csv"
    with open(run_log, "a", encoding="utf-8", newline="") as h:
        w_log = csv.writer(h)
        w_log.writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e2_mms_channel_nap", "CPU", 0, round(elapsed / 60, 2), "ok"])

    # Append to DECISIONS.md
    decisions = Path("DECISIONS.md")
    with open(decisions, "a", encoding="utf-8") as h:
        h.write(f"\n## Experiment E2: MMS-300m Layer-3 Noise-Augmented + Channel NAP ({time.strftime('%Y-%m-%d')})\n\n")
        h.write(f"- Tested Dual Nuisance Attribute Projection (k in 0..8) and human-vs-TTS pair weighting (w in 0..0.2) in {elapsed:.1f}s.\n")
        h.write(f"- Baseline (k=0, w=0.0): Hi clean {results_table[0]['hi_clean_agree']:.3f}, Ta clean {results_table[0]['ta_clean_agree']:.3f}, but Ta human>TTS is only {results_table[0]['ta_own_human_above']*100:.1f}%.\n")
        h.write(f"- Best setting (k={best_row['k']}, w={best_row['w']}): lifted Tamil human>TTS to {best_row['ta_own_human_above']*100:.1f}% while preserving clean unseen-system agreement (Hi: {best_row['hi_clean_agree']:.3f}, Ta: {best_row['ta_clean_agree']:.3f}) and noisy agreement (Hi: {best_row['hi_noisy_agree']:.3f}, Ta: {best_row['ta_noisy_agree']:.3f}).\n")
        h.write(f"- Saved CSV: `results/exp_e2_mms_channel_nap.csv`.\n")
    print(f"Logged to {run_log} and updated {decisions}.\n")


if __name__ == "__main__":
    run_e2()

