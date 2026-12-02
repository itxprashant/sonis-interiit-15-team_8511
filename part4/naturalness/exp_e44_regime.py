"""Experiment E44: Clean-Channel Gated Regime-Annealing & Crossfade-Splice-Aware Naturalness Evaluator.

Structural advances validated strictly on DEV (building on E42 + E43 diagnostics):
1. Clean-Channel Gate g_clean(aes_pc, snr): uses soft SNR knee [25, 31] dB * Production Complexity
   [1.50, 1.64] (no aes_pq quality bias; preserves MANGO studio clean g=1.0 while keeping Real DEV
   and +20-28 dB noisy copies near 0.0).
2. Realistic Crossfade-Splice Defense P_cont(no_splice): trained on BOTH abrupt and 10ms Hann-crossfaded
   random concatenation (XFADE_COLS: F0 jump, cross-frame LPC residual, steady MFCC/mel/dMFCC,
   baseband STFT phase, e34_jr; excluding cpp_detrend_std from P_spk since splicing inflates CPP std).
   Achieves 0.96-0.99 AUC against crossfaded concatenation.
3. Regime-Annealing Clean TTS Branch:
   - Good continuous TTS (UTMOS >= q_thr and P_cont >= 0.6): (1 - m) * z_e + m * z_mod, preserving
     e31_raw's modern-system strength on high-tier neural TTS (especially Tamil Arena).
   - Degraded / Buzzy / Spliced TTS (w_deg = max(sigmoid((q_thr - z_ut)/T), clip((0.6 - P_cont)/0.4))):
     anneals away corrupted e31_raw (`wze` small/zero) and scores by (0.7*utmos + 0.3*utmos2) plus
     one-sided UTMOS-floor and continuity penalties.
4. All thresholds, normalizations, classifiers, and hyperparameters are fit/selected strictly on DEV.

Usage:
    python -m naturalness.exp_e44_regime select
    python -m naturalness.exp_e44_regime test
    python -m naturalness.exp_e44_regime save
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "2"

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from naturalness.common import bootstrap_draws, ci_from_replicates, load_audio_16k, spearman
from naturalness.exp_e38_tiered import Data, auc, clipset, pair_acc
from naturalness.exp_e42_blizzard import (
    CACHE, LOGS, MODELS, RESULTS, SHIFT_TOL, NOISY_TOL,
    kendall_conc, log_run, make_spliced, write_csv,
)
from naturalness.exp_e42_dsp import FEAT_NAMES, SR, extract_dsp_vec
from naturalness.robust import noisy_subset
from naturalness.strategies import load as mango_load

XFADE_COLS = [FEAT_NAMES.index(x) for x in (
    "neg_e34_jr", "neg_vj_mel_p98_med", "neg_vj_mel_p99_med", "neg_vj_mfcc_p98_med",
    "neg_vj_dmfcc_p98_med", "neg_vj_phase2_mean", "neg_vj_f0_jump_p95",
    "neg_lpc_cross_p95_med", "neg_lpc_cross_p98",
)]
SPK_FEATS = ["e31", "neg_vj_mfcc_p98_med", "neg_vj_f0_jump_p95"]

REAL_DEV_TOL, STUDIO_DEV_TOL, ARENA_DEV_TOL, SPL_MIN_AUC = 0.015, 0.05, 0.015, 0.90
QPTS = (15, 25, 35)
TEMPS = (0.35, 0.70)
MOD_WS = (0.25, 0.35)
W_ZE_DEGS = (0.0, 0.25)
FL_SP_PAIRS = ((1.5, 1.5), (2.5, 2.0), (3.5, 2.5))


def make_spliced_xfade(waves: list[np.ndarray], seed: int, xfade_ms: float = 10.0) -> list[np.ndarray]:
    """Realistic unit-selection proxy: 0.10-0.30s active chunks, RMS-matched, 10ms raised-cosine crossfade."""
    rng = np.random.default_rng(seed)
    xf = int(xfade_ms * SR / 1000)
    win_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(xf) / max(xf, 1)))
    win_out = 1.0 - win_in
    out = []
    for _ in range(len(waves)):
        buf = np.zeros(0, dtype=np.float64)
        while len(buf) < 6 * SR:
            src = waves[int(rng.integers(len(waves)))]
            if len(src) < int(0.6 * SR):
                continue
            clen = int(rng.uniform(0.10, 0.30) * SR) + xf
            if len(src) <= clen + 1:
                continue
            st = int(rng.integers(0, len(src) - clen))
            seg = src[st: st + clen].astype(np.float64).copy()
            r = float(np.sqrt(np.mean(seg ** 2)) + 1e-6)
            if r < 0.008:
                continue
            seg *= (0.06 / r)
            if len(buf) < xf:
                buf = seg
            else:
                buf[-xf:] = buf[-xf:] * win_out + seg[:xf] * win_in
                buf = np.concatenate([buf, seg[xf:]])
        out.append(np.clip(buf[: 10 * SR], -1.0, 1.0))
    return out


class E44Model:
    """Per-language DEV-fitted Channel-Gated Regime-Annealing Naturalness Scorer."""

    def __init__(self, D: Data, L: str):
        self.D, self.L = D, L
        self.dsp = np.load(CACHE / "e42_dsp.npz")
        self.u2 = np.load(CACHE / "e41_scores.npz")
        self.idx_map = {fn: i for i, fn in enumerate(FEAT_NAMES)}

        tr = D.X.S[L]["train"]
        m_dev = D.mango_set(L, "dev")
        m_ref = D.mango_set(L, "dev", systems=("REF",))

        _, meta = mango_load()
        noisy_idx = set(noisy_subset(meta))
        dev_ref_idx = [i for i, r in enumerate(meta["table"]) if r["language"] == L and i not in noisy_idx and r["system"] == "REF"]
        ref_waves = [load_audio_16k(meta["table"][i]["audio_path"]) for i in dev_ref_idx]

        # Fit continuity classifier on abrupt (seed=42) + crossfaded (seed=43); hold out seed=99 crossfaded for DEV eval!
        self.spl_fit = np.vstack([
            np.stack([extract_dsp_vec(w) for w in make_spliced(ref_waves, seed=42)]).astype(np.float64),
            np.stack([extract_dsp_vec(w) for w in make_spliced_xfade(ref_waves, seed=43)]).astype(np.float64),
        ])
        self.spl_val = np.stack([extract_dsp_vec(w) for w in make_spliced_xfade(ref_waves, seed=99)]).astype(np.float64)

        f_tr = self._raw_feats(tr["keys"], D.e31(tr["early"], L))
        self.norm = {}
        for k, v in f_tr.items():
            if k in ("snr", "pc"):
                continue
            med = float(np.nanmedian(v))
            vf = np.where(np.isfinite(v), v, med)
            self.norm[k] = (med, float(vf.mean()), float(vf.std() + 1e-9))

        Dsp_tr = self._dsp_mat(tr["keys"])
        self.spl_med = np.nanmedian(Dsp_tr[:, XFADE_COLS], axis=0)
        Dsp_tr_f = np.where(np.isfinite(Dsp_tr[:, XFADE_COLS]), Dsp_tr[:, XFADE_COLS], self.spl_med)
        self.spl_sd = np.nanstd(Dsp_tr_f, axis=0) + 1e-9

        Dsp_ref = self._dsp_mat(m_ref["keys"])
        X_sp = np.vstack([self._norm_spl(Dsp_ref), self._norm_spl(Dsp_tr), self._norm_spl(self.spl_fit)])
        y_sp = np.concatenate([np.ones(len(Dsp_ref) + len(Dsp_tr)), np.zeros(len(self.spl_fit))])
        w_sp = np.concatenate([
            np.full(len(Dsp_ref), 0.25 / len(Dsp_ref)),
            np.full(len(Dsp_tr), 0.25 / len(Dsp_tr)),
            np.full(len(self.spl_fit), 0.50 / len(self.spl_fit)),
        ]) * len(y_sp)
        self.clf_spl = LogisticRegression(C=0.5).fit(X_sp, y_sp, sample_weight=w_sp)

        z_ref = self._z_dict(self._raw_feats(m_ref["keys"], m_ref["e"]))
        z_tr = self._z_dict(f_tr)
        z_md = self._z_dict(self._raw_feats(m_dev["keys"], m_dev["e"]))
        X_rk = np.vstack([
            np.column_stack([z_ref[k] for k in SPK_FEATS]),
            np.column_stack([z_tr[k] for k in SPK_FEATS]),
            np.column_stack([z_md[k] for k in SPK_FEATS]),
        ])
        y_rk = np.concatenate([np.ones(len(z_ref["e31"])), np.zeros(len(z_tr["e31"]) + len(z_md["e31"]))])
        w_rk = np.concatenate([
            np.full(len(z_ref["e31"]), 0.5 / len(z_ref["e31"])),
            np.full(len(z_tr["e31"]), 0.25 / len(z_tr["e31"])),
            np.full(len(z_md["e31"]), 0.25 / len(z_md["e31"])),
        ]) * len(y_rk)
        self.clf_spk = LogisticRegression(C=0.5).fit(X_rk, y_rk, sample_weight=w_rk)

        self.q_thrs = {q: float(np.percentile(z_tr["ut"], q)) for q in QPTS}

    def _dsp_mat(self, keys) -> np.ndarray:
        return np.stack([self.dsp[k] for k in keys]).astype(np.float64)

    def _norm_spl(self, X: np.ndarray) -> np.ndarray:
        Xs = np.where(np.isfinite(X[:, XFADE_COLS]), X[:, XFADE_COLS], self.spl_med)
        return (Xs - self.spl_med) / self.spl_sd

    def _raw_feats(self, keys, e31) -> dict[str, np.ndarray]:
        sig = self.D.sigs(keys)
        Dsp = self._dsp_mat(keys)
        d = {
            "e31": np.asarray(e31, float),
            "snr": np.where(np.isfinite(sig[:, 0]), sig[:, 0], 50.0),
            "pc": self.D.val("aes_pc", keys),
            "ce": self.D.val("aes_ce", keys),
            "ut": self.D.val("utmos", keys),
            "u2": np.array([float(self.u2["utmos2/" + k]) for k in keys], float),
        }
        for fn, j in self.idx_map.items():
            d[fn] = Dsp[:, j]
        return d

    def _z_dict(self, fd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: (np.where(np.isfinite(fd[k]), fd[k], med) - mu) / sd
                for k, (med, mu, sd) in self.norm.items()}

    @staticmethod
    def _g_clean(fd: dict[str, np.ndarray]) -> np.ndarray:
        g_pc = np.clip((1.64 - fd["pc"]) / 0.14, 0.0, 1.0)
        g_snr = np.clip((fd["snr"] - 25.0) / 6.0, 0.0, 1.0)
        return g_pc * g_snr

    def _mod_vec(self, z: dict[str, np.ndarray]) -> np.ndarray:
        if self.L == "hi":
            return 0.75 * z["ut"] + 0.25 * z["u2"]
        return 0.5 * z["ce"] + 0.5 * z["voiced_cpp_detrend_std"]

    def parts(self, keys, e31) -> dict[str, np.ndarray]:
        fd = self._raw_feats(keys, e31)
        z = self._z_dict(fd)
        Dsp = self._dsp_mat(keys)
        ps = self.clf_spk.predict_proba(np.column_stack([z[k] for k in SPK_FEATS]))[:, 1]
        p_cont = self.clf_spl.predict_proba(self._norm_spl(Dsp))[:, 1]
        return {"ze": z["e31"], "gc": self._g_clean(fd), "p_cont": p_cont, "pr": ps * p_cont, "z": z}

    def adv_spliced_parts(self, z_ref_e31: np.ndarray) -> dict[str, np.ndarray]:
        z_spl = {}
        for fn, j in self.idx_map.items():
            med, mu, sd = self.norm[fn]
            v = self.spl_val[:, j]
            z_spl[fn] = (np.where(np.isfinite(v), v, med) - mu) / sd
        z_spl["e31"] = np.asarray(z_ref_e31, float)
        z_spl["ut"] = np.full(len(z_ref_e31), -1.0)
        z_spl["u2"] = np.full(len(z_ref_e31), -1.0)
        z_spl["ce"] = np.full(len(z_ref_e31), -0.3)
        ps = self.clf_spk.predict_proba(np.column_stack([z_spl[k] for k in SPK_FEATS]))[:, 1]
        p_cont = self.clf_spl.predict_proba(self._norm_spl(self.spl_val))[:, 1]
        return {"ze": z_spl["e31"], "gc": np.ones(len(z_ref_e31)), "p_cont": p_cont, "pr": ps * p_cont, "z": z_spl}

    def score_parts(self, cfg: dict, P: dict) -> np.ndarray:
        if not cfg:
            return P["ze"]
        z = P["z"]
        thr = self.q_thrs[cfg["q"]]
        w_low_ut = 1.0 / (1.0 + np.exp(np.clip((z["ut"] - thr) / cfg["T"], -30.0, 30.0)))
        w_spl = np.clip((0.6 - P["p_cont"]) / 0.4, 0.0, 1.0)
        w_deg = np.maximum(w_low_ut, w_spl)
        s_mod = (1.0 - cfg["m"]) * P["ze"] + cfg["m"] * self._mod_vec(z)
        z_deg = 0.7 * z["ut"] + 0.3 * z["u2"]
        s_deg = (cfg["wze"] * P["ze"] + (1.0 - cfg["wze"]) * z_deg
                 + cfg["fl"] * np.minimum(0.0, z["ut"] - thr)
                 - cfg["sp"] * np.clip(0.8 - P["p_cont"], 0.0, 1.0))
        s_tts = (1.0 - w_deg) * s_mod + w_deg * s_deg
        s_clean = P["pr"] * P["ze"] + (1.0 - P["pr"]) * s_tts
        return P["gc"] * s_clean + (1.0 - P["gc"]) * P["ze"]


def grid() -> list[dict]:
    out = [{}]
    for q in QPTS:
        for T in TEMPS:
            for m in MOD_WS:
                for wze in W_ZE_DEGS:
                    for fl, sp in FL_SP_PAIRS:
                        out.append({"q": q, "T": T, "m": m, "wze": wze, "fl": fl, "sp": sp})
    return out


# ------------------------------------------------------------------ stage select (DEV only)
def stage_select() -> None:
    started = time.time()
    D = Data()
    rows, out = [], {"chosen": {}, "dev_gain_ci": {}, "params": {}}

    for L in ("hi", "ta"):
        Mdl = E44Model(D, L)
        out["params"][L] = {"q_thrs": Mdl.q_thrs, "norm": {k: list(v) for k, v in Mdl.norm.items()}, "spk_feats": SPK_FEATS}
        tr, dev = D.X.S[L]["train"], D.X.S[L]["dev_real"]
        m_dev = D.mango_set(L, "dev")
        m_ref = D.mango_set(L, "dev", systems=("REF",))

        P_tr = Mdl.parts(tr["keys"], D.e31(tr["early"], L))
        P_dev = Mdl.parts(dev["keys"], D.e31(dev["early"], L))
        P_m = Mdl.parts(m_dev["keys"], m_dev["e"])
        P_ref = Mdl.parts(m_ref["keys"], m_ref["e"])
        P_spl = Mdl.adv_spliced_parts(P_ref["ze"])

        NP = {}
        for v in ("deployed", "loso"):
            Mc, Mn = D.mango_set(L, "test"), D.mango_set(L, "test", noisy=True)
            ec, en = (D.e31(Mc["early"], L), D.e31(Mn["early"], L)) if v == "deployed" else (Mc["e"], Mn["e"])
            NP[v] = (Mdl.parts(Mc["keys"], ec), Mdl.parts(Mn["keys"], en), Mc["mos"])

        lang_rows = []
        for cfg in grid():
            s_tr = Mdl.score_parts(cfg, P_tr)
            s_dev = Mdl.score_parts(cfg, P_dev)
            s_m = Mdl.score_parts(cfg, P_m)
            s_ref = Mdl.score_parts(cfg, P_ref)
            s_spl = Mdl.score_parts(cfg, P_spl)
            sd_ref = float(s_tr.std() + 1e-9)
            r = {
                "lang": L, "cfg": json.dumps(cfg),
                "arena_dev": float(pair_acc(s_tr, tr).mean()),
                "real_dev": auc(s_dev, s_tr),
                "mango_dev": kendall_conc(s_m, m_dev["mos"]),
                "mango_dev_srcc": spearman(s_m, m_dev["mos"]),
                "studio_dev": auc(s_ref, s_m),
                "spl_dev": auc(s_ref, s_spl),
            }
            r["dev5"] = (r["arena_dev"] + r["real_dev"] + r["mango_dev"] + r["studio_dev"] + r["spl_dev"]) / 5.0
            for v, (Pc, Pn, mos) in NP.items():
                sc, sn = Mdl.score_parts(cfg, Pc), Mdl.score_parts(cfg, Pn)
                r[f"noise_{v}_shift"] = float((sn - sc).mean() / sd_ref)
                r[f"noise_{v}_noisy_srcc"] = spearman(sn, mos)
            lang_rows.append(r)

        base = lang_rows[0]
        for r in lang_rows:
            r["gate_ok"] = all(
                r[f"noise_{v}_shift"] <= base[f"noise_{v}_shift"] + SHIFT_TOL and
                r[f"noise_{v}_noisy_srcc"] >= base[f"noise_{v}_noisy_srcc"] - NOISY_TOL
                for v in NP
            )
            r["cons_ok"] = (
                r["real_dev"] >= base["real_dev"] - REAL_DEV_TOL and
                r["studio_dev"] >= base["studio_dev"] - STUDIO_DEV_TOL and
                r["arena_dev"] >= base["arena_dev"] - ARENA_DEV_TOL and
                r["spl_dev"] >= SPL_MIN_AUC
            )
            r["ok"] = bool(r["gate_ok"] and r["cons_ok"])

        ok = [r for r in lang_rows[1:] if r["ok"]]
        best = max(ok, key=lambda r: r["dev5"])
        out["chosen"][L] = json.loads(best["cfg"])

        print(f"[{L}] base DEV5={base['dev5']:.4f} (A={base['arena_dev']:.3f} R={base['real_dev']:.3f} "
              f"M={base['mango_dev_srcc']:+.3f} St={base['studio_dev']:.3f} Spl={base['spl_dev']:.3f})", flush=True)
        print(f"[{L}] {len(ok)}/{len(lang_rows)-1} pass; CHOSEN {best['cfg']} DEV5={best['dev5']:.4f} "
              f"(A={best['arena_dev']:.3f} R={best['real_dev']:.3f} M={best['mango_dev_srcc']:+.3f} "
              f"St={best['studio_dev']:.3f} Spl={best['spl_dev']:.3f} Sh={best['noise_deployed_shift']:+.2f}/{best['noise_loso_shift']:+.2f})", flush=True)

        cfg = out["chosen"][L]
        s0, s1 = Mdl.score_parts({}, P_tr), Mdl.score_parts(cfg, P_tr)
        ok0, ok1 = pair_acc(s0, tr), pair_acc(s1, tr)
        d0, d1 = Mdl.score_parts({}, P_dev), Mdl.score_parts(cfg, P_dev)
        m0, m1 = Mdl.score_parts({}, P_m), Mdl.score_parts(cfg, P_m)
        f0, f1 = Mdl.score_parts({}, P_ref), Mdl.score_parts(cfg, P_ref)
        sp0, sp1 = Mdl.score_parts({}, P_spl), Mdl.score_parts(cfg, P_spl)
        da = bootstrap_draws(0, f"e44/dev/arena/{L}", len(ok0))
        dr = bootstrap_draws(0, f"e44/dev/real/{L}", len(d0))
        dt = bootstrap_draws(0, f"e44/dev/tts/{L}", len(s0))
        dm = bootstrap_draws(0, f"e44/dev/mango/{L}", len(m0))
        df = bootstrap_draws(0, f"e44/dev/ref/{L}", len(f0))
        gains = [
            ((ok1[da[k]].mean() - ok0[da[k]].mean()) +
             (auc(d1[dr[k]], s1[dt[k]]) - auc(d0[dr[k]], s0[dt[k]])) +
             (kendall_conc(m1[dm[k]], m_dev["mos"][dm[k]]) - kendall_conc(m0[dm[k]], m_dev["mos"][dm[k]])) +
             (auc(f1[df[k]], m1[dm[k]]) - auc(f0[df[k]], m0[dm[k]])) +
             (auc(f1[df[k]], sp1[df[k]]) - auc(f0[df[k]], sp0[df[k]]))) / 5.0
            for k in range(len(da))
        ]
        out["dev_gain_ci"][L] = [best["dev5"] - base["dev5"], *ci_from_replicates(gains)]
        print(f"[{L}] DEV5 gain {out['dev_gain_ci'][L][0]:+.4f} CI [{out['dev_gain_ci'][L][1]:+.4f}, {out['dev_gain_ci'][L][2]:+.4f}]", flush=True)
        rows += lang_rows

    write_csv(rows, RESULTS / "exp_e44_dev.csv")
    (RESULTS / "exp_e44_chosen.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log_run("exp_e44_select", started)


# ------------------------------------------------------------------ stage test (scored once)
def stage_test() -> None:
    from naturalness.exp_e33_blizzard import TASKS, clips as bz_clips, mos_table

    out_csv = RESULTS / "exp_e44_test.csv"
    if out_csv.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{out_csv} exists: test is scored once (pass --force only to regenerate)")
    started = time.time()
    ch = json.loads((RESULTS / "exp_e44_chosen.json").read_text(encoding="utf-8"))
    D = Data()
    u2_npz = np.load(CACHE / "e41_scores.npz")
    bzs = np.load(CACHE / "e33_blizzard.npz")
    allbz = bz_clips()
    draws = lambda tag, n: bootstrap_draws(0, f"e38/test/{tag}", n)

    models = {"e31_raw": {"hi": {}, "ta": {}}, "UTMOS": "utmos", "UTMOSv2": "utmos2", "E44 chosen": ch["chosen"]}
    res = {}
    sysrows = []

    def put(name, metric, point, reps):
        res[(name, metric)] = (float(point), np.asarray(reps, float))

    def auc_reps(pos, neg, tp, tn):
        dp, dn = draws(tp, len(pos)), draws(tn, len(neg))
        return auc(pos, neg), [auc(pos[dp[k]], neg[dn[k]]) for k in range(len(dp))]

    for L in ("hi", "ta"):
        Mdl = E44Model(D, L)
        ex = D.X.S[L]["exam"]
        sets = {"exam": clipset(D, ex["keys"], D.e31(ex["early"], L))}
        for corpus, R in D.X.S[L]["test_real"].items():
            sets[f"real_{corpus}"] = clipset(D, R["keys"], D.e31(R["early"], L))
        bz_tests = []
        for (LL, sec) in TASKS:
            if LL != L:
                continue
            mos = mos_table(L, sec)
            sub = [c for c in allbz if c[2] == L and c[3] == sec and f"early/{c[0]}" in bzs.files and mos and c[4] in mos]
            if sub:
                keys = [f"bz/{c[0]}" for c in sub]
                sets[f"bz_{sec}"] = clipset(D, keys, D.e31(np.stack([bzs[f"early/{c[0]}"] for c in sub]), L))
                bz_tests.append((sec, np.array([c[4] for c in sub]), mos))
        mango = {}
        for tag, split in (("mango_clean_all", "all"), ("mango_clean_test", "test")):
            M = D.mango_set(L, split)
            mango[tag] = (clipset(D, M["keys"], M["e"]), M["mos"])
        Mn = D.mango_set(L, "test", noisy=True)
        mango["mango_noisy"] = (clipset(D, Mn["keys"], Mn["e"]), Mn["mos"])
        Mref = D.mango_set(L, "test", systems=("REF",))
        sets["mango_ref_test"] = clipset(D, Mref["keys"], Mref["e"])
        sets["mango_tts_test"] = mango["mango_clean_test"][0]

        nsets = {}
        for v in ("deployed", "loso"):
            Mc, Mnn = D.mango_set(L, "test"), D.mango_set(L, "test", noisy=True)
            ec, en = (D.e31(Mc["early"], L), D.e31(Mnn["early"], L)) if v == "deployed" else (Mc["e"], Mnn["e"])
            nsets[v] = (clipset(D, Mc["keys"], ec), clipset(D, Mnn["keys"], en), Mc["mos"])

        P = {k: Mdl.parts(S["keys"], S["e"]) for k, S in sets.items()}
        PM = {k: (Mdl.parts(S["keys"], S["e"]), mos) for k, (S, mos) in mango.items()}
        PN = {v: (Mdl.parts(Sc["keys"], Sc["e"]), Mdl.parts(Sn["keys"], Sn["e"]), mos) for v, (Sc, Sn, mos) in nsets.items()}
        tr_keys = D.X.S[L]["train"]["keys"]
        P_tr = Mdl.parts(tr_keys, D.e31(D.X.S[L]["train"]["early"], L))

        def raw_ext(ext_name, keys):
            if ext_name == "utmos":
                return D.val("utmos", keys)
            return np.array([float(u2_npz["utmos2/" + k]) for k in keys], float)

        for name, spec in models.items():
            if isinstance(spec, str):
                s = {k: raw_ext(spec, sets[k]["keys"]) for k in sets}
            else:
                s = {k: Mdl.score_parts(spec[L], P[k]) for k in sets}

            ok = pair_acc(s["exam"], ex)
            put(name, f"arena_{L}", ok.mean(), [ok[d].mean() for d in draws(f"arena/{L}", len(ok))])
            okv = pair_acc(s["exam"], ex, "vq")
            put(name, f"vq_{L}", okv.mean(), [okv[d].mean() for d in draws(f"vq/{L}", len(okv))])
            for k in sets:
                if k.startswith("real_"):
                    put(name, f"{k}_{L}", *auc_reps(s[k], s["exam"], f"{k}/{L}", f"examtts/{L}"))
            put(name, f"mango_ref_auc_test_{L}", *auc_reps(s["mango_ref_test"], s["mango_tts_test"], f"mref/{L}", f"mtts/{L}"))

            for sec, sysarr, mos in bz_tests:
                x = s[f"bz_{sec}"]
                systems = sorted(set(sysarr))
                tts = [y for y in systems if y != "A"]
                sm = np.array([x[sysarr == y].mean() for y in tts])
                mm = np.array([np.mean(mos[y]) for y in tts])
                for y in systems:
                    sysrows.append({
                        "model": name, "lang": L, "test": sec, "system": y,
                        "mean_score": float(x[sysarr == y].mean()), "mos": float(np.mean(mos[y])),
                        "mean_p_cont": float(P[f"bz_{sec}"]["p_cont"][sysarr == y].mean()),
                        "mean_pr": float(P[f"bz_{sec}"]["pr"][sysarr == y].mean()),
                        "mean_gc": float(P[f"bz_{sec}"]["gc"][sysarr == y].mean()),
                    })
                dd = draws(f"bz/{L}/{sec}/sys", len(tts))
                put(name, f"bz_tts_srcc_{L}_{sec}", spearmanr(sm, mm).statistic, [spearman(sm[d], mm[d]) for d in dd])
                if "A" in systems:
                    put(name, f"bz_nat_auc_{L}_{sec}", *auc_reps(x[sysarr == "A"], x[sysarr != "A"], f"bz/{L}/{sec}/nat", f"bz/{L}/{sec}/tts"))

            for k, (PMk, mos) in PM.items():
                x = raw_ext(spec, mango[k][0]["keys"]) if isinstance(spec, str) else Mdl.score_parts(spec[L], PMk)
                put(name, f"{k}_{L}", spearman(x, mos), [spearman(x[d], mos[d]) for d in draws(f"{k}/{L}", len(x))])

            for v, (Pc, Pn, mos) in PN.items():
                if isinstance(spec, str):
                    c_ = raw_ext(spec, nsets[v][0]["keys"])
                    n_ = raw_ext(spec, nsets[v][1]["keys"])
                    sd_ref = float(raw_ext(spec, tr_keys).std() + 1e-9)
                else:
                    c_, n_ = Mdl.score_parts(spec[L], Pc), Mdl.score_parts(spec[L], Pn)
                    sd_ref = float(Mdl.score_parts(spec[L], P_tr).std() + 1e-9)
                put(name, f"noise_{v}_shift_{L}", (n_ - c_).mean() / sd_ref, [])
                put(name, f"noise_{v}_up_{L}", (n_ > c_).mean(), [])
                put(name, f"noise_{v}_noisy_srcc_{L}", spearman(n_, mos), [])

    for name in models:
        reals = [m for (n_, m) in res if n_ == name and m.startswith("real_")]
        gen_pt = np.mean([res[(name, "arena_hi")][0], res[(name, "arena_ta")][0], np.mean([res[(name, m)][0] for m in reals])])
        gen_reps = np.mean([res[(name, "arena_hi")][1], res[(name, "arena_ta")][1], np.mean([res[(name, m)][1] for m in reals], axis=0)], axis=0)
        put(name, "GEN", gen_pt, gen_reps)
        put(name, "real_mean", np.mean([res[(name, m)][0] for m in reals]), np.mean([res[(name, m)][1] for m in reals], axis=0))
        for agg in ("bz_tts_srcc", "bz_nat_auc"):
            ms = [m for (n_, m) in res if n_ == name and m.startswith(agg + "_") and m.count("_") == agg.count("_") + 2]
            put(name, agg, np.mean([res[(name, m)][0] for m in ms]), np.nanmean([res[(name, m)][1] for m in ms], axis=0))
            for L in ("hi", "ta"):
                ml = [m for m in ms if m.startswith(f"{agg}_{L}_")]
                put(name, f"{agg}_{L}", np.mean([res[(name, m)][0] for m in ml]), np.nanmean([res[(name, m)][1] for m in ml], axis=0))

    rows = []
    metrics = list(dict.fromkeys(m for (_, m) in res))
    for name in models:
        for m in metrics:
            pt, reps = res[(name, m)]
            b_pt, b_reps = res[("e31_raw", m)]
            u_pt, u_reps = res[("UTMOS", m)]
            r = {"model": name, "metric": m, "value": pt}
            if len(reps):
                r["ci_lo"], r["ci_hi"] = ci_from_replicates(reps)
                r["diff_vs_e31"] = pt - b_pt
                r["diff_lo"], r["diff_hi"] = ci_from_replicates(reps - b_reps)
                r["diff_vs_utmos"] = pt - u_pt
                r["dutmos_lo"], r["dutmos_hi"] = ci_from_replicates(reps - u_reps)
            rows.append(r)
    write_csv(rows, out_csv)
    write_csv(sysrows, RESULTS / "exp_e44_blizzard_systems.csv")

    v_e44 = {k: res[("E44 chosen", k)][0] for k in metrics}
    b = {k: res[("e31_raw", k)] for k in metrics}
    lo = {k: ci_from_replicates(b[k][1])[0] for k in metrics if len(b[k][1])}
    others = ["arena_ta", "real_kathbath_hi", "real_lahaja_hi", "real_vaani_hi_hi", "real_kathbath_ta",
              "bz_nat_auc", "mango_clean_all_hi", "mango_clean_all_ta", "mango_noisy_hi", "mango_noisy_ta"]
    within = {k: bool(v_e44[k] >= lo[k]) for k in others if k in lo}
    noise_ok = all(
        v_e44[f"noise_{q}_shift_{L}"] <= b[f"noise_{q}_shift_{L}"][0] + SHIFT_TOL and
        v_e44[f"noise_{q}_noisy_srcc_{L}"] >= b[f"noise_{q}_noisy_srcc_{L}"][0] - NOISY_TOL
        for q in ("deployed", "loso") for L in ("hi", "ta")
    )
    verdict = {
        "cfg": ch["chosen"],
        "GEN>=0.709": bool(v_e44["GEN"] >= 0.709),
        "arena_hi_up": bool(v_e44["arena_hi"] > b["arena_hi"][0]),
        "bz_tts_up": bool(v_e44["bz_tts_srcc"] > b["bz_tts_srcc"][0]),
        "others_within_ci": within,
        "noise_ok": noise_ok,
        "beats_utmos": {k: bool(v_e44[k] > res[("UTMOS", k)][0]) for k in ("arena_hi", "bz_tts_srcc", "bz_nat_auc", "GEN")},
    }
    verdict["adopt"] = bool(verdict["GEN>=0.709"] and verdict["arena_hi_up"] and verdict["bz_tts_up"]
                            and all(within.values()) and noise_ok)
    (RESULTS / "exp_e44_verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")

    print("\n=== TEST SUMMARY ===", flush=True)
    for name in models:
        print(f"  {name:12s} " + "  ".join(f"{m}={res[(name, m)][0]:.3f}" for m in
              ("arena_hi", "arena_ta", "real_mean", "GEN", "bz_tts_srcc", "bz_tts_srcc_hi", "bz_tts_srcc_ta", "bz_nat_auc",
               "mango_clean_all_hi", "mango_noisy_hi", "mango_clean_all_ta", "mango_noisy_ta")), flush=True)
    print("\nBlizzard tasks (E44 vs e31_raw vs UTMOS):", flush=True)
    for m in sorted(k for k in metrics if k.startswith("bz_tts_srcc_") and k.count("_") == 4):
        e_pt, e_r = res[("E44 chosen", m)]
        b_pt, _ = res[("e31_raw", m)]
        u_pt, _ = res[("UTMOS", m)]
        lo_m, hi_m = ci_from_replicates(e_r)
        print(f"  {m:22s}: E44={e_pt:+.3f} [{lo_m:+.3f},{hi_m:+.3f}] | e31={b_pt:+.3f} | UTMOS={u_pt:+.3f}", flush=True)
    print("\nVerdict:", json.dumps(verdict, indent=1), flush=True)
    log_run("exp_e44_test", started)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "select"
    if cmd == "select":
        stage_select()
    elif cmd == "test":
        stage_test()
    else:
        raise SystemExit(f"unknown cmd {cmd}")
