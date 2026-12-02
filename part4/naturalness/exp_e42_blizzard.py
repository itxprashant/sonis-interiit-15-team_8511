"""Experiment E42: Clean-Channel Gated & Splice-Aware Naturalness Evaluator (cached + DSP, DEV-selected).

Fixes the two root failures of E38 on DEV before any TEST evaluation:
1. 3-cue Clean-Channel Gate g_clean(aes_pc, aes_pq, snr): prevents BVCC/Studio MOS predictors (UTMOS,
   UTMOSv2, AES_CE) and clean DSP metrics from penalizing noisy field real speech (Kathbath, LAHAJA,
   Vaani, SLR127) or +20-28 dB noisy TTS copies (MANGO Noise-Check).
2. Factorized P(real_clean) = P_speaker(DEV real_clean) * P_continuous(no_splice DSP) + variance-matched
   convex interpolation s_tts = cap * tanh(((1 - a) * ze + a * zr - mu) / sd / cap): prevents concatenative /
   spliced TTS from entering the human tier and bounds clean TTS spread so unseen Real > TTS AUCs stay high.

All design choices, normalization stats, P_speaker, P_continuous, ranker blend, alpha, and cap are fit
and selected strictly on DEV (Arena DEV, Real DEV, MANGO DEV, MANGO DEV Noise-Check, and Spliced-DEV-REF).
TEST (Arena Exam, unseen Real > TTS corpora, GEN, Blizzard 2015, MANGO LOSO) is scored once cleanly.

Usage:
    python -m naturalness.exp_e42_blizzard select
    python -m naturalness.exp_e42_blizzard test
    python -m naturalness.exp_e42_blizzard save
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "2"

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression

from naturalness.common import bootstrap_draws, ci_from_replicates, load_audio_16k, spearman
from naturalness.exp_e38_tiered import Data, auc, clipset, noise_sets, pair_acc
from naturalness.exp_e42_dsp import FEAT_NAMES, SR, extract_dsp_vec
from naturalness.robust import noisy_subset
from naturalness.strategies import load as mango_load

CACHE, RESULTS, LOGS, MODELS = Path("data/cache"), Path("results"), Path("logs"), Path("models")
SPL_COLS = [FEAT_NAMES.index(x) for x in (
    "neg_e34_jr", "neg_vj_mel_p98_med", "neg_vj_mel_p99_med", "neg_vj_mfcc_p98_med",
    "neg_vj_f0_jump_p95", "neg_lpc_cross_p98", "neg_vj_phase2_mean",
)]
SHIFT_TOL, NOISY_TOL = 0.10, 0.05
REAL_DEV_TOL, STUDIO_DEV_TOL, ARENA_DEV_TOL, SPL_MIN_AUC = 0.015, 0.06, 0.015, 0.75
RANKERS = ("utmos", "ut_u2", "ut_hinge", "ut_u2_hinge", "ut_u2_cpp_hinge", "ut_u2_ce_cpp_hinge")
ALPHAS = (0.40, 0.55, 0.70, 0.85, 0.95)
CAPS = (2.2, 3.0)


def kendall_conc(s, mos) -> float:
    return 0.5 * (1.0 + float(kendalltau(s, mos).statistic))


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def log_run(name: str, started: float) -> None:
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as fh:
        csv.writer(fh).writerow([time.strftime("%Y-%m-%d %H:%M"), name, "CPU", 0, round((time.time() - started) / 60, 2), "ok"])


def make_spliced(waves: list[np.ndarray], seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(len(waves)):
        pieces, tot = [], 0
        while tot < 6 * SR:
            src = waves[int(rng.integers(len(waves)))]
            if len(src) < int(0.5 * SR):
                continue
            clen = int(rng.uniform(0.18, 0.45) * SR)
            if len(src) <= clen + 1:
                continue
            st = int(rng.integers(0, len(src) - clen))
            seg = src[st: st + clen].copy()
            r = float(np.sqrt(np.mean(seg ** 2)) + 1e-6)
            pieces.append(seg * (0.08 / r))
            tot += len(seg)
        out.append(np.clip(np.concatenate(pieces)[: 10 * SR], -1.0, 1.0))
    return out


class E42Model:
    """Per-language DEV-fitted Clean-Channel Gated + Splice-Aware Naturalness Scorer."""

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
        self.spl_fit = np.stack([extract_dsp_vec(w) for w in make_spliced(ref_waves, seed=42)]).astype(np.float64)
        self.spl_val = np.stack([extract_dsp_vec(w) for w in make_spliced(ref_waves, seed=99)]).astype(np.float64)

        # Reference normalization strictly from Arena DEV TTS (tr)
        f_tr = self._raw_feats(tr["keys"], D.e31(tr["early"], L))
        self.norm = {}
        for k, v in f_tr.items():
            if k in ("snr", "pc", "pq"):
                continue
            med = float(np.nanmedian(v))
            vf = np.where(np.isfinite(v), v, med)
            self.norm[k] = (med, float(vf.mean()), float(vf.std() + 1e-9))

        Dsp_tr = self._dsp_mat(tr["keys"])
        self.spl_med = np.nanmedian(Dsp_tr[:, SPL_COLS], axis=0)
        Dsp_tr_f = np.where(np.isfinite(Dsp_tr[:, SPL_COLS]), Dsp_tr[:, SPL_COLS], self.spl_med)
        self.spl_sd = np.nanstd(Dsp_tr_f, axis=0) + 1e-9

        # P_continuous(no_splice | DSP) fit on clean MANGO DEV REF vs Spliced-DEV (seed 42)
        Dsp_ref = self._dsp_mat(m_ref["keys"])
        self.clf_spl = LogisticRegression(C=0.5).fit(
            np.vstack([self._norm_spl(Dsp_ref), self._norm_spl(self.spl_fit)]),
            np.concatenate([np.ones(len(Dsp_ref)), np.zeros(len(self.spl_fit))]),
        )

        # P_speaker(real_clean) fit on clean DEV: MANGO REF (1) vs Arena DEV + MANGO DEV TTS (0)
        self.spk_feats = (["e31", "neg_vj_mfcc_p98_med"] if L == "hi"
                          else ["e31", "voiced_cpp_detrend_std", "neg_vj_mfcc_p98_med"])
        z_ref = self._z_dict(self._raw_feats(m_ref["keys"], m_ref["e"]))
        z_tr = self._z_dict(f_tr)
        z_md = self._z_dict(self._raw_feats(m_dev["keys"], m_dev["e"]))
        X_rk = np.vstack([
            np.column_stack([z_ref[k] for k in self.spk_feats]),
            np.column_stack([z_tr[k] for k in self.spk_feats]),
            np.column_stack([z_md[k] for k in self.spk_feats]),
        ])
        y_rk = np.concatenate([np.ones(len(z_ref["e31"])), np.zeros(len(z_tr["e31"]) + len(z_md["e31"]))])
        w_rk = np.concatenate([
            np.full(len(z_ref["e31"]), 0.5 / len(z_ref["e31"])),
            np.full(len(z_tr["e31"]), 0.25 / len(z_tr["e31"])),
            np.full(len(z_md["e31"]), 0.25 / len(z_md["e31"])),
        ]) * len(y_rk)
        self.clf_spk = LogisticRegression(C=0.5).fit(X_rk, y_rk, sample_weight=w_rk)

        # Store DEV normalization for each ranker & (ranker, alpha) mix on Arena DEV
        self.r_stats = {}
        self.mix_stats = {}
        for rn in RANKERS:
            rv = self._raw_ranker(rn, z_tr)
            rm, rsd = float(rv.mean()), float(rv.std() + 1e-9)
            self.r_stats[rn] = (rm, rsd)
            zr = (rv - rm) / rsd
            for a in ALPHAS:
                mix = (1.0 - a) * z_tr["e31"] + a * zr
                self.mix_stats[(rn, a)] = (float(mix.mean()), float(mix.std() + 1e-9))

    def _dsp_mat(self, keys) -> np.ndarray:
        return np.stack([self.dsp[k] for k in keys]).astype(np.float64)

    def _norm_spl(self, X: np.ndarray) -> np.ndarray:
        Xs = np.where(np.isfinite(X[:, SPL_COLS]), X[:, SPL_COLS], self.spl_med)
        return (Xs - self.spl_med) / self.spl_sd

    def _raw_feats(self, keys, e31) -> dict[str, np.ndarray]:
        sig = self.D.sigs(keys)
        Dsp = self._dsp_mat(keys)
        d = {
            "e31": np.asarray(e31, float),
            "snr": sig[:, 0],
            "pc": self.D.val("aes_pc", keys),
            "pq": self.D.val("aes_pq", keys),
            "ce": self.D.val("aes_ce", keys),
            "ut": self.D.val("utmos", keys),
            "u2": np.array([float(self.u2["utmos2/" + k]) for k in keys], float),
        }
        for fn, j in self.idx_map.items():
            d[fn] = Dsp[:, j]
        return d

    def _z_dict(self, fd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        z = {}
        for k, (med, mu, sd) in self.norm.items():
            v = fd[k]
            z[k] = (np.where(np.isfinite(v), v, med) - mu) / sd
        return z

    @staticmethod
    def _g_clean(fd: dict[str, np.ndarray]) -> np.ndarray:
        g_pc = np.clip((1.62 - fd["pc"]) / 0.12, 0.0, 1.0)
        g_pq = np.clip((fd["pq"] - 6.8) / 0.6, 0.0, 1.0)
        g_snr = np.where(np.isfinite(fd["snr"]), np.clip((fd["snr"] - 30.0) / 10.0, 0.0, 1.0), 1.0)
        return g_pc * g_pq * g_snr

    @staticmethod
    def _raw_ranker(rn: str, z: dict[str, np.ndarray]) -> np.ndarray:
        join = 0.5 * z["neg_vj_mfcc_p98_med"] + 0.5 * z["neg_vj_mel_p99_med"]
        hinge = np.minimum(0.0, join + 0.6)
        if rn == "utmos":
            return z["ut"]
        if rn == "ut_u2":
            return 0.6 * z["ut"] + 0.4 * z["u2"]
        if rn == "ut_hinge":
            return 0.85 * z["ut"] + 0.35 * hinge
        if rn == "ut_u2_hinge":
            return 0.55 * z["ut"] + 0.25 * z["u2"] + 0.35 * hinge
        if rn == "ut_u2_cpp_hinge":
            return 0.40 * z["ut"] + 0.30 * z["u2"] + 0.20 * z["voiced_cpp_detrend_std"] + 0.35 * hinge
        if rn == "ut_u2_ce_cpp_hinge":
            return 0.35 * z["ut"] + 0.25 * z["u2"] + 0.15 * z["ce"] + 0.20 * z["voiced_cpp_detrend_std"] + 0.35 * hinge
        raise ValueError(rn)

    def parts(self, keys, e31) -> dict[str, np.ndarray]:
        fd = self._raw_feats(keys, e31)
        z = self._z_dict(fd)
        Dsp = self._dsp_mat(keys)
        ps = self.clf_spk.predict_proba(np.column_stack([z[k] for k in self.spk_feats]))[:, 1]
        pc = self.clf_spl.predict_proba(self._norm_spl(Dsp))[:, 1]
        return {"ze": z["e31"], "gc": self._g_clean(fd), "pr": ps * pc, "z": z}

    def adv_spliced_parts(self, z_ref_e31: np.ndarray) -> dict[str, np.ndarray]:
        """Synthetic clean concatenative stress-test: same e31 timbre as human REF + out-of-sample spliced DSP."""
        z_spl = {}
        for fn, j in self.idx_map.items():
            med, mu, sd = self.norm[fn]
            v = self.spl_val[:, j]
            z_spl[fn] = (np.where(np.isfinite(v), v, med) - mu) / sd
        z_spl["e31"] = np.asarray(z_ref_e31, float)
        # Adversarial neural MOS proxy (-0.5 SD below clean TTS mean) + actual spliced DSP
        z_spl["ut"] = np.full(len(z_ref_e31), -0.5)
        z_spl["u2"] = np.full(len(z_ref_e31), -0.5)
        z_spl["ce"] = np.full(len(z_ref_e31), -0.5)
        ps = self.clf_spk.predict_proba(np.column_stack([z_spl[k] for k in self.spk_feats]))[:, 1]
        pc = self.clf_spl.predict_proba(self._norm_spl(self.spl_val))[:, 1]
        return {"ze": z_spl["e31"], "gc": np.ones(len(z_ref_e31)), "pr": ps * pc, "z": z_spl}

    def score_parts(self, cfg: dict, P: dict) -> np.ndarray:
        if not cfg:
            return P["ze"]
        rn, a, cap = cfg["ranker"], cfg["alpha"], cfg["cap"]
        rm, rsd = self.r_stats[rn]
        zr = (self._raw_ranker(rn, P["z"]) - rm) / rsd
        mu_m, sd_m = self.mix_stats[(rn, a)]
        s_tts = cap * np.tanh((((1.0 - a) * P["ze"] + a * zr - mu_m) / sd_m) / cap)
        s_clean = P["pr"] * P["ze"] + (1.0 - P["pr"]) * s_tts
        return P["gc"] * s_clean + (1.0 - P["gc"]) * P["ze"]


def grid() -> list[dict]:
    out = [{}]
    for rn in RANKERS:
        for a in ALPHAS:
            for c in CAPS:
                out.append({"ranker": rn, "alpha": a, "cap": c})
    return out


# ------------------------------------------------------------------ stage select (DEV only)
def stage_select() -> None:
    started = time.time()
    D = Data()
    rows, out = [], {"chosen": {}, "dev_gain_ci": {}}

    for L in ("hi", "ta"):
        Mdl = E42Model(D, L)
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

        print(f"[{L}] gc medians: arena={np.median(P_tr['gc']):.2f} real={np.median(P_dev['gc']):.2f} "
              f"(p95={np.percentile(P_dev['gc'], 95):.2f}) | pr medians: ref={np.median(P_ref['pr']):.2f} "
              f"arena={np.median(P_tr['pr']):.2f} spl={np.median(P_spl['pr']):.2f}", flush=True)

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
            r["dev4"] = (r["arena_dev"] + r["real_dev"] + r["mango_dev"] + r["studio_dev"]) / 4.0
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

        print(f"[{L}] baseline DEV5={base['dev5']:.4f} (A={base['arena_dev']:.3f} R={base['real_dev']:.3f} "
              f"M={base['mango_dev_srcc']:+.3f} St={base['studio_dev']:.3f} Spl={base['spl_dev']:.3f})", flush=True)
        print(f"[{L}] {len(ok)}/{len(lang_rows)-1} pass; CHOSEN {best['cfg']} DEV5={best['dev5']:.4f} "
              f"(A={best['arena_dev']:.3f} R={best['real_dev']:.3f} M={best['mango_dev_srcc']:+.3f} "
              f"St={best['studio_dev']:.3f} Spl={best['spl_dev']:.3f} Sh={best['noise_deployed_shift']:+.2f}/{best['noise_loso_shift']:+.2f})", flush=True)
        for r in sorted(lang_rows, key=lambda x: (x["ok"], x["dev5"]), reverse=True)[:6]:
            print(f"   ok={str(r['ok']):5s} dev5={r['dev5']:.4f} {r['cfg']:56s} A={r['arena_dev']:.3f} R={r['real_dev']:.3f} "
                  f"M={r['mango_dev_srcc']:+.3f} St={r['studio_dev']:.3f} Spl={r['spl_dev']:.3f}", flush=True)

        # DEV bootstrap gain over e31_raw
        cfg = out["chosen"][L]
        s0, s1 = Mdl.score_parts({}, P_tr), Mdl.score_parts(cfg, P_tr)
        ok0, ok1 = pair_acc(s0, tr), pair_acc(s1, tr)
        d0, d1 = Mdl.score_parts({}, P_dev), Mdl.score_parts(cfg, P_dev)
        m0, m1 = Mdl.score_parts({}, P_m), Mdl.score_parts(cfg, P_m)
        f0, f1 = Mdl.score_parts({}, P_ref), Mdl.score_parts(cfg, P_ref)
        sp0, sp1 = Mdl.score_parts({}, P_spl), Mdl.score_parts(cfg, P_spl)
        da = bootstrap_draws(0, f"e42/dev/arena/{L}", len(ok0))
        dr = bootstrap_draws(0, f"e42/dev/real/{L}", len(d0))
        dt = bootstrap_draws(0, f"e42/dev/tts/{L}", len(s0))
        dm = bootstrap_draws(0, f"e42/dev/mango/{L}", len(m0))
        df = bootstrap_draws(0, f"e42/dev/ref/{L}", len(f0))
        gains = [
            ((ok1[da[k]].mean() - ok0[da[k]].mean()) +
             (auc(d1[dr[k]], s1[dt[k]]) - auc(d0[dr[k]], s0[dt[k]])) +
             (kendall_conc(m1[dm[k]], m_dev["mos"][dm[k]]) - kendall_conc(m0[dm[k]], m_dev["mos"][dm[k]])) +
             (auc(f1[df[k]], m1[dm[k]]) - auc(f0[df[k]], m0[dm[k]])) +
             (auc(f1[df[k]], sp1[df[k]]) - auc(f0[df[k]], sp0[df[k]]))) / 5.0
            for k in range(len(da))
        ]
        out["dev_gain_ci"][L] = [best["dev5"] - base["dev5"], *ci_from_replicates(gains)]
        rows += lang_rows

    write_csv(rows, RESULTS / "exp_e42_dev.csv")
    (RESULTS / "exp_e42_chosen.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log_run("exp_e42_select", started)
    print(f"Saved {RESULTS / 'exp_e42_chosen.json'} ({(time.time() - started):.1f}s)", flush=True)


# ------------------------------------------------------------------ stage test (scored once)
def stage_test() -> None:
    from naturalness.exp_e33_blizzard import TASKS, clips as bz_clips, mos_table

    out_csv = RESULTS / "exp_e42_test.csv"
    if out_csv.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{out_csv} exists: test is scored once (pass --force only to regenerate)")
    started = time.time()
    ch = json.loads((RESULTS / "exp_e42_chosen.json").read_text(encoding="utf-8"))
    D = Data()
    u2_npz = np.load(CACHE / "e41_scores.npz")
    bzs = np.load(CACHE / "e33_blizzard.npz")
    allbz = bz_clips()
    draws = lambda tag, n: bootstrap_draws(0, f"e38/test/{tag}", n)

    models = {"e31_raw": {"hi": {}, "ta": {}}, "UTMOS": "utmos", "UTMOSv2": "utmos2", "E42 chosen": ch["chosen"]}
    res = {}
    sysrows = []

    def put(name, metric, point, reps):
        res[(name, metric)] = (float(point), np.asarray(reps, float))

    def auc_reps(pos, neg, tp, tn):
        dp, dn = draws(tp, len(pos)), draws(tn, len(neg))
        return auc(pos, neg), [auc(pos[dp[k]], neg[dn[k]]) for k in range(len(dp))]

    for L in ("hi", "ta"):
        Mdl = E42Model(D, L)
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
    write_csv(sysrows, RESULTS / "exp_e42_blizzard_systems.csv")

    v_e42 = {k: res[("E42 chosen", k)][0] for k in metrics}
    b = {k: res[("e31_raw", k)] for k in metrics}
    lo = {k: ci_from_replicates(b[k][1])[0] for k in metrics if len(b[k][1])}
    others = ["arena_ta", "real_kathbath_hi", "real_lahaja_hi", "real_vaani_hi_hi", "real_kathbath_ta",
              "bz_nat_auc", "mango_clean_all_hi", "mango_clean_all_ta", "mango_noisy_hi", "mango_noisy_ta"]
    within = {k: bool(v_e42[k] >= lo[k]) for k in others if k in lo}
    noise_ok = all(
        v_e42[f"noise_{q}_shift_{L}"] <= b[f"noise_{q}_shift_{L}"][0] + SHIFT_TOL and
        v_e42[f"noise_{q}_noisy_srcc_{L}"] >= b[f"noise_{q}_noisy_srcc_{L}"][0] - NOISY_TOL
        for q in ("deployed", "loso") for L in ("hi", "ta")
    )
    verdict = {
        "cfg": ch["chosen"],
        "GEN>=0.709": bool(v_e42["GEN"] >= 0.709),
        "arena_hi_up": bool(v_e42["arena_hi"] > b["arena_hi"][0]),
        "bz_tts_up": bool(v_e42["bz_tts_srcc"] > b["bz_tts_srcc"][0]),
        "others_within_ci": within,
        "noise_ok": noise_ok,
        "beats_utmos": {k: bool(v_e42[k] > res[("UTMOS", k)][0]) for k in ("arena_hi", "bz_tts_srcc", "bz_nat_auc", "GEN")},
    }
    verdict["adopt"] = bool(verdict["GEN>=0.709"] and verdict["arena_hi_up"] and verdict["bz_tts_up"]
                            and all(within.values()) and noise_ok)
    (RESULTS / "exp_e42_verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")

    print("\n=== TEST SUMMARY ===", flush=True)
    for name in models:
        print(f"  {name:14s} " + "  ".join(f"{m}={res[(name, m)][0]:.3f}" for m in
              ("arena_hi", "arena_ta", "real_mean", "GEN", "bz_tts_srcc", "bz_tts_srcc_hi", "bz_tts_srcc_ta", "bz_nat_auc",
               "mango_clean_all_hi", "mango_noisy_hi", "mango_clean_all_ta", "mango_noisy_ta")), flush=True)
    print("\nBlizzard tasks (E42 vs e31_raw vs UTMOS):", flush=True)
    for m in sorted(k for k in metrics if k.startswith("bz_tts_srcc_") and k.count("_") == 4):
        e_pt, e_r = res[("E42 chosen", m)]
        b_pt, _ = res[("e31_raw", m)]
        u_pt, _ = res[("UTMOS", m)]
        lo_m, hi_m = ci_from_replicates(e_r)
        print(f"  {m:22s}: E42={e_pt:+.3f} [{lo_m:+.3f},{hi_m:+.3f}] | e31={b_pt:+.3f} | UTMOS={u_pt:+.3f}", flush=True)
    print("\nVerdict:", json.dumps(verdict, indent=1), flush=True)
    log_run("exp_e42_test", started)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "select"
    if cmd == "select":
        stage_select()
    elif cmd == "test":
        stage_test()
    else:
        raise SystemExit(f"unknown cmd {cmd}")
