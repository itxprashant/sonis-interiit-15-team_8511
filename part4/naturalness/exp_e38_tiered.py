"""Experiment E38: tiered (hierarchical) fusion -- e31_raw decides how real a clip is, a separate ranker orders
clips inside the TTS tier.

Why (E31-E36, reports/TTS system ranking metrics.md recommendation 3): e31_raw separates real speech from TTS well
(unseen real-vs-TTS AUC 0.82-0.95) but orders TTS systems poorly (Blizzard 2015 TTS-only Spearman -0.28); UTMOS
orders Blizzard TTS well (+0.43) but rates phone-recorded real speech far below TTS (AUC 0.05-0.24). Additive blends
(E20, E26, E32, E34) inherit e31_raw's TTS ordering or damage real-vs-TTS. Here the ranker only acts inside the TTS
tier, so real clips are protected by construction.

Score (per language L; z-scales from the DEV arena training-shard TTS clips of L):
    ze   = z(e31_raw)                                      e31_raw's score (deployed model; MANGO: leave-one-system-out)
    p    = sigmoid((ze - tau) / T)                         P(real): class-balanced logistic fit of raw real dev speech (1)
                                                           vs DEV arena TTS (0) on ze
    zr   = z(ranker)                                       within-TTS ranker; missing values -> DEV median
    g    = clip((SNR_dB - 25) / 15, 0, 1)                  E9's SNR gate, constants not tuned (gate "none": g = 1)
    zr^  = a + b * ze                                      fallback where the ranker cannot be trusted (noisy audio): ze
                                                           mapped to the ranker's mean / SD on MANGO DEV TTS clips, so
                                                           switching ranker -> fallback does not move clips on average
                                                           (gate "snr"); gate "snr0": zr^ = 0, i.e. noisy clips fall back
                                                           to e31_raw itself (the task's form ze + lam (1 - p) g zr)
    s    = ze + R * p + lam * (1 - p) * [g * zr + (1 - g) * zr^]
  R lifts the real tier above the TTS tier; lam sets how strongly the ranker orders the TTS tier (large lam: the ranker
  decides, i.e. the mixture p * R + (1 - p) * r_TTS). lam = 0 gives e31_raw exactly (s is then monotone in ze).

PROTOCOL (fixed after the DEV screen, before any selection or test number):
  DEV per language = mean of four components
      arena_dev   pair accuracy on the SpeechArena TRAINING shards (E19; 250 single-winner pairs; nothing here was
                  trained on them)
      real_dev    AUC(raw real dev speech > DEV arena TTS) (E26 dev sets: Vaani/LAHAJA/Kathbath speakers disjoint from
                  the test, SLR127 Tamil)
      mango_dev   (1 + Kendall tau_b) / 2 of score vs listener MOS over MANGO FS2/VITS/ST2 clips of the 60 sentences per
                  language that are NOT in the noisy subset (older-TTS axis); e31 part = leave-one-system-out predictions
      studio_dev  AUC(MANGO studio REF > MANGO FS2/VITS/ST2) on the same 60 sentences (clean studio real speech vs older
                  TTS; REF scored by leave-sentence-out folds) -- the DEV analogue of Blizzard natural > TTS. Added after a
                  DEV check showed Hindi studio REF gets P(real) ~ 0.2 (the real tier is calibrated on phone speech).
  The four components mirror the target rows (Hindi arena, Blizzard TTS ranking, Blizzard natural > TTS, real > TTS).
  Grid per language: ranker in {utmos, aes_ce, mix = z-mean of utmos and aes_ce re-standardised, join_r = minus E34
      spectral spike ratio} x lam in {0.5, 1, 2, 4, 8} x R = kappa * lam, kappa in {0, 1.5, 3} x gate in {none, snr,
      snr0} = 180 candidates (Distill-MOS and SQUIM dropped by the screen: below chance on Hindi DEV arena, no test cache).
  Noise gate (E34 rule, before selection; MANGO noise-check TTS clips = 40 noisy-subset sentences x 3 systems, clean vs
      +20-28 dB noise): fail if the mean TTS score shift (in SD of the candidate's own scores over DEV arena TTS)
      exceeds e31_raw's by > 0.10, or the Spearman with MOS on the noisy copies is > 0.05 below e31_raw's. Computed with
      the deployed e31_raw (as E32/E34) and with the leave-one-system-out e31_raw; a candidate must pass both.
  Selection: among survivors with real_dev >= e31_raw's - 0.01, max DEV; keep e31_raw unless DEV >= e31_raw's + 0.01.
  TEST, scored once, for e31_raw, UTMOS, the chosen model and two diagnostics that are never used for adoption: the
      DEV-best tiered candidate per language (same rule without the +0.01 threshold) if it differs, and a structural
      reference fixed here, "tiered UTMOS" = {ranker utmos, lam 8, R 24 (kappa 3), gate snr} in both languages (the
      textbook p * R + (1 - p) * UTMOS form, to show what the structure itself does). Rows: arena exam hi/ta, real vs
      exam TTS AUC (Kathbath-hi, LAHAJA, Vaani, Kathbath-ta), GEN, Blizzard 2015 TTS-system Spearman and natural>TTS AUC
      (means of 6 tests), MANGO held-out clean (all 100 sentences as the table; also the 40 non-DEV sentences) and
      noisy; 95% hash-bootstrap CIs (naturalness/common.py) and paired differences vs e31_raw.
  Adoption: TEST GEN >= 0.709, Hindi arena AND Blizzard TTS ranking above e31_raw, every other row >= the lower end of
      e31_raw's 95% CI, noise check passed.

Stages:
    python -m naturalness.exp_e38_tiered loso           e31_raw MANGO leave-one-system-out predictions (cached features)
    python -m naturalness.exp_e38_tiered screen         DEV screen of each ranker alone / blended (no selection)
    heavy_lock ... .venv_indicf5 ... extract_aes        Audiobox for MANGO DEV-sentence clips (E32 covered only the rest)
    heavy_lock ... .venv ... extract_light              E34 join features for those clips; SNR for Blizzard clips
    python -m naturalness.exp_e38_tiered select         noise gate + DEV grid -> results/exp_e38_dev.csv, _chosen.json
    python -m naturalness.exp_e38_tiered test           TEST once -> results/exp_e38_test.csv
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # cached-feature stages: <= 2 threads
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

CACHE, RESULTS, LOGS, MODELS = Path("data/cache"), Path("results"), Path("logs"), Path("models")
LOSO = CACHE / "e38_mango_loso.npz"


def log(name, started):
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as fh:
        csv.writer(fh).writerow([time.strftime("%Y-%m-%d %H:%M"), name, "CPU", 0, round((time.time() - started) / 60, 2), "ok"])


def write(rows, path):
    RESULTS.mkdir(exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    print(f"-> {path}", flush=True)


# ------------------------------------------------------------------ stage loso (cached features only)
def stage_loso() -> None:
    """Raw joint / per-language head predictions of e31_raw for every MANGO clip, each scored by a model that never
    saw the clip's TTS system (REF/ANC: sentence folds); clean and +20-28 dB noisy copies (noisy subset)."""
    from naturalness import exp_e10_hindi_native as e10
    from naturalness import exp_e15_consensus_bandwidth as e15
    from naturalness.exp_e37_nap_ablation import e31_mutate

    started = time.time()
    d = e10.Data()
    e31_mutate()(d)
    e15.rebuild_pool(d)
    v = {**e10.VARIANTS["V3 pairs + rows"], "drop_hi_anc": True, "ta_native": True}
    empty_x, empty_f = np.zeros((0, 4, d.clean.shape[2])), np.zeros(0, int)
    out, heads = {}, {}
    for name, vv in (("joint", v), ("per", {**v, "per_lang": True, "native_w": e15.NATIVE_W})):
        c, nz, own, xt = e15.run_heads(d, vv, empty_x, empty_f)
        heads[name] = {"clean": c, "noisy": nz, "own": own, "xtts": xt}
        out[f"{name}_clean"], out[f"{name}_noisy"] = c, nz
        print(f"  {name} head done ({time.time() - started:.0f}s)", flush=True)
    out["noisy_idx"] = np.asarray(d.bench.noisy_idx)
    np.savez(LOSO, **out)
    own_lang = np.array([r["lang"] for r in d.bench.own])
    comb = e15.combine(heads["joint"], heads["per"], d.meta["lang"], own_lang)
    for r in d.bench.evaluate_method("e31_raw LOSO", comb["clean"], comb["noisy"], comb["own"]):
        print("  ", r, flush=True)
    log("exp_e38_loso", started)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ stage extract (heavy: run through tools/heavy_lock.py)
EXTRA = CACHE / "e38_extra.npz"  # join/mango_clean/<id>, sig/bz/<key>  (main venv)
AES_STORE = CACHE / "e38_aes_mango.npz"  # aes_{ce,cu,pc,pq}/mango_clean/<id>  (isolated venv)
AES_CROP_S = 10  # as E32


def stage_extract_aes(budget_min: float = 50.0) -> None:
    """Audiobox Aesthetics (4 axes, as E32) for MANGO clean clips that E32 did not cover (the 60 DEV sentences per
    language). Needs the isolated venv: .venv_indicf5/Scripts/python.exe -m naturalness.exp_e38_tiered extract_aes"""
    import torch
    from audiobox_aesthetics.infer import initialize_predictor

    from naturalness.common import load_audio_16k
    from naturalness.strategies import load as mango_load

    started = time.time()
    torch.set_num_threads(6)
    store = dict(np.load(AES_STORE)) if AES_STORE.exists() else {}
    have = set(np.load(CACHE / "e32_predictors.npz").files)
    _, meta = mango_load()
    todo = [r for r in meta["table"] if f"aes_ce/mango_clean/{r['clip_id']}" not in have and f"aes_ce/mango_clean/{r['clip_id']}" not in store]
    print(f"{len(todo)} MANGO clips to score", flush=True)
    aes = initialize_predictor()
    for i, r in enumerate(todo, 1):
        if time.time() - started > budget_min * 60:
            print(f"time budget reached after {i - 1}", flush=True)
            break
        w = load_audio_16k(r["audio_path"])
        x = torch.from_numpy(np.ascontiguousarray(w[: AES_CROP_S * 16000], dtype=np.float32))[None]
        with torch.inference_mode():
            a = aes.forward([{"path": x, "sample_rate": 16000}])[0]
        for name, k in zip(("aes_ce", "aes_cu", "aes_pc", "aes_pq"), ("CE", "CU", "PC", "PQ")):
            store[f"{name}/mango_clean/{r['clip_id']}"] = np.array(float(a[k]))
        if i % 50 == 0 or i == len(todo):
            np.savez(AES_STORE, **store)
            print(f"  {i}/{len(todo)} ({time.time() - started:.0f}s)", flush=True)
    np.savez(AES_STORE, **store)
    log("exp_e38_extract_aes", started)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


def stage_extract_light() -> None:
    """E34 join features for the MANGO clips E34 did not cover, and [SNR, rolloff95] for the Blizzard clips (the only
    set without them; same functions as the arena / real stores). Main venv (librosa + parselmouth)."""
    from naturalness.common import load_audio_16k
    from naturalness.exp_e1_signal_stats import compute_signal_stats
    from naturalness.exp_e33_blizzard import clips as bz_clips
    from naturalness.exp_e34_deconfound import join_feats
    from naturalness.exp_e8_extract_spec_bw import bandwidth_features
    from naturalness.strategies import load as mango_load

    started = time.time()
    store = dict(np.load(EXTRA)) if EXTRA.exists() else {}
    have = set(np.load(JOIN).files)
    _, meta = mango_load()
    todo = [r for r in meta["table"] if f"join/mango_clean/{r['clip_id']}" not in have and f"join/mango_clean/{r['clip_id']}" not in store]
    print(f"{len(todo)} MANGO clips for join features", flush=True)
    for i, r in enumerate(todo, 1):
        store[f"join/mango_clean/{r['clip_id']}"] = join_feats(load_audio_16k(r["audio_path"]))
        if i % 100 == 0:
            np.savez(EXTRA, **store)
            print(f"  join {i}/{len(todo)} ({time.time() - started:.0f}s)", flush=True)
    its = [c for c in bz_clips() if f"sig/bz/{c[0]}" not in store]
    print(f"{len(its)} Blizzard clips for signal stats", flush=True)
    for i, (key, path, *_r) in enumerate(its, 1):
        try:
            w = load_audio_16k(path)
        except Exception as e:
            print(f"  skip {key}: {e}", flush=True)
            continue
        store[f"sig/bz/{key}"] = np.array([compute_signal_stats(w)[0], float(bandwidth_features(w)[0])])
        if i % 200 == 0:
            np.savez(EXTRA, **store)
            print(f"  sig {i}/{len(its)} ({time.time() - started:.0f}s)", flush=True)
    np.savez(EXTRA, **store)
    log("exp_e38_extract_light", started)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ data (cached only)
TTS_SYS = ("FS2", "VITS", "ST2")
JOIN = CACHE / "e34_join.npz"
RANKERS = ("utmos", "aes_ce", "aes_pq", "aes_cu", "aes_pc", "distill_mos", "squim_stoi", "squim_pesq", "squim_sisdr",
           "join_r", "join_f")
SIGN = {"join_r": -1.0, "join_f": -1.0}  # join features: larger = more discontinuity = worse


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def pair_acc(score, A, axis="overall"):
    from naturalness.exp_e19_arena_train import pair_acc as pa
    return pa(score, A, A["pairs"], axis)


def boot_ci(stat, n, tag, reps=1000):
    """95% interval of stat(idx) over the project's hash bootstrap (naturalness/common.py)."""
    from naturalness.common import bootstrap_draws, ci_from_replicates
    return ci_from_replicates([stat(d) for d in bootstrap_draws(0, tag, n, reps)])


class Data:
    """Every clip set of E38 with e31_raw scores (MOS-like scale), ranker values and signal stats, from caches."""

    def __init__(self):
        from naturalness import exp_e32_predictors as e32
        from naturalness.exp_e18_ood import STORE as E18
        from naturalness.exp_e26_combo import DEV_STORE
        from naturalness.robust import noisy_subset
        from naturalness.strategies import load as mango_load

        self.X = X = e32.Sets()  # arena train (DEV) / exam (TEST), raw real dev (DEV) / unseen corpora (TEST)
        self.zs31 = json.loads((MODELS / "naturalness_e31_raw_meta.json").read_text(encoding="utf-8"))["z"]
        self.pred = np.load(e32.STORE)
        self.join = np.load(JOIN)
        # ---- UTMOS (as E34)
        ut = {}
        e20 = np.load(CACHE / "e20_extra.npz")
        for L in ("hi", "ta"):
            for c in X.S[L]["train"]["ids"]:
                ut[f"arena/{c}"] = float(e20[f"utmos/{c}"])
            ex = X.S[L]["exam"]
            for c, v in zip(ex["ids"], ex["ut"]):
                ut[f"arena/{c}"] = float(v)
        for f in (DEV_STORE, E18):
            st = np.load(f)
            for k in st.files:
                if k.startswith("utmos/"):
                    ut["real/" + k[6:]] = float(np.atleast_1d(st[k])[0])
        bz = np.load(CACHE / "e33_blizzard.npz")
        for k in bz.files:
            if k.startswith("utmos/"):
                ut["bz/" + k[6:]] = float(bz[k])
        with open(CACHE / "utmos_mango.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                ut[f"mango_clean/{r['clip_id']}"] = float(r["utmos"])
        un = np.load(CACHE / "utmos_noisy.npz")
        for k in un.files:
            ut["mango_noisy/" + k[6:]] = float(un[k])
        self.ut = ut
        # ---- signal stats [SNR dB (P90-P10 frame energy), rolloff95 Hz]
        sig = {}
        for L in ("hi", "ta"):
            for A in (X.S[L]["train"], X.S[L]["exam"]):
                for c, v in zip(A["ids"], A["sig"]):
                    sig[f"arena/{c}"] = np.asarray(v, float)[:2]
        for f in (DEV_STORE, E18):
            st = np.load(f)
            for k in st.files:
                if k.startswith("sig/"):
                    sig["real/" + k[4:]] = np.asarray(st[k], float)[:2]
        snr, bw = np.load(CACHE / "signal_stats.npz"), np.load(CACHE / "bandwidth_stats.npz")
        for k in snr.files:
            if k.startswith(("hi/", "ta/")):
                sig[f"mango_clean/{k}"] = np.array([float(snr[k][0]), float(bw[k][0])])
            elif k.startswith("noisy/"):
                sig[f"mango_noisy/{k[6:]}"] = np.array([float(snr[k][0]), float(bw[k][0])])
        self.extra = {}
        for f in (EXTRA, AES_STORE):
            if f.exists():
                st = np.load(f)
                self.extra.update({k: np.asarray(st[k]) for k in st.files})
        for k, v in self.extra.items():
            if k.startswith("sig/"):
                sig[k[4:]] = v.astype(float)
        self.sig = sig
        # ---- MANGO: clips, listener MOS, e31_raw leave-one-system-out scores (clean + noisy), deployed features
        data, meta = mango_load()
        self.meta = meta
        ids = [r["clip_id"] for r in meta["table"]]
        self.mango_ids = ids
        self.noisy_idx = noisy_subset(meta)
        noisy_sents = set(meta["sent"][self.noisy_idx])
        self.mango_split = np.array(["test" if s in noisy_sents else "dev" for s in meta["sent"]])
        self.mango_clean_early = data["mms"][:, :4].astype(np.float64)
        en = np.load(CACHE / "early_noisy.npz")
        self.mango_noisy_early = {i: en[f"noisy/{ids[i]}"].astype(np.float64) for i in self.noisy_idx}
        self.loso_clean, self.loso_noisy = self._loso(meta) if LOSO.exists() else (None, None)

    def _loso(self, meta):
        """LOSO head outputs -> e31_raw's combination -> the deployed MOS-like scale (clean-clip z-scales for both
        clean and noisy, so a noise-induced shift is kept). Hindi lacks the 0.1 * D term (as the table's MANGO row)."""
        st = np.load(LOSO)
        lang = meta["lang"]
        out = {"clean": np.full(len(lang), np.nan), "noisy": np.full(len(lang), np.nan)}
        for L in ("hi", "ta"):
            m = lang == L
            z = {}
            for h in ("joint", "per"):
                c = st[f"{h}_clean"]
                mu, sd = c[m].mean(), c[m].std() + 1e-9
                z[h] = {"clean": (c - mu) / sd, "noisy": (st[f"{h}_noisy"] - mu) / sd}
            comb = {k: (z["per"][k] if L == "ta" else z["joint"][k] + 0.5 * z["per"][k]) for k in ("clean", "noisy")}
            mu, sd = comb["clean"][m].mean(), comb["clean"][m].std() + 1e-9
            for k in ("clean", "noisy"):
                out[k][m] = ((comb[k] - mu) / sd * self.zs31[f"mos_{L}"][1] + self.zs31[f"mos_{L}"][0])[m]
        return out["clean"], out["noisy"]

    # ---- lookups
    def val(self, name, keys):
        """Raw ranker values (NaN if missing); join features are sign-flipped so that higher is better."""
        if name == "utmos":
            v = np.array([self.ut.get(k, np.nan) for k in keys])
        elif name in ("join_r", "join_f"):
            j = 0 if name == "join_r" else 1
            f = set(self.join.files)
            v = np.array([float(self.join[f"join/{k}"][j]) if f"join/{k}" in f else
                          float(self.extra[f"join/{k}"][j]) if f"join/{k}" in self.extra else np.nan for k in keys])
        else:
            f = set(self.pred.files)
            v = np.array([float(self.pred[f"{name}/{k}"]) if f"{name}/{k}" in f else
                          float(self.extra[f"{name}/{k}"]) if f"{name}/{k}" in self.extra else np.nan for k in keys])
        return SIGN.get(name, 1.0) * v

    def sigs(self, keys):
        return np.stack([self.sig.get(k, np.array([np.nan, np.nan])) for k in keys])

    def e31(self, E, L):
        return self.X.base(np.asarray(E, np.float64), L)

    def mango_set(self, L, split, noisy=False, systems=TTS_SYS):
        """MANGO clips of language L. split: 'dev' (60 sentences), 'test' (the 40 noisy-subset sentences), 'all'.
        Default TTS-only. Returns dict(keys, e (LOSO, MOS-like), early (deployed features), mos, sys)."""
        meta = self.meta
        m = (meta["lang"] == L) & np.isin(meta["system"], systems)
        if split != "all":
            m &= self.mango_split == split
        idx = np.where(m)[0]
        if noisy:
            idx = np.array([i for i in idx if i in self.mango_noisy_early])
        tag = "mango_noisy" if noisy else "mango_clean"
        keys = [f"{tag}/{self.mango_ids[i]}" for i in idx]
        e = (self.loso_noisy if noisy else self.loso_clean)[idx] if self.loso_clean is not None else None
        early = np.stack([self.mango_noisy_early[i] for i in idx]) if noisy else self.mango_clean_early[idx]
        return {"idx": idx, "keys": keys, "e": e, "early": early, "mos": meta["mos"][idx], "sys": meta["system"][idx]}


# ------------------------------------------------------------------ stage screen (DEV only, nothing selected)
def stage_screen() -> None:
    from naturalness.common import spearman

    started = time.time()
    D = Data()
    rows = []
    for L in ("hi", "ta"):
        tr, dev = D.X.S[L]["train"], D.X.S[L]["dev_real"]
        e_tr, e_dev = D.e31(tr["early"], L), D.e31(dev["early"], L)
        mu, sd = e_tr.mean(), e_tr.std() + 1e-9
        ze_tr, ze_dev = (e_tr - mu) / sd, (e_dev - mu) / sd
        base_ok = pair_acc(ze_tr, tr)
        n = len(base_ok)
        M = D.mango_set(L, "dev")
        ze_m = (M["e"] - mu) / sd

        def z_of(name, keys, ref_keys):
            v, r = D.val(name, keys), D.val(name, ref_keys)
            med, m_, s_ = np.nanmedian(r), np.nanmean(r), np.nanstd(r) + 1e-9
            return (np.where(np.isfinite(v), v, med) - m_) / s_, np.isfinite(v).mean()

        def mango_stat(score, tag):
            ok = np.isfinite(score)
            if ok.mean() < 0.95:
                return float("nan"), float("nan"), float("nan")
            r = spearman(score, M["mos"])
            lo, hi = boot_ci(lambda d: spearman(score[d], M["mos"][d]), len(score), tag)
            return r, lo, hi

        for name in ("e31_raw",) + RANKERS:
            if name == "e31_raw":
                s_tr, s_dev, s_m, cov = ze_tr, ze_dev, ze_m, 1.0
            else:
                s_tr, cov = z_of(name, tr["keys"], tr["keys"])
                s_dev, _ = z_of(name, dev["keys"], tr["keys"])
                s_m, cov_m = z_of(name, M["keys"], tr["keys"])
                if cov_m < 0.95:
                    s_m = np.full(len(M["keys"]), np.nan)
            ok = pair_acc(s_tr, tr)
            lo, hi = boot_ci(lambda d: ok[d].mean(), n, f"e38/screen/arena/{L}")
            dlo, dhi = boot_ci(lambda d: ok[d].mean() - base_ok[d].mean(), n, f"e38/screen/arena/{L}")
            mr, mlo, mhi = mango_stat(s_m, f"e38/screen/mango/{L}")
            rows.append({"lang": L, "signal": name, "coverage_dev": cov, "arena_dev": ok.mean(), "arena_lo": lo, "arena_hi": hi,
                         "arena_minus_e31": ok.mean() - base_ok.mean(), "diff_lo": dlo, "diff_hi": dhi,
                         "arena_vq": pair_acc(s_tr, tr, "vq").mean(), "real_dev_auc": auc(s_dev, s_tr),
                         "mango_dev_srcc": mr, "mango_lo": mlo, "mango_hi": mhi, "n_arena": n, "n_mango": len(M["keys"])})
            print(f"  [{L}] {name:12s} cov {cov:.2f} arena {ok.mean():.3f} [{lo:.3f},{hi:.3f}] d {ok.mean() - base_ok.mean():+.3f} "
                  f"[{dlo:+.3f},{dhi:+.3f}]  real>TTS {rows[-1]['real_dev_auc']:.3f}  mango {mr:.3f} [{mlo:.3f},{mhi:.3f}]", flush=True)
        # within-TTS blends ze + w * zr (what the TTS tier would do)
        for name in ("utmos", "aes_ce", "aes_pq", "distill_mos", "join_r"):
            zr_tr, _ = z_of(name, tr["keys"], tr["keys"])
            zr_m, cov_m = z_of(name, M["keys"], tr["keys"])
            for w in (0.25, 0.5, 1.0, 2.0, 4.0):
                s = ze_tr + w * zr_tr
                ok = pair_acc(s, tr)
                dlo, dhi = boot_ci(lambda d: ok[d].mean() - base_ok[d].mean(), n, f"e38/screen/arena/{L}")
                mr, mlo, mhi = mango_stat(ze_m + w * zr_m if cov_m >= 0.95 else np.full(len(M["keys"]), np.nan), f"e38/screen/mango/{L}")
                rows.append({"lang": L, "signal": f"e31 + {w} * {name}", "arena_dev": ok.mean(), "arena_minus_e31": ok.mean() - base_ok.mean(),
                             "diff_lo": dlo, "diff_hi": dhi, "arena_vq": pair_acc(s, tr, "vq").mean(),
                             "mango_dev_srcc": mr, "mango_lo": mlo, "mango_hi": mhi})
                print(f"  [{L}] e31 + {w:4.2f} * {name:12s} arena {ok.mean():.3f} d {ok.mean() - base_ok.mean():+.3f} [{dlo:+.3f},{dhi:+.3f}]  "
                      f"mango {mr:.3f} [{mlo:.3f},{mhi:.3f}]", flush=True)
    write(rows, RESULTS / "exp_e38_screen.csv")
    log("exp_e38_screen", started)


# ------------------------------------------------------------------ the tiered scorer
GRID_RANKERS = ("utmos", "aes_ce", "mix", "join_r")
GRID_LAMS = (0.5, 1.0, 2.0, 4.0, 8.0)
GRID_KAPPAS = (0.0, 1.5, 3.0)
GRID_GATES = ("none", "snr", "snr0")
SNR_LO, SNR_RANGE = 25.0, 15.0  # E9's SNR gate
MIN_GAIN, REAL_TOL, SHIFT_TOL, NOISY_TOL = 0.01, 0.01, 0.10, 0.05


def grid():
    out = [{}]
    for r in GRID_RANKERS:
        for lam in GRID_LAMS:
            for kappa in GRID_KAPPAS:
                for gate in GRID_GATES:
                    out.append({"ranker": r, "lam": lam, "R": kappa * lam, "gate": gate})
    return out


def fit_logistic(x, y):
    """Class-balanced 1-D logistic regression p = sigmoid(a x + b) (tiny L2 on a). Returns (tau, T) = (-b/a, 1/a)."""
    from scipy.optimize import minimize

    w = np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum())

    def f(t):
        z = t[0] * x + t[1]
        return float((w * (np.logaddexp(0.0, z) - y * z)).sum() + 1e-4 * t[0] ** 2)

    t = minimize(f, np.array([1.0, 0.0]), method="BFGS").x
    return float(-t[1] / t[0]), float(1.0 / t[0])


class Tier:
    """Per-language E38 scorer s = ze + R p + lam (1 - p) [g zr + (1 - g) zr^]; every constant from DEV data."""

    def __init__(self, D: Data, L: str):
        self.D, self.L = D, L
        tr, dev = D.X.S[L]["train"], D.X.S[L]["dev_real"]
        e_tr, e_dev = D.e31(tr["early"], L), D.e31(dev["early"], L)
        self.mu_e, self.sd_e = float(e_tr.mean()), float(e_tr.std() + 1e-9)
        ze_tr, ze_dev = self.ze(e_tr), self.ze(e_dev)
        self.tau, self.T = fit_logistic(np.concatenate([ze_dev, ze_tr]), np.r_[np.ones(len(ze_dev)), np.zeros(len(ze_tr))])
        self.rz = {}
        for r in ("utmos", "aes_ce", "join_r"):
            v = D.val(r, tr["keys"])
            self.rz[r] = (float(np.nanmedian(v)), float(np.nanmean(v)), float(np.nanstd(v) + 1e-9))
        mix = 0.5 * (self._z1("utmos", tr["keys"]) + self._z1("aes_ce", tr["keys"]))
        self.rz["mix"] = (0.0, float(mix.mean()), float(mix.std() + 1e-9))
        M = D.mango_set(L, "dev")  # fallback zr^ = a + b ze: ze mapped to the ranker's mean / SD on MANGO DEV TTS
        zem = self.ze(M["e"])
        self.fb = {}
        for r in GRID_RANKERS:
            zr = self.zr(r, M["keys"])
            b = float(zr.std() / (zem.std() + 1e-9))
            self.fb[r] = (float(zr.mean() - b * zem.mean()), b)

    def ze(self, e):
        return (np.asarray(e, float) - self.mu_e) / self.sd_e

    def _z1(self, r, keys):
        med, mu, sd = self.rz[r]
        v = self.D.val(r, keys)
        return (np.where(np.isfinite(v), v, med) - mu) / sd

    def zr(self, r, keys):
        if r == "mix":
            _, mu, sd = self.rz["mix"]
            return (0.5 * (self._z1("utmos", keys) + self._z1("aes_ce", keys)) - mu) / sd
        return self._z1(r, keys)

    def parts(self, S):
        """S = dict(keys, e = e31_raw MOS-like scores, sig = (n, 2) [SNR dB, rolloff95])."""
        ze = self.ze(S["e"])
        snr = np.asarray(S["sig"], float)[:, 0]
        return {"ze": ze, "p": 1.0 / (1.0 + np.exp(-(ze - self.tau) / self.T)),
                "g": np.where(np.isfinite(snr), np.clip((snr - SNR_LO) / SNR_RANGE, 0.0, 1.0), 1.0),
                "zr": {r: self.zr(r, S["keys"]) for r in GRID_RANKERS}}

    def score(self, cfg, P):
        if not cfg:
            return P["ze"]
        r = cfg["ranker"]
        zr = P["zr"][r]
        if cfg["gate"] == "snr":
            a, b = self.fb[r]
            zr = P["g"] * zr + (1.0 - P["g"]) * (a + b * P["ze"])
        elif cfg["gate"] == "snr0":
            zr = P["g"] * zr
        return P["ze"] + cfg["R"] * P["p"] + cfg["lam"] * (1.0 - P["p"]) * zr

    def params(self):
        return {"mu_e": self.mu_e, "sd_e": self.sd_e, "tau": self.tau, "T": self.T, "rz": self.rz, "fallback": self.fb,
                "snr_lo": SNR_LO, "snr_range": SNR_RANGE}


def score_e38(params: dict, cfg: dict, e31_score, ranker_values, snr_db):
    """Deployable form of one language's E38 score from saved params (models/naturalness_e38_*.json):
    e31_score = e31_raw's MOS-like score (train_e10b_anc0.score_arrays), ranker_values = raw values of cfg['ranker']
    (UTMOS: naturalness.models.UtmosScorer; for 'mix' pass a (n, 2) array [utmos, aes_ce]), snr_db = exp_e1 SNR."""
    ze = (np.asarray(e31_score, float) - params["mu_e"]) / params["sd_e"]
    if not cfg:
        return ze
    p = 1.0 / (1.0 + np.exp(-(ze - params["tau"]) / params["T"]))

    def z1(r, v):
        med, mu, sd = params["rz"][r]
        v = np.asarray(v, float)
        return (np.where(np.isfinite(v), v, med) - mu) / sd

    r = cfg["ranker"]
    if r == "mix":
        v = np.asarray(ranker_values, float)
        _, mu, sd = params["rz"]["mix"]
        zr = (0.5 * (z1("utmos", v[:, 0]) + z1("aes_ce", v[:, 1])) - mu) / sd
    else:
        zr = z1(r, (-1.0 if r == "join_r" else 1.0) * np.asarray(ranker_values, float))
    if cfg["gate"] in ("snr", "snr0"):
        g = np.clip((np.asarray(snr_db, float) - params["snr_lo"]) / params["snr_range"], 0.0, 1.0)
        a, b = params["fallback"][r] if cfg["gate"] == "snr" else (0.0, 0.0)
        zr = g * zr + (1.0 - g) * (a + b * ze)
    return ze + cfg["R"] * p + cfg["lam"] * (1.0 - p) * zr


def clipset(D, keys, e):
    return {"keys": list(keys), "e": np.asarray(e, float), "sig": D.sigs(keys)}


def noise_sets(D, L, version):
    """MANGO noise-check TTS clips (40 noisy-subset sentences x FS2/VITS/ST2): clean and +20-28 dB noisy copies."""
    Mc, Mn = D.mango_set(L, "test"), D.mango_set(L, "test", noisy=True)
    assert list(Mc["idx"]) == list(Mn["idx"])
    if version == "deployed":
        ec, en = D.e31(Mc["early"], L), D.e31(Mn["early"], L)
    else:
        ec, en = Mc["e"], Mn["e"]
    return clipset(D, Mc["keys"], ec), clipset(D, Mn["keys"], en), Mc["mos"]


def kendall_conc(s, mos):
    from scipy.stats import kendalltau
    return 0.5 * (1.0 + float(kendalltau(s, mos).statistic))


# ------------------------------------------------------------------ stage select (DEV + noise gate)
def stage_select() -> None:
    from naturalness.common import bootstrap_draws, ci_from_replicates, spearman

    started = time.time()
    D = Data()
    rows, out = [], {"chosen": {}, "best_tiered": {}, "params": {}, "dev_gain_ci": {}}
    for L in ("hi", "ta"):
        T = Tier(D, L)
        out["params"][L] = T.params()
        print(f"[{L}] P(real) tau {T.tau:.3f} T {T.T:.3f}; fallback {T.fb}", flush=True)
        tr, dev = D.X.S[L]["train"], D.X.S[L]["dev_real"]
        M = D.mango_set(L, "dev")
        P_tr = T.parts(clipset(D, tr["keys"], D.e31(tr["early"], L)))
        P_dev = T.parts(clipset(D, dev["keys"], D.e31(dev["early"], L)))
        P_m = T.parts(clipset(D, M["keys"], M["e"]))
        Mr = D.mango_set(L, "dev", systems=("REF",))
        P_ref = T.parts(clipset(D, Mr["keys"], Mr["e"]))
        NP = {}
        for v in ("deployed", "loso"):
            Sc, Sn, mos = noise_sets(D, L, v)
            NP[v] = (T.parts(Sc), T.parts(Sn), mos)
        print(f"[{L}] real dev p: median {np.median(P_dev['p']):.3f}, DEV TTS p: median {np.median(P_tr['p']):.3f} "
              f"(share > 0.5: real {np.mean(P_dev['p'] > .5):.3f}, TTS {np.mean(P_tr['p'] > .5):.3f}); "
              f"MANGO DEV TTS p median {np.median(P_m['p']):.3f}; g: TTS {np.median(P_tr['g']):.2f} real {np.median(P_dev['g']):.2f}", flush=True)
        lang_rows = []
        for cfg in grid():
            s_tr = T.score(cfg, P_tr)
            sd_ref = float(s_tr.std() + 1e-9)
            nc = {}
            for v, (Pc, Pn, mos) in NP.items():
                sc, sn = T.score(cfg, Pc), T.score(cfg, Pn)
                nc[v] = {"shift": float((sn - sc).mean() / sd_ref), "up": float((sn > sc).mean()),
                         "noisy_srcc": spearman(sn, mos), "clean_srcc": spearman(sc, mos)}
            r = {"lang": L, "cfg": json.dumps(cfg), "arena_dev": float(pair_acc(s_tr, tr).mean()),
                 "real_dev": auc(T.score(cfg, P_dev), s_tr), "mango_dev": kendall_conc(T.score(cfg, P_m), M["mos"]),
                 "studio_dev": auc(T.score(cfg, P_ref), T.score(cfg, P_m)),
                 "mango_dev_srcc": spearman(T.score(cfg, P_m), M["mos"]), "arena_dev_vq": float(pair_acc(s_tr, tr, "vq").mean())}
            r["dev"] = (r["arena_dev"] + r["real_dev"] + r["mango_dev"] + r["studio_dev"]) / 4
            for v in nc:
                for k, x in nc[v].items():
                    r[f"noise_{v}_{k}"] = x
            lang_rows.append(r)
        base = lang_rows[0]
        for r in lang_rows:
            r["gate_ok"] = all(r[f"noise_{v}_shift"] <= base[f"noise_{v}_shift"] + SHIFT_TOL and
                               r[f"noise_{v}_noisy_srcc"] >= base[f"noise_{v}_noisy_srcc"] - NOISY_TOL for v in NP)
            r["real_ok"] = r["real_dev"] >= base["real_dev"] - REAL_TOL
        ok = [r for r in lang_rows[1:] if r["gate_ok"] and r["real_ok"]]
        best = max(ok, key=lambda r: r["dev"]) if ok else None
        out["best_tiered"][L] = json.loads(best["cfg"]) if best else {}
        out["chosen"][L] = json.loads(best["cfg"]) if best and best["dev"] >= base["dev"] + MIN_GAIN else {}
        print(f"[{L}] e31_raw DEV {base['dev']:.4f} (arena {base['arena_dev']:.3f} real {base['real_dev']:.3f} mango {base['mango_dev']:.3f} "
              f"studio {base['studio_dev']:.3f}); "
              f"{len(ok)}/{len(lang_rows) - 1} pass gate+real; best {best['cfg'] if best else None} DEV {best['dev'] if best else float('nan'):.4f} "
              f"-> chosen {out['chosen'][L]}", flush=True)
        for r in sorted(lang_rows, key=lambda x: -x["dev"])[:12]:
            print(f"   {r['cfg']:62s} dev {r['dev']:.4f} arena {r['arena_dev']:.3f} real {r['real_dev']:.3f} mango {r['mango_dev']:.3f} "
                  f"studio {r['studio_dev']:.3f} "
                  f"shift {r['noise_deployed_shift']:+.2f}/{r['noise_loso_shift']:+.2f} noisy {r['noise_deployed_noisy_srcc']:.3f}/"
                  f"{r['noise_loso_noisy_srcc']:.3f} gate {r['gate_ok']} real_ok {r['real_ok']}", flush=True)
        # paired bootstrap of the DEV gain of the best tiered candidate over e31_raw
        if best:
            cfg = json.loads(best["cfg"])
            s0, s1 = T.score({}, P_tr), T.score(cfg, P_tr)
            ok0, ok1 = pair_acc(s0, tr), pair_acc(s1, tr)
            d0, d1 = T.score({}, P_dev), T.score(cfg, P_dev)
            m0, m1 = T.score({}, P_m), T.score(cfg, P_m)
            f0, f1 = T.score({}, P_ref), T.score(cfg, P_ref)
            df = bootstrap_draws(0, f"e38/dev/ref/{L}", len(f0))
            da = bootstrap_draws(0, f"e38/dev/arena/{L}", len(ok0))
            dr = bootstrap_draws(0, f"e38/dev/real/{L}", len(d0))
            dt = bootstrap_draws(0, f"e38/dev/tts/{L}", len(s0))
            dm = bootstrap_draws(0, f"e38/dev/mango/{L}", len(m0))
            gains = []
            for k in range(len(da)):
                a = ok1[da[k]].mean() - ok0[da[k]].mean()
                rr = auc(d1[dr[k]], s1[dt[k]]) - auc(d0[dr[k]], s0[dt[k]])
                mm = kendall_conc(m1[dm[k]], M["mos"][dm[k]]) - kendall_conc(m0[dm[k]], M["mos"][dm[k]])
                st = auc(f1[df[k]], m1[dm[k]]) - auc(f0[df[k]], m0[dm[k]])
                gains.append((a + rr + mm + st) / 4)
            out["dev_gain_ci"][L] = [best["dev"] - base["dev"], *ci_from_replicates(gains)]
            print(f"[{L}] best tiered DEV gain {best['dev'] - base['dev']:+.4f}, 95% CI [{out['dev_gain_ci'][L][1]:+.4f}, "
                  f"{out['dev_gain_ci'][L][2]:+.4f}]", flush=True)
        rows += lang_rows
    write(rows, RESULTS / "exp_e38_dev.csv")
    (RESULTS / "exp_e38_chosen.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log("exp_e38_select", started)
    print(f"chosen {out['chosen']}; best tiered {out['best_tiered']} ({(time.time() - started) / 60:.1f} min)", flush=True)


# ------------------------------------------------------------------ stage test (scored once)
def stage_test() -> None:
    from scipy.stats import spearmanr

    from naturalness.common import bootstrap_draws, ci_from_replicates, spearman
    from naturalness.exp_e33_blizzard import TASKS, clips as bz_clips, mos_table

    out_csv = RESULTS / "exp_e38_test.csv"
    if out_csv.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{out_csv} exists: the test is scored once (pass --force only to regenerate identical numbers)")
    started = time.time()
    ch = json.loads((RESULTS / "exp_e38_chosen.json").read_text(encoding="utf-8"))
    D = Data()
    models = {"e31_raw": {"hi": {}, "ta": {}}, "UTMOS": None, "E38 chosen": ch["chosen"]}
    if ch["best_tiered"] != ch["chosen"]:
        models["E38 DEV-best tiered (diagnostic)"] = ch["best_tiered"]
    ref = {"ranker": "utmos", "lam": 8.0, "R": 24.0, "gate": "snr"}
    models["REF tiered UTMOS (pre-declared, not eligible)"] = {"hi": ref, "ta": ref}
    bzs = np.load(CACHE / "e33_blizzard.npz")
    allbz = bz_clips()
    draws = lambda tag, n: bootstrap_draws(0, f"e38/test/{tag}", n)
    res = {}  # (model, metric) -> (point, replicates)
    sysrows = []  # Blizzard per-system means (same single scoring pass)

    def put(name, metric, point, reps):
        res[(name, metric)] = (float(point), np.asarray(reps, float))

    def auc_reps(pos, neg, tp, tn):
        dp, dn = draws(tp, len(pos)), draws(tn, len(neg))
        return auc(pos, neg), [auc(pos[dp[k]], neg[dn[k]]) for k in range(len(dp))]

    for L in ("hi", "ta"):
        T = Tier(D, L)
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
        nsets = {v: noise_sets(D, L, v) for v in ("deployed", "loso")}
        P = {k: T.parts(S) for k, S in sets.items()}
        PM = {k: (T.parts(S), mos) for k, (S, mos) in mango.items()}
        PN = {v: (T.parts(Sc), T.parts(Sn), mos) for v, (Sc, Sn, mos) in nsets.items()}
        for name, cfgs in models.items():
            if cfgs is None:  # UTMOS: raw predictor values
                sc = lambda Pk, S: D.val("utmos", S["keys"])
            else:
                sc = (lambda c: (lambda Pk, S: T.score(c, Pk)))(cfgs[L])
            s = {k: sc(P[k], sets[k]) for k in sets}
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
                    sysrows.append({"model": name, "lang": L, "test": sec, "system": y, "mean_score": float(x[sysarr == y].mean()),
                                    "mos": float(np.mean(mos[y])), "mean_p_real": float(P[f"bz_{sec}"]["p"][sysarr == y].mean())})
                dd = draws(f"bz/{L}/{sec}/sys", len(tts))
                put(name, f"bz_tts_srcc_{L}_{sec}", spearmanr(sm, mm).statistic,
                    [spearman(sm[d], mm[d]) for d in dd])
                if "A" in systems:
                    put(name, f"bz_nat_auc_{L}_{sec}", *auc_reps(x[sysarr == "A"], x[sysarr != "A"], f"bz/{L}/{sec}/nat", f"bz/{L}/{sec}/tts"))
            for k, (PMk, mos) in PM.items():
                x = D.val("utmos", mango[k][0]["keys"]) if cfgs is None else T.score(cfgs[L], PMk)
                put(name, f"{k}_{L}", spearman(x, mos), [spearman(x[d], mos[d]) for d in draws(f"{k}/{L}", len(x))])
            for v, (Pc, Pn, mos) in PN.items():
                if cfgs is None:
                    c_, n_ = D.val("utmos", nsets[v][0]["keys"]), D.val("utmos", nsets[v][1]["keys"])
                    sd_ref = D.val("utmos", D.X.S[L]["train"]["keys"]).std()
                else:
                    c_, n_ = T.score(cfgs[L], Pc), T.score(cfgs[L], Pn)
                    tr = D.X.S[L]["train"]
                    sd_ref = T.score(cfgs[L], T.parts(clipset(D, tr["keys"], D.e31(tr["early"], L)))).std()
                put(name, f"noise_{v}_shift_{L}", (n_ - c_).mean() / sd_ref, [])
                put(name, f"noise_{v}_up_{L}", (n_ > c_).mean(), [])
                put(name, f"noise_{v}_noisy_srcc_{L}", spearman(n_, mos), [])
        print(f"[{L}] scored ({time.time() - started:.0f}s)", flush=True)

    # aggregates
    for name in models:
        reals = [m for (n_, m) in res if n_ == name and m.startswith("real_")]
        gen_pt = np.mean([res[(name, "arena_hi")][0], res[(name, "arena_ta")][0], np.mean([res[(name, m)][0] for m in reals])])
        gen_reps = np.mean([res[(name, "arena_hi")][1], res[(name, "arena_ta")][1],
                            np.mean([res[(name, m)][1] for m in reals], axis=0)], axis=0)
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
            r = {"model": name, "metric": m, "value": pt}
            if len(reps):
                r["ci_lo"], r["ci_hi"] = ci_from_replicates(reps)
                r["diff_vs_e31"] = pt - b_pt
                r["diff_lo"], r["diff_hi"] = ci_from_replicates(reps - b_reps)
                u_pt, u_reps = res[("UTMOS", m)]
                r["diff_vs_utmos"] = pt - u_pt
                r["dutmos_lo"], r["dutmos_hi"] = ci_from_replicates(reps - u_reps)
            rows.append(r)
    write(rows, out_csv)
    write(sysrows, RESULTS / "exp_e38_blizzard_systems.csv")
    # adoption check (fixed rule)
    verdict = {}
    for name in [n for n in models if n.startswith(("E38", "REF"))]:
        v = {k: res[(name, k)][0] for k in metrics}
        b = {k: res[("e31_raw", k)] for k in metrics}
        lo = {k: ci_from_replicates(b[k][1])[0] for k in metrics if len(b[k][1])}
        others = ["arena_ta", "real_kathbath_hi", "real_lahaja_hi", "real_vaani_hi_hi", "real_kathbath_ta", "bz_nat_auc",
                  "mango_clean_all_hi", "mango_clean_all_ta", "mango_noisy_hi", "mango_noisy_ta"]
        within = {k: bool(v[k] >= lo[k]) for k in others if k in lo}
        noise_ok = all(v[f"noise_{q}_shift_{L}"] <= b[f"noise_{q}_shift_{L}"][0] + SHIFT_TOL and
                       v[f"noise_{q}_noisy_srcc_{L}"] >= b[f"noise_{q}_noisy_srcc_{L}"][0] - NOISY_TOL
                       for q in ("deployed", "loso") for L in ("hi", "ta"))
        verdict[name] = {"cfg": models[name], "GEN>=0.709": v["GEN"] >= 0.709, "arena_hi_up": v["arena_hi"] > b["arena_hi"][0],
                         "bz_tts_up": v["bz_tts_srcc"] > b["bz_tts_srcc"][0], "others_within_ci": within, "noise_ok": noise_ok,
                         "is_e31_raw": models[name] == {"hi": {}, "ta": {}}}
        verdict[name]["adopt"] = bool(not verdict[name]["is_e31_raw"] and verdict[name]["GEN>=0.709"] and verdict[name]["arena_hi_up"]
                                      and verdict[name]["bz_tts_up"] and all(within.values()) and noise_ok)
        verdict[name]["beats_utmos"] = {k: v[k] > res[("UTMOS", k)][0] for k in ("arena_hi", "bz_tts_srcc", "bz_nat_auc")}
    (RESULTS / "exp_e38_verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    for name in models:
        print(f"  {name:36s} " + "  ".join(f"{m}={res[(name, m)][0]:.3f}" for m in
              ("arena_hi", "arena_ta", "real_mean", "GEN", "bz_tts_srcc", "bz_nat_auc", "mango_clean_all_hi", "mango_noisy_hi",
               "mango_clean_all_ta", "mango_noisy_ta")), flush=True)
    print(json.dumps(verdict, indent=1), flush=True)
    log("exp_e38_test", started)


# ------------------------------------------------------------------ stage save (only for an adopted candidate)
def stage_save() -> None:
    """Write models/naturalness_e38_tiered.json: per-language cfg + DEV-fitted constants for score_e38()."""
    ch = json.loads((RESULTS / "exp_e38_chosen.json").read_text(encoding="utf-8"))
    verdict = json.loads((RESULTS / "exp_e38_verdict.json").read_text(encoding="utf-8"))
    if not verdict.get("E38 chosen", {}).get("adopt"):
        raise SystemExit("E38 chosen was not adopted by the fixed rule; nothing saved")
    out = MODELS / "naturalness_e38_tiered.json"
    out.write_text(json.dumps({"model": "e38_tiered", "base": "e31_raw", "cfg": ch["chosen"], "params": ch["params"],
                               "usage": "naturalness.exp_e38_tiered.score_e38(params[L], cfg[L], e31_score, ranker_values, snr_db)"},
                              indent=1), encoding="utf-8")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    {"loso": stage_loso, "screen": stage_screen, "extract_aes": stage_extract_aes, "extract_light": stage_extract_light,
     "select": stage_select, "test": stage_test, "save": stage_save}[sys.argv[1]]()
