"""Experiment E20: a small learned blend of signals, trained on modern-TTS preferences AND real-vs-TTS.

Why (E18/E19, DECISIONS.md): UTMOS is the best single signal for ranking modern Hindi TTS clips
against each other (arena 0.667) but scores real everyday speech far below TTS (AUC 0.03-0.21);
the deployed e10b_anc0 head is the reverse (real>TTS 0.70-0.85, Hindi arena 0.589). Pushing 250
arena pairs into the 8,192-feature ridge (E19) changed nothing. A 4-weight blend can be fit reliably
from a few hundred pairs, and training it on both kinds of pairs should keep each signal where it works.

Signals per clip (language-specific z-scales from MANGO):
  main      deployed e10b_anc0 score
  utmos     UTMOS
  utmos_g   UTMOS x E9's SNR/bandwidth gate (UTMOS only counts on clean, wide-band audio)
  dist      mean distance of MMS layer statistics to native everyday speech (lower = more real-like)
Blend: per-language logistic regression on pair differences (Bradley-Terry, no intercept, L2 C=1),
fixed in advance (no tuning). Pair sources, equal total weight:
  arena     E19 training shards (3 per language), single-winner pairs
  real      IndicVoices-R clips the deployed model never trained on (Hindi dev split 85; Tamil dev +
            unused train, 200) each paired with 3 arena-training TTS clips -> real should win

Evaluation (no setting chosen on it):
  arena final exam  (E16 shards) each pair scored by a blend trained WITHOUT both of its systems
  real vs TTS       unseen Kathbath/LAHAJA/Vaani clips (E18) vs final-exam arena TTS clips
  GEN               same definition as naturalness/scoreboard.py

    python -m naturalness.exp_e20_blend extract [--budget_min 55]
    python -m naturalness.exp_e20_blend eval
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

CACHE, RESULTS, LOGS, MODELS = Path("data/cache"), Path("results"), Path("logs"), Path("models")
ROOT = Path("data/speecharena")
STORE = CACHE / "e20_extra.npz"
N_TA_REAL = 200
REAL_PAIRS_PER_CLIP = 3
SIGNALS = ("main", "utmos", "utmos_g", "dist")


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def real_train_rows():
    from naturalness.exp_e10_hindi_native import N_TAMIL_NATIVE, native_rows

    hi = native_rows("Hindi", "dev")
    ta_dev = native_rows("Tamil", "dev")
    ta_unused = native_rows("Tamil", "train")[N_TAMIL_NATIVE:]  # E10b used the first 300 (same order)
    ta_unused = sorted(ta_unused, key=lambda r: h(f"e20|{r['clip_id']}"))[: N_TA_REAL - len(ta_dev)]
    return {"hi": hi, "ta": ta_dev + ta_unused}


# ------------------------------------------------------------------ extract
def stage_extract(budget_min: float) -> None:
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download

    from naturalness.exp_e1_signal_stats import compute_signal_stats
    from naturalness.exp_e8_extract_spec_bw import bandwidth_features
    from naturalness.exp_e16_speecharena import decode
    from naturalness.exp_e19_arena_train import N_SHARDS, REPO, REV, TRAIN_CROP_S, shard_ids
    from naturalness.extract_early import EarlyMms
    from naturalness.models import UtmosScorer

    started = time.time()
    torch.set_num_threads(8)
    store = dict(np.load(STORE)) if STORE.exists() else {}
    ut, ex = UtmosScorer(), EarlyMms()

    def sig(w):
        return np.array([compute_signal_stats(w)[0], float(bandwidth_features(w)[0])])

    # arena training clips: UTMOS on the same first-10 s crop the E19 features used
    jobs = []
    for L in ("hi", "ta"):
        pairs = json.loads((ROOT / f"e19_train_pairs_{L}.json").read_text(encoding="utf-8"))
        need = {p[k] for p in pairs for k in ("id_a", "id_b")} - {k[6:] for k in store if k.startswith("utmos/")}
        if need:
            for s in shard_ids(L)[1]:
                p = hf_hub_download(REPO, f"{L}/val-{s:05d}-of-{N_SHARDS[L]:05d}.parquet", repo_type="dataset", revision=REV)
                for r in pq.read_table(p, columns=["audio_a", "audio_b"]).to_pylist():
                    for side in ("audio_a", "audio_b"):
                        a = r[side]
                        if a is not None and a["path"] in need:
                            jobs.append(("arena", a["path"], a["bytes"]))
                            need.discard(a["path"])
    for L, rows in real_train_rows().items():
        jobs += [("real", r["clip_id"], r["path"]) for r in rows if f"utmos/{r['clip_id']}" not in store]
    print(f"{len(jobs)} clips to extract", flush=True)
    for i, (kind, key, src) in enumerate(jobs, 1):
        if time.time() - started > budget_min * 60:
            print(f"time budget reached after {i - 1}", flush=True)
            break
        if kind == "arena":
            w = decode(src)[: int(TRAIN_CROP_S * 16000)]
        else:
            w, sr = sf.read(src, dtype="float32", always_2d=True)
            w = w.mean(axis=1)[: 30 * 16000]
            store[f"early/{key}"] = ex(w)
            store[f"sig/{key}"] = sig(w)
        store[f"utmos/{key}"] = np.array(ut.score(w))
        if kind == "arena":
            store[f"sig10/{key}"] = sig(w)  # signal stats of the same 10 s crop
        if i % 50 == 0 or i == len(jobs):
            np.savez(STORE, **store)
            print(f"  {i}/{len(jobs)} ({time.time() - started:.0f}s)", flush=True)
    np.savez(STORE, **store)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ signals and blend
class Signals:
    def __init__(self):
        from naturalness import exp_e13_eval as e13
        from naturalness.exp_e18_ood import Scorers
        from naturalness.fast_bench import get_baseline_predictions
        from naturalness.score import E9_BW_LO, E9_BW_RANGE, E9_SNR_LO, E9_SNR_RANGE
        from naturalness.train_e10b_anc0 import score_arrays

        self.S = Scorers()
        self.e13 = e13
        self.save = dict(np.load(MODELS / "naturalness_e10b_anc0.npz"))
        self.zs = json.loads((MODELS / "naturalness_e10b_anc0_meta.json").read_text(encoding="utf-8"))["z"]
        self.score_arrays = score_arrays
        self.gate_c = (E9_SNR_LO, E9_SNR_RANGE, E9_BW_LO, E9_BW_RANGE)
        meta = self.S.d.meta
        _, ut_c, _, _ = get_baseline_predictions()
        self.ut_z = {L: (ut_c[meta["lang"] == L].mean(), ut_c[meta["lang"] == L].std() + 1e-9) for L in ("hi", "ta")}
        dm = {L: self._dist(self.S.d.clean[meta["lang"] == L], L) for L in ("hi", "ta")}
        self.dist_z = {L: (dm[L].mean(), dm[L].std() + 1e-9) for L in ("hi", "ta")}

    def _dist(self, early, L):
        return self.e13.w2(early, self.S.nat_ref[L]).mean(axis=1)

    def __call__(self, early, ut, sig, L) -> np.ndarray:
        early = early.astype(np.float64)
        main = self.score_arrays(self.save, self.zs, early, L)
        main = (main - self.zs[f"mos_{L}"][0]) / self.zs[f"mos_{L}"][1]
        u = (np.asarray(ut, float) - self.ut_z[L][0]) / self.ut_z[L][1]
        a, b, c, d = self.gate_c
        g = np.clip(np.minimum((sig[:, 0] - a) / b, (sig[:, 1] - c) / d), 0.0, 1.0)
        dist = (self._dist(early, L) - self.dist_z[L][0]) / self.dist_z[L][1]
        return np.stack([main, u, u * g, dist], axis=1)


def fit_blend(D_arena, D_real):
    """Logistic regression on pair differences, symmetric (no intercept); each source total weight 0.5."""
    from sklearn.linear_model import LogisticRegression

    blocks = [(D, 0.5 / max(len(D), 1)) for D in (D_arena, D_real) if len(D)]
    X = np.concatenate([np.concatenate([D, -D]) for D, _ in blocks])
    y = np.concatenate([np.r_[np.ones(len(D)), np.zeros(len(D))] for D, _ in blocks])
    w = np.concatenate([np.full(2 * len(D), wt) for D, wt in blocks])
    m = LogisticRegression(C=1.0, fit_intercept=False, max_iter=1000)
    m.fit(X, y, sample_weight=w * len(X))
    return m.coef_[0]


def stage_eval() -> None:
    from naturalness.exp_e18_ood import CORPORA, LANG, STORE as E18_STORE, auc_ci, pick_real
    from naturalness.exp_e19_arena_train import load_arena, pair_acc

    started = time.time()
    sigs = Signals()
    ext = np.load(STORE)
    print(f"signals ready ({time.time() - started:.0f}s)", flush=True)
    out_rows, weights = [], {}
    gen_parts = {}
    for L in ("hi", "ta"):
        # training arena clips (features from E19 store; UTMOS + 10 s signal stats from E20 store)
        tr = load_arena(L, "train")
        ok = np.array([f"utmos/{c}" in ext.files for c in tr["ids"]])
        assert ok.all(), f"{L}: {int((~ok).sum())} training clips lack UTMOS; run extract again"
        F_tr = sigs(tr["early"], np.array([float(ext[f"utmos/{c}"]) for c in tr["ids"]]),
                    np.stack([ext[f"sig10/{c}"] for c in tr["ids"]]), L)
        # real training clips (never used by the deployed head)
        rr = [r for r in real_train_rows()[L] if f"utmos/{r['clip_id']}" in ext.files]
        F_real = sigs(np.stack([ext[f"early/{r['clip_id']}"] for r in rr]), np.array([float(ext[f"utmos/{r['clip_id']}"]) for r in rr]),
                      np.stack([ext[f"sig/{r['clip_id']}"] for r in rr]), L)
        real_pairs = []  # (real index, tts index in tr)
        for i, r in enumerate(rr):
            order = sorted(range(len(tr["ids"])), key=lambda j: h(f"e20rp|{r['clip_id']}|{tr['ids'][j]}"))[:REAL_PAIRS_PER_CLIP]
            real_pairs += [(i, j) for j in order]

        def arena_diffs(excl):
            D = []
            for p in tr["pairs"]:
                if excl & {p["model_a"], p["model_b"]}:
                    continue
                a, b = tr["pos"][p["id_a"]], tr["pos"][p["id_b"]]
                D.append(F_tr[a] - F_tr[b] if p["preference"] == p["model_a"] else F_tr[b] - F_tr[a])
            return np.array(D).reshape(-1, len(SIGNALS))

        def real_diffs(excl):
            D = [F_real[i] - F_tr[j] for i, j in real_pairs if tr["sys"][j] not in excl]
            return np.array(D).reshape(-1, len(SIGNALS))

        # final exam, each pair scored by a blend trained without both of its systems
        ex = load_arena(L, "exam")
        F_ex = sigs(ex["early"], ex["ut"], ex["sig"], L)
        correct = {"overall": [], "vq": []}
        cache_w = {}
        for p in ex["pairs"]:
            key = frozenset((p["model_a"], p["model_b"]))
            if key not in cache_w:
                cache_w[key] = fit_blend(arena_diffs(set(key)), real_diffs(set(key)))
            s = F_ex @ cache_w[key]
            for axis in ("overall", "vq"):
                v = pair_acc(s, ex, [p], axis)
                correct[axis] += v.tolist()
        w_all = fit_blend(arena_diffs(set()), real_diffs(set()))
        weights[L] = dict(zip(SIGNALS, np.round(w_all, 4).tolist()))
        print(f"[{L}] blend weights (all training pairs): {weights[L]}  |  arena train pairs {len(arena_diffs(set()))}, "
              f"real pairs {len(real_pairs)} from {len(rr)} real clips", flush=True)
        # baselines on the same exam pairs
        base = {"utmos": ex["ut"], "e10b_anc0 (deployed)": F_ex[:, 0]}
        for axis in ("overall", "vq"):
            for name, s in base.items():
                v = pair_acc(s, ex, ex["pairs"], axis)
                out_rows.append({"test": f"arena_{axis}", "language": L, "method": name, "value": round(v.mean(), 4), "n": len(v)})
            v = np.array(correct[axis])
            out_rows.append({"test": f"arena_{axis}", "language": L, "method": "e20 blend (held-out systems)", "value": round(v.mean(), 4), "n": len(v)})
        # unseen real corpora vs final-exam arena TTS, blend trained on everything
        st = np.load(E18_STORE)
        real = [r for r in pick_real(10**6) if f"early/{r['clip_id']}" in st.files]
        s_ex = {"utmos": ex["ut"], "e10b_anc0 (deployed)": F_ex[:, 0], "e20 blend (held-out systems)": F_ex @ w_all}
        for corpus, language in CORPORA:
            if LANG[language] != L:
                continue
            rs = [r for r in real if r["corpus"] == corpus and r["lang"] == L]
            g = lambda pre: np.stack([np.atleast_1d(st[f"{pre}/{r['clip_id']}"]) for r in rs])
            ut_r = g("utmos")[:, 0]
            F_r = sigs(g("early"), ut_r, g("sig"), L)
            s_r = {"utmos": ut_r, "e10b_anc0 (deployed)": F_r[:, 0], "e20 blend (held-out systems)": F_r @ w_all}
            for name in s_ex:
                a, lo, hi_ = auc_ci(s_r[name], s_ex[name], f"e20/{corpus}/{L}/{name}")
                out_rows.append({"test": f"real_{corpus}", "language": L, "method": name, "value": round(a, 4), "n": len(rs)})
    for r in out_rows:
        print(f"  {r['test']:18s} {r['language']} {r['method']:30s} {r['value']:.3f} (n={r['n']})", flush=True)
    # GEN, as in naturalness/scoreboard.py
    for name in ("utmos", "e10b_anc0 (deployed)", "e20 blend (held-out systems)"):
        get = lambda t, L: [r["value"] for r in out_rows if r["test"] == t and r["language"] == L and r["method"] == name]
        reals = [r["value"] for r in out_rows if r["test"].startswith("real_") and r["method"] == name]
        gen = np.mean([get("arena_overall", "hi")[0], get("arena_overall", "ta")[0], np.mean(reals)])
        out_rows.append({"test": "GEN", "language": "hi+ta", "method": name, "value": round(float(gen), 4), "n": ""})
        print(f"  GEN {name:30s} {gen:.4f}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp_e20_blend.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    (RESULTS / "exp_e20_blend_weights.json").write_text(json.dumps(weights, indent=1), encoding="utf-8")
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e20_blend", "CPU", 0, round((time.time() - started) / 60, 2), "ok"])
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "eval"])
    ap.add_argument("--budget_min", type=float, default=55.0)
    a = ap.parse_args()
    stage_extract(a.budget_min) if a.stage == "extract" else stage_eval()
