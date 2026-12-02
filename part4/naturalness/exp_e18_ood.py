"""Experiment E18: out-of-domain tests of the naturalness models on data they never saw.

Two tests, both on datasets that were never used for training or for choosing any setting:

1. SpeechArenaBench (native listeners' pairwise preferences over modern TTS systems; clips already
   extracted by E16): adds E17 to the E16 comparison (UTMOS, E9, E10b).
2. Unseen real speech vs TTS: real clips from Kathbath (read, Hindi + Tamil), LAHAJA (read and
   extempore Hindi) and Vaani (spontaneous phone Hindi) -- one clip per speaker, hash-chosen --
   against TTS clips. A good naturalness model scores real speech above TTS; we report the AUC
   (probability a random real clip outscores a random TTS clip). TTS sets:
     arena  SpeechArenaBench TTS clips (7 modern systems; never trained on)  <- primary
     own    our own test-set TTS (mms, bulbul v3, indic parler). Hindi never trained on; Tamil
            own TTS clips appear in E9/E10b/E17 training as human>TTS pair constraints
     mango  MANGO TTS (FS2/VITS/ST2) -- in the training set, reported for reference only

Models are fit once on all training data (as E16 does). E17 = E10b with MANGO Hindi ANC dropped,
+ 0.1 x real-speech-distance head (Hindi) or + 0.25 x prosody head (Tamil).

    python -m naturalness.exp_e18_ood extract [--per_corpus 50] [--budget_min 55] [--threads 3]
    python -m naturalness.exp_e18_ood eval
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

CACHE, RESULTS, LOGS = Path("data/cache"), Path("results"), Path("logs")
STORE = CACHE / "e18_real.npz"
CORPORA = [("kathbath", "Hindi"), ("kathbath", "Tamil"), ("lahaja", "Hindi"), ("vaani_hi", "Hindi")]
LANG = {"Hindi": "hi", "Tamil": "ta"}
BETA_D_HI, BETA_P_TA = 0.1, 0.25


def pick_real(per_corpus: int) -> list[dict]:
    """One clip per speaker (hash-chosen), first per_corpus speakers in hash order, per corpus x language."""
    out = []
    for name, language in CORPORA:
        rows = [r for r in csv.DictReader(open(f"data/native/{name}/clips.csv", encoding="utf-8")) if r["language"] == language]
        by = {}
        for r in rows:
            by.setdefault(r["speaker_id"], []).append(r)
        h = lambda s: hashlib.sha256(s.encode()).hexdigest()
        spk = sorted(by, key=lambda s: h(f"e18|{name}|{s}"))[:per_corpus]
        for s in spk:
            r = sorted(by[s], key=lambda r: h(f"e18clip|{r['clip_id']}"))[0]
            out.append({"corpus": name, "lang": LANG[language], "clip_id": r["clip_id"], "path": r["path"],
                        "style": r.get("style", "")})
    return out


# ------------------------------------------------------------------ extract
def stage_extract(per_corpus: int, budget_min: float, threads: int) -> None:
    import soundfile as sf
    import torch

    from naturalness.exp_e1_signal_stats import compute_signal_stats
    from naturalness.exp_e8_extract_spec_bw import bandwidth_features
    from naturalness.extract_early import EarlyMms
    from naturalness.models import UtmosScorer
    from naturalness.prosody_vq import describe

    started = time.time()
    torch.set_num_threads(threads)  # S4 training may be sharing the CPU
    store = dict(np.load(STORE)) if STORE.exists() else {}
    real = pick_real(per_corpus)
    # interleave corpora so a budget stop still leaves every corpus partly covered
    real.sort(key=lambda r: (hashlib.sha256(f"e18ord|{r['clip_id']}".encode()).hexdigest()))
    todo = [r for r in real if f"early/{r['clip_id']}" not in store]
    print(f"{len(real)} real clips selected, {len(todo)} to extract", flush=True)
    ex, ut = EarlyMms(), UtmosScorer()
    for i, r in enumerate(todo, 1):
        if time.time() - started > budget_min * 60:
            print(f"time budget reached after {i - 1}", flush=True)
            break
        w, sr = sf.read(r["path"], dtype="float32", always_2d=True)
        w = w.mean(axis=1)[: 30 * 16000]
        assert sr == 16000, r["path"]
        k = r["clip_id"]
        store[f"early/{k}"] = ex(w)
        store[f"pros/{k}"] = describe(w)
        store[f"utmos/{k}"] = np.array(ut.score(w))
        store[f"sig/{k}"] = np.array([compute_signal_stats(w)[0], float(bandwidth_features(w)[0])])
        if i % 20 == 0 or i == len(todo):
            np.savez(STORE, **store)
            print(f"  {i}/{len(todo)} ({time.time() - started:.0f}s)", flush=True)
    np.savez(STORE, **store)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ models
class Scorers:
    """UTMOS, E9 (deployed), E10b and E17, all fit on the full training data; z-scales from MANGO."""

    def __init__(self):
        from naturalness import exp_e10_hindi_native as e10
        from naturalness import exp_e13_eval as e13
        from naturalness import exp_e15_consensus_bandwidth as e15
        from naturalness.exp_e16_eval import e9_scorer

        self.e10, self.e13, self.e15 = e10, e13, e15
        d = self.d = e10.Data()
        e15.rebuild_pool(d)
        meta, n = d.meta, d.n
        self.e9 = e9_scorer()
        all_rows = np.arange(len(d.pool_y))
        base = dict(e10.VARIANTS["V3 pairs + rows"])
        self.fits = {}
        for tag, v in (("", base), ("anc0", {**base, "drop_hi_anc": True})):
            for h, vv in (("joint", v), ("per", {**v, "per_lang": True, "native_w": e15.NATIVE_W})):
                self.fits[(tag, h)] = e10.run_variant(d, vv, all_rows, None)
        self.zs = {}
        for key, (pred, B) in self.fits.items():
            p = pred(e10.feats(d.clean, B), meta["lang"])
            for L in ("hi", "ta"):
                self.zs[(key, L)] = (p[meta["lang"] == L].mean(), p[meta["lang"] == L].std() + 1e-9)
        # prosody (P, Tamil) and real-speech-distance (D, Hindi) heads, Hindi ANC dropped as in E17
        ps = np.load(e13.STORE)
        P = lambda keys: np.stack([ps[k] if k in ps.files else np.full(15, np.nan) for k in keys])
        ids = [r["clip_id"] for r in meta["table"]]
        pool_P = np.concatenate([P(ids), P([f"aug/{ids[i]}" for i in d.aug_idx])])
        pool_layers = np.concatenate([d.clean, d.aug])
        keep = ~((d.pool_lang == "hi") & (d.pool_sys == "ANC"))
        self.nat_ref = {"hi": e13.ref_gaussian(d.hi_nat), "ta": e13.ref_gaussian(d.ta_nat)}
        self.studio_ref = {L: e13.ref_gaussian(d.clean[(meta["lang"] == L) & (meta["system"] == "REF")]) for L in ("hi", "ta")}
        ta = keep & (d.pool_lang == "ta")
        hi = keep & (d.pool_lang == "hi")
        self.P_head = e13.ridge(pool_P[ta], d.pool_y[ta])
        self.D_head = e13.ridge(self.dfeat(pool_layers[hi], "hi"), d.pool_y[hi])
        mh, mt = meta["lang"] == "hi", meta["lang"] == "ta"
        pd_ = self.D_head(self.dfeat(d.clean[mh], "hi"))
        pp_ = self.P_head(P(ids)[mt])
        self.zD, self.zP = (pd_.mean(), pd_.std() + 1e-9), (pp_.mean(), pp_.std() + 1e-9)

    def dfeat(self, arr, L):
        return np.concatenate([self.e13.w2(arr, self.nat_ref[L]), self.e13.w2(arr, self.studio_ref[L])], axis=1)

    def e10b(self, early, L, tag):
        z = {}
        for h in ("joint", "per"):
            pred, B = self.fits[(tag, h)]
            mu, sd = self.zs[((tag, h), L)]
            z[h] = (pred(self.e10.feats(early, B), np.array([L] * len(early))) - mu) / sd
        return z["per"] if L == "ta" else z["joint"] + self.e15.G_HINDI * z["per"]

    def all(self, early, pros, ut, sig, L) -> dict:
        early = early.astype(np.float64)
        e9, _ = self.e9(early, ut, sig, L)
        e10b_anc0 = self.e10b(early, L, "anc0")
        if L == "hi":
            add = BETA_D_HI * (self.D_head(self.dfeat(early, "hi")) - self.zD[0]) / self.zD[1]
        else:
            add = BETA_P_TA * (self.P_head(pros) - self.zP[0]) / self.zP[1]
        return {"utmos": ut, "e9 (deployed)": e9, "e10b": self.e10b(early, L, ""), "e17": e10b_anc0 + add}


# ------------------------------------------------------------------ eval
def auc_ci(pos, neg, tag):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    a = lambda p, q: float((p[:, None] > q[None, :]).mean() + 0.5 * (p[:, None] == q[None, :]).mean())
    seed = int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed)
    reps = [a(pos[rng.randint(0, len(pos), len(pos))], neg[rng.randint(0, len(neg), len(neg))]) for _ in range(500)]
    return a(pos, neg), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def stage_eval() -> None:
    from naturalness.exp_e16_eval import ROOT as ARENA, metrics
    from naturalness.fast_bench import get_baseline_predictions

    started = time.time()
    S = Scorers()
    d, meta = S.d, S.d.meta
    print(f"models fit ({time.time() - started:.0f}s)", flush=True)
    rows_arena, rows_real = [], []

    # ---- TTS sets
    tts = {}
    for L in ("hi", "ta"):
        st = np.load(CACHE / f"e16_{L}.npz")
        pairs = json.loads((ARENA / f"pairs_{L}.json").read_text(encoding="utf-8"))
        pairs = [p for p in pairs if f"early/{p['id_a']}" in st.files and f"early/{p['id_b']}" in st.files]
        ids = sorted({p[k] for p in pairs for k in ("id_a", "id_b")})
        g = lambda pre: np.stack([np.atleast_1d(st[f"{pre}/{i}"]) for i in ids])
        sc = S.all(g("early"), g("pros"), g("utmos")[:, 0], g("sig"), L)
        tts[("arena", L)] = sc
        print(f"[arena {L}] {len(pairs)} pairs over {len(ids)} clips", flush=True)
        for mname, s in sc.items():
            m = metrics(dict(zip(ids, s)), pairs, f"e18/{L}/{mname}")
            rows_arena.append({"language": L, "method": mname, **{k: v for k, v in m.items() if k != "system_detail"}})
            print(f"  {mname:14s} overall={m['overall_pref_acc']:.3f} [{m['overall_lo']:.3f},{m['overall_hi']:.3f}] (n={m['n_overall']}) "
                  f"naturalness={m['naturalness_vq_acc']:.3f} [{m['vq_lo']:.3f},{m['vq_hi']:.3f}] (n={m['n_vq']}) "
                  f"system-SRCC={m['system_srcc']:+.3f}", flush=True)

    bench, ut_c, _, ut_o = get_baseline_predictions()
    ps = np.load(S.e13.STORE)
    P = lambda keys: np.stack([ps[k] if k in ps.files else np.full(15, np.nan) for k in keys])
    snr, bw = np.load(CACHE / "signal_stats.npz"), np.load(CACHE / "bandwidth_stats.npz")
    ids = [r["clip_id"] for r in meta["table"]]
    own_keys = bench.own_keys
    own_sys = np.array([r["system"] for r in bench.own])
    own_lang = np.array([r["lang"] for r in bench.own])
    for L in ("hi", "ta"):
        k = (meta["lang"] == L) & np.isin(meta["system"], ("FS2", "VITS", "ST2"))
        idx = np.where(k)[0]
        sig = np.array([[snr[ids[i]][0], bw[ids[i]][0]] for i in idx])
        tts[("mango", L)] = S.all(d.clean[idx], P([ids[i] for i in idx]), ut_c[idx], sig, L)
        idx = np.where((own_lang == L) & (own_sys != "human"))[0]
        sig = np.array([[snr[own_keys[i]][0], bw[own_keys[i]][0]] for i in idx])
        tts[("own", L)] = S.all(d.own[idx], P([own_keys[i] for i in idx]), ut_o[idx], sig, L)

    # ---- unseen real corpora
    st = np.load(STORE) if STORE.exists() else None
    real = [r for r in pick_real(10**6) if st is not None and f"early/{r['clip_id']}" in st.files]
    for (name, language) in CORPORA:
        L = LANG[language]
        rs = [r for r in real if r["corpus"] == name and r["lang"] == L]
        if len(rs) < 5:
            print(f"[{name} {L}] only {len(rs)} clips extracted, skipped", flush=True)
            continue
        g = lambda pre: np.stack([np.atleast_1d(st[f"{pre}/{r['clip_id']}"]) for r in rs])
        sc = S.all(g("early"), g("pros"), g("utmos")[:, 0], g("sig"), L)
        print(f"[{name} {L}] {len(rs)} real clips (snr median {np.median(g('sig')[:, 0]):.1f} dB)", flush=True)
        for src in ("arena", "own", "mango"):
            neg = tts[(src, L)]
            line = []
            for mname in sc:
                a, lo, hi = auc_ci(sc[mname], neg[mname], f"e18/{name}/{L}/{src}/{mname}")
                rows_real.append({"corpus": name, "language": L, "n_real": len(rs), "tts_set": src,
                                  "n_tts": len(neg[mname]), "method": mname, "auc_real_gt_tts": round(a, 4),
                                  "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
                line.append(f"{mname}={a:.3f}")
            print(f"  vs {src:5s} TTS (n={len(neg['utmos'])}): " + "  ".join(line), flush=True)

    RESULTS.mkdir(exist_ok=True)
    for fname, rows in (("exp_e18_arena.csv", rows_arena), ("exp_e18_real_vs_tts.csv", rows_real)):
        if rows:
            with open(RESULTS / fname, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e18_ood_eval", "CPU", 0, round((time.time() - started) / 60, 2), "ok"])
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "eval"])
    ap.add_argument("--per_corpus", type=int, default=50)
    ap.add_argument("--budget_min", type=float, default=55.0)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    if a.stage == "extract":
        stage_extract(a.per_corpus, a.budget_min, a.threads)
    else:
        stage_eval()
