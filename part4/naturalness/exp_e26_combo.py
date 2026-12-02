"""Experiments E26/E27/E28a/E30-lite: add a modern-TTS ranking signal to the deployed e10b_anc0 model
without disturbing its real-vs-TTS behaviour. Cached features only (no new audio processing).

  E26   Hindi-only, bounded UTMOS tie-breaker: UTMOS z-score residualised on the 8 NAP nuisance
        coordinates (noise / phone channel / system directions), optionally minus a ridge prediction of
        that residual from our own features; added as gamma * tanh(u / tau).
  E27   Orthogonal ranking head: a dual ridge on NAP-standardised MMS features after projecting out
        the deployed heads' directions and the real-minus-TTS mean direction, trained on MANGO
        same-sentence TTS pairs (+ arena training pairs; optional per-system centring); added as
        lambda * z(rank).
  E28a  Hindi distance term computed on NAP-projected features (the deployed one uses raw features).
  E30L  Hinge-gated ASR penalty from cached E23 features: kappa * [max(0, cer-.18) + max(0, del-.12)
        + max(0, ins-.10)]; zero inside normal real-speech variation, missing ASR -> 0.

Protocol (no setting chosen on test):
  DEV  per language: mean of (a) arena TRAINING-shard pairs, each scored by a model trained without
       both of its systems, and (b) AUC of raw real dev clips vs arena training TTS clips. Dev real =
       Hindi: one clip per speaker from Vaani / LAHAJA / Kathbath speakers NOT in the E18 test;
       Tamil: SLR127 (not a test corpus). IndicVoices-R is NOT used as "real": it is speech-restored
       ("_enhanced") audio, and unseen IndicVoices-R clips score below TTS (DECISIONS, E26).
  Settings are chosen greedily per language by DEV; then the chosen models are scored ONCE on the
  final exam (arena E16 shards, held-out systems) and the unseen real corpora (E18), giving GEN.

    python -m naturalness.exp_e26_combo
"""

from __future__ import annotations

import csv
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

CACHE, RESULTS, LOGS, MODELS = Path("data/cache"), Path("results"), Path("logs"), Path("models")
DEV_STORE = CACHE / "e26_devreal.npz"


def dev_real_rows():
    """Raw real speech for DEV, speaker-disjoint from the E18 test clips."""
    import csv as _csv
    import hashlib

    from naturalness.exp_e10_hindi_native import native_rows
    from naturalness.exp_e18_ood import pick_real

    test_spk = {(r["corpus"], r.get("speaker_id", "")) for r in pick_real(50)}
    test_ids = {r["clip_id"] for r in pick_real(50)}
    h = lambda x: hashlib.sha256(x.encode()).hexdigest()
    out = {"hi": [], "ta": []}
    for corpus, n in (("vaani_hi", 50), ("lahaja", 40), ("kathbath", 40)):
        rows = [r for r in _csv.DictReader(open(f"data/native/{corpus}/clips.csv", encoding="utf-8")) if r["language"] == "Hindi"]
        test_speakers = set()
        for r in rows:
            if r["clip_id"] in test_ids:
                test_speakers.add(r["speaker_id"])
        by = {}
        for r in rows:
            if r["speaker_id"] not in test_speakers:
                by.setdefault(r["speaker_id"], []).append(r)
        for spk in sorted(by, key=lambda x: h(f"e26dev|{x}"))[:n]:
            r = sorted(by[spk], key=lambda r: h(f"e26devc|{r['clip_id']}"))[0]
            out["hi"].append({"clip_id": r["clip_id"], "path": r["path"], "corpus": corpus})
    ta = [r for sp in ("train", "dev") for r in native_rows("Tamil", sp) if r["source"] == "slr127"]
    by = {}
    for r in ta:
        by.setdefault(r["speaker_id"], []).append(r)
    picked = []
    for spk in sorted(by, key=lambda x: h(f"e26dev|{x}")):
        picked += sorted(by[spk], key=lambda r: h(f"e26devc|{r['clip_id']}"))[:2]
    out["ta"] = [{"clip_id": r["clip_id"], "path": r["path"], "corpus": "slr127"} for r in picked[:150]]
    return out


def extract_dev(budget_min: float = 50) -> None:
    import soundfile as sf
    import torch

    from naturalness.exp_e1_signal_stats import compute_signal_stats
    from naturalness.exp_e8_extract_spec_bw import bandwidth_features
    from naturalness.extract_early import EarlyMms
    from naturalness.models import UtmosScorer

    started = time.time()
    torch.set_num_threads(8)
    store = dict(np.load(DEV_STORE)) if DEV_STORE.exists() else {}
    jobs = [r for L, rs in dev_real_rows().items() for r in rs if f"early/{r['clip_id']}" not in store]
    print(f"{len(jobs)} dev real clips to extract", flush=True)
    ex, ut = EarlyMms(), UtmosScorer()
    for i, r in enumerate(jobs, 1):
        if time.time() - started > budget_min * 60:
            break
        w, _ = sf.read(r["path"], dtype="float32", always_2d=True)
        w = w.mean(axis=1)[: 30 * 16000]
        store[f"early/{r['clip_id']}"] = ex(w)
        store[f"utmos/{r['clip_id']}"] = np.array(ut.score(w))
        store[f"sig/{r['clip_id']}"] = np.array([compute_signal_stats(w)[0], float(bandwidth_features(w)[0])])
        if i % 25 == 0 or i == len(jobs):
            np.savez(DEV_STORE, **store)
            print(f"  {i}/{len(jobs)} ({time.time() - started:.0f}s)", flush=True)
    np.savez(DEV_STORE, **store)


def tanh(x):
    return np.tanh(x)


class Pipe:
    def __init__(self):
        from naturalness import exp_e10_hindi_native as e10
        from naturalness import exp_e13_eval as e13
        from naturalness import exp_e15_consensus_bandwidth as e15
        from naturalness.exp_e2_mms_channel_nap import project_nap
        from naturalness.fast_bench import get_baseline_predictions
        from naturalness.train_e10b_anc0 import head_raw, predict_D, ridge_params

        self.e13, self.project_nap, self.head_raw, self.predict_D = e13, project_nap, head_raw, predict_D
        self.save = dict(np.load(MODELS / "naturalness_e10b_anc0.npz"))
        self.zs = json.loads((MODELS / "naturalness_e10b_anc0_meta.json").read_text(encoding="utf-8"))["z"]
        d = self.d = e10.Data()
        e15.rebuild_pool(d)
        meta = self.meta = d.meta
        bench, ut_c, _, _ = get_baseline_predictions()
        self.ut_c = ut_c
        un = np.load(CACHE / "utmos_noisy.npz")
        ids = [r["clip_id"] for r in meta["table"]]
        self.ut_noisy = np.array([float(un[f"noisy/{ids[i]}"]) for i in bench.noisy_idx])
        self.noisy_idx = np.array(bench.noisy_idx)
        self.uz = {L: (ut_c[meta["lang"] == L].mean(), ut_c[meta["lang"] == L].std() + 1e-9) for L in ("hi", "ta")}
        # NAP bases are shared by the joint and per heads (same training rows)
        self.V = [self.save[f"joint_nap{l}"] for l in range(4)]
        # E28a: Hindi distance head on NAP-projected features (ANC dropped, as deployed)
        proj = lambda arr: np.stack([project_nap(arr[:, l].astype(np.float64), self.V[l]) for l in range(4)], axis=1)
        self.proj = proj
        nat = e13.ref_gaussian(proj(d.hi_nat))
        studio = e13.ref_gaussian(proj(d.clean[(meta["lang"] == "hi") & (meta["system"] == "REF")]))
        self.dref = (nat, studio)
        keep = (d.pool_lang == "hi") & (d.pool_sys != "ANC")
        pool = np.concatenate([d.clean, d.aug])
        self.Dn = ridge_params(self.dfeat_nap(pool[keep]), d.pool_y[keep])
        hm = meta["lang"] == "hi"
        p = self.pred_Dn(d.clean[hm])
        self.zDn = (p.mean(), p.std() + 1e-9)

    # ---------------- deployed pieces
    def dfeat_nap(self, early):
        e = self.proj(early)
        return np.concatenate([self.e13.w2(e, self.dref[0]), self.e13.w2(e, self.dref[1])], axis=1)

    def pred_Dn(self, early):
        X = self.dfeat_nap(early.astype(np.float64))
        X = np.where(np.isnan(X), self.Dn["med"], X)
        return (X - self.Dn["mu"]) / self.Dn["sd"] @ self.Dn["w"] + self.Dn["b"]

    def base(self, early, L, nap_D=False):
        """Deployed combined score (z units, before the MOS mapping); E28a swaps the D term."""
        s, zs = self.save, self.zs
        early = early.astype(np.float64)
        z = {n: (self.head_raw(s, n, early, L) - zs[f"{n}_{L}"][0]) / zs[f"{n}_{L}"][1] for n in ("joint", "per")}
        if L == "ta":
            return z["per"]
        if nap_D:
            zD = (self.pred_Dn(early) - self.zDn[0]) / self.zDn[1]
        else:
            zD = (self.predict_D(s, early) - zs["D_hi"][0]) / zs["D_hi"][1]
        return z["joint"] + 0.5 * z["per"] + 0.1 * zD

    def zfeat(self, early):
        """NAP-projected, joint-standardised features (the space the joint head lives in)."""
        s = self.save
        x = np.concatenate([np.sqrt(0.25) * self.project_nap(early[:, l].astype(np.float64), self.V[l]) for l in range(4)], axis=1)
        return (x - s["joint_all_mu"]) / s["joint_all_sd"]

    def nuis(self, early):
        return np.concatenate([early[:, l].astype(np.float64) @ self.V[l] for l in range(4)], axis=1)  # (n, 8)

    def ut_z(self, u, L):
        return (np.asarray(u, float) - self.uz[L][0]) / self.uz[L][1]


# ------------------------------------------------------------------ data sets (cached)
def load_sets(P):
    from naturalness.asr_ctc import FEATURES
    from naturalness.exp_e18_ood import CORPORA, LANG, STORE as E18, pick_real
    from naturalness.exp_e19_arena_train import load_arena
    from naturalness.exp_e20_blend import real_train_rows

    asr = np.load(CACHE / "e23_asr.npz")
    ext = np.load(CACHE / "e20_extra.npz")
    fi = {f: FEATURES.index(f) for f in FEATURES}

    def hinge(keys):
        out = np.zeros(len(keys))
        for k, c in enumerate(keys):
            if f"asr/{c}" in asr.files:
                f = asr[f"asr/{c}"]
                if np.isfinite(f[fi["cer"]]):
                    out[k] = max(0, f[fi["cer"]] - .18) + max(0, f[fi["del"]] - .12) + max(0, f[fi["ins"]] - .10)
        return out

    S = {}
    for L in ("hi", "ta"):
        tr, ex = load_arena(L, "train"), load_arena(L, "exam")
        tr["ut"] = np.array([float(ext[f"utmos/{c}"]) for c in tr["ids"]])
        for A in (tr, ex):
            A["hinge"] = hinge(A["ids"])
        dv = np.load(DEV_STORE)
        rr = [r for r in dev_real_rows()[L] if f"early/{r['clip_id']}" in dv.files]
        dev = {"early": np.stack([dv[f"early/{r['clip_id']}"] for r in rr]),
               "ut": np.array([float(dv[f"utmos/{r['clip_id']}"]) for r in rr]), "hinge": np.zeros(len(rr))}
        st = np.load(E18)
        real = [r for r in pick_real(10**6) if f"early/{r['clip_id']}" in st.files and r["lang"] == L]
        tests = {}
        for corpus, language in CORPORA:
            if LANG[language] != L:
                continue
            rs = [r for r in real if r["corpus"] == corpus]
            tests[corpus] = {"early": np.stack([st[f"early/{r['clip_id']}"] for r in rs]),
                             "ut": np.array([float(st[f"utmos/{r['clip_id']}"]) for r in rs]),
                             "hinge": hinge([r["clip_id"] for r in rs])}
        S[L] = {"train": tr, "exam": ex, "dev_real": dev, "test_real": tests}
    return S


# ------------------------------------------------------------------ the candidate model
class Model:
    """score = base(+E28a) + gamma*tanh(u/tau) [E26, hi] + lam*z(rank) [E27] - kappa*hinge [E30L]."""

    def __init__(self, P, L, cfg):
        self.P, self.L, self.cfg = P, L, cfg

    def prepare(self, S):
        P, L, cfg, d, meta = self.P, self.L, self.cfg, self.P.d, self.P.meta
        self.cache = {}
        if cfg.get("gamma", 0) > 0:  # E26: residualise UTMOS on nuisance coordinates (MANGO clean + noisy, language L)
            k = meta["lang"] == L
            C = np.concatenate([P.nuis(d.clean[k]), P.nuis(d.noisy[self.P.noisy_idx][meta["lang"][self.P.noisy_idx] == L])])
            u = np.concatenate([P.ut_z(P.ut_c[k], L), P.ut_z(P.ut_noisy[meta["lang"][self.P.noisy_idx] == L], L)])
            X = np.column_stack([np.ones(len(C)), C])
            self.beta = np.linalg.lstsq(X, u, rcond=None)[0]
            if cfg.get("upred"):
                tts = k & np.isin(meta["system"], ("FS2", "VITS", "ST2"))
                A = S[L]["train"]
                Z = np.concatenate([P.zfeat(d.clean[tts]), P.zfeat(A["early"])])
                r = np.concatenate([self.ures(d.clean[tts], P.ut_c[tts], raw=True), self.ures(A["early"], A["ut"], raw=True)])
                self.wu = Z.T @ np.linalg.solve(Z @ Z.T + 1e4 * np.eye(len(Z)), r - r.mean())
                self.wu_b = r.mean()
        if cfg.get("lam", 0) > 0:  # E27 basis: remove deployed directions and the real-minus-TTS mean direction
            s = P.save
            dirs = [s["joint_all_w"]]
            if L == "hi" or True:
                lab = L
                w_per = s[f"per_{lab}_w"] / s[f"per_{lab}_sd"] * s["joint_all_sd"]
                dirs.append(w_per)
            Q, _ = np.linalg.qr(np.stack(dirs, axis=1))
            self.Q = Q
            k = meta["lang"] == L
            real = np.concatenate([P.zfeat(d.clean[k & (meta["system"] == "REF")]), P.zfeat(d.hi_nat if L == "hi" else d.ta_nat)])
            tts = P.zfeat(d.clean[k & np.isin(meta["system"], ("FS2", "VITS", "ST2"))])
            g = self.perp(real.mean(0, keepdims=True) - tts.mean(0, keepdims=True), gap=False)[0]
            self.vgap = g / (np.linalg.norm(g) + 1e-9)
            self.mango_idx = np.where(k)[0]
            self.Zm = self.perp(P.zfeat(d.clean[k]))
            from naturalness.strategies import strict_pairs
            pos = {g_: i for i, g_ in enumerate(self.mango_idx)}
            tts_pairs, _ = strict_pairs(meta)
            self.mp = [(pos[i], pos[j], float(meta["mos"][i] - meta["mos"][j])) for i, j, _ in tts_pairs if i in pos and j in pos]
            A = S[L]["train"]
            self.Za = self.perp(P.zfeat(A["early"]))
            if cfg.get("syscentre"):
                for sysn in set(A["sys"]):
                    m = A["sys"] == sysn
                    self.Za[m] -= self.Za[m].mean(0)
            Zm_all = self.perp(P.zfeat(d.clean[k]))
            self.rank_z = None  # set per fit
        return self

    def perp(self, Z, gap=True):
        Z = Z - (Z @ self.Q) @ self.Q.T
        if gap and hasattr(self, "vgap"):
            Z = Z - np.outer(Z @ self.vgap, self.vgap)
        return Z

    def ures(self, early, u, raw=False):
        uz = self.P.ut_z(u, self.L)
        r = uz - np.column_stack([np.ones(len(early)), self.P.nuis(early)]) @ self.beta
        if raw or not self.cfg.get("upred"):
            return r
        return r - (self.P.zfeat(early) @ self.wu + self.wu_b)

    def fit_rank(self, A, excl):
        """Dual ridge on MANGO TTS pair diffs (target dMOS) + arena training pair diffs (target GAP)."""
        cfg = self.cfg
        D = [self.Zm[i] - self.Zm[j] for i, j, _ in self.mp]
        y = [g for _, _, g in self.mp]
        if cfg.get("arena", True):
            for p in A["pairs"]:
                if excl & {p["model_a"], p["model_b"]}:
                    continue
                a, b = A["pos"][p["id_a"]], A["pos"][p["id_b"]]
                w, l = (a, b) if p["preference"] == p["model_a"] else (b, a)
                D.append(self.Za[w] - self.Za[l])
                y.append(cfg.get("gap", 5.0))
        D, y = np.array(D), np.array(y)
        W = D.T @ np.linalg.solve(D @ D.T + cfg.get("alpha", 1e4) * np.eye(len(D)), y)
        r = self.Zm @ W
        return W, (r.mean(), r.std() + 1e-9)

    def score(self, early, ut, hinge, W=None):
        P, L, cfg = self.P, self.L, self.cfg
        s = P.base(early, L, nap_D=cfg.get("napD", False))
        if cfg.get("gamma", 0) > 0 and L == "hi":
            s = s + cfg["gamma"] * tanh(self.ures(early, ut) / cfg["tau"])
        if cfg.get("lam", 0) > 0 and W is not None:
            Wv, (mu, sd) = W
            s = s + cfg["lam"] * ((self.perp(P.zfeat(early)) @ Wv - mu) / sd)
        if cfg.get("kappa", 0) > 0:
            s = s - cfg["kappa"] * hinge
        return s


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def evaluate(P, S, L, cfg, split):
    """split='dev': arena train shards (LOSO) + IVR dev real vs train TTS.  split='test': exam + unseen corpora."""
    from naturalness.exp_e19_arena_train import pair_acc

    m = Model(P, L, cfg).prepare(S)
    A_tr = S[L]["train"]
    A = A_tr if split == "dev" else S[L]["exam"]
    need_fit = cfg.get("lam", 0) > 0
    cache, correct, correct_vq = {}, [], []
    base_s = None
    for p in A["pairs"]:
        key = frozenset((p["model_a"], p["model_b"]))
        if key not in cache:
            W = m.fit_rank(A_tr, set(key)) if need_fit else None
            cache[key] = m.score(A["early"], A["ut"], A["hinge"], W)
        correct += pair_acc(cache[key], A, [p], "overall").tolist()
        correct_vq += pair_acc(cache[key], A, [p], "vq").tolist()
    W_all = m.fit_rank(A_tr, set()) if need_fit else None
    tts = m.score(A["early"], A["ut"], A["hinge"], W_all)
    out = {"arena": float(np.mean(correct)), "arena_vq": float(np.mean(correct_vq)) if correct_vq else float("nan")}
    if split == "dev":
        R = S[L]["dev_real"]
        out["real"] = auc(m.score(R["early"], R["ut"], R["hinge"], W_all), m.score(A_tr["early"], A_tr["ut"], A_tr["hinge"], W_all))
        out["score"] = 0.5 * (out["arena"] + out["real"])
    else:
        for corpus, R in S[L]["test_real"].items():
            out[f"real_{corpus}"] = auc(m.score(R["early"], R["ut"], R["hinge"], W_all), tts)
    return out


def main() -> None:
    started = time.time()
    P = Pipe()
    S = load_sets(P)
    print(f"ready ({time.time() - started:.0f}s)", flush=True)
    log = []
    chosen = {}
    for L in ("hi", "ta"):
        def run(cfg, tag):
            r = evaluate(P, S, L, cfg, "dev")
            log.append({"lang": L, "stage": tag, "cfg": json.dumps(cfg), **{k: round(v, 4) for k, v in r.items()}})
            print(f"  [{L}] {tag:10s} {json.dumps(cfg):95s} dev arena={r['arena']:.3f} real={r['real']:.3f} -> {r['score']:.4f}", flush=True)
            return r["score"]
        best_cfg, best = {}, run({}, "deployed")
        # greedy, one component at a time, each kept only if DEV improves
        grids = []
        if L == "hi":
            grids.append(("E28a", [{"napD": True}]))
            grids.append(("E26", [{"gamma": g, "tau": t, "upred": up} for g, t, up in product((0.15, 0.3, 0.5), (0.5, 1.0), (False, True))]))
        grids.append(("E27", [{"lam": lam, "alpha": a, "gap": 5.0, "syscentre": sc, "arena": ar}
                              for lam, a, sc, ar in product((0.25, 0.5, 1.0), (1e3, 1e4), (False, True), (True, False))
                              if not (sc and not ar)]))
        grids.append(("E30L", [{"kappa": k} for k in (0.25, 0.5, 1.0, 2.0)]))
        for tag, grid in grids:
            res = [(run({**best_cfg, **g}, tag), g) for g in grid]
            sc, g = max(res, key=lambda t: t[0])
            if sc > best + 1e-4:
                best, best_cfg = sc, {**best_cfg, **g}
                print(f"  [{L}] {tag} kept: {g} (dev {sc:.4f})", flush=True)
            else:
                print(f"  [{L}] {tag} not kept (best {sc:.4f} <= {best:.4f})", flush=True)
        chosen[L] = best_cfg
        print(f"[{L}] chosen by DEV: {best_cfg}  ({time.time() - started:.0f}s)", flush=True)

    # ---- final exam + unseen corpora, scored once for the deployed model and the chosen one
    rows = []
    for name, cfgs in (("e10b_anc0 (deployed)", {"hi": {}, "ta": {}}), ("chosen (E26-E30 by dev)", chosen)):
        res = {L: evaluate(P, S, L, cfgs[L], "test") for L in ("hi", "ta")}
        reals = [v for L in res for k, v in res[L].items() if k.startswith("real_")]
        gen = float(np.mean([res["hi"]["arena"], res["ta"]["arena"], np.mean(reals)]))
        row = {"model": name, "arena_hi": res["hi"]["arena"], "arena_ta": res["ta"]["arena"],
               "vq_hi": res["hi"]["arena_vq"], "vq_ta": res["ta"]["arena_vq"],
               **{f"{k}_{L}": v for L in res for k, v in res[L].items() if k.startswith("real_")}, "GEN": gen,
               "cfg_hi": json.dumps(cfgs["hi"]), "cfg_ta": json.dumps(cfgs["ta"])}
        rows.append(row)
        print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp_e26_combo_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    with open(RESULTS / "exp_e26_combo_dev.csv", "w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in log for k in r}, key=lambda k: ["lang", "stage", "cfg", "arena", "arena_vq", "real", "score"].index(k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log)
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e26_combo", "CPU", 0, round((time.time() - started) / 60, 2), "ok"])
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    import sys

    extract_dev() if sys.argv[1:] == ["extract_dev"] else main()
