"""Experiment E34: separate "is it real speech" from "which TTS is better" (E34a + E34c).

Why (E32/E33, reports/TTS system ranking metrics.md): e31_raw separates real speech from TTS well but ranks TTS
systems poorly (Blizzard 2015 TTS-only Spearman -0.28 vs UTMOS +0.43). Pretrained quality predictors (UTMOS,
Audiobox CE/PQ) rank TTS better but punish noisy real recordings, because they fold recording noise into quality.

E34a  environment-deconfounded quality q*: on REAL speech only (raw dev speech + MANGO REF clean and +20-28 dB
      noisy copies) fit q ~ a + b * env, env = Audiobox production complexity (how busy/noisy the recording is).
      q*(x) = q(x) - min(0, qenv(env(x)) - qenv(env_studio)); env_studio = median over clean MANGO REF clips.
      So noise no longer drags q down; clean clips are unchanged. q in {UTMOS, Audiobox CE, Audiobox PQ, mean
      of UTMOS* and CE*}. Score = z(e31_raw) + lam * z(q*), lam in {0.25, 0.5, 1}.
E34c  voiced-join discontinuity penalty D_join: from log-mel frames, the spectral acceleration of consecutive
      voiced frames (spike ratio P98 / median) and the P95 frame-to-frame F0 step (semitones). One-sided hinge
      above the 90th percentile of the same real speech: D = max(0, (r - tau_r)/sd_r) + max(0, (f - tau_f)/sd_f).
      Score -= gamma * D, gamma in {0.25, 0.5, 1}. Targets spliced / unit-selection joins.
(E34b, spliced-real counter-examples in training, needs new MMS extraction: later.)

Protocol, fixed before any result:
  1. Noise gate (MANGO clips, not test): a candidate is dropped if adding noise raises its TTS scores more than
     e31_raw's (+0.10 SD tolerance) or lowers its agreement on noisy TTS clips by more than 0.05.
  2. Among survivors, pick max DEV per language (arena training pairs + raw real dev vs arena training TTS);
     keep e31_raw unless DEV improves by >= 0.01.
  3. Score once on TEST: arena exam, unseen real corpora (GEN), Blizzard 2015 (TTS-only system Spearman, mean
     over the 6 tests, and natural > TTS AUC).
  4. Adopt only if GEN >= 0.704 AND Blizzard TTS ranking beats e31_raw's.

    python -m naturalness.exp_e34_deconfound join_extract     (waveform join features, cached)
    python -m naturalness.exp_e34_deconfound                  (gate, select, test)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

CACHE, RESULTS, LOGS, MODELS = Path("data/cache"), Path("results"), Path("logs"), Path("models")
JOIN = CACHE / "e34_join.npz"
CROP_S = 15
QS = ("utmos", "aes_ce", "aes_pq", "mix")
LAMS, GAMMAS = (0.25, 0.5, 1.0), (0.25, 0.5, 1.0)
MIN_GAIN, SHIFT_TOL, NOISY_TOL = 0.01, 0.10, 0.05


# ------------------------------------------------------------------ E34c features
def join_feats(w: np.ndarray) -> np.ndarray:
    import librosa
    import parselmouth

    w = np.asarray(w[: CROP_S * 16000], dtype=np.float64)
    if len(w) < 16000:
        return np.full(2, np.nan)
    S = librosa.feature.melspectrogram(y=w, sr=16000, n_fft=512, win_length=400, hop_length=160, n_mels=80)
    M = np.log(S + 1e-10).T
    rms = librosa.feature.rms(y=w, frame_length=400, hop_length=160)[0]
    zcr = librosa.feature.zero_crossing_rate(w, frame_length=400, hop_length=160)[0]
    n = min(len(M), len(rms), len(zcr))
    M, e_db, zcr = M[:n], 20 * np.log10(rms[:n] + 1e-9), zcr[:n]
    v = (e_db > np.percentile(e_db, 95) - 22) & (zcr < 0.15)
    t = np.where(v[:-2] & v[1:-1] & v[2:])[0] + 1
    r = np.nan
    if len(t) >= 20:
        a = np.linalg.norm(M[t + 1] - 2 * M[t] + M[t - 1], axis=1)
        r = float(np.percentile(a, 98) / (np.median(a) + 1e-9))
    f0 = parselmouth.Sound(w, 16000).to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=500).selected_array["frequency"]
    ok = (f0[1:] > 0) & (f0[:-1] > 0)
    df = np.nan
    if ok.sum() >= 20:
        df = float(np.percentile(np.abs(12 * np.log2(f0[1:][ok] / f0[:-1][ok])), 95))
    return np.array([r, df])


def stage_join_extract() -> None:
    import io
    from math import gcd

    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly

    from naturalness.common import load_audio_16k
    from naturalness.exp_e32_predictors import MANIFEST, NOISE_ITEMS
    from naturalness.keepawake import keep_awake
    from naturalness.noise import TEST_SNR, add_noise

    keep_awake()
    started = time.time()
    store = dict(np.load(JOIN)) if JOIN.exists() else {}
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    todo = [it for it in man["items"] if f"join/{it['key']}" not in store]
    need = {}
    for it in todo:
        if it["kind"] != "path":
            need.setdefault(it["kind"], set()).add(it["src"])
    audio = {}
    for kind, ids in need.items():
        for f in man["parquet"][kind]:
            for r in pq.read_table(f, columns=["audio_a", "audio_b"]).to_pylist():
                for side in ("audio_a", "audio_b"):
                    a = r[side]
                    if a is not None and a["path"] in ids and a["path"] not in audio:
                        audio[a["path"]] = a["bytes"]
    print(f"{len(todo)} manifest clips to do", flush=True)
    for i, it in enumerate(todo, 1):
        try:
            if it["kind"] == "path":
                w = load_audio_16k(it["src"])
            else:
                x, sr = sf.read(io.BytesIO(audio[it["src"]]), dtype="float32", always_2d=True)
                x = x.mean(axis=1)
                if sr != 16000:
                    g = gcd(int(sr), 16000)
                    x = resample_poly(x, 16000 // g, int(sr) // g)
                w = x
            store[f"join/{it['key']}"] = join_feats(w)
        except Exception as e:
            print(f"  skip {it['key']}: {e}", flush=True)
        if i % 250 == 0:
            np.savez(JOIN, **store)
            print(f"  {i}/{len(todo)} ({time.time() - started:.0f}s)", flush=True)
    for it in json.loads(NOISE_ITEMS.read_text(encoding="utf-8")):
        if f"join/mango_noisy/{it['clip_id']}" in store:
            continue
        w = load_audio_16k(it["path"])
        store[f"join/mango_clean/{it['clip_id']}"] = join_feats(w)
        store[f"join/mango_noisy/{it['clip_id']}"] = join_feats(add_noise(w, it["clip_id"], "test", TEST_SNR))
    np.savez(JOIN, **store)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ evaluation
def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


class Data:
    def __init__(self):
        from naturalness import exp_e32_predictors as e32
        from naturalness.exp_e10_hindi_native import Data as E10Data
        from naturalness.exp_e18_ood import STORE as E18
        from naturalness.exp_e26_combo import DEV_STORE
        from naturalness.exp_e33_blizzard import TASKS, clips as bz_clips, mos_table

        self.X = X = e32.Sets()
        self.pred = np.load(e32.STORE)
        self.join = np.load(JOIN) if JOIN.exists() else None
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
        # MANGO noise-check clips (training-side data, used for the gate and the q-env fit)
        d = E10Data()
        meta = d.meta
        pos = {r["clip_id"]: i for i, r in enumerate(meta["table"])}
        noisy = np.load(CACHE / "early_noisy.npz")
        items = json.loads(e32.NOISE_ITEMS.read_text(encoding="utf-8"))
        self.mango = {}
        for L in ("hi", "ta"):
            its = [it["clip_id"] for it in items if meta["lang"][pos[it["clip_id"]]] == L and f"noisy/{it['clip_id']}" in noisy.files]
            idx = np.array([pos[c] for c in its])
            self.mango[L] = {"ids": its, "sys": meta["system"][idx], "mos": meta["mos"][idx], "Ec": d.clean[idx],
                             "En": np.stack([noisy[f"noisy/{c}"] for c in its])}
        # Blizzard
        bzs = np.load(CACHE / "e33_blizzard.npz")
        self.bz = {}
        for L in ("hi", "ta"):
            tests = []
            for (LL, sec) in TASKS:
                if LL != L:
                    continue
                mos = mos_table(L, sec)
                sub = [c for c in bz_clips() if c[2] == L and c[3] == sec and f"early/{c[0]}" in bzs.files and mos and c[4] in mos]
                if sub:
                    tests.append({"sec": sec, "keys": [f"bz/{c[0]}" for c in sub], "sys": np.array([c[4] for c in sub]),
                                  "early": np.stack([bzs[f"early/{c[0]}"] for c in sub]), "mos": mos})
            self.bz[L] = tests

    def val(self, name, keys):
        if name == "utmos":
            return np.array([self.ut.get(k, np.nan) for k in keys])
        if name in ("join_r", "join_f"):
            j = 0 if name == "join_r" else 1
            f = self.join.files if self.join is not None else []
            return np.array([float(self.join[f"join/{k}"][j]) if f"join/{k}" in f else np.nan for k in keys])
        f = self.pred.files
        return np.array([float(self.pred[f"{name}/{k}"]) if f"{name}/{k}" in f else np.nan for k in keys])


class Model:
    """Per-language E34 scorer fit on real speech (q-env, join thresholds) and DEV z-scales."""

    def __init__(self, D: Data, L: str):
        self.D, self.L = D, L
        X = D.X
        tr, dev = X.S[L]["train"], X.S[L]["dev_real"]
        m = D.mango[L]
        ref_clean = [f"mango_clean/{c}" for c, s in zip(m["ids"], m["sys"]) if s == "REF"]
        ref_noisy = [f"mango_noisy/{c}" for c, s in zip(m["ids"], m["sys"]) if s == "REF"]
        real_keys = list(dev["keys"]) + ref_clean + ref_noisy
        env = D.val("aes_pc", real_keys)
        self.env_studio = float(np.nanmedian(D.val("aes_pc", ref_clean)))
        self.qenv = {}
        for q in ("utmos", "aes_ce", "aes_pq"):
            y = D.val(q, real_keys)
            ok = np.isfinite(y) & np.isfinite(env)
            self.qenv[q] = np.polyfit(env[ok], y[ok], 1) if ok.sum() > 30 else None
        # join thresholds from the same real speech
        self.jt = {}
        for name in ("join_r", "join_f"):
            v = D.val(name, real_keys)
            v = v[np.isfinite(v)]
            self.jt[name] = (float(np.percentile(v, 90)), float(v.std() + 1e-9)) if len(v) > 30 else None
        # z-scales from arena training TTS clips (DEV)
        b = X.base(tr["early"], L)
        self.zb = (b.mean(), b.std() + 1e-9)
        self.zq = {}
        for q in ("utmos", "aes_ce", "aes_pq"):
            v = self.qstar(q, tr["keys"])
            self.zq[q] = (np.nanmean(v), np.nanstd(v) + 1e-9, np.nanmedian(v)) if np.isfinite(v).sum() > 30 else None

    def qstar(self, q, keys):
        v = self.D.val(q, keys)
        if self.qenv.get(q) is None:
            return v
        a, b = self.qenv[q][0], self.qenv[q][1]
        e = self.D.val("aes_pc", keys)
        corr = np.minimum(0.0, (a * e + b) - (a * self.env_studio + b))
        return v - np.where(np.isfinite(corr), corr, 0.0)

    def zqs(self, q, keys):
        if q == "mix":
            return 0.5 * (self.zqs("utmos", keys) + self.zqs("aes_ce", keys))
        mu, sd, med = self.zq[q]
        v = self.qstar(q, keys)
        return (np.where(np.isfinite(v), v, med) - mu) / sd

    def djoin(self, keys):
        out = np.zeros(len(keys))
        for name in ("join_r", "join_f"):
            if self.jt.get(name) is None:
                continue
            tau, sd = self.jt[name]
            v = self.D.val(name, keys)
            out += np.where(np.isfinite(v), np.maximum(0.0, (v - tau) / sd), 0.0)
        return out

    def score(self, cfg, E, keys):
        s = (self.D.X.base(E.astype(np.float64), self.L) - self.zb[0]) / self.zb[1]
        if cfg.get("q"):
            s = s + cfg["lam"] * self.zqs(cfg["q"], keys)
        if cfg.get("gamma"):
            s = s - cfg["gamma"] * self.djoin(keys)
        return s


def noise_check(Mdl: Model, cfg):
    from scipy.stats import spearmanr

    m = Mdl.D.mango[Mdl.L]
    c = Mdl.score(cfg, m["Ec"], [f"mango_clean/{x}" for x in m["ids"]])
    n = Mdl.score(cfg, m["En"], [f"mango_noisy/{x}" for x in m["ids"]])
    tts = ~np.isin(m["sys"], ["REF", "ANC"])
    return {"tts_shift": float((n - c)[tts].mean()), "noisy_above": float((n > c)[tts].mean()),
            "noisy_srcc": float(spearmanr(n[tts], m["mos"][tts]).statistic),
            "clean_srcc": float(spearmanr(c[tts], m["mos"][tts]).statistic)}


def pair_acc(score, A, axis="overall"):
    from naturalness.exp_e19_arena_train import pair_acc as pa
    return float(pa(score, A, A["pairs"], axis).mean())


def blizzard(Mdl: Model, cfg):
    from scipy.stats import spearmanr

    sr, nat = [], []
    for t in Mdl.D.bz[Mdl.L]:
        s = Mdl.score(cfg, t["early"], t["keys"])
        systems = sorted(set(t["sys"]))
        tts = [x for x in systems if x != "A"]
        sr.append(float(spearmanr([s[t["sys"] == x].mean() for x in tts], [np.mean(t["mos"][x]) for x in tts]).statistic))
        if "A" in systems:
            nat.append(auc(s[t["sys"] == "A"], s[t["sys"] != "A"]))
    return sr, nat


def main() -> None:
    started = time.time()
    D = Data()
    cands = [{}] + [{"q": q, "lam": l} for q, l in product(QS, LAMS)] + [{"gamma": g} for g in GAMMAS] \
        + [{"q": q, "lam": l, "gamma": g} for q, l, g in product(QS, LAMS, GAMMAS)]
    rows, chosen, models = [], {}, {}
    for L in ("hi", "ta"):
        Mdl = models[L] = Model(D, L)
        print(f"[{L}] q-env slopes " + ", ".join(f"{q}: {None if v is None else round(float(v[0]), 3)}" for q, v in Mdl.qenv.items())
              + f"; join thresholds {Mdl.jt}", flush=True)
        tr, dev = D.X.S[L]["train"], D.X.S[L]["dev_real"]
        base_nc = noise_check(Mdl, {})
        best, base_dev = None, None
        for cfg in cands:
            if cfg.get("gamma") and D.join is None:
                continue
            nc = noise_check(Mdl, cfg)
            gate = (nc["tts_shift"] <= base_nc["tts_shift"] + SHIFT_TOL) and (nc["noisy_srcc"] >= base_nc["noisy_srcc"] - NOISY_TOL)
            s_tr = Mdl.score(cfg, tr["early"], tr["keys"])
            s_dev = Mdl.score(cfg, dev["early"], dev["keys"])
            r = {"lang": L, "cfg": json.dumps(cfg), "arena": pair_acc(s_tr, tr), "real": auc(s_dev, s_tr), **nc, "gate": gate}
            r["dev"] = 0.5 * (r["arena"] + r["real"])
            rows.append(r)
            if not cfg:
                base_dev = r["dev"]
            if gate and (best is None or r["dev"] > best["dev"]):
                best = r
        chosen[L] = json.loads(best["cfg"]) if best["dev"] >= base_dev + MIN_GAIN else {}
        print(f"[{L}] e31_raw DEV {base_dev:.4f} noise {base_nc}; best gated {best['cfg']} DEV {best['dev']:.4f} -> chosen {chosen[L]}", flush=True)
        for r in sorted([x for x in rows if x["lang"] == L], key=lambda x: -x["dev"])[:6]:
            print(f"   {r['cfg']:55s} dev {r['dev']:.3f} arena {r['arena']:.3f} real {r['real']:.3f} shift {r['tts_shift']:+.2f} noisy {r['noisy_srcc']:.3f} gate {r['gate']}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp_e34_dev.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])

    # ---------------- TEST, once
    out = []
    for name, cfgs in (("e31_raw (default)", {"hi": {}, "ta": {}}), ("E34 chosen", chosen)):
        row, reals, bzr, bzn = {"model": name, "cfg": json.dumps(cfgs)}, [], [], []
        for L in ("hi", "ta"):
            Mdl, X = models[L], D.X
            ex = X.S[L]["exam"]
            s_ex = Mdl.score(cfgs[L], ex["early"], ex["keys"])
            row[f"arena_{L}"], row[f"vq_{L}"] = pair_acc(s_ex, ex), pair_acc(s_ex, ex, "vq")
            for corpus, R in X.S[L]["test_real"].items():
                row[f"real_{corpus}_{L}"] = auc(Mdl.score(cfgs[L], R["early"], R["keys"]), s_ex)
                reals.append(row[f"real_{corpus}_{L}"])
            sr, nat = blizzard(Mdl, cfgs[L])
            row[f"bz_tts_srcc_{L}"], row[f"bz_nat_auc_{L}"] = float(np.mean(sr)), float(np.mean(nat))
            bzr += sr
            bzn += nat
        row["GEN"] = float(np.mean([row["arena_hi"], row["arena_ta"], np.mean(reals)]))
        row["bz_tts_srcc"], row["bz_nat_auc"] = float(np.mean(bzr)), float(np.mean(bzn))
        out.append(row)
        print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    base, new = out
    adopt = bool(chosen["hi"] or chosen["ta"]) and new["GEN"] >= 0.704 and new["bz_tts_srcc"] > base["bz_tts_srcc"]
    print(f"ADOPT: {adopt}", flush=True)
    with open(RESULTS / "exp_e34_test.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in out])
    (RESULTS / "exp_e34_chosen.json").write_text(json.dumps({"chosen": chosen, "adopt": adopt}), encoding="utf-8")
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as fh:
        csv.writer(fh).writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e34_deconfound", "CPU", 0, round((time.time() - started) / 60, 2), "ok"])
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    {"join_extract": stage_join_extract}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
