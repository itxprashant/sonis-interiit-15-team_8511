"""Experiment E32: off-the-shelf speech-quality predictors as an add-on to e31_raw.

Why (REPORT_NATURALNESS.md, section 6): the arena is decided mostly by which system made a clip, and
our model orders the six commercial Hindi systems at chance (0.53). UTMOS orders them better (0.59) but
penalises real noisy speech. Other pretrained predictors may carry a better "synthetic artefact" signal.
This finishes E14's idea, which was paused after 50 clips.

Predictors (none trained on any of our data; all run on CPU):
  distill_mos      Distill-MOS v7 (Microsoft, MIT): distilled XLS-R speech-quality model
  squim_stoi/pesq/sisdr   TorchAudio-SQUIM objective: reference-free STOI, PESQ, SI-SDR estimates
  aes_ce/cu/pc/pq  Audiobox Aesthetics (Meta, CC-BY-4.0): content enjoyment / usefulness,
                   production complexity / quality
(NISQA was considered for its "discontinuity" dimension but its weights are CC BY-NC-SA, so it is
 left out of a deployable evaluator. UTMOS was already tested as an add-on in E26.)

Protocol (fixed before any result):
  1. extract all predictors on DEV clips only (arena training-shard clips + raw real dev speech);
  2. per language, candidates = e31_raw alone, or z(e31_raw) + w * z(signal) for each of the 8 signals
     and w in {0.25, 0.5, 1}; z-scales from the arena training TTS clips; higher is better for all;
  3. pick max DEV = 0.5 * arena-training pair accuracy + 0.5 * AUC(real dev speech > arena training TTS);
     keep e31_raw unless DEV improves by >= 0.01;
  4. extract only the chosen predictor on TEST clips and score once: arena final exam, unseen real
     corpora (GEN) and the Blizzard 2015 system-level test (E33).

    .venv/Scripts/python.exe         -m naturalness.exp_e32_predictors manifest
    .venv_indicf5/Scripts/python.exe -m naturalness.exp_e32_predictors extract dev [--groups distill,squim,aes]
    .venv/Scripts/python.exe         -m naturalness.exp_e32_predictors select
    .venv_indicf5/Scripts/python.exe -m naturalness.exp_e32_predictors extract test --groups <chosen>
    .venv/Scripts/python.exe         -m naturalness.exp_e32_predictors eval
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

CACHE, RESULTS, LOGS, MODELS = Path("data/cache"), Path("results"), Path("logs"), Path("models")
MANIFEST = CACHE / "e32_manifest.json"
STORE = CACHE / "e32_predictors.npz"
GROUPS = {"distill": ("distill_mos",), "squim": ("squim_stoi", "squim_pesq", "squim_sisdr"),
          "aes": ("aes_ce", "aes_cu", "aes_pc", "aes_pq")}
SIGNALS = [s for g in GROUPS.values() for s in g]
WEIGHTS = (0.25, 0.5, 1.0)
MIN_GAIN = 0.01
CROP_S = 10


# ------------------------------------------------------------------ manifest (main venv)
def stage_manifest() -> None:
    from huggingface_hub import hf_hub_download

    from naturalness.exp_e16_speecharena import shard_files
    from naturalness.exp_e18_ood import STORE as E18, pick_real
    from naturalness.exp_e19_arena_train import N_SHARDS, REPO, REV, load_arena, shard_ids
    from naturalness.exp_e26_combo import dev_real_rows
    from naturalness.exp_e33_blizzard import clips as bz_clips

    items, parquet = [], {}
    for L in ("hi", "ta"):
        tr, ex = load_arena(L, "train"), load_arena(L, "exam")
        items += [{"key": f"arena/{c}", "kind": f"train_{L}", "src": c, "split": "dev"} for c in tr["ids"]]
        items += [{"key": f"arena/{c}", "kind": f"exam_{L}", "src": c, "split": "test"} for c in ex["ids"]]
        parquet[f"exam_{L}"] = [str(p) for p in shard_files(L)]
        parquet[f"train_{L}"] = [str(hf_hub_download(REPO, f"{L}/val-{s:05d}-of-{N_SHARDS[L]:05d}.parquet",
                                                     repo_type="dataset", revision=REV)) for s in shard_ids(L)[1]]
        items += [{"key": f"real/{r['clip_id']}", "kind": "path", "src": r["path"], "split": "dev"} for r in dev_real_rows()[L]]
    st18 = np.load(E18)
    items += [{"key": f"real/{r['clip_id']}", "kind": "path", "src": r["path"], "split": "test"}
              for r in pick_real(10**6) if f"early/{r['clip_id']}" in st18.files]
    items += [{"key": f"bz/{k}", "kind": "path", "src": p, "split": "test"} for k, p, *_ in bz_clips()]
    seen, out = set(), []
    for it in items:
        if it["key"] not in seen:
            seen.add(it["key"])
            out.append(it)
    MANIFEST.write_text(json.dumps({"items": out, "parquet": parquet}, ensure_ascii=False), encoding="utf-8")
    print({s: sum(it["split"] == s for it in out) for s in ("dev", "test")}, flush=True)


# ------------------------------------------------------------------ extract (isolated venv: torchaudio + audiobox)
def stage_extract(split: str, groups: list[str], budget_min: float) -> None:
    import hashlib
    import io
    from math import gcd

    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly

    from naturalness.keepawake import keep_awake

    keep_awake()
    started = time.time()
    torch.set_num_threads(8)
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    store = dict(np.load(STORE)) if STORE.exists() else {}
    want = [s for g in groups for s in GROUPS[g]]
    todo = [it for it in man["items"] if it["split"] == split and any(f"{s}/{it['key']}" not in store for s in want)]
    todo.sort(key=lambda it: hashlib.sha256(f"e32|{it['key']}".encode()).hexdigest())  # interleave sets
    print(f"{split}: {len(todo)} clips to extract for {groups}", flush=True)

    def to16(x, sr):
        x = x.mean(axis=1) if x.ndim == 2 else x
        if sr != 16000:
            g = gcd(int(sr), 16000)
            x = resample_poly(x, 16000 // g, int(sr) // g)
        return np.ascontiguousarray(x[: CROP_S * 16000], dtype=np.float32)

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

    models = {}
    if "distill" in groups:
        import distillmos
        models["distill"] = distillmos.ConvTransformerSQAModel().eval()
    if "squim" in groups:
        from torchaudio.pipelines import SQUIM_OBJECTIVE
        models["squim"] = SQUIM_OBJECTIVE.get_model().eval()
    if "aes" in groups:
        from audiobox_aesthetics.infer import initialize_predictor
        models["aes"] = initialize_predictor()

    for i, it in enumerate(todo, 1):
        if time.time() - started > budget_min * 60:
            print(f"time budget reached after {i - 1}", flush=True)
            break
        try:
            if it["kind"] == "path":
                x, sr = sf.read(it["src"], dtype="float32", always_2d=True)
            else:
                x, sr = sf.read(io.BytesIO(audio[it["src"]]), dtype="float32", always_2d=True)
            w = to16(x, sr)
        except Exception as e:  # unreadable: left missing, treated as neutral
            print(f"  skip {it['key']}: {e}", flush=True)
            continue
        if len(w) < 16000:
            w = np.pad(w, (0, 16000 - len(w)))
        t = torch.from_numpy(w)[None]
        with torch.inference_mode():
            if "distill" in models:
                store[f"distill_mos/{it['key']}"] = np.array(float(models["distill"](t)))
            if "squim" in models:
                for name, v in zip(GROUPS["squim"], models["squim"](t)):
                    store[f"{name}/{it['key']}"] = np.array(float(v[0]))
            if "aes" in models:
                a = models["aes"].forward([{"path": t, "sample_rate": 16000}])[0]
                for name, k in zip(GROUPS["aes"], ("CE", "CU", "PC", "PQ")):
                    store[f"{name}/{it['key']}"] = np.array(float(a[k]))
        if i % 50 == 0 or i == len(todo):
            np.savez(STORE, **store)
            print(f"  {i}/{len(todo)} ({time.time() - started:.0f}s)", flush=True)
    np.savez(STORE, **store)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ shared scoring (main venv)
def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


class Sets:
    def __init__(self):
        from naturalness.exp_e18_ood import CORPORA, LANG, STORE as E18, pick_real
        from naturalness.exp_e19_arena_train import load_arena
        from naturalness.exp_e26_combo import DEV_STORE, dev_real_rows
        from naturalness.train_e10b_anc0 import score_arrays

        save = dict(np.load(MODELS / "naturalness_e31_raw.npz"))
        zs = json.loads((MODELS / "naturalness_e31_raw_meta.json").read_text(encoding="utf-8"))["z"]
        self.base = lambda E, L: score_arrays(save, zs, E.astype(np.float64), L)
        self.pred = np.load(STORE) if STORE.exists() else None
        dv, st = np.load(DEV_STORE), np.load(E18)
        real = [r for r in pick_real(10**6) if f"early/{r['clip_id']}" in st.files]
        self.S = {}
        for L in ("hi", "ta"):
            tr, ex = load_arena(L, "train"), load_arena(L, "exam")
            rr = [r for r in dev_real_rows()[L] if f"early/{r['clip_id']}" in dv.files]
            dev = {"keys": [f"real/{r['clip_id']}" for r in rr], "early": np.stack([dv[f"early/{r['clip_id']}"] for r in rr])}
            tests = {}
            for corpus, language in CORPORA:
                if LANG[language] == L:
                    rs = [r for r in real if r["corpus"] == corpus and r["lang"] == L]
                    tests[corpus] = {"keys": [f"real/{r['clip_id']}" for r in rs],
                                     "early": np.stack([st[f"early/{r['clip_id']}"] for r in rs])}
            for A in (tr, ex):
                A["keys"] = [f"arena/{c}" for c in A["ids"]]
            self.S[L] = {"train": tr, "exam": ex, "dev_real": dev, "test_real": tests}

    def signal(self, name, keys):
        """Predictor values; missing clips get NaN (replaced by the reference median when z-scoring)."""
        f = self.pred.files if self.pred is not None else []
        return np.array([float(self.pred[f"{name}/{k}"]) if f"{name}/{k}" in f else np.nan for k in keys])

    def zref(self, L):
        """z-scales from the arena training TTS clips (DEV data)."""
        tr = self.S[L]["train"]
        b = self.base(tr["early"], L)
        ref = {"base": (b.mean(), b.std() + 1e-9)}
        for s in SIGNALS:
            v = self.signal(s, tr["keys"])
            if np.isfinite(v).sum() > 20:
                ref[s] = (np.nanmedian(v), np.nanmean(v), np.nanstd(v) + 1e-9)
        return ref

    def score(self, L, cfg, E, keys, ref):
        zb = (self.base(E, L) - ref["base"][0]) / ref["base"][1]
        if not cfg:
            return zb
        med, mu, sd = ref[cfg["signal"]]
        v = self.signal(cfg["signal"], keys)
        v = np.where(np.isfinite(v), v, med)
        return zb + cfg["w"] * (v - mu) / sd


def pair_acc(score, A, axis="overall"):
    from naturalness.exp_e19_arena_train import pair_acc as pa
    return float(pa(score, A, A["pairs"], axis).mean())


# ------------------------------------------------------------------ select (DEV only)
def stage_select() -> None:
    started = time.time()
    X = Sets()
    rows, chosen = [], {}
    for L in ("hi", "ta"):
        ref = X.zref(L)
        tr, dev = X.S[L]["train"], X.S[L]["dev_real"]
        # screen: each signal alone
        for s in SIGNALS:
            if s not in ref:
                continue
            v_tr, v_dev = X.signal(s, tr["keys"]), X.signal(s, dev["keys"])
            v_tr = np.where(np.isfinite(v_tr), v_tr, ref[s][0])
            v_dev = np.where(np.isfinite(v_dev), v_dev, ref[s][0])
            rows.append({"lang": L, "stage": "screen (signal alone)", "cfg": s, "arena": pair_acc(v_tr, tr),
                         "arena_vq": pair_acc(v_tr, tr, "vq"), "real": auc(v_dev, v_tr)})
        cands = [{}] + [{"signal": s, "w": w} for s in SIGNALS if s in ref for w in WEIGHTS]
        best = None
        for cfg in cands:
            s_tr = X.score(L, cfg, tr["early"], tr["keys"], ref)
            s_dev = X.score(L, cfg, dev["early"], dev["keys"], ref)
            r = {"lang": L, "stage": "e31_raw + signal" if cfg else "e31_raw", "cfg": json.dumps(cfg),
                 "arena": pair_acc(s_tr, tr), "arena_vq": pair_acc(s_tr, tr, "vq"), "real": auc(s_dev, s_tr)}
            r["dev"] = 0.5 * (r["arena"] + r["real"])
            rows.append(r)
            if not cfg:
                base_dev = r["dev"]
            if best is None or r["dev"] > best["dev"]:
                best = r
        chosen[L] = json.loads(best["cfg"]) if best["dev"] >= base_dev + MIN_GAIN else {}
        print(f"[{L}] e31_raw DEV {base_dev:.4f}; best {best['cfg']} DEV {best['dev']:.4f} -> chosen {chosen[L]}", flush=True)
    for r in rows:
        if r["stage"].startswith("screen"):
            print(f"  {r['lang']} {r['cfg']:12s} arena {r['arena']:.3f}  vq {r['arena_vq']:.3f}  real>TTS {r['real']:.3f}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp_e32_dev.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["lang", "stage", "cfg", "arena", "arena_vq", "real", "dev"])
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    (RESULTS / "exp_e32_chosen.json").write_text(json.dumps(chosen), encoding="utf-8")
    print(f"chosen: {chosen}  ({(time.time() - started) / 60:.1f} min)", flush=True)


# ------------------------------------------------------------------ eval (TEST, once)
def stage_eval() -> None:
    from scipy.stats import spearmanr

    from naturalness.exp_e33_blizzard import TASKS, clips as bz_clips, mos_table

    started = time.time()
    chosen = json.loads((RESULTS / "exp_e32_chosen.json").read_text(encoding="utf-8"))
    X = Sets()
    rows = []
    bz = np.load(CACHE / "e33_blizzard.npz") if (CACHE / "e33_blizzard.npz").exists() else None
    for name, cfgs in (("e31_raw (default)", {"hi": {}, "ta": {}}), ("E32 chosen", chosen)):
        row, reals = {"model": name, "cfg": json.dumps(cfgs)}, []
        for L in ("hi", "ta"):
            ref = X.zref(L)
            ex = X.S[L]["exam"]
            s_ex = X.score(L, cfgs[L], ex["early"], ex["keys"], ref)
            row[f"arena_{L}"], row[f"vq_{L}"] = pair_acc(s_ex, ex), pair_acc(s_ex, ex, "vq")
            for corpus, R in X.S[L]["test_real"].items():
                row[f"real_{corpus}_{L}"] = auc(X.score(L, cfgs[L], R["early"], R["keys"], ref), s_ex)
                reals.append(row[f"real_{corpus}_{L}"])
            if bz is not None:
                its = [c for c in bz_clips() if c[2] == L and f"early/{c[0]}" in bz.files]
                sr, nat = [], []
                for sec in ("RD", "SUS", "ML"):
                    mos = mos_table(L, sec)
                    sub = [c for c in its if c[3] == sec and mos and c[4] in mos]
                    if not sub:
                        continue
                    E = np.stack([bz[f"early/{c[0]}"] for c in sub])
                    sc = X.score(L, cfgs[L], E, [f"bz/{c[0]}" for c in sub], ref)
                    sy = np.array([c[4] for c in sub])
                    systems = sorted(set(sy))
                    tts = [s for s in systems if s != "A"]
                    sr.append(spearmanr([sc[sy == s].mean() for s in tts], [np.mean(mos[s]) for s in tts]).statistic)
                    if "A" in systems:
                        nat.append(auc(sc[sy == "A"], sc[sy != "A"]))
                row[f"blizzard_sys_srcc_tts_{L}"] = float(np.mean(sr)) if sr else float("nan")
                row[f"blizzard_nat_auc_{L}"] = float(np.mean(nat)) if nat else float("nan")
        row["GEN"] = float(np.mean([row["arena_hi"], row["arena_ta"], np.mean(reals)]))
        rows.append(row)
        print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    with open(RESULTS / "exp_e32_test.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as fh:
        csv.writer(fh).writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e32_predictors", "CPU", 0, round((time.time() - started) / 60, 2), "ok"])


# ------------------------------------------------------------------ noise check (after the test, before adoption)
# Does the chosen add-on reward recording noise itself? Same MANGO clips clean vs with 20-28 dB noise
# (the robust.py noisy test copies, regenerated identically). A naturalness score should not rise when
# noise is added to a TTS clip.
NOISE_ITEMS = CACHE / "e32_noise_items.json"


def stage_noise_items() -> None:
    from naturalness.robust import noisy_subset
    from naturalness.strategies import load

    _, meta = load()
    table = meta["table"]
    items = [{"clip_id": table[i]["clip_id"], "path": table[i]["audio_path"]} for i in noisy_subset(meta)]
    NOISE_ITEMS.write_text(json.dumps(items), encoding="utf-8")
    print(f"{len(items)} clips", flush=True)


def stage_noise_extract() -> None:
    import torch
    from audiobox_aesthetics.infer import initialize_predictor

    from naturalness.common import load_audio_16k
    from naturalness.keepawake import keep_awake
    from naturalness.noise import TEST_SNR, add_noise

    keep_awake()
    started = time.time()
    torch.set_num_threads(8)
    store = dict(np.load(STORE)) if STORE.exists() else {}
    aes = initialize_predictor()
    items = json.loads(NOISE_ITEMS.read_text(encoding="utf-8"))
    for i, it in enumerate(items, 1):
        w = load_audio_16k(it["path"])
        for tag, wave in (("clean", w), ("noisy", add_noise(w, it["clip_id"], "test", TEST_SNR))):
            if f"aes_ce/mango_{tag}/{it['clip_id']}" not in store:  # all four axes (E34 needs CE/PQ too)
                x = torch.from_numpy(np.ascontiguousarray(wave[: CROP_S * 16000], dtype=np.float32))[None]
                with torch.inference_mode():
                    a = aes.forward([{"path": x, "sample_rate": 16000}])[0]
                for name, k in zip(GROUPS["aes"], ("CE", "CU", "PC", "PQ")):
                    store[f"{name}/mango_{tag}/{it['clip_id']}"] = np.array(float(a[k]))
        if i % 50 == 0 or i == len(items):
            np.savez(STORE, **store)
            print(f"  {i}/{len(items)} ({time.time() - started:.0f}s)", flush=True)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


def stage_noise_eval() -> None:
    from scipy.stats import spearmanr

    from naturalness.exp_e10_hindi_native import Data

    chosen = json.loads((RESULTS / "exp_e32_chosen.json").read_text(encoding="utf-8"))
    X = Sets()
    d = Data()
    meta = d.meta
    pos = {r["clip_id"]: i for i, r in enumerate(meta["table"])}
    noisy = np.load(CACHE / "early_noisy.npz")
    pred = np.load(STORE)
    items = json.loads(NOISE_ITEMS.read_text(encoding="utf-8"))
    rows = []
    for L in ("hi", "ta"):
        ref = X.zref(L)
        its = [it for it in items if meta["lang"][pos[it["clip_id"]]] == L and f"noisy/{it['clip_id']}" in noisy.files]
        idx = np.array([pos[it["clip_id"]] for it in its])
        sysn = meta["system"][idx]
        mos = meta["mos"][idx]
        Ec = d.clean[idx]
        En = np.stack([noisy[f"noisy/{it['clip_id']}"] for it in its])
        pc_c = np.array([float(pred[f"aes_pc/mango_clean/{it['clip_id']}"]) for it in its])
        pc_n = np.array([float(pred[f"aes_pc/mango_noisy/{it['clip_id']}"]) for it in its])
        for name, cfg in (("e31_raw", {}), ("E32 chosen", chosen[L])):
            def sc(E, pc):
                zb = (X.base(E, L) - ref["base"][0]) / ref["base"][1]
                if not cfg:
                    return zb
                _, mu, sd = ref[cfg["signal"]]
                return zb + cfg["w"] * (pc - mu) / sd
            c, n = sc(Ec, pc_c), sc(En, pc_n)
            tts = ~np.isin(sysn, ["REF", "ANC"])
            row = {"lang": L, "model": name,
                   "tts_shift_z": float((n - c)[tts].mean()), "tts_noisy_above_clean": float((n > c)[tts].mean()),
                   "ref_shift_z": float((n - c)[sysn == "REF"].mean()),
                   "noisy_srcc_tts": float(spearmanr(n[tts], mos[tts]).statistic),
                   "clean_srcc_tts": float(spearmanr(c[tts], mos[tts]).statistic)}
            rows.append(row)
            print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    with open(RESULTS / "exp_e32_noisecheck.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])


if __name__ == "__main__":
    import sys as _sys

    if len(_sys.argv) > 1 and _sys.argv[1] in ("noise_items", "noise_extract", "noise_eval"):
        {"noise_items": stage_noise_items, "noise_extract": stage_noise_extract, "noise_eval": stage_noise_eval}[_sys.argv[1]]()
        raise SystemExit
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["manifest", "extract", "select", "eval"])
    ap.add_argument("split", nargs="?", default="dev", choices=["dev", "test"])
    ap.add_argument("--groups", default="distill,squim,aes")
    ap.add_argument("--budget_min", type=float, default=55.0)
    a = ap.parse_args()
    if a.stage == "manifest":
        stage_manifest()
    elif a.stage == "extract":
        stage_extract(a.split, a.groups.split(","), a.budget_min)
    elif a.stage == "select":
        stage_select()
    else:
        stage_eval()
