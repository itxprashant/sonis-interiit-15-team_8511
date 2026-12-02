"""Experiment E37: what does each NAP nuisance group do in e31_raw, and is real > TTS only a channel cue?

(1) Ablation (stage `ablate`). e31_raw's NAP basis per layer is the top-2 right singular vectors of three
    balanced groups: clean-minus-noisy MANGO differences, one everyday-minus-studio channel shift, and
    MANGO's per-system mean offsets. Variants rebuild the whole model (MANGO folds, final fit) with:
      full            the deployed recipe (reproduces e31_raw)
      no_system       system means left out of the basis
      no_channel      channel shift left out
      no_nap          k = 0 (nothing projected)
    Reported per variant: MANGO leave-one-TTS-system-out Spearman (clean / noisy, joint+per heads combined by
    the E10b rule, as the E31 guard), arena exam accuracy, real-vs-TTS AUC on the four unseen corpora, GEN, and
    the noise check (TTS score shift in SD when 20-28 dB noise is added to MANGO TTS clips).
    Test data is scored once per variant; nothing is selected here (this is an ablation, not a model change).

(2) Channel-matched control (stages `extract`, `channel`). A fixed hash-chosen subset of the arena exam TTS
    clips is passed through a phone-like channel: 20-28 dB coloured noise (same generator as the noise check),
    then telephone band (300-3400 Hz band-pass, 8 kHz resample). Real-vs-TTS AUC on the unseen real corpora is
    recomputed against these degraded TTS clips. If the AUC stays high, e31_raw does not separate real from
    TTS by the recording channel alone.

    python -m naturalness.exp_e37_nap_ablation ablate
    python -m naturalness.exp_e37_nap_ablation extract
    python -m naturalness.exp_e37_nap_ablation channel
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

CACHE, RESULTS, LOGS, MODELS = Path("data/cache"), Path("results"), Path("logs"), Path("models")
CH_STORE = CACHE / "e37_channel.npz"
N_CHANNEL = 120  # exam TTS clips per language for the channel control


def h(x):
    return hashlib.sha256(x.encode()).hexdigest()


# ---------------------------------------------------------------- NAP variants
VARIANTS = {"full": {}, "no_system": {"sys": False}, "no_channel": {"chan": False}, "no_nap": {"k": 0}}


def patch_bases(e10, flags):
    """Replace exp_e10.bases_for with a copy whose nuisance groups can be switched off."""
    from naturalness.exp_e2_mms_channel_nap import get_nap_basis

    def bases_for(d, tr, use_ta_native):
        meta = d.meta
        mango_tr = tr[tr < d.n]
        aug_pos = np.where(np.isin(d.aug_idx, mango_tr))[0]
        out = {}
        for l in e10.MMS_LAYERS:
            cl = d.clean[:, l]
            diff = cl[d.aug_idx[aug_pos]] - d.aug[aug_pos, l]
            ref = lambda lang: cl[mango_tr[(meta["lang"][mango_tr] == lang) & (meta["system"][mango_tr] == "REF")]].mean(axis=0)
            shifts = [d.own[d.ta_human, l].mean(axis=0) - ref("ta"), d.hi_nat[:, l].mean(axis=0) - ref("hi")]
            if use_ta_native:
                shifts.append(d.ta_nat[:, l].mean(axis=0) - ref("ta"))
            tr_sys = meta["system"][mango_tr]
            sys_means = np.stack([cl[mango_tr[tr_sys == s]].mean(axis=0) - cl[mango_tr].mean(axis=0) for s in np.unique(tr_sys)])
            out[l] = get_nap_basis(diff if flags.get("noise", True) else diff[:0],
                                   np.mean(shifts, axis=0) if flags.get("chan", True) else np.zeros(0),
                                   sys_means if flags.get("sys", True) else sys_means[:0],
                                   flags.get("k", e10.NAP_K))
        return out

    e10.bases_for = bases_for


def e31_mutate():
    from naturalness.exp_e31_raw_anchors import STORE, anchor_rows

    st = np.load(STORE)
    A = anchor_rows()
    hi = [r for r in A["hi"] if f"early/{r['clip_id']}" in st.files]
    ta = [r for r in A["ta"] if f"early/{r['clip_id']}" in st.files]
    Hv = np.stack([st[f"early/{r['clip_id']}"] for r in hi]).astype(np.float64)
    Tv = np.stack([st[f"early/{r['clip_id']}"] for r in ta]).astype(np.float64)

    def mutate(d):
        d.hi_nat, d.hi_nat_ids = Hv, [r["clip_id"] for r in hi]
        d.ta_nat, d.ta_nat_ids = Tv, [r["clip_id"] for r in ta]
    return mutate


def mango_loso(e10, mutate):
    """Joint + per-language heads, honest folds, combined by the E10b rule (the E31 MANGO guard)."""
    from naturalness import exp_e15_consensus_bandwidth as e15

    d = e10.Data()
    mutate(d)
    e15.rebuild_pool(d)
    v = {**e10.VARIANTS["V3 pairs + rows"], "drop_hi_anc": True, "ta_native": True}
    empty_x, empty_f = np.zeros((0, 4, d.clean.shape[2])), np.zeros(0, int)
    heads = {}
    for name, vv in (("joint", v), ("per", {**v, "per_lang": True, "native_w": e15.NATIVE_W})):
        c, nz, own, xt = e15.run_heads(d, vv, empty_x, empty_f)
        heads[name] = {"clean": c, "noisy": nz, "own": own, "xtts": xt}
    own_lang = np.array([r["lang"] for r in d.bench.own])
    comb = e15.combine(heads["joint"], heads["per"], d.meta["lang"], own_lang)
    rows = d.bench.evaluate_method("x", comb["clean"], comb["noisy"], comb["own"])
    return {r["language"]: r for r in rows}, d


def stage_ablate() -> None:
    from naturalness import exp_e10_hindi_native as e10
    from naturalness import train_e10b_anc0 as tr
    from naturalness.exp_e19_arena_train import pair_acc
    from naturalness.exp_e26_combo import Pipe, auc, load_sets

    started = time.time()
    orig = e10.bases_for
    mutate = e31_mutate()
    S = load_sets(Pipe())
    out_rows = []
    for name, flags in VARIANTS.items():
        t0 = time.time()
        patch_bases(e10, flags)
        try:
            guard, d = mango_loso(e10, mutate)
            path = CACHE / f"e37_{name}.npz"
            tr.main(out=path, mutate=mutate, variant_extra={"ta_native": True})
        finally:
            e10.bases_for = orig
        save = dict(np.load(path))
        zs = json.loads(path.with_name(path.stem + "_meta.json").read_text(encoding="utf-8"))["z"]
        f = lambda E, L: tr.score_arrays(save, zs, E.astype(np.float64), L)
        row = {"variant": name}
        for L in ("hi", "ta"):
            row[f"mango_clean_{L}"] = guard[L]["clean_agree_tts"]
            row[f"mango_noisy_{L}"] = guard[L]["noisy_agree_tts"]
        reals = []
        for L in ("hi", "ta"):
            ex = S[L]["exam"]
            s_ex = f(ex["early"], L)
            row[f"arena_{L}"] = float(pair_acc(s_ex, ex, ex["pairs"], "overall").mean())
            for corpus, R in S[L]["test_real"].items():
                row[f"real_{corpus}_{L}"] = auc(f(R["early"], L), s_ex)
                reals.append(row[f"real_{corpus}_{L}"])
        row["real_mean"] = float(np.mean(reals))
        row["GEN"] = float(np.mean([row["arena_hi"], row["arena_ta"], row["real_mean"]]))
        # noise check: same MANGO TTS clips, clean vs +20-28 dB noise (fast_bench's noisy subset)
        meta, idx = d.meta, d.bench.noisy_idx
        for L in ("hi", "ta"):
            k = idx[(meta["lang"][idx] == L) & ~np.isin(meta["system"][idx], ["REF", "ANC"])]
            sc, sn = f(d.clean[k], L), f(d.noisy[k], L)
            row[f"noise_shift_sd_{L}"] = float(np.median(sn - sc) / (sc.std() + 1e-9))
            row[f"noise_up_{L}"] = float((sn > sc).mean())
        row["minutes"] = round((time.time() - t0) / 60, 1)
        out_rows.append(row)
        print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    write(out_rows, RESULTS / "exp_e37_nap_ablation.csv")
    log("exp_e37_ablate", started)


# ---------------------------------------------------------------- channel-matched control
def phone_channel(w: np.ndarray, key: str) -> np.ndarray:
    from scipy.signal import butter, resample_poly, sosfiltfilt

    from naturalness.noise import TEST_SNR, add_noise

    x = add_noise(w.astype(np.float32), key, "e37_phone", TEST_SNR)
    x = sosfiltfilt(butter(4, [300, 3400], btype="bandpass", fs=16000, output="sos"), x)
    x = resample_poly(resample_poly(x, 1, 2), 2, 1)[: len(w)]
    return np.clip(x, -1, 1).astype(np.float32)


def channel_ids(lang: str) -> list[str]:
    from naturalness.exp_e19_arena_train import load_arena

    ex = load_arena(lang, "exam")
    return sorted(ex["ids"], key=lambda c: h(f"e37ch|{lang}|{c}"))[:N_CHANNEL]


def stage_extract(budget_min: float = 50) -> None:
    import pyarrow.parquet as pq

    from naturalness.exp_e16_speecharena import decode, shard_files
    from naturalness.extract_early import EarlyMms

    started = time.time()
    store = dict(np.load(CH_STORE)) if CH_STORE.exists() else {}
    ex = EarlyMms()
    for L in ("hi", "ta"):
        want = {c for c in channel_ids(L) if f"phone/{c}" not in store}
        print(f"[{L}] {len(want)} clips to extract", flush=True)
        done = 0
        for fpath in shard_files(L):
            for r in pq.read_table(fpath).to_pylist():
                for side in ("audio_a", "audio_b"):
                    a = r[side]
                    if a is None or a["path"] not in want:
                        continue
                    if time.time() - started > budget_min * 60:
                        np.savez(CH_STORE, **store)
                        print("time budget reached", flush=True)
                        return
                    w = decode(a["bytes"])
                    store[f"phone/{a['path']}"] = ex(phone_channel(w, a["path"]))
                    want.discard(a["path"])
                    done += 1
                    if done % 20 == 0:
                        np.savez(CH_STORE, **store)
                        print(f"  {L} {done} ({time.time() - started:.0f}s)", flush=True)
        np.savez(CH_STORE, **store)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)
    log("exp_e37_extract", started)


def stage_channel() -> None:
    from naturalness import train_e10b_anc0 as tr
    from naturalness.exp_e18_ood import auc_ci
    from naturalness.exp_e19_arena_train import load_arena
    from naturalness.exp_e26_combo import Pipe, load_sets

    started = time.time()
    st = np.load(CH_STORE)
    S = load_sets(Pipe())
    models = {"e31_raw": MODELS / "naturalness_e31_raw.npz"}
    for name in VARIANTS:
        if (CACHE / f"e37_{name}.npz").exists() and name != "full":
            models[f"e31 {name}"] = CACHE / f"e37_{name}.npz"
    rows = []
    for mname, path in models.items():
        save = dict(np.load(path))
        zs = json.loads(path.with_name(path.stem + "_meta.json").read_text(encoding="utf-8"))["z"]
        f = lambda E, L: tr.score_arrays(save, zs, np.asarray(E, np.float64), L)
        for L in ("hi", "ta"):
            exam = load_arena(L, "exam")
            ids = [c for c in channel_ids(L) if f"phone/{c}" in st.files]
            clean = f(np.stack([exam["early"][exam["pos"][c]] for c in ids]), L)
            phone = f(np.stack([st[f"phone/{c}"] for c in ids]), L)
            for corpus, R in S[L]["test_real"].items():
                sr = f(R["early"], L)
                a_c, lo_c, hi_c = auc_ci(sr, clean, f"e37/{mname}/{corpus}/{L}/clean")
                a_p, lo_p, hi_p = auc_ci(sr, phone, f"e37/{mname}/{corpus}/{L}/phone")
                rows.append({"model": mname, "lang": L, "corpus": corpus, "n_real": len(sr), "n_tts": len(ids),
                             "auc_clean_tts": a_c, "ci_clean": f"[{lo_c:.3f}, {hi_c:.3f}]",
                             "auc_phone_tts": a_p, "ci_phone": f"[{lo_p:.3f}, {hi_p:.3f}]",
                             "tts_shift_sd": float(np.median(phone - clean) / (clean.std() + 1e-9)),
                             "tts_up": float((phone > clean).mean())})
                print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in rows[-1].items()), flush=True)
    write(rows, RESULTS / "exp_e37_channel.csv")
    log("exp_e37_channel", started)


def write(rows, path):
    RESULTS.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    print(f"-> {path}", flush=True)


def log(name, started):
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as fh:
        csv.writer(fh).writerow([time.strftime("%Y-%m-%d %H:%M"), name, "CPU", 0, round((time.time() - started) / 60, 2), "ok"])


if __name__ == "__main__":
    {"ablate": stage_ablate, "extract": stage_extract, "channel": stage_channel}[sys.argv[1]]()
