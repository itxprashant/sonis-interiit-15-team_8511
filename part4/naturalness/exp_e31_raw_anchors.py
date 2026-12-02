"""Experiment E31: retrain the deployed naturalness model with RAW real-speech anchors.

Why (DECISIONS, E26 diagnosis): the deployed model's Hindi "real speech" anchors are 687 IndicVoices-R
clips, which are speech-restored ("_enhanced") audio. The model scores those exact clips ~80 (in-sample)
but unseen IndicVoices-R clips ~66 Hindi / ~46 Tamil, i.e. below modern TTS (~75): it learned the
specific clips, not "natural speech". Raw everyday recordings should be a cleaner anchor for what
natural Hindi/Tamil sounds like, which is what ranking near-human TTS depends on.

Anchors (no tuning knobs; everything else as the deployed model, incl. E28a):
  Hindi  300 Vaani clips, one per speaker, speakers disjoint from the E18 test and E26 dev clips.
         LAHAJA and Kathbath are therefore true cross-corpus real-vs-TTS tests; Vaani is in-corpus
         (different speakers) and flagged.
  Tamil  SLR127 clips from speakers not in the E26 dev set (Tamil test corpus is Kathbath: cross-corpus).

Variants: A deployed (IndicVoices-R Hindi, no Tamil native) | B Hindi anchors = Vaani |
          C = B + Tamil SLR127 anchors (rows + pairs) | D Hindi anchors = IndicVoices-R + Vaani.
Reported: DEV (as E26), final-exam arena, unseen real corpora, GEN.

    python -m naturalness.exp_e31_raw_anchors extract
    python -m naturalness.exp_e31_raw_anchors eval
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
STORE = CACHE / "e31_anchors.npz"
N_VAANI = 300


def h(x):
    return hashlib.sha256(x.encode()).hexdigest()


def anchor_rows():
    from naturalness.exp_e10_hindi_native import native_rows
    from naturalness.exp_e18_ood import pick_real
    from naturalness.exp_e26_combo import dev_real_rows

    banned_clips = {r["clip_id"] for r in pick_real(50)} | {r["clip_id"] for L in ("hi", "ta") for r in dev_real_rows()[L]}
    rows = [r for r in csv.DictReader(open("data/native/vaani_hi/clips.csv", encoding="utf-8"))]
    banned_spk = {r["speaker_id"] for r in rows if r["clip_id"] in banned_clips}
    by = {}
    for r in rows:
        if r["speaker_id"] not in banned_spk:
            by.setdefault(r["speaker_id"], []).append(r)
    hi = [sorted(by[s], key=lambda r: h(f"e31c|{r['clip_id']}"))[0] for s in sorted(by, key=lambda s: h(f"e31|{s}"))[:N_VAANI]]
    ta_all = [r for sp in ("train", "dev") for r in native_rows("Tamil", sp) if r["source"] == "slr127"]
    dev_spk = {r["speaker_id"] for r in ta_all if r["clip_id"] in banned_clips}
    ta = [r for r in ta_all if r["speaker_id"] not in dev_spk]
    return {"hi": [{"clip_id": r["clip_id"], "path": r["path"]} for r in hi],
            "ta": [{"clip_id": r["clip_id"], "path": r["path"]} for r in ta]}


def stage_extract(budget_min: float = 55) -> None:
    import soundfile as sf
    import torch

    from naturalness.extract_early import EarlyMms

    started = time.time()
    torch.set_num_threads(8)
    store = dict(np.load(STORE)) if STORE.exists() else {}
    jobs = [r for L, rs in anchor_rows().items() for r in rs if f"early/{r['clip_id']}" not in store]
    jobs.sort(key=lambda r: h(f"e31ord|{r['clip_id']}"))
    print(f"{len(jobs)} anchor clips to extract", flush=True)
    ex = EarlyMms()
    for i, r in enumerate(jobs, 1):
        if time.time() - started > budget_min * 60:
            print(f"time budget reached after {i - 1}", flush=True)
            break
        w, _ = sf.read(r["path"], dtype="float32", always_2d=True)
        store[f"early/{r['clip_id']}"] = ex(w.mean(axis=1)[: 30 * 16000])
        if i % 50 == 0 or i == len(jobs):
            np.savez(STORE, **store)
            print(f"  {i}/{len(jobs)} ({time.time() - started:.0f}s)", flush=True)
    np.savez(STORE, **store)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


def stage_eval() -> None:
    from naturalness import train_e10b_anc0 as tr
    from naturalness.exp_e19_arena_train import pair_acc
    from naturalness.exp_e26_combo import Pipe, auc, load_sets

    started = time.time()
    st = np.load(STORE)
    A = anchor_rows()
    hi = [r for r in A["hi"] if f"early/{r['clip_id']}" in st.files]
    ta = [r for r in A["ta"] if f"early/{r['clip_id']}" in st.files]
    Hv = np.stack([st[f"early/{r['clip_id']}"] for r in hi]).astype(np.float64)
    Tv = np.stack([st[f"early/{r['clip_id']}"] for r in ta]).astype(np.float64)
    print(f"anchors: Hindi Vaani {len(hi)}, Tamil SLR127 {len(ta)}", flush=True)

    def m_vaani(d):
        d.hi_nat, d.hi_nat_ids = Hv, [r["clip_id"] for r in hi]

    def m_both(d):
        d.hi_nat = np.concatenate([d.hi_nat, Hv])
        d.hi_nat_ids = list(d.hi_nat_ids) + [r["clip_id"] for r in hi]

    def m_vaani_ta(d):
        m_vaani(d)
        d.ta_nat, d.ta_nat_ids = Tv, [r["clip_id"] for r in ta]

    variants = {"A deployed (IndicVoices-R)": None,
                "B Hindi anchors = Vaani raw": (m_vaani, {}),
                "C B + Tamil SLR127 anchors": (m_vaani_ta, {"ta_native": True}),
                "D Hindi anchors = IndicVoices-R + Vaani": (m_both, {})}
    P = Pipe()
    S = load_sets(P)
    rows = []
    for name, spec in variants.items():
        out = MODELS / "naturalness_e10b_anc0.npz" if spec is None else CACHE / f"e31_{name[0]}.npz"
        if spec is not None:
            tr.main(out=out, mutate=spec[0], variant_extra=spec[1])
        save = dict(np.load(out))
        zs = json.loads(out.with_name(out.stem + "_meta.json").read_text(encoding="utf-8"))["z"]
        f = lambda E, L: tr.score_arrays(save, zs, E.astype(np.float64), L)
        row = {"variant": name}
        reals, dev = [], {}
        for L in ("hi", "ta"):
            ex, trn = S[L]["exam"], S[L]["train"]
            s_ex = f(ex["early"], L)
            row[f"arena_{L}"] = float(pair_acc(s_ex, ex, ex["pairs"], "overall").mean())
            row[f"vq_{L}"] = float(pair_acc(s_ex, ex, ex["pairs"], "vq").mean())
            for corpus, R in S[L]["test_real"].items():
                row[f"real_{corpus}_{L}"] = auc(f(R["early"], L), s_ex)
                reals.append(row[f"real_{corpus}_{L}"])
            s_tr = f(trn["early"], L)
            dev[L] = 0.5 * (float(pair_acc(s_tr, trn, trn["pairs"], "overall").mean()) + auc(f(S[L]["dev_real"]["early"], L), s_tr))
            row[f"dev_{L}"] = dev[L]
        row["GEN"] = float(np.mean([row["arena_hi"], row["arena_ta"], np.mean(reals)]))
        rows.append(row)
        print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp_e31_raw_anchors.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as fh:
        csv.writer(fh).writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e31_raw_anchors", "CPU", 0, round((time.time() - started) / 60, 2), "ok"])
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


def train_deploy() -> None:
    """Fit variant C on all data and save it as the deployable model models/naturalness_e31_raw.npz."""
    from naturalness import train_e10b_anc0 as tr

    st = np.load(STORE)
    A = anchor_rows()
    hi = [r for r in A["hi"] if f"early/{r['clip_id']}" in st.files]
    ta = [r for r in A["ta"] if f"early/{r['clip_id']}" in st.files]

    def mutate(d):
        d.hi_nat = np.stack([st[f"early/{r['clip_id']}"] for r in hi]).astype(np.float64)
        d.hi_nat_ids = [r["clip_id"] for r in hi]
        d.ta_nat = np.stack([st[f"early/{r['clip_id']}"] for r in ta]).astype(np.float64)
        d.ta_nat_ids = [r["clip_id"] for r in ta]
    out = MODELS / "naturalness_e31_raw.npz"
    tr.main(out=out, mutate=mutate, variant_extra={"ta_native": True})
    meta_p = out.with_name(out.stem + "_meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["model"] = "e31_raw"
    meta["trained_on"] = (f"MANGO (Hindi ANC dropped) + noise-aug copies + {len(hi)} raw Vaani Hindi clips (1 per speaker) "
                          f"+ {len(ta)} raw SLR127 Tamil clips as real-speech anchors (rows + pairs) + own Tamil human pairs")
    meta_p.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"extract": stage_extract, "deploy": train_deploy}.get(sys.argv[1] if len(sys.argv) > 1 else "", stage_eval)()
