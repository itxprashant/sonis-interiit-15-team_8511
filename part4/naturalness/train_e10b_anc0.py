"""Fit and save the deployed naturalness model "e10b_anc0" (see DECISIONS.md, E10b / E12 / E17 / E18).

Model, per language:
  joint head      ridge on NAP-projected MMS-300m layers 2/3/4/6 (both languages), MANGO + native
                  speech rows + real>TTS pair constraints, MANGO Hindi ANC dropped
  per head        the same, fit separately per language (native rows weight 0.1)
  Hindi           z(joint) + 0.5 z(per) + 0.1 z(D), D = ridge on distances to native / studio speech,
                  computed on NAP-projected features (E28a, 2026-11-01: the raw-feature version partly
                  measured recording channel)
  Tamil           z(per)                     (E17's Tamil prosody head is NOT used: E18)
Chosen over E9 because it generalises to unseen data (E18): unseen real speech vs modern TTS
AUC 0.68-0.84 vs E9 0.29-0.64, SpeechArena Tamil 0.71 vs 0.45.

    python -m naturalness.train_e10b_anc0          -> models/naturalness_e10b_anc0.npz (+ _meta.json)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

MODELS = Path("models")
OUT = MODELS / "naturalness_e10b_anc0.npz"
G_HINDI, BETA_D = 0.5, 0.1
D_ALPHA = 10.0


def ridge_params(X, y, alpha=D_ALPHA):
    """Same maths as exp_e13_eval.ridge, but returns the parameters so they can be saved."""
    med = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), med, X)
    mu, sd = Xf.mean(axis=0), Xf.std(axis=0) + 1e-9
    Z = (Xf - mu) / sd
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return {"med": med, "mu": mu, "sd": sd, "w": w, "b": float(y.mean())}


def main(out: Path = OUT, mutate=None, variant_extra: dict | None = None) -> None:
    """mutate(d) may swap training data (e.g. E31 real-speech anchors); variant_extra adds E10 flags."""
    from naturalness import exp_e10_hindi_native as e10
    from naturalness import exp_e13_eval as e13
    from naturalness import exp_e15_consensus_bandwidth as e15

    started = time.time()
    d = e10.Data()
    if mutate is not None:
        mutate(d)
    e15.rebuild_pool(d)
    meta = d.meta
    v = {**e10.VARIANTS["V3 pairs + rows"], "drop_hi_anc": True, **(variant_extra or {})}
    all_rows = np.arange(len(d.pool_y))

    captured = []
    real_fit = e10.fit

    def capture(*a, **k):
        m = real_fit(*a, **k)
        captured.append(m)
        return m

    e10.fit = capture
    save = {}
    try:
        heads = {}
        for name, vv in (("joint", v), ("per", {**v, "per_lang": True, "native_w": e15.NATIVE_W})):
            captured.clear()
            pred, B = e10.run_variant(d, vv, all_rows, None)
            heads[name] = (pred, B)
            for l in e10.MMS_LAYERS:
                save[f"{name}_nap{l}"] = B[l]
            fits = list(captured)
            labels = ["all"] if name == "joint" else ["hi", "ta"]  # run_variant fits hi then ta
            assert len(fits) == len(labels), (name, len(fits))
            for lab, (w, mu, sd, bias) in zip(labels, fits):
                save[f"{name}_{lab}_w"], save[f"{name}_{lab}_mu"], save[f"{name}_{lab}_sd"] = w, mu, sd
                save[f"{name}_{lab}_b"] = np.array(bias)
    finally:
        e10.fit = real_fit

    # z-scales from MANGO clean predictions
    zs, raw = {}, {}
    for name, (pred, B) in heads.items():
        raw[name] = pred(e10.feats(d.clean, B), meta["lang"])
        for L in ("hi", "ta"):
            k = meta["lang"] == L
            zs[f"{name}_{L}"] = [float(raw[name][k].mean()), float(raw[name][k].std() + 1e-9)]

    # Hindi real-speech-distance head (ANC dropped), on NAP-projected features (E28a)
    proj = lambda arr: nap_project(save, arr)
    nat = e13.ref_gaussian(proj(d.hi_nat))
    studio = e13.ref_gaussian(proj(d.clean[(meta["lang"] == "hi") & (meta["system"] == "REF")]))
    dfeat = lambda arr: np.concatenate([e13.w2(proj(arr), nat), e13.w2(proj(arr), studio)], axis=1)
    keep = (d.pool_lang == "hi") & (d.pool_sys != "ANC")
    D = ridge_params(dfeat(np.concatenate([d.clean, d.aug])[keep]), d.pool_y[keep])
    for k, val in D.items():
        save[f"D_{k}"] = np.asarray(val)
    save["D_nap"] = np.array(1)
    save["D_nat_mu"], save["D_nat_sd"] = nat
    save["D_studio_mu"], save["D_studio_sd"] = studio
    hm = meta["lang"] == "hi"
    pd_ = predict_D(save, d.clean[hm])
    zs["D_hi"] = [float(pd_.mean()), float(pd_.std() + 1e-9)]

    # combined score on MANGO -> its own z-scale, and MANGO MOS stats to map back to a MOS-like value
    comb = {}
    for L in ("hi", "ta"):
        k = meta["lang"] == L
        c = combine(save, zs, {n: raw[n][k] for n in raw}, d.clean[k], L)
        comb[L] = [float(c.mean()), float(c.std() + 1e-9)]
        zs[f"mos_{L}"] = [float(meta["mos"][k].mean()), float(meta["mos"][k].std())]
    zs["comb"] = comb
    MODELS.mkdir(exist_ok=True)
    np.savez(out, **save)
    out.with_name(out.stem + "_meta.json").write_text(json.dumps({
        "model": "e10b_anc0", "mms_layers_hidden_states": [2, 3, 4, 6], "g_hindi": G_HINDI, "beta_d": BETA_D,
        "z": zs, "trained_on": "MANGO (Hindi ANC dropped) + noise-aug copies + 687 IndicVoices-R Hindi native + own Tamil human pairs",
        "seconds": round(time.time() - started, 1)}, indent=1), encoding="utf-8")
    print(f"saved {out} ({time.time() - started:.0f}s)")


def nap_project(save, early):
    from naturalness.exp_e2_mms_channel_nap import project_nap

    return np.stack([project_nap(early[:, l].astype(np.float64), save[f"joint_nap{l}"]) for l in range(4)], axis=1)


def predict_D(save, early):
    from naturalness import exp_e13_eval as e13

    if "D_nap" in save:  # E28a models: distances on NAP-projected features
        early = nap_project(save, early)

    nat = (save["D_nat_mu"], save["D_nat_sd"])
    studio = (save["D_studio_mu"], save["D_studio_sd"])
    X = np.concatenate([e13.w2(early, nat), e13.w2(early, studio)], axis=1)
    X = np.where(np.isnan(X), save["D_med"], X)
    return (X - save["D_mu"]) / save["D_sd"] @ save["D_w"] + float(save["D_b"])


def head_raw(save, name, early, L):
    from naturalness.exp_e2_mms_channel_nap import project_nap

    x = np.concatenate([np.sqrt(0.25) * project_nap(early[:, l].astype(np.float64), save[f"{name}_nap{l}"]) for l in range(4)], axis=1)
    lab = "all" if name == "joint" else L
    return (x - save[f"{name}_{lab}_mu"]) / save[f"{name}_{lab}_sd"] @ save[f"{name}_{lab}_w"] + float(save[f"{name}_{lab}_b"])


def combine(save, zs, raw, early, L):
    z = {n: (raw[n] - zs[f"{n}_{L}"][0]) / zs[f"{n}_{L}"][1] for n in ("joint", "per")}
    if L == "ta":
        return z["per"]
    zD = (predict_D(save, early) - zs["D_hi"][0]) / zs["D_hi"][1]
    return z["joint"] + G_HINDI * z["per"] + BETA_D * zD


def score_arrays(save, zs, early, L):
    """early: (n, 4, 2048) MMS-300m hidden states 2/3/4/6 [mean|std]. Returns a 0-100 MOS-like value."""
    early = early.astype(np.float64)
    raw = {n: head_raw(save, n, early, L) for n in ("joint", "per")}
    c = combine(save, zs, raw, early, L)
    zc = (c - zs["comb"][L][0]) / zs["comb"][L][1]
    return zc * zs[f"mos_{L}"][1] + zs[f"mos_{L}"][0]


if __name__ == "__main__":
    main()
