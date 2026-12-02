"""Evaluation stage of Experiment E16 (see exp_e16_speecharena.py)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from naturalness import exp_e10_hindi_native as e10
from naturalness import exp_e15_consensus_bandwidth as e15
from naturalness.common import bootstrap_draws, ci_from_replicates, spearman
from naturalness.exp_e2_mms_channel_nap import project_nap

CACHE, RESULTS, LOGS, MODELS = Path("data/cache"), Path("results"), Path("logs"), Path("models")
ROOT = Path("data/speecharena")


def e9_scorer():
    st = np.load(MODELS / "naturalness_e9_final.npz")
    meta = json.loads((MODELS / "naturalness_e9_final_meta.json").read_text(encoding="utf-8"))
    V = [st[f"V_nap_layer{i}"] for i in range(4)]

    def head(early):  # early: (n, 4, 2048), layers 2,3,4,6 in order
        x = np.concatenate([np.sqrt(0.25) * project_nap(early[:, i].astype(np.float64), V[i]) for i in range(4)], axis=1)
        return (x - st["mu"]) / st["sd"] @ st["weights"] + float(st["bias"])

    def score(early, ut, sig, lang):
        z = meta["z_stats"][lang]
        h = head(early)
        gate = np.clip(np.minimum((sig[:, 0] - meta["snr_lo"]) / meta["snr_range"], (sig[:, 1] - meta["bw_lo"]) / meta["bw_range"]), 0, 1)
        return 0.5 * (h - z["head_mu"]) / z["head_sd"] + 0.5 * (ut - z["utmos_mu"]) / z["utmos_sd"] * gate, h
    return score


def metrics(score: dict, pairs: list[dict], tag: str):
    single = [p for p in pairs if p["preference"] in (p["model_a"], p["model_b"])]
    vq = [p for p in pairs if p["vq_a"] is not None and p["vq_b"] is not None and p["vq_a"] != p["vq_b"]]
    ok_single = np.array([(score[p["id_a"]] > score[p["id_b"]]) == (p["preference"] == p["model_a"]) for p in single], float)
    ok_vq = np.array([(score[p["id_a"]] > score[p["id_b"]]) == (p["vq_a"] > p["vq_b"]) for p in vq], float)

    def ci(v, name):
        d = bootstrap_draws(0, f"e16/{tag}/{name}", len(v))
        return ci_from_replicates([v[i].mean() for i in d])
    systems = sorted({p["model_a"] for p in pairs} | {p["model_b"] for p in pairs})
    wins = {s: [0, 0] for s in systems}
    for p in single:
        for s in (p["model_a"], p["model_b"]):
            wins[s][1] += 1
        wins[p["preference"]][0] += 1
    clips = {}
    for p in pairs:
        clips.setdefault(p["model_a"], set()).add(p["id_a"])
        clips.setdefault(p["model_b"], set()).add(p["id_b"])
    win_rate = [wins[s][0] / max(wins[s][1], 1) for s in systems]
    mean_score = [float(np.mean([score[c] for c in clips[s]])) for s in systems]
    lo1, hi1 = ci(ok_single, "single")
    lo2, hi2 = ci(ok_vq, "vq")
    return {"overall_pref_acc": round(ok_single.mean(), 4), "overall_lo": round(lo1, 4), "overall_hi": round(hi1, 4), "n_overall": len(single),
            "naturalness_vq_acc": round(ok_vq.mean(), 4), "vq_lo": round(lo2, 4), "vq_hi": round(hi2, 4), "n_vq": len(vq),
            "system_srcc": round(spearman(win_rate, mean_score), 4), "n_systems": len(systems),
            "system_detail": {s: (round(w, 3), round(m, 3)) for s, w, m in zip(systems, win_rate, mean_score)}}


def stage_eval() -> None:
    started = time.time()
    d = e10.Data()
    meta = d.meta
    e15.rebuild_pool(d)
    base = e10.VARIANTS["V3 pairs + rows"]
    all_rows = np.arange(len(d.pool_y))
    fits = {name: e10.run_variant(d, v, all_rows, None)
            for name, v in (("joint", base), ("per", {**base, "per_lang": True, "native_w": e15.NATIVE_W}))}
    mango_pred = {name: pred(e10.feats(d.clean, B), meta["lang"]) for name, (pred, B) in fits.items()}
    zstat = {(name, L): (mango_pred[name][meta["lang"] == L].mean(), mango_pred[name][meta["lang"] == L].std() + 1e-9)
             for name in fits for L in ("hi", "ta")}
    e9 = e9_scorer()
    print(f"models fit on all of MANGO ({time.time() - started:.0f}s)", flush=True)

    rows = []
    for lang in ("hi", "ta"):
        pf, sp = ROOT / f"pairs_{lang}.json", CACHE / f"e16_{lang}.npz"
        if not (pf.exists() and sp.exists()):
            print(f"[{lang}] not extracted yet, skipping", flush=True)
            continue
        pairs = json.loads(pf.read_text(encoding="utf-8"))
        st = np.load(sp)
        ids = sorted({p[k] for p in pairs for k in ("id_a", "id_b") if f"early/{p[k]}" in st.files})
        pairs = [p for p in pairs if f"early/{p['id_a']}" in st.files and f"early/{p['id_b']}" in st.files]
        early = np.stack([st[f"early/{i}"] for i in ids]).astype(np.float64)
        ut = np.array([float(st[f"utmos/{i}"]) for i in ids])
        sig = np.stack([st[f"sig/{i}"] for i in ids])
        langs = np.array([lang] * len(ids))
        raw = {name: pred(e10.feats(early, B), langs) for name, (pred, B) in fits.items()}
        z = {name: (raw[name] - zstat[(name, lang)][0]) / zstat[(name, lang)][1] for name in fits}
        e10b = z["per"] if lang == "ta" else z["joint"] + e15.G_HINDI * z["per"]
        e9_score, e9_head = e9(early, ut, sig, lang)
        methods = {"utmos": ut, "e9 (production)": e9_score, "e9 head only": e9_head,
                   "e10b": e10b, "joint head only": z["joint"], "per-language head only": z["per"]}
        print(f"[{lang}] {len(pairs)} pairs over {len(ids)} clips", flush=True)
        for mname, s in methods.items():
            m = metrics(dict(zip(ids, s)), pairs, f"{lang}/{mname}")
            rows.append({"language": lang, "method": mname, **{k: v for k, v in m.items() if k != "system_detail"},
                         "system_detail": json.dumps(m["system_detail"])})
            print(f"  {mname:24s} overall={m['overall_pref_acc']:.3f} [{m['overall_lo']:.3f},{m['overall_hi']:.3f}] (n={m['n_overall']}) "
                  f"naturalness(vq)={m['naturalness_vq_acc']:.3f} [{m['vq_lo']:.3f},{m['vq_hi']:.3f}] (n={m['n_vq']}) "
                  f"system-SRCC={m['system_srcc']:+.3f} ({m['n_systems']} systems)", flush=True)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp_e16_speecharena.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e16_speecharena", "CPU", 0, round((time.time() - started) / 60, 2), "ok"])
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)
