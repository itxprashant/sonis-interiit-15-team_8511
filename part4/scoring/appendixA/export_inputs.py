#!/usr/bin/env python3
"""One-off exporter: copies the SAVED scores that appendixA_ci.py needs out of the full working tree into
small files under scoring/appendixA/inputs/. Run it ONLY in the full working tree (it needs the cached
score stores and embedding caches that are not part of this repository); appendixA_ci.py does not need it.

No audio is read and no model is loaded: it reads (a) the per-clip SSL-AASIST window logits and UTMOS22 scores
that earlier experiments stored, and (b) the cached speaker embeddings, and applies the repo's own scoring
arithmetic (cosine -> AS-norm -> dev z-scale -> weighted sum, speaker_similarity/exp_s6_eval.py) to produce
the trial-score matrices of the evaluated pools.

    cd <full working tree>
    python <repo>/scoring/appendixA/export_inputs.py <repo>/scoring/appendixA/inputs

Clip ids are the corpora's own clip ids (naturalness) or a SHA-256 prefix of the clip's path (speakers); speaker
labels are SHA-256 prefixes; `spk_rank` keeps the position of the speaker in the sorted original id list so that
the speaker-cluster draws of the original scripts can be reproduced exactly.
"""
from __future__ import annotations

import csv
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, ".")


def h(s: str, n: int = 16) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def write(name, rows, fields):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def nan_or(v, nd=6):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else repr(float(v))


# --------------------------------------------------------------------------- naturalness: per-clip scores
def export_naturalness():
    from naturalness import exp_e40_aasist as E
    from naturalness.exp_e18_ood import CORPORA, LANG
    from naturalness.exp_e19_arena_train import load_arena
    from naturalness.exp_e33_blizzard import STORE as BZ, TASKS, clips as bz_clips

    z = np.load(E.store_path("df"))
    st = {k: z[k] for k in z.files}
    real = E.real_items()
    exam = {L: load_arena(L, "exam") for L in ("hi", "ta")}
    bz = np.load(BZ)
    rows = []
    # SSL-AASIST (DF checkpoint) bona fide logit: window 0 ("first") and mean over windows ("mean", empty if incomplete)
    sets = [("real", [r["clip_id"] for r in real], [f"{r['corpus']}|{r['lang']}" for r in real])]
    for L in ("hi", "ta"):
        sets.append((f"arena_{L}", exam[L]["ids"], [f"arena|{L}"] * len(exam[L]["ids"])))
    items = E.blizzard_items()
    sets.append(("blizzard", [c[0] for c in items], [f"{c[2]}|{c[3]}|{c[4]}" for c in items]))
    for sname, ids, groups in sets:
        first, _ = E.clip_scores(st, sname, ids, "first")
        mean, _ = E.clip_scores(st, sname, ids, "mean")
        for cid, g, a, b in zip(ids, groups, first, mean):
            rows.append({"set": sname, "id": cid, "group": g, "first": nan_or(a), "mean": nan_or(b)})
    write("aasist_clip_scores.csv", rows, ["set", "id", "group", "first", "mean"])

    # UTMOS22 per clip (stored by E18 / E16 / E33)
    e18 = np.load(E.CACHE / "e18_real.npz")
    rows = [{"set": "real", "id": r["clip_id"], "group": f"{r['corpus']}|{r['lang']}",
             "utmos": repr(float(e18[f"utmos/{r['clip_id']}"].reshape(-1)[0]))} for r in real]
    for L in ("hi", "ta"):
        A = exam[L]
        rows += [{"set": f"arena_{L}", "id": c, "group": f"arena|{L}", "utmos": repr(float(u))} for c, u in zip(A["ids"], A["ut"])]
    rows += [{"set": "blizzard", "id": c[0], "group": f"{c[2]}|{c[3]}|{c[4]}", "utmos": repr(float(bz[f"utmos/{c[0]}"]))} for c in items]
    write("utmos_clip_scores.csv", rows, ["set", "id", "group", "utmos"])

    R = Path("results")
    v = [r for r in csv.DictReader(open(R / "exp_e40_verify.csv", encoding="utf-8")) if r["ckpt"] == "df"][0]
    write("published_e40_asv.csv", [{k: v[k] for k in ("ckpt", "asv_n_bona", "asv_n_spoof", "asv_auc", "asv_auc_lo", "asv_auc_hi", "asv_eer")}],
          ["ckpt", "asv_n_bona", "asv_n_spoof", "asv_auc", "asv_auc_lo", "asv_auc_hi", "asv_eer"])
    for src, dst in (("exp_e52_test.csv", "published_e52_test.csv"), ("exp_e52_blizzard_systems.csv", "published_e52_blizzard_systems.csv"),
                     ("exp_e33_blizzard.csv", "published_e33_blizzard.csv"), ("exp_e33_blizzard_systems.csv", "published_e33_blizzard_systems.csv"),
                     ("exp_e40_aasist.csv", "published_e40_aasist.csv"), ("exp_e40_asv_scores_df.csv", "e40_asv_sample_scores.csv"),
                     ("exp_s6_test.csv", "published_s6_test.csv"), ("exp_s6_s5.csv", "published_s6_s5.csv"),
                     ("exp_s7_s5.csv", "published_s7_s5.csv"), ("exp_s7_test.csv", "published_s7_test.csv")):
        shutil.copyfile(R / src, OUT / dst)


# --------------------------------------------------------------------------- speaker: trial-score matrices
S6_TEST = ["campp+ecapa", "wavlm_sv@raw", "ecapa+rdn2_b6_mel", "campp+ecapa+wavlm_l_sv+wespeaker_r293"]
S5_SYS = ["campp+ecapa", "ecapa+rdn2_b6_mel", "campp+ecapa+wavlm_l_sv+wespeaker_r293"]


def export_pool(tag, pool, mats, extra_cols=None):
    """pool: exp_s6_eval.Pool; mats: {system: full score matrix}. Saves metadata csv + upper-triangle float32 scores."""
    uspk = list(pool.uspk)
    rank = {s: i for i, s in enumerate(uspk)}
    rows = []
    for k, r in enumerate(pool.rows):
        row = {"idx": k, "clip": h(pool.paths[k]), "spk": h("spk|" + pool.spk[k], 10), "spk_rank": rank[pool.spk[k]],
               "lang": pool.lang[k], "rec": h("rec|" + str(pool.rec[k]), 10)}
        rows.append(row)
    write(f"spk_{tag}_clips.csv", rows, ["idx", "clip", "spk", "spk_rank", "lang", "rec"])
    iu = np.triu_indices(len(pool.rows), 1)
    np.savez_compressed(OUT / f"spk_{tag}_scores.npz", systems=np.array(list(mats)),
                        scores=np.stack([m[iu].astype(np.float32) for m in mats.values()]))


def export_speaker():
    from speaker_similarity import exp_s6_eval as s6
    from speaker_similarity.exp_s5_unseen import CORPORA, select

    pool = s6.role_pool("test")
    export_pool("s6test", pool, {s: s6.system_scores(s, "test", pool) for s in S6_TEST})
    sel = select()
    for name, language in CORPORA:
        rs = [dict(r, language=language, rec=r["path"], clip_id=r["path"]) for r in sel if r["corpus"] == name and r["lang"] == language]
        p5 = s6.Pool(rs)
        export_pool(f"s5_{name}_{language}", p5, {s: s6.system_scores(s, f"s5|{name}|{language}", p5) for s in S5_SYS})


if __name__ == "__main__":
    export_naturalness()
    export_speaker()
    print("exported to", OUT)
