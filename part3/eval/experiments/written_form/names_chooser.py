"""N2: a text-only chooser over IndicXlit's n-best for Hindi names, trained on the voice's renderings (README, N2).

    python -m eval.experiments.written_form.names_chooser --train wf_n2_member_k wf_n2_bn_male_bn wf_n2_gu_female_en \
        --test wf_n1_member_k wf_n1_bn_male_bn wf_n1_gu_female_en

Label of a candidate spelling: spoken like gold (its clip's GOP of the gold spelling >= the gold clip's - 0.25) in at
least 2 of the 3 voices. Features compare a candidate with the name's top-1 spelling; the chooser never sees audio.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.experiments.written_form.keys import lev, native_key
from eval.experiments.written_form.score import RUNS, boot_ci, read_jsonl, voice_base
from shared.paths import outputs_for

HERE = Path(__file__).resolve().parent
MARKS = ["ा", "ि", "ी", "ु", "ू", "े", "ै", "ो", "ौ", "ॉ", "ं", "ँ", "्", "़", "ः"]


def like_gold(runs, table):
    rows = {(r["reply"], r["arm"]): r for r in read_jsonl(HERE / "inputs" / table)}
    gg = {}
    for rid in runs:
        out = RUNS / rid / "out"
        mms = {r["id"]: r for r in read_jsonl(out / "mms.jsonl")}
        for q in read_jsonl(out / "requests.jsonl"):
            m = mms.get(q["id"])
            t = (m or {}).get("targets") or [None]
            if t[0] is not None:
                gg[(q["reply"], q["arm"], voice_base(q["voice"]))] = t[0]["native"].get(rows[(q["reply"], q["arm"])]["gold"])
    voices = sorted({v for _, _, v in gg})
    out = {}
    for (name, arm), r in rows.items():
        if arm == "N" or r["pair"] != "hi-en":
            continue
        votes = [gg[(name, arm, v)] >= gg[(name, "N", v)] - 0.25 for v in voices
                 if gg.get((name, arm, v)) is not None and gg.get((name, "N", v)) is not None]
        if len(votes) >= 2:
            out[(name, arm)] = sum(votes) >= 2
    return out, rows


def features(cand, score, top, top_score, rank, key):
    kc, kt = native_key(cand), native_key(top)
    f = [float(rank == k) for k in (1, 2, 3, 4)]
    f += [score, top_score - score, lev(kc, kt) / max(len(kc), len(kt), 1), len(cand) - len(top), float(cand == top)]
    f += [cand.count(m) - top.count(m) for m in MARKS]
    f += [len(key), float("aa" in key or "ee" in key or "oo" in key), float(key.endswith("a")), float(any(a == b for a, b in itertools.pairwise(key)))]
    return f


def table_features(spell_rows, names, k):
    X, idx = [], []
    for s in spell_rows:
        if s["source_id"] not in names:
            continue
        cands = s["xlit"][:k]
        for r, (c, sc) in enumerate(cands, 1):
            X.append(features(c, sc, cands[0][0], cands[0][1], r, s["key"]))
            idx.append((s["source_id"], f"X{r}"))
    return np.array(X, dtype=float), idx


def main(argv=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--test", nargs="+", required=True)
    a = p.parse_args(argv)
    lab_tr, _ = like_gold(a.train, "arms_n2.jsonl")
    lab_te, _ = like_gold(a.test, "arms_n1.jsonl")
    sp_tr = [s for s in read_jsonl(HERE / "inputs" / "names_n2_xlit.jsonl") if s["pair"] == "hi-en"]
    sp_te = [s for s in read_jsonl(HERE / "inputs" / "names_n1_xlit.jsonl") if s["pair"] == "hi-en"]
    X, idx = table_features(sp_tr, {n for n, _ in lab_tr}, 4)
    keep = [i for i, k in enumerate(idx) if k in lab_tr]
    X, idx = X[keep], [idx[i] for i in keep]
    y = np.array([lab_tr[k] for k in idx])
    sc = StandardScaler().fit(X)
    model = LogisticRegression(C=0.3, max_iter=3000).fit(sc.transform(X), y)
    # test: choose among the top 3 of each N1 name
    Xt, it = table_features(sp_te, {n for n, _ in lab_te}, 3)
    prob = model.predict_proba(sc.transform(Xt))[:, 1]
    by = defaultdict(list)
    for (name, arm), pr in zip(it, prob):
        by[name].append((pr, -int(arm[1:]), arm))
    gains, chose = [], defaultdict(int)
    for name, opts in by.items():
        if (name, "X1") not in lab_te:
            continue
        pick = max(opts)[2]
        if (name, pick) not in lab_te:
            pick = "X1"
        chose[pick] += 1
        gains.append(float(lab_te[(name, pick)]) - float(lab_te[(name, "X1")]))
    top1 = float(np.mean([lab_te[(n, "X1")] for n in by if (n, "X1") in lab_te]))
    res = {"train_names": len({n for n, _ in idx}), "train_candidates": len(idx), "train_positive": float(y.mean()),
               "test_names": len(gains), "top1_spoken_like_gold": round(top1, 4), "chosen": dict(chose),
               "chooser_minus_top1": boot_ci(gains)}
    res["n2_pass"] = bool(res["chooser_minus_top1"] and res["chooser_minus_top1"][0] >= 0.04 and res["chooser_minus_top1"][1] > 0)
    (outputs_for("written_form") / "n2_report.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
