"""E2: per-occurrence labels from the complementary design, a trained per-word chooser, and its held-out evaluation (CPU).

    python -m eval.experiments.written_form.chooser table --runs wf_e2_a wf_e2_b wf_e2_c        # -> e2_occurrences.jsonl
    python -m eval.experiments.written_form.chooser train --features wf_feat_01                 # -> e2_report.json

Every pool reply is spoken twice per voice (A, B): each English word is native in one and Latin in the other, so each
occurrence has both outcomes in every voice, and any policy can be scored exactly. The score of a form for an
occurrence in a voice is ``s = W + LAMBDA * G`` (README, rule fixed after E1 and before E2 audio).

Training uses the training voices and training word types only; held-out word types (``word_fold``) and the held-out
voice are reported separately, against always-Latin, always-native and a lookup table on seen types (the PS's required
comparison with a table). The model: logistic regression on frozen MuRIL vectors of the word (in context and alone) plus
what OmniVoice's tokenizer does with each form; regularisation chosen by grouped cross-validation over training types.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.experiments.written_form.score import RUNS, load, read_jsonl
from shared.paths import outputs_for

HERE = Path(__file__).resolve().parent
OUT = outputs_for("written_form")
TRAIN_VOICES = ("member_k_pvcmix", "v3_bn_male_bn", "v3_gu_female_en", "v3_gu_female_gu")
HELDOUT_VOICES = ("v3_gu_male_en", "fleurs")
LAMBDA = 0.5          # weight of the native GOP next to Whisper recovery; fixed in README before E2 audio


def cmd_table(a):
    clips = load(a.runs, HERE / "inputs" / "arms_e2.jsonl")
    forms = {(r["reply"], r["arm"]): r["forms"] for r in read_jsonl(HERE / "inputs" / "arms_e2.jsonl") if r["arm"] in "AB"}
    folds = {(r["reply"], i): t["fold"] for r in read_jsonl(HERE / "inputs" / "arms_e2.jsonl") if r["arm"] == "A"
             for i, t in enumerate(r["targets"])}
    by = {(c["reply"], c["arm"], c["voice"]): c for c in clips if c["arm"] in ("A", "B") and not c["failed"]}
    rows = []
    for (reply, arm, voice), c in by.items():
        if arm != "A" or (reply, "B", voice) not in by:
            continue
        d = by[(reply, "B", voice)]
        for i, key in enumerate(c["keys"]):
            fa = forms[(reply, "A")][i]
            nat, lat = (c, d) if fa == "N" else (d, c)
            if not nat.get("W") or not lat.get("W"):
                continue
            rows.append({"reply": reply, "target": i, "key": key, "pair": c["pair"], "voice": voice, "fold": folds[(reply, i)],
                             "W_N": float(nat["W"][i]), "W_L": float(lat["W"][i]),
                             "G_N": (nat.get("G") or [None] * 99)[i], "G_L": (lat.get("G") or [None] * 99)[i],
                             "E_N": (nat.get("E") or [None] * 99)[i], "E_L": (lat.get("E") or [None] * 99)[i]})
    path = OUT / "e2_occurrences.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    print(json.dumps({"rows": len(rows), "occurrences": len({(r["reply"], r["target"]) for r in rows}), "path": str(path)}))


def score(r, form):
    g = r[f"G_{form}"]
    return r[f"W_{form}"] + LAMBDA * (g if g is not None else -3.0)


def cmd_train(a):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    occ = read_jsonl(OUT / "e2_occurrences.jsonl")
    idx = read_jsonl(RUNS / a.features / "out" / "index.jsonl")
    with np.load(RUNS / a.features / "out" / "features.npz") as z:      # decompress once (an NpzFile reloads per access)
        feats = {k: z[k].astype(np.float32) for k in z.files}
    row_of = {(o["reply"], o["target"]): k for k, o in enumerate(idx) if o["table"] == "arms_e2.jsonl"}

    def x_of(k):
        o = idx[k]
        meta = [o["qwen_latin"], o["qwen_native"], o["qwen_latin"] - o["qwen_native"], o["chars_latin"], o["chars_native"],
                float(o["pair"] == "ta-en"), float(o["core"][:1].isupper()), float("-" in o["core"])]
        return np.concatenate([feats["context"][k], feats["alone"][k], np.array(meta, np.float32)])

    # per occurrence: mean score difference (native - Latin) over a voice set
    def diffs(voices):
        acc = defaultdict(list)
        for r in occ:
            if r["voice"] in voices:
                acc[(r["reply"], r["target"])].append(score(r, "N") - score(r, "L"))
        return {k: float(np.mean(v)) for k, v in acc.items()}

    info = {(r["reply"], r["target"]): r for r in occ}
    d_train = diffs(TRAIN_VOICES)
    from eval.experiments.written_form.score import boot_ci as boot
    report = {"lambda_": LAMBDA, "pairs": {}}
    for pair in ("hi-en", "ta-en"):
        keys_train = [k for k in d_train if info[k]["fold"] == "train" and info[k]["pair"] == pair and k in row_of]
        keys_test = [k for k in d_train if info[k]["fold"] == "heldout" and info[k]["pair"] == pair and k in row_of]
        X = np.stack([x_of(row_of[k]) for k in keys_train])
        y = np.array([d_train[k] > 0 for k in keys_train])
        w = np.array([abs(d_train[k]) for k in keys_train]) + 1e-3          # decisive occurrences weigh more
        groups = [info[k]["key"] for k in keys_train]
        scaler = StandardScaler().fit(X)
        pca = PCA(n_components=min(128, X.shape[1], len(X) - 1), random_state=4).fit(scaler.transform(X))
        Z = pca.transform(scaler.transform(X))
        uniform_native = float(np.mean([d_train[k] for k in keys_train])) > 0   # the pair's best uniform form (training data)
        best = None
        for C in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
            gains = []
            for tr, va in GroupKFold(n_splits=5).split(Z, y, groups):
                m = LogisticRegression(C=C, max_iter=3000).fit(Z[tr], y[tr], sample_weight=w[tr])
                for j, p_ in zip(va, m.predict(Z[va])):
                    d = d_train[keys_train[j]]
                    gains.append((d if p_ else -d) - (d if uniform_native else -d))
            if best is None or np.mean(gains) > best[1]:
                best = (C, float(np.mean(gains)))
        model = LogisticRegression(C=best[0], max_iter=3000).fit(Z, y, sample_weight=w)
        by_type = defaultdict(list)
        for k in keys_train:
            by_type[info[k]["key"]].append(d_train[k])

        def evaluate(keys, voices):
            d = diffs(voices)
            keys = [k for k in keys if k in d]
            if not keys:
                return None
            Zt = pca.transform(scaler.transform(np.stack([x_of(row_of[k]) for k in keys])))  # noqa: B023 - closure left as written (frozen study)
            pred = model.predict(Zt)  # noqa: B023 - closure left as written (frozen study)
            table = [np.mean(by_type[info[k]["key"]]) > 0 if info[k]["key"] in by_type else uniform_native for k in keys]  # noqa: B023 - closure left as written (frozen study)
            acc = defaultdict(list)
            for r in occ:
                if r["voice"] in voices and (r["reply"], r["target"]) in d:
                    acc[(r["reply"], r["target"])].append(r)
            res = {}
            for name, choice in (("always_L", [False] * len(keys)), ("always_N", [True] * len(keys)), ("table", table),
                                 ("chooser", list(pred)), ("oracle", [d[k] > 0 for k in keys])):
                res[name] = {
                    "W": round(float(np.mean([np.mean([x["W_N" if c else "W_L"] for x in acc[k]]) for k, c in zip(keys, choice)])), 4),
                    "G": round(float(np.mean([np.mean([(x["G_N"] if c else x["G_L"]) if (x["G_N"] if c else x["G_L"]) is not None else -3.0
                                                    for x in acc[k]]) for k, c in zip(keys, choice)])), 4),
                    "s": round(float(np.mean([np.mean([score(x, "N" if c else "L") for x in acc[k]]) for k, c in zip(keys, choice)])), 4),
                    "native_share": round(float(np.mean(choice)), 3)}
            res["chooser_minus_uniform"] = boot([(d[k] if p_ else -d[k]) - (d[k] if uniform_native else -d[k]) for k, p_ in zip(keys, pred)])  # noqa: B023 - closure left as written (frozen study)
            res["chooser_minus_table"] = boot([(d[k] if p_ else -d[k]) - (d[k] if t else -d[k]) for k, p_, t in zip(keys, pred, table)])
            res["n"] = len(keys)
            return res

        r = {"C": best[0], "cv_gain_over_uniform": best[1], "train_occurrences": len(keys_train), "heldout_occurrences": len(keys_test),
                 "uniform": "N" if uniform_native else "L",
                 "heldout_types_train_voices": evaluate(keys_test, TRAIN_VOICES),
                 "heldout_types_heldout_voice": evaluate(keys_test, ("v3_gu_male_en",)),
                 "heldout_types_fleurs": evaluate(keys_test, ("fleurs",)),
                 "seen_types_heldout_voice": evaluate(keys_train, ("v3_gu_male_en",))}
        hv = r["heldout_types_heldout_voice"]
        r["e2_pass"] = bool(hv and hv["chooser_minus_uniform"] and hv["chooser_minus_uniform"][0] >= 0.03
                            and hv["chooser_minus_uniform"][1] > 0 and hv["chooser_minus_table"][1] > -0.01)
        report["pairs"][pair] = r
    (OUT / "e2_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--runs", nargs="+", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--features", required=True)
    a = p.parse_args(argv)
    {"table": cmd_table, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
