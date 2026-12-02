"""Exploratory (not a rule): can simple word-shape features predict a word's native-vs-Latin advantage for unseen words?

    python -m eval.experiments.written_form.explore_features

Training word types of E2 only, cross-validated grouped by type (held-out types are not read). Target: the occurrence's
mean ``s_N - s_L`` over the four training voices. Reports the cross-validated gain over the pair's uniform form for
several feature sets and models, so a later model is not tuned on the held-out types.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from eval.experiments.written_form.chooser import OUT, RUNS, TRAIN_VOICES, score
from eval.experiments.written_form.score import boot_ci, read_jsonl

VIRAMA = re.compile(r"[्்]")


def shape(o, count):
    w, n = o["core"].lower(), o["native"]
    vowels = len(re.findall(r"[aeiouy]+", w))
    clusters = len(re.findall(r"[^aeiouy\W\d]{2,}", w))
    return [len(w), vowels, clusters, float(w.endswith("e")), float(bool(re.search(r"(.)\1", w))),
            float(bool(re.search(r"ph|gh|th|ch|sh|ck|x|q|w", w))), float(o["core"][:1].isupper()), float("-" in w),
            len(n), len(VIRAMA.findall(n)), float(bool(VIRAMA.search(n[-1:]))), o["qwen_latin"], o["qwen_native"],
            np.log1p(count), float(o["pair"] == "ta-en")]


def main():
    from scipy.sparse import csr_matrix, hstack
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    occ = read_jsonl(OUT / "e2_occurrences.jsonl")
    idx = read_jsonl(RUNS / "wf_feat_01" / "out" / "index.jsonl")
    row_of = {(o["reply"], o["target"]): o for o in idx if o["table"] == "arms_e2.jsonl"}
    acc = defaultdict(list)
    info = {}
    for r in occ:
        if r["voice"] in TRAIN_VOICES and r["fold"] == "train":
            acc[(r["reply"], r["target"])].append(score(r, "N") - score(r, "L"))
            info[(r["reply"], r["target"])] = r
    counts = defaultdict(int)
    for k in acc:
        counts[(info[k]["pair"], info[k]["key"])] += 1
    for pair in ("hi-en", "ta-en"):
        keys = [k for k in acc if info[k]["pair"] == pair and k in row_of]
        d = np.array([np.mean(acc[k]) for k in keys])
        groups = [info[k]["key"] for k in keys]
        uniform = d.mean() > 0
        X_shape = np.array([shape(row_of[k], counts[(pair, info[k]["key"])]) for k in keys], dtype=float)
        words = [row_of[k]["core"].lower() for k in keys]
        print(f"== {pair}: {len(keys)} occurrences, {len(set(groups))} types, uniform {'N' if uniform else 'L'}, mean d {d.mean():+.3f}")
        for name in ("shape+GBM", "shape+ridge", "char-ngrams+ridge", "shape+char+ridge"):
            gains = []
            for tr, va in GroupKFold(n_splits=5).split(X_shape, d, groups):
                if name == "shape+GBM":
                    m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=4).fit(X_shape[tr], d[tr])
                    p = m.predict(X_shape[va])
                else:
                    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2).fit([words[i] for i in tr])
                    if name == "shape+ridge":
                        Xt, Xv = X_shape[tr], X_shape[va]
                    elif name == "char-ngrams+ridge":
                        Xt, Xv = tf.transform([words[i] for i in tr]), tf.transform([words[i] for i in va])
                    else:
                        mu, sd = X_shape[tr].mean(0), X_shape[tr].std(0) + 1e-6
                        Xt = hstack([tf.transform([words[i] for i in tr]), csr_matrix((X_shape[tr] - mu) / sd)])
                        Xv = hstack([tf.transform([words[i] for i in va]), csr_matrix((X_shape[va] - mu) / sd)])
                    m = Ridge(alpha=10.0).fit(Xt, d[tr])
                    p = m.predict(Xv)
                for j, pj in zip(va, p):
                    gains.append((d[j] if pj > 0 else -d[j]) - (d[j] if uniform else -d[j]))
            print(f"   {name:20s} CV gain over uniform {boot_ci(gains)}  native share {np.nan}")


def heldout():
    """The frozen second-look model (ta-en, char 2-4-grams + ridge alpha 10) read once on held-out types."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    occ = read_jsonl(OUT / "e2_occurrences.jsonl")
    idx = read_jsonl(RUNS / "wf_feat_01" / "out" / "index.jsonl")
    row_of = {(o["reply"], o["target"]): o for o in idx if o["table"] == "arms_e2.jsonl"}

    def diffs(voices, fold):
        acc = defaultdict(list)
        for r in occ:
            if r["voice"] in voices and r["fold"] == fold and r["pair"] == "ta-en":
                acc[(r["reply"], r["target"])].append(score(r, "N") - score(r, "L"))
        return {k: float(np.mean(v)) for k, v in acc.items() if k in row_of}

    tr = diffs(TRAIN_VOICES, "train")
    keys = list(tr)
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2).fit([row_of[k]["core"].lower() for k in keys])
    m = Ridge(alpha=10.0).fit(tf.transform([row_of[k]["core"].lower() for k in keys]), np.array([tr[k] for k in keys]))
    for name, voices in (("held-out voice v3_gu_male_en", ("v3_gu_male_en",)), ("FLEURS", ("fleurs",)), ("training voices", TRAIN_VOICES)):
        te = diffs(voices, "heldout")
        ks = list(te)
        p = m.predict(tf.transform([row_of[k]["core"].lower() for k in ks]))
        gains = [(te[k] if pk > 0 else -te[k]) - te[k] for k, pk in zip(ks, p)]          # uniform is native in ta-en
        print(f"ta-en held-out types, {name}: n {len(ks)}, Latin chosen {float(np.mean(p <= 0)):.2f}, gain over uniform native {boot_ci(gains)}")


if __name__ == "__main__":
    import sys
    heldout() if "--heldout" in sys.argv else main()
