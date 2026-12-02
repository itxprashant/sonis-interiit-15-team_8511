"""How diverse is a set? Sentence embeddings + clustering over the replies of eval/data/<set>/final.jsonl.

    python -m eval.curation.diversity [--set clean] [--model <sentence-transformers id>] [--sim 0.78] [--lex 0.5] [--keep 3] [--all]

Needs sentence-transformers and scikit-learn (not part of the repo's base install). Writes next to the set:
    diversity.md           per slice and source: near-duplicate share, cluster counts, biggest clusters with examples, openers
    dedupe_proposal.json   {"sim", "keep", "drop": {id: cluster id}}: the rows a cap of --keep per cluster would remove. To adopt it, copy it
                           to dedupe.json: eval.curation.clean excludes the rows listed there. (Never overwritten by this tool.)

The cap applies to the real-corpus and legacy rows only (--all adds the generated rows): the Gemma-written rows are written to differ,
and measure far from each other (no lexical twin above 0.6), while real corpora repeat templates (train timetables, one customer-service
scenario) that would otherwise fill the set.

A reply is embedded twice: as written, and with digits masked ("0"), so replies that differ only in their numbers (one template, many
values) land in the same cluster. Two rows count as duplicates only if BOTH agree: embedding cosine >= --sim (same cluster) and character 3-5-gram TF-IDF cosine >= --lex
(a connected component of the lexical graph inside the cluster). The multilingual embedder is weak on Tamil and scores unrelated Tamil
sentences at 0.93-0.95; the lexical check keeps those apart. Clusters are agglomerative, average linkage, cosine distance. The report cuts at 0.85; the cap cuts at --sim
(0.78 collapses the 19 "yeh train" timetable rows into one cluster and the repeated "account number ... mobile" scenario). Inside a cluster the rows kept are chosen farthest-first, preferring human-checked rows and rows that carry
the rarest span classes, so a cap never costs a scarce class.
"""
from __future__ import annotations

import argparse
import collections
import json
import re

import numpy as np

from shared import jsonl
from shared.paths import EVAL_DATA

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def mask(text: str) -> str:
    return re.sub(r"\d+", "0", text)


def embed(texts: list[str], model: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    return np.asarray(SentenceTransformer(model).encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False))


def cluster(E: np.ndarray, sim: float) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=1 - sim).fit_predict(E)


def lexical(texts: list[str]) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform([mask(t).lower() for t in texts])
    return (X @ X.T).toarray()


def components(S: np.ndarray, members: list[int], thr: float) -> list[list[int]]:
    """connected components of the graph on `members` with an edge wherever S >= thr"""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    n, lab = connected_components(csr_matrix(S[np.ix_(members, members)] >= thr), directed=False)
    return [[members[j] for j in range(len(members)) if lab[j] == c] for c in range(n)]


def nearest(E: np.ndarray) -> np.ndarray:
    S = E @ E.T
    np.fill_diagonal(S, -1)
    return S.max(1)


def span_classes(r) -> list[str]:
    return [f["cls"] for f in r["facts"] or []] + [o["kind"] for o in r["others"] or []] + (["NAME"] if r["names"] else [])


def pick_keep(rows, E, members, keep, freq):
    """farthest-first inside one cluster: start from the row with the rarest classes (human-checked first), then add the row least
    similar to those already kept"""
    rank = lambda i: (0 if rows[i].get("human") else 1, min((freq[c] for c in span_classes(rows[i])), default=10 ** 9), rows[i]["id"])
    chosen = [min(members, key=rank)]
    while len(chosen) < min(keep, len(members)):
        rest = [i for i in members if i not in chosen]
        chosen.append(min(rest, key=lambda i: (max(float(E[i] @ E[j]) for j in chosen), rank(i))))
    return set(chosen)


def stats(label, idx, rows, near, lab, sims):
    n = len(idx)
    cl = collections.Counter(lab[i] for i in idx)
    in_big = sum(c for c in cl.values() if c >= 3)
    return [label, n, f"{np.mean(near[idx]):.2f}"] + [f"{100 * np.mean(near[idx] >= s):.0f}" for s in sims] + [len(cl), f"{len(cl) / n:.2f}", f"{100 * in_big / n:.0f}", max(cl.values())]


def md(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="clean"); ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--sim", type=float, default=0.78, help="cluster cut of the cap: cosine similarity of masked embeddings")
    ap.add_argument("--lex", type=float, default=0.5, help="lexical confirmation: char n-gram cosine")
    ap.add_argument("--all", action="store_true", help="apply the cap to generated rows too")
    ap.add_argument("--keep", type=int, default=3, help="rows kept per cluster in dedupe.json")
    a = ap.parse_args(argv)
    d = EVAL_DATA / a.set
    rows = jsonl.read(d / "final.jsonl")
    Er, Em = embed([r["text"] for r in rows], a.model), embed([mask(r["text"]) for r in rows], a.model)
    near_r, near_m = nearest(Er), nearest(Em)
    lab = cluster(Em, 0.85)
    freq = collections.Counter(c for r in rows for c in span_classes(r))
    sims = (0.95, 0.90, 0.85)
    head = ["", "rows", "mean nearest", *[f"% with a twin >= {s}" for s in sims], "clusters", "clusters / rows", "% of rows in a cluster of 3+", "biggest"]
    groups = [("all", list(range(len(rows))))]
    groups += [(f"slice {s}", [i for i, r in enumerate(rows) if r["slice"] == s]) for s in sorted({r["slice"] for r in rows})]
    groups += [(f"real: {s}", [i for i, r in enumerate(rows) if r["source"] == s]) for s, _ in collections.Counter(r["source"] for r in rows if r["slice"] == "real").most_common()]
    groups += [(f"pair {p}", [i for i, r in enumerate(rows) if r["pair"] == p]) for p in ("hi-en", "ta-en")]
    L = [f"# Diversity of `{a.set}` ({len(rows)} replies)", "", (f"Model `{a.model}`, masked-digit embeddings, clusters at cosine >= 0.85 (average linkage). "
         "\"Twin\" = another reply in the whole set at least that similar. Lower % and more clusters per row = more diverse."), ""]
    L += ["## Whole replies as written: nearest-neighbour similarity", "", md([stats(g, ix, rows, near_r, lab, sims) for g, ix in groups], head), ""]
    L += ["## Digits masked (same template, different numbers counts as a twin)", "", md([stats(g, ix, rows, near_m, lab, sims) for g, ix in groups], head), ""]
    big = collections.Counter(lab).most_common(15)
    L += ["## Largest clusters", ""]
    for c, n in big:
        ix = [i for i in range(len(rows)) if lab[i] == c]
        L += [(f"- **{n} replies**, slices {dict(collections.Counter(rows[i]['slice'] for i in ix))}, sources {dict(collections.Counter(rows[i]['source'] for i in ix).most_common(2))}: "
              f"{rows[ix[0]]['text'][:110]!r}")]
    L += ["", "## Most common two-word openers", ""]
    for s in sorted({r["slice"] for r in rows}):
        op = collections.Counter(" ".join(r["text"].lower().split()[:2]) for r in rows if r["slice"] == s)
        L.append(f"- {s}: " + ", ".join(f"{k} ({v})" for k, v in op.most_common(5)))
    cand = [i for i, r in enumerate(rows) if a.all or r["source"] != "gemma"]
    sub, rc, drop = Em[cand], [rows[i] for i in cand], {}
    cl, Lx = cluster(sub, a.sim), lexical([r["text"] for r in rc])
    for c in set(cl):
        for comp in components(Lx, [j for j in range(len(cand)) if cl[j] == c], a.lex):
            if len(comp) > a.keep:
                kept = pick_keep(rc, sub, comp, a.keep, freq)
                drop.update({rc[j]["id"]: int(c) for j in comp if j not in kept})
    L += ["", f"## Cap of {a.keep} per cluster at embedding cosine >= {a.sim} and lexical >= {a.lex} ({'all rows' if a.all else 'real-corpus and legacy rows'})", "",
          f"would remove {len(drop)} of {len(cand)} candidate replies ({dict(collections.Counter(r['slice'] for r in rows if r['id'] in drop))}).", ""]
    (d / "diversity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (d / "dedupe_proposal.json").write_text(json.dumps({"sim": a.sim, "keep": a.keep, "model": a.model, "drop": dict(sorted(drop.items()))}, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"wrote {d / 'diversity.md'} and dedupe_proposal.json ({len(drop)} rows over the cap)")


if __name__ == "__main__":
    main()
