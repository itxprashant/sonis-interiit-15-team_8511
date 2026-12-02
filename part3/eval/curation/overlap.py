"""Eval text in training data: which eval rows share an 8-word run or an ID / phone / email value with a training row.

    python -m eval.curation.overlap --train TRAIN.jsonl[.gz] [...] [--split train] [--sets clean handwritten devr hard] [--out hits.tsv]

The same tests as ``dataset_generation/data/final_v7/mine.py``'s ``eval_guard`` (an 8-word run of whitespace tokens, an eval
PHONE / EMAIL / ID value of 6+ characters with a digit or @), plus the same 8-word run after lower-casing and dropping
punctuation (``norm8``). A training row is read from ``text`` or else ``tokens``; rows whose id or source starts with
``claude`` are skipped, as every training loader does; ``--split`` keeps only rows whose ``split`` field has that value (a pool
such as ``gemma_v1`` holds the held-out rows the eval set was drawn from: check its ``train`` split only). Prints, per eval set and split, how many rows hit each test; ``--out``
writes one line per hit: set, split, eval id, test, share of the eval row's 8-word runs found in any training row, and the
training row holding the most of them (its count). CPU, stdlib.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

from shared.paths import EVAL_DATA

N = 8
SETS = ("clean", "handwritten", "devr", "hard")
VALUE_CLASSES = ("PHONE", "EMAIL", "ID")


def norm_words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def grams(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + N]) for i in range(len(words) - N + 1)}


def read_jsonl(path: Path):
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, encoding="utf-8")) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def training_text(r: dict) -> str | None:
    if str(r.get("id", "")).startswith("claude") or str(r.get("source", "")).startswith("claude"):
        return None
    return r.get("text") or (" ".join(r["tokens"]) if r.get("tokens") else None)


def eval_rows(sets):
    """-> [(set, split, row)]; clean rows carry their pinned split, the other sets are one split each"""
    splits = json.loads((EVAL_DATA / "clean" / "splits.json").read_text(encoding="utf-8"))
    out = []
    for s in sets:
        for r in read_jsonl(EVAL_DATA / s / "final.jsonl"):
            out.append((s, splits.get(r["id"], "?") if s == "clean" else r.get("split") or s, r))
    return out


def values_of(r: dict) -> set[str]:
    return {fa.get("surface", "") for fa in r.get("facts") or []
            if fa.get("cls") in VALUE_CLASSES and len(fa.get("surface", "")) >= 6 and re.search(r"[\d@]", fa.get("surface", ""))}


def check(train_paths, sets=SETS, split=None):
    """-> (hits, n_train): hits = [(set, split, eval id, test, share, training id)]"""
    rows = eval_rows(sets)
    want_raw, want_norm, want_val = {}, {}, {}
    for k, (_s, _sp, r) in enumerate(rows):
        for g in grams(r["text"].split()): want_raw.setdefault(g, set()).add(k)
        for g in grams(norm_words(r["text"])): want_norm.setdefault(g, set()).add(k)
        for v in values_of(r): want_val.setdefault(v, set()).add(k)
    found = {}                                         # (k, test) -> (set of matched grams, Counter training id -> grams)
    n_train = 0
    for path in train_paths:
        for t in read_jsonl(Path(path)):
            text = training_text(t)
            if not text or (split and t.get("split") != split):
                continue
            n_train += 1
            tid = t.get("id", "?")
            for test, want, gs in (("raw8", want_raw, grams(text.split())), ("norm8", want_norm, grams(norm_words(text)))):
                for g in gs & want.keys():
                    for k in want[g]:
                        got = found.setdefault((k, test), (set(), Counter()))
                        got[0].add(g); got[1][tid] += 1
            for v, ks in want_val.items():
                if v in text:
                    for k in ks:
                        found.setdefault((k, "value"), (set(), Counter()))[1][tid] += 1
    hits = []
    for (k, test), (gs, by_tid) in sorted(found.items()):
        s, sp, r = rows[k]
        total = len(grams(r["text"].split() if test == "raw8" else norm_words(r["text"]))) or 1
        tid, n = by_tid.most_common(1)[0]
        hits.append((s, sp, r["id"], test, round(len(gs) / total, 2) if test != "value" else 1.0, f"{tid} ({n})"))
    return hits, n_train


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--split", help="keep only training rows with this split value (e.g. train)")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    hits, n_train = check(a.train, a.sets, a.split)
    print(f"{n_train} training rows read (claude rows skipped{', split ' + a.split if a.split else ''})")
    by = Counter((s, sp, test) for s, sp, _i, test, _sh, _t in hits)
    rows_hit = Counter((s, sp) for s, sp, *_ in {(h[0], h[1], h[2]) for h in hits})
    for (s, sp), n in sorted(rows_hit.items()):
        tests = ", ".join(f"{t} {by[(s, sp, t)]}" for t in ("raw8", "norm8", "value") if by[(s, sp, t)])
        print(f"{s:12s} {sp:12s} {n:5d} eval rows hit ({tests})")
    if not hits:
        print("no eval row shares an 8-word run or an ID / phone / email value with the training rows")
    if a.out:
        Path(a.out).write_text("set\tsplit\teval_id\ttest\tshare\ttrain_id\n"
                               + "".join("\t".join(map(str, h)) + "\n" for h in hits), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
