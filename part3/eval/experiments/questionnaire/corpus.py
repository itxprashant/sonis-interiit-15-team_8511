"""Candidate written forms from the corpus (``gemma_v1`` train split): every DATETIME / MONEY span, its reply, its
written shape and the shape's frequency. The pool of instance questions is drawn from here.

    python -m eval.experiments.questionnaire.corpus          # writes outputs/questionnaire/corpus_spans.jsonl + pool

Rows whose text equals an eval reply (clean or devr) are dropped. Only the train split is read for questions; the dev
split is kept for coverage counts.
"""
from __future__ import annotations

import ast
import collections
import gzip
import json
import re

from eval.experiments.questionnaire.gold import CLEAN, DEVR
from shared.paths import GEMMA_V1, OUTPUTS
from shared.rng import rng_for

OUT = OUTPUTS / "questionnaire"
TAGS = {"DATETIME": "time", "MONEY": "amount"}


def _list(x):
    return x if isinstance(x, list) else ast.literal_eval(x)


def _key(s):
    return re.sub(r"\W+", "", s.lower())[:120]


def eval_keys():
    keys = set()
    for p in (CLEAN, DEVR):
        with open(p, encoding="utf-8") as _fh:
            for line in _fh:
                keys.add(_key(json.loads(line)["text"]))
    return keys


def script(w):
    if re.search(r"[ऀ-ॿ]", w):
        return "<deva>"
    if re.search(r"[஀-௿]", w):
        return "<taml>"
    if re.search(r"[A-Za-z]", w):
        return "<latn>"
    return "<sym>"


def shape(surface, common):
    """Digit runs -> D; a word kept if common inside facts, else its script class (exp1's shape function)."""
    out = []
    for tok in re.findall(r"\d+|[^\W\d_]+|[^\s\w]", surface.lower()):
        if tok.isdigit():
            out.append("D")
        elif re.fullmatch(r"[^\W\d_]+", tok):
            out.append(tok if tok in common else script(tok))
        else:
            out.append(tok)
    return " ".join(out)


def time_candidate(surface):
    """A DATETIME span that could be a clock time: one or two number runs of at most two digits, at most four words."""
    runs = re.findall(r"\d+", surface)
    return 1 <= len(runs) <= 2 and all(len(r) <= 2 for r in runs) and len(surface.split()) <= 4


def money_candidate(surface):
    return bool(re.search(r"\d", surface)) and len(surface.split()) <= 5


def spans():
    bad = eval_keys()
    with gzip.open(GEMMA_V1, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            toks, tags = _list(r["tokens"]), _list(r["tags"])
            langs = _list(r["langs"])
            text = " ".join(toks)
            if _key(text) in bad:
                continue
            i = 0
            while i < len(toks):
                t = tags[i]
                j = i
                while j + 1 < len(toks) and tags[j + 1] == t:
                    j += 1
                if t in TAGS:
                    surface = " ".join(toks[i:j + 1]).strip(".,!?;:()\"'।")
                    fam = TAGS[t]
                    ok = time_candidate(surface) if fam == "time" else money_candidate(surface)
                    if ok and re.search(r"\d", surface):
                        lang = collections.Counter(langs[i:j + 1]).most_common(1)[0][0]
                        yield {"row": r["id"], "split": r["split"], "pair": r["pair"], "family": fam, "surface": surface,
                                   "text": text, "lang": lang}
                i = j + 1


def main(per_shape=3, max_pool=400):
    OUT.mkdir(parents=True, exist_ok=True)
    allspans = list(spans())
    words = collections.Counter()
    for s in allspans:
        if s["split"] == "train":
            for w in re.findall(r"[^\W\d_]+", s["surface"].lower()):
                words[(s["family"], w)] += 1
    common = {w for (fam, w), n in words.items() if n >= 20}
    for s in allspans:
        s["shape"] = shape(s["surface"], common)
    with open(OUT / "corpus_spans.jsonl", "w", encoding="utf-8") as f:
        for s in allspans:
            f.write(json.dumps(s, ensure_ascii=False, sort_keys=True) + "\n")
    rng = rng_for("questionnaire.pool")
    pool = []
    for pair in ("hi-en", "ta-en"):
        for fam in ("time", "amount"):
            tr = [s for s in allspans if s["split"] == "train" and s["pair"] == pair and s["family"] == fam]
            by_shape = collections.defaultdict(list)
            for s in tr:
                by_shape[s["shape"]].append(s)
            freq = sorted(by_shape.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            chosen = []
            for _shp, items in freq:
                seen = set()
                rng.shuffle(items)
                for s in items:
                    if s["surface"].lower() in seen or len(s["text"].split()) > 60:
                        continue
                    seen.add(s["surface"].lower())
                    chosen.append(dict(s, shape_count=len(items)))
                    if len(seen) >= per_shape:
                        break
                if len(chosen) >= max_pool:
                    break
            for k, s in enumerate(chosen):
                s["qid"] = f"{pair}.{fam}.{k:04d}"
            pool += chosen
            print(pair, fam, "train spans", len(tr), "shapes", len(by_shape), "pool", len(chosen),
                  "shape coverage of train spans by pool shapes",
                  f"{sum(len(by_shape[s]) for s in {c['shape'] for c in chosen}) / max(1, len(tr)):.3f}")
    with open(OUT / "pool.jsonl", "w", encoding="utf-8") as f:
        for s in pool:
            f.write(json.dumps(s, ensure_ascii=False, sort_keys=True) + "\n")


def surfaces():
    """One row per distinct (pair, family, lowercased surface) of the TRAIN split: count, the most common spelling,
    majority language, shape and one short reply as context. The run-4 loop diagnoses rules against these."""
    rows = {}
    with open(OUT / "corpus_spans.jsonl", encoding="utf-8") as _fh:
        for line in _fh:
            s = json.loads(line)
            if s["split"] != "train":
                continue
            k = (s["pair"], s["family"], s["surface"].lower())
            r = rows.setdefault(k, {"pair": s["pair"], "family": s["family"], "surfaces": collections.Counter(),
                                        "langs": collections.Counter(), "shape": s["shape"], "count": 0, "text": None})
            r["count"] += 1
            r["surfaces"][s["surface"]] += 1
            r["langs"][s["lang"]] += 1
            if len(s["text"].split()) <= 50 and (r["text"] is None or len(s["text"]) < len(r["text"])):
                r["text"] = s["text"]
    path = OUT / "corpus_surfaces.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in sorted(rows.values(), key=lambda r: (r["pair"], r["family"], -r["count"])):
            if r["text"] is None:
                continue
            f.write(json.dumps({"pair": r["pair"], "family": r["family"], "surface": r["surfaces"].most_common(1)[0][0],
                                    "count": r["count"], "lang": r["langs"].most_common(1)[0][0], "shape": r["shape"],
                                    "text": r["text"]}, ensure_ascii=False, sort_keys=True) + "\n")
    with open(path, encoding="utf-8") as _fh:
        print(path, sum(1 for _ in _fh))


if __name__ == "__main__":
    import sys
    surfaces() if sys.argv[1:] == ["surfaces"] else main()
