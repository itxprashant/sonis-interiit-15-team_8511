"""Mine real text for the thin leaves (docs/plans/final_tagger_run.md §5.1): shape filters over the harvest corpora we already hold.

  python -m dataset_generation.data.final_v7.mine --pool <tagging_pool>/parsed --sangraha <dir>/sangraha_ta.jsonl \
      --train outputs/final_v7/lint/rows_v7.jsonl --out outputs/final_v7/mine

Sources: every parsed pool corpus with a recorded licence except CuCom (synthetic, generator unnamed: audit A1-A3) and the Bhojpuri sets
(bhltr, ud_bho, codemixed_bho, vaani_bho: not a target pair), plus Sangraha Tamil. A row is kept when its text has one of SHAPES, is not
already a training row (same whitespace-joined text), and is clean against every eval set: no 8-word sequence shared with an eval reply
(validation + test, hand-written 100, dev-R) and no eval PHONE / EMAIL / ID value of 6+ characters with a digit or @ (the two_level rule,
tagger/experiments/two_level/build_data.py). At most --cap rows per shape (rows hit by several shapes count once, for their rarest shape;
order rng_for("final_v7_mine", shape)).

Writes mine.jsonl ({id, pair, tokens, text, source "<corpus>_v7mine", split train, shapes}) for the blind label job
(label.sh TASKS=mine:tag+value) and mine.md (counts per shape x source, drops).
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import re
from pathlib import Path

from shared.paths import EVAL_DATA
from shared.rng import rng_for

WD = r"(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?"
SHAPES = {                       # rarest first: a row hit by several shapes is counted for the first one it matches
    "weekday_range": rf"\b{WD}\s?(?:-|–|to|se|से)\s?{WD}",
    "mixed_num": r"\b\d+\s\d/\d\b|[½¼¾⅓⅔]",
    "email": r"[\w.+-]+@[A-Za-z][\w.-]*",
    "phone": r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)",
    "slash": r"(?<![\d/])\d{1,4}\s?/\s?\d{1,4}(?![\d/])",
    "short_form": r"\b(?:Dr|Mr|Mrs|Ms|St|Rs|No|Sec|Govt|Prof|Sh|Smt|Jr|Sr|Ltd|Pvt|approx|min|max|hrs|mins)\.",
    "colon_ratio": r"(?<![\d:])\d{1,2}\s?:\s?\d(?![\d:])",
    "vs": r"\b(?:vs|versus)\b\.?",
    "dash_score": r"(?<![\d-])\d{1,2}\s?[-–]\s?\d{1,2}(?![\d-])",
    "short_number": r"(?<!\d)(?:100|101|102|108|112|1098|1930|139|198|1800[\s-]?\d{3}[\s-]?\d{3,4})(?!\d)",
    "glued_unit": r"\b\d+(?:\.\d+)?\s?[mkKlL]\b",
    "ordinal": r"\b\d+(?:st|nd|rd|th)\b|\d+\s?(?:वां|वीं|वें|वाँ|ஆம்|ஆவது|வது)",
}
RX = {k: re.compile(v, re.IGNORECASE if k in ("vs", "weekday_range") else 0) for k, v in SHAPES.items()}
SKIP_SOURCES = {"cucom", "bhltr", "ud_bho", "codemixed_bho", "vaani_bho"}
TA_SOURCES = {"tanglish", "dravidian_codemix", "sangraha_ta"}
TAMIL = re.compile(r"[஀-௿]")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def shapes_of(text):
    return [k for k, rx in RX.items() if rx.search(text)]


def pair_of(text, source, slice_=""):
    if TAMIL.search(text) or source in TA_SOURCES or "ta" in (slice_ or ""): return "ta-en"
    return "hi-en"


def eval_guard():
    """-> contaminated(tokens) -> reason or None (8-word overlap with any eval reply, or an eval PHONE / EMAIL / ID value)"""
    texts, facts = [], set()
    regress = EVAL_DATA.parent.parent / "tagger" / "tests" / "regress" / "cases.jsonl"     # the tagger regression suite never trains
    for f in (EVAL_DATA / "clean" / "final.jsonl", EVAL_DATA / "handwritten" / "final.jsonl", EVAL_DATA / "devr" / "final.jsonl",
              EVAL_DATA / "bhojpuri" / "final.jsonl", regress):
        assert f.exists(), f
        for r in jl(f):
            texts.append(r["text"].split())
            for fa in r.get("facts") or []:
                s = fa.get("surface", "")
                if fa.get("cls") in ("PHONE", "EMAIL", "ID") and len(s) >= 6 and re.search(r"[\d@]", s): facts.add(s)
    grams = {tuple(w[i:i + 8]) for w in texts for i in range(len(w) - 7)}

    def contaminated(w):
        if any(tuple(w[i:i + 8]) in grams for i in range(len(w) - 7)): return "eval_8gram"
        txt = " ".join(w)
        if any(s in txt for s in facts): return "eval_fact_value"
        return None
    return contaminated


def candidates(pool_dir, sangraha):
    for f in sorted(glob.glob(str(Path(pool_dir) / "*.jsonl"))):
        for r in jl(f):
            if r.get("source") in SKIP_SOURCES or not r.get("licence"): continue
            yield r["source"], r["id"], r["text"], r.get("slice", "")
    if sangraha:
        for r in jl(sangraha):
            yield "sangraha_ta", "sangraha_ta/" + r.get("doc_id", hashlib.sha1(r["text"].encode()).hexdigest()), r["text"], "ta"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True); ap.add_argument("--sangraha", default="")
    ap.add_argument("--train", required=True, help="rows_v7.jsonl (every current training row)"); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=2500); ap.add_argument("--min-words", type=int, default=4); ap.add_argument("--max-words", type=int, default=60)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    seen = {" ".join(r["tokens"]) for r in jl(a.train)}
    contaminated = eval_guard()
    drop, by_shape, mined_text = collections.Counter(), collections.defaultdict(list), set()
    for src, rid, text, slice_ in candidates(a.pool, a.sangraha):
        toks = text.split()
        sh = shapes_of(text)
        if not sh: continue
        if not a.min_words <= len(toks) <= a.max_words: drop["length"] += 1; continue
        key = " ".join(toks)
        if key in seen: drop["in_training"] += 1; continue
        if key in mined_text: drop["duplicate"] += 1; continue
        if (why := contaminated(toks)): drop[why] += 1; continue
        mined_text.add(key)
        by_shape[sh[0]].append({"id": f"v7mine:{rid}", "pair": pair_of(text, src, slice_), "tokens": toks, "text": " ".join(toks),
                                    "source": f"{src}_v7mine", "split": "train", "shapes": sh})
    out, tab = [], collections.Counter()
    for shape in SHAPES:
        rows = sorted(by_shape.get(shape, []), key=lambda r: r["id"])
        rng_for("final_v7_mine", shape).shuffle(rows)
        if len(rows) > a.cap: drop[f"cap:{shape}"] += len(rows) - a.cap
        for r in rows[:a.cap]:
            out.append(r); tab[(shape, r["source"])] += 1
    with open(a.out / "mine.jsonl", "w", encoding="utf-8") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    srcs = sorted({s for _, s in tab})
    L = ["# final_v7 mined real rows (plan §5.1)", "", f"kept {len(out)} rows; drops {dict(sorted(drop.items()))}", "",
         "| shape | " + " | ".join(srcs) + " | total |", "|---" * (len(srcs) + 2) + "|"]
    for shape in SHAPES:
        L.append(f"| {shape} | " + " | ".join(str(tab[(shape, s)]) for s in srcs) + f" | {sum(tab[(shape, s)] for s in srcs)} |")
    pairs = collections.Counter(r["pair"] for r in out)
    L += ["", f"pairs {dict(pairs)}"]
    (a.out / "mine.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
