"""Contraction set: real sentences holding a meaning's full word, the word replaced by its family's short form (README.md).

    python -m frontend.experiments.short_sense_pair.data --pool <tagging_pool dir>    # -> outputs/short_sense_pair/contraction.jsonl

The text is human-written (the tagging pool's candidates); the contraction is this code. No LLM writes anything here.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import re
from pathlib import Path

from frontend.planner.sense_mlm import families
from shared.paths import EVAL_DATA, OUTPUTS, TAGGING_POOL
from shared.rng import rng_for

OUT = OUTPUTS / "short_sense_pair"
CAP = 1500                       # examples per meaning (train); val keeps its share of the same draw
VAL_SHARE = 10                   # percent of rows (by id hash) held out for the val split

# the full words matched (whole token, punctuation stripped), meaning -> spellings; English matches in any case
ENGLISH = {"doctor": ["doctor"], "debit": ["debit"], "drive": ["drive"], "dear": ["dear"], "saint": ["saint"],
           "street": ["street"], "station": ["station"], "dated": ["dated"], "district": ["district"], "credit": ["credit"],
           "crore": ["crore", "crores"], "second": ["seconds"], "secretary": ["secretary"], "section": ["section"],
           "sector": ["sector"], "pandit": ["pandit"], "patient": ["patient"], "point": ["point"], "colonel": ["colonel"],
           "colony": ["colony"], "column": ["column"], "senior": ["senior"], "serial": ["serial"], "minimum": ["minimum"],
           "minutes": ["minute", "minutes"]}
# native spellings (loanword or translation); exact token. காலம் (time) is left out: it is not column there.
NATIVE = {"doctor": ["डॉक्टर", "डाक्टर", "டாக்டர்"], "debit": ["डेबिट", "டெபிட்"], "drive": ["ड्राइव", "டிரைவ்"],
          "dear": ["डियर", "டியர்"], "saint": ["संत", "செயின்ட்"], "street": ["स्ट्रीट", "ஸ்ட்ரீட்"],
          "station": ["स्टेशन", "ஸ்டேஷன்"], "district": ["जिला", "ज़िला", "डिस्ट्रिक्ट", "மாவட்டம்"],
          "credit": ["क्रेडिट", "கிரெடிட்"], "crore": ["करोड़", "करोड़", "கோடி"], "second": ["सेकंड", "வினாடி", "செகண்ட்"],
          "secretary": ["सचिव", "सेक्रेटरी", "செயலாளர்"], "section": ["सेक्शन", "செக்ஷன்"], "sector": ["सेक्टर", "செக்டர்"],
          "pandit": ["पंडित", "பண்டிட்"], "patient": ["मरीज", "मरीज़", "पेशेंट", "நோயாளி"], "point": ["पॉइंट", "பாயிண்ட்"],
          "colonel": ["कर्नल", "கர்னல்"], "colony": ["कॉलोनी", "காலனி"], "column": ["कॉलम"], "senior": ["सीनियर", "சீனியர்"],
          "serial": ["सीरियल", "சீரியல்"], "minimum": ["मिनिमम", "न्यूनतम", "மினிமம்"], "minutes": ["मिनट", "நிமிடம்", "நிமிட"]}
PLURAL_WORDS = {"seconds", "minutes", "crores"}
# written forms per family: the same list for every meaning, so the shape says nothing of the meaning; plurals for plural words
SHAPES = {k: [k.capitalize() + ".", k.capitalize(), k.upper(), k + "."] for k in families()}
PLURAL_SHAPES = {"sec": ["secs", "Secs.", "sec", "Sec."], "min": ["mins", "Mins.", "min", "Min."], "cr": ["Cr.", "Cr", "cr"]}
_EDGE = re.compile(r"^([(\[{\"'“‘]*)(.*?)([)\]}\"'”’.,!?;:।]*)$", re.S)


def _lexicon() -> dict[str, tuple[str, str]]:
    """matched token (English lower-cased) -> (family key, meaning)"""
    key_of = {s: k for k, senses in families().items() for s in senses}
    out = {}
    for sense, words in ENGLISH.items():
        for w in words:
            out[w] = (key_of[sense], sense)
    for sense, words in NATIVE.items():
        for w in words:
            out[w] = (key_of[sense], sense)
    return out


def _ngrams(text: str, n: int = 8):
    ws = re.sub(r"[^\w\s]", " ", text.lower()).split()
    if len(ws) < n:
        return {" ".join(ws)}
    return {" ".join(ws[k:k + n]) for k in range(len(ws) - n + 1)}


def _held_text() -> set[str]:
    """8-word windows of every eval-like set: dev-S, eval raw / raw_balance / clean / handwritten, dev-R"""
    grams: set[str] = set()
    files = [EVAL_DATA / "senses_probe" / "rows.jsonl", EVAL_DATA / "devr" / "final.jsonl"]
    for sub in ("raw", "raw_balance", "clean", "handwritten"):
        files += sorted((EVAL_DATA / sub).glob("**/*.jsonl"))
    for f in files:
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            if isinstance(r.get("text"), str):
                grams |= _ngrams(r["text"])
    return grams


def _non_train_ids(pool: Path) -> set[str]:
    g = pool.parent.parent / "gemma_labels" / "out" / "train" / "gemma_v1.jsonl.gz"
    g = g if g.exists() else pool / "gemma_v1.jsonl.gz"
    out = set()
    for line in gzip.open(g, "rt", encoding="utf-8"):
        r = json.loads(line)
        if r["split"] != "train":
            out.add(r["id"])
    return out


def build(pool: Path, out: Path):
    lex = _lexicon()
    held_ids = _non_train_ids(pool)
    held = _held_text()
    seen_text: set[str] = set()
    found = collections.defaultdict(list)            # sense -> examples
    drop = collections.Counter()
    for line in (pool / "candidates.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in held_ids:
            drop["gemma_v1 val/test"] += 1
            continue
        if str(r.get("source", "")).startswith("claude"):
            drop["claude"] += 1
            continue
        text = r["text"]
        words = text.split()
        hits = []
        for i, w in enumerate(words):
            m = _EDGE.match(w)
            core = m.group(2)
            hit = lex.get(core.lower()) if core.isascii() else lex.get(core)
            if hit:
                hits.append((i, hit))
        if not hits:
            continue
        norm = " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
        if norm in seen_text:
            drop["duplicate text"] += 1
            continue
        seen_text.add(norm)
        if _ngrams(text) & held:
            drop["shares 8 words with an eval set"] += 1
            continue
        split = "val" if int(hashlib.sha256(r["id"].encode()).hexdigest(), 16) % 100 < VAL_SHARE else "train"
        for i, (key, sense) in hits:
            found[sense].append(dict(row=r["id"], source=r.get("source"), licence=r.get("licence"), script=r.get("script"),
                                     split=split, words=words, i=i, key=key, sense=sense))
    rows = []
    for sense in sorted(found):
        xs = found[sense]
        rng = rng_for("short_sense_pair", "cap", sense)
        rng.shuffle(xs)
        tr = [x for x in xs if x["split"] == "train"][:CAP]
        va = [x for x in xs if x["split"] == "val"][: max(1, CAP * VAL_SHARE // 100)]
        for x in tr + va:
            rows.append(_contract(x))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "contraction.jsonl").open("w", encoding="utf-8") as fh:
        for x in rows:
            fh.write(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n")
    stats = dict(drop=dict(drop), per_sense={s: dict(collections.Counter(x["split"] for x in rows if x["sense"] == s))
                                             for s in sorted(found)},
                 found={s: len(v) for s, v in sorted(found.items())},
                 sources=dict(collections.Counter(x["source"] for x in rows)), n=len(rows))
    (out / "contraction_stats.json").write_text(json.dumps(stats, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


def _contract(x: dict) -> dict:
    words = list(x["words"])
    w = words[x["i"]]
    pre, core, post = _EDGE.match(w).groups()
    rng = rng_for("short_sense_pair", "shape", x["row"], str(x["i"]))
    shapes = PLURAL_SHAPES.get(x["key"], SHAPES[x["key"]]) if core.lower() in PLURAL_WORDS else SHAPES[x["key"]]
    form = rng.choice(shapes)
    if form.endswith(".") and post.startswith("."):
        post = post[1:]
    words[x["i"]] = pre + form + post
    return dict(id=f"{x['row']}#{x['i']}", row=x["row"], source=x["source"], licence=x["licence"], script=x["script"],
                split=x["split"], key=x["key"], sense=x["sense"], full=core, form=form, i=x["i"], text=" ".join(words))


def load(split: str | None = None, path: Path = OUT / "contraction.jsonl") -> list[dict]:
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    return [r for r in rows if split is None or r["split"] == split]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(TAGGING_POOL), help="the tagging pool dir (candidates.jsonl)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    build(Path(a.pool), Path(a.out))


if __name__ == "__main__":
    main()
