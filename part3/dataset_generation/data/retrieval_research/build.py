"""Rebuild raw spans without inheriting regex readings or closed-model corrections.

The allowlist records the origin of the raw text, separately from the open Gemma
tagging teacher. Unverified synthetic sources are deliberately not allowlisted.
Family labels from the existing parser are used only for split stratification;
the parser's spoken readings are never called or supplied to teachers.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from shared.paths import RETRIEVAL_DATA
from shared.rng import rng_for

SOURCES = {
    "phinc": "https://aclanthology.org/2020.wnut-1.7/",
    "tanglish": "https://huggingface.co/datasets/vishnuexe/Tanglish-Corpus-185k",
    "sangraha_ta": "https://huggingface.co/datasets/ai4bharat/sangraha (verified/tam only)",
    "massive_hi": "https://huggingface.co/datasets/AmazonScience/massive",
    "massive_ta": "https://huggingface.co/datasets/AmazonScience/massive",
    "naamapadam_hi": "https://huggingface.co/datasets/ai4bharat/naamapadam",
    "naamapadam_ta": "https://huggingface.co/datasets/ai4bharat/naamapadam",
    "cmu_dog": "https://github.com/festvox/datasets-CMU_DoG",
}
TAGS = ("MONEY", "MEASURE", "DATETIME", "RANGE", "CARDINAL", "ORDINAL", "FRACTION", "PHONE")
KINDS = {"MONEY": ("AMT",), "MEASURE": ("PCT", "NUM"), "DATETIME": ("TIME", "DATE"),
         "RANGE": ("AMT", "TIME", "DATE", "NUM"), "PHONE": ("ID",),
         "CARDINAL": ("NUM",), "ORDINAL": ("NUM",), "FRACTION": ("NUM",)}


def norm(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(str(unicodedata.digit(c)) if c.isdecimal() else c for c in text).split())


def form(text):
    return re.sub(r"\d+(?:,\d+)*", "0", norm(text))


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def family(tag, text):
    from frontend.common.reading.parse import parse_fact
    for kind in KINDS[tag]:
        try:
            spec = parse_fact(kind, text)
        except (ValueError, KeyError, IndexError, OverflowError):
            spec = None
        if not spec:
            continue
        # Structural/lexical features only; never a numeric value or reading.
        parts = [tag, kind]
        for key, value in sorted(spec.items()):
            if key == "type" or value is None or value is False:
                continue
            if isinstance(value, str) and key not in ("s", "name", "text", "suffix"):
                parts.append(f"{key}={value}")
            elif key not in ("v", "h", "m", "d", "y", "s", "cents"):
                parts.append(key)
        return "|".join(parts)
    return tag + "|unparsed|" + form(text)


def extract_row(row):
    words, tags, langs, mask = (row[k] for k in ("tokens", "tags", "langs", "mask"))
    if len({len(words), len(tags), len(langs), len(mask)}) != 1:
        return []
    if row.get("pair") not in ("hi-en", "ta-en") or not 3 <= len(words) <= 40:
        return []
    result, i = [], 0
    while i < len(words):
        j = i + 1
        while j < len(words) and (tags[j], langs[j]) == (tags[i], langs[i]):
            j += 1
        orig = " ".join(words[i:j])
        if tags[i] in TAGS and langs[i] in ("en", "hi", "ta") and all(mask[i:j]) and any(c.isdecimal() for c in orig) \
                and len(orig) <= 100 and j - i <= 12:
            result.append({"id": f"{row['id']}:{i}:{j}", "reply_id": row["id"], "source": row["source"],
                               "source_url": SOURCES[row["source"]], "original_split": row["split"], "pair": row["pair"],
                               "tag": tags[i], "lang": langs[i], "orig": orig, "left": words[:i], "right": words[j:],
                               "words": words, "start": i, "end": j, "form": form(orig), "family": family(tags[i], orig),
                               "raw_text_sha256": digest(" ".join(words)),
                               "provenance": {"raw": "public_corpus", "tagger_teacher": "google/gemma-4-31B-it",
                                           "reading_teacher": None, "closed_model_review": False}})
        i = j
    return result


def balanced(rows, count, namespace):
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        cells[r["pair"], r["tag"], r["lang"]][r["family"]].append(r)
    rng = rng_for("retrieval_research", namespace)
    buckets = {}
    for key, families in sorted(cells.items()):
        queues = []
        for name, group in sorted(families.items()):
            group = sorted(group, key=lambda r: r["id"])
            rng.shuffle(group)
            queues.append(group)
        rng.shuffle(queues)
        bucket = []
        while any(queues):
            for q in queues:
                if q:
                    bucket.append(q.pop())
        buckets[key] = bucket
    result = []
    while len(result) < count and any(buckets.values()):
        for key, q in sorted(buckets.items()):
            if q and len(result) < count:
                result.append(q.pop(0))
    return result


def split_rows(rows):
    """Globally held-out families/forms, with parent reply exclusion as well.

The selector's holdout is independent of its own training, not a claim that the
legacy tagger never saw these raw sentences. Its inherited exposure is recorded.
"""
    fams = collections.defaultdict(set)
    for r in rows:
        fams[r["tag"]].add(r["family"])
    held, devheld = set(), set()
    for tag, families in sorted(fams.items()):
        candidates = sorted(families)
        rng_for("retrieval_family", tag).shuffle(candidates)
        n = max(1, len(candidates) // 10) if len(candidates) >= 8 else 0
        held.update(candidates[:n])
        devheld.update(candidates[n:2 * n])
    # If the same writing aliases a withheld family in another language/tag,
    # exclude that writing globally too. No pair or lang enters this key.
    held_forms = {r["form"] for r in rows if r["family"] in held}
    dev_forms = {r["form"] for r in rows if r["family"] in devheld} - held_forms
    forms = sorted({r["form"] for r in rows} - held_forms - dev_forms)
    for f in forms:
        if len(f) <= 1:  # do not remove every bare number from the bank
            continue
        n = int(digest("4|writing|" + f)[:8], 16) % 20
        if n == 0:
            held_forms.add(f)
        elif n == 1:
            dev_forms.add(f)
    priorities = {"bank": 0, "train": 1, "validation": 2, "heldout": 3}
    parent = {}
    for r in rows:
        f, fam = r["form"], r["family"]
        if fam in held or f in held_forms:
            split = "heldout"
        elif fam in devheld or f in dev_forms:
            split = "validation"
        else:
            bucket = int(digest("4|reply|" + r["raw_text_sha256"])[:8], 16) % 20
            split = "heldout" if bucket == 0 else "validation" if bucket <= 2 else "bank" if bucket <= 8 else "train"
        key = r["raw_text_sha256"]
        if priorities[split] > priorities.get(parent.get(key), -1):
            parent[key] = split
    # A literal span must live on one side across both languages as well.
    literal = {}
    for r in rows:
        k = norm(r["orig"])
        s = parent[r["raw_text_sha256"]]
        if priorities[s] > priorities.get(literal.get(k), -1):
            literal[k] = s
    out = []
    for r in rows:
        s = parent[r["raw_text_sha256"]]
        if s != literal[norm(r["orig"])]:
            continue  # quarantine collisions; do not contaminate another side
        level = "unseen_meaning" if r["family"] in held | devheld else "unseen_writing" if r["form"] in held_forms | dev_forms else "new_value"
        out.append(dict(r, split=s, level=level))
    return out, {"heldout_families": sorted(held), "validation_families": sorted(devheld),
                     "heldout_forms": sorted(held_forms), "validation_forms": sorted(dev_forms),
                     "policy": "global family/form exclusions; parent text and literal spans disjoint; seed 4"}


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in sorted(rows, key=lambda r: r["id"]):
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, default=RETRIEVAL_DATA / "out")
    p.add_argument("--bank", type=int, default=1600)
    p.add_argument("--train", type=int, default=2400)
    p.add_argument("--validation", type=int, default=600)
    p.add_argument("--heldout", type=int, default=600)
    a = p.parse_args()
    if (a.out / "manifest.json").exists():
        raise SystemExit("frozen output already exists; use a new version directory")
    rows, counts, reject, unique = [], collections.Counter(), collections.Counter(), set()
    with gzip.open(a.source, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            counts[r["source"], r["split"]] += 1
            if r["source"] not in SOURCES:
                reject[r["source"]] += 1
                continue
            if r["split"] not in ("train", "dev"):
                continue
            for s in extract_row(r):
                key = (s["pair"], s["lang"], s["tag"], norm(s["orig"]), s["raw_text_sha256"])
                if key not in unique:
                    rows.append(s)
                    unique.add(key)
    split, policy = split_rows(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    stats = {"raw_rows": {"|".join(k): v for k, v in sorted(counts.items())},
                 "excluded_sources": dict(reject), "extracted_spans": len(rows), "collision_filtered_spans": len(split),
                 "source_sha256": hashlib.sha256(a.source.read_bytes()).hexdigest(), "seed": 4,
                 "reading_supervision": "none: raw inputs only", "sources": SOURCES, "splits": {}}
    for side in ("bank", "train", "validation", "heldout"):
        chosen = balanced([r for r in split if r["split"] == side], getattr(a, side), side)
        dest = a.out / f"{side}.jsonl"
        write_rows(dest, chosen)
        stats["splits"][side] = {"n": len(chosen), "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                                   "cells": dict(collections.Counter("|".join((r["pair"], r["tag"], r["lang"], r["level"])) for r in chosen))}
    (a.out / "split_policy.json").write_text(json.dumps(policy, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    (a.out / "manifest.json").write_text(json.dumps(stats, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: {"n": v["n"], "sha256": v["sha256"]} for k, v in stats["splits"].items()}, indent=2))
    print("Excluded sources:", dict(reject))


if __name__ == "__main__":
    main()
