"""Blinded Hindi/Tamil reading review packs, without model-proxy answer leakage."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

from shared.rng import rng_for

from .report import read


def pack(rows, systems, out, per_pair=40):
    if not rows or per_pair < 1:
        raise ValueError("nonempty decisions and positive sample size required")
    expected = {r["id"] for r in rows}
    if len(expected) != len(rows):
        raise ValueError("duplicate decision ids")
    for predictions in systems.values():
        if len(predictions) != len(expected) or {r["id"] for r in predictions} != expected:
            raise ValueError("review selections need complete matched predictions")
    tables = {name: {r["id"]: r["pick"] for r in predictions} for name, predictions in systems.items()}
    for row in rows:
        if any(type(t[row["id"]]) is not int or not 0 <= t[row["id"]] <= len(row["cands"]) for t in tables.values()):
            raise ValueError("invalid candidate selection")
    if out.exists():
        raise ValueError("review version exists; never overwrite reviewer work")
    out.mkdir(parents=True)
    groups = collections.defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        groups[row["pair"]].append(row)
    selected = []
    for pair, items in sorted(groups.items()):
        rng_for("reader_review", pair).shuffle(items)
        by = collections.defaultdict(list)
        for row in items:
            by[row["tag"], row["level"]].append(row)
        while by and sum(r["pair"] == pair for r in selected) < per_pair:
            for key in sorted(by):
                if sum(r["pair"] == pair for r in selected) >= per_pair:
                    break
                selected.append(by[key].pop())
                if not by[key]:
                    del by[key]
    forms, answer_key, audio = [], [], []
    for row in selected:
        choices = collections.defaultdict(list)
        choices[row["cands"][0] if row["cands"] else ""].append("top_candidate")
        for name, table in tables.items():
            if row["id"] not in table:
                raise ValueError("review selections need complete matched predictions")
            pick = table[row["id"]]
            if pick < len(row["cands"]):
                choices[row["cands"][pick]].append(name)
        options = list(choices)
        rng_for("reader_review_order", row["id"]).shuffle(options)
        review_id = hashlib.sha256(("review|"+row["id"]).encode()).hexdigest()[:12]
        for i, reading in enumerate(options):
            option = chr(65+i)
            forms.append({"review_id": review_id, "pair": row["pair"], "source": " ".join(row["words"]),
                        "marked_span": row["orig"], "language": row["lang"], "option": option, "reading": reading,
                        "faithful": "", "naturalness_1_to_5": "", "preferred": "", "notes": ""})
            answer_key.append({"review_id": review_id, "option": option, "original_id": row["id"], "systems": choices[reading]})
            if reading:
                audio.append({"id": review_id+"_"+option, "pair": row["pair"], "lang": row["lang"], "text": reading})
    for pair in sorted(groups):
        with (out/f"review_{pair}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(forms[0]))
            writer.writeheader()
            writer.writerows(r for r in forms if r["pair"] == pair)
    private = out.parent/(out.name+"_private_key.json")
    private.write_text(json.dumps(answer_key, ensure_ascii=False, sort_keys=True, indent=2)+"\n")
    with (out/"audio_requests.jsonl").open("w", encoding="utf-8") as f:
        for row in audio:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True)+"\n")
    (out/"README.md").write_text("""# Blinded reading review

Review only your language pair. Read the source sentence and marked span, then
judge each option independently. Several options can be faithful.

- faithful: yes / no / uncertain; check all numbers, units, scales, signs,
  suffixes and leading zeroes. Do not favor an option merely because it is fluent.
- naturalness_1_to_5: 1 = very unnatural, 5 = ordinary spoken usage.
- preferred: yes for a preferred faithful option; ties are allowed.
- notes: explain incorrect facts, awkward wording, or ambiguous source spans.

Options and order are blinded; identical readings from different systems share
one option. No automatic judgment is shown. Naturalness here concerns the written
reading unless matched audio clips are supplied. Completed forms are human
annotations only after an actual reviewer fills them; empty cells are not scores.
An empty reading means no reading was produced; it has no audio request.
""", encoding="utf-8")
    manifest = {"n_spans": len(selected), "options": len(forms), "seed": 4, "labels": "pending_human_review",
                    "pair_counts": dict(collections.Counter(r["pair"] for r in selected)),
                    "private_mapping_outside_pack": str(private.name)}
    (out/"manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2)+"\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decisions", type=Path, required=True)
    p.add_argument("--predictions", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-pair", type=int, default=40)
    a = p.parse_args()
    systems = {name: read(path) for name, path in (s.split("=", 1) for s in a.predictions)}
    print(json.dumps(pack(read(a.decisions), systems, a.out, a.per_pair), indent=2))


if __name__ == "__main__":
    main()
