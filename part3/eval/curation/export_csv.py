"""Export the Part 3 gold eval set, the handwritten set and the hard set to flat CSVs.

Per dataset, two files in eval/data/csv/:
  <name>_sentences.csv  one row per sentence (text, normalised, split, slice, names, notes, review)
  <name>_spans.csv      one row per annotated span: every fact (role=fact) and every other
                        semiotic span (role=other), with preferred / accepted / forbidden readings

List fields are joined with " | " (no reading contains "|"; checked below). Tokens, tags and
langs are space-joined and aligned one to one. Written as UTF-8 with BOM so Excel shows
Devanagari and Tamil correctly; pandas reads it with the default encoding.

    python -m eval.curation.export_csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data"
SOURCES = {
    "gold": ROOT / "clean" / "final.jsonl",
    "handwritten": ROOT / "handwritten" / "final.jsonl",
    "hard": ROOT / "hard" / "final.jsonl",
}
OUT = ROOT / "csv"
SEP = " | "

SENTENCE_COLS = [
    "id", "pair", "split", "slice", "source", "trap", "text", "normalised",
    "n_facts", "fact_classes", "n_others", "other_classes", "names", "notes", "flags",
    "human_verdict", "human_review", "human_comment", "tokens", "tags", "langs",
]
SPAN_COLS = [
    "id", "pair", "split", "slice", "role", "idx", "class", "class_v1", "surface",
    "preferred", "readings", "forbidden", "note", "value", "generated", "suggested",
    "dropped", "verdicts",
]


def join(items: list[str]) -> str:
    for s in items:
        if "|" in s:
            raise ValueError(f"separator inside a value: {s!r}")
    return SEP.join(items)


def sentence_row(r: dict) -> dict:
    human = r.get("human") or {}
    return {
        "id": r["id"],
        "pair": r["pair"],
        "split": r["split"],
        "slice": r["slice"],
        "source": r["source"],
        "trap": r.get("trap") or "",
        "text": r["text"],
        "normalised": r["normalised"],
        "n_facts": len(r["facts"]),
        "fact_classes": join([f["cls"] for f in r["facts"]]),
        "n_others": len(r["others"]),
        "other_classes": join([o["kind"] for o in r["others"]]),
        "names": join([f"{n['surface']} = {n['native']}" for n in r["names"]]),
        "notes": join(r["notes"]),
        "flags": join(r["flags"]),
        "human_verdict": human.get("verdict", ""),
        "human_review": human.get("review", ""),
        "human_comment": human.get("comment", ""),
        "tokens": " ".join(r["tokens"]),
        "tags": " ".join(r["tags"]),
        "langs": " ".join(r["langs"]),
    }


def span_rows(r: dict):
    base = {"id": r["id"], "pair": r["pair"], "split": r["split"], "slice": r["slice"]}
    for i, f in enumerate(r["facts"]):
        yield {
            **base, "role": "fact", "idx": i, "class": f["cls"], "class_v1": "",
            "surface": f["surface"], "preferred": f["preferred"],
            "readings": join(f["readings"]), "forbidden": join(f["forbidden"]),
            "note": f.get("note", ""),
            "value": json.dumps(f["value"], ensure_ascii=False, separators=(",", ":")),
            "generated": join(f.get("generated", [])),
            "suggested": join(f.get("suggested", [])),
            "dropped": join([f"{d['reading']} ({d['why']})" for d in f.get("dropped", [])]),
            "verdicts": join([f"{v['reading']}: {v['verdict']}" for v in f.get("verdicts", [])]),
        }
    for i, o in enumerate(r["others"]):
        yield {
            **base, "role": "other", "idx": i, "class": o["kind"], "class_v1": o.get("kind_v1", ""),
            "surface": o["surface"], "preferred": o["preferred"],
            "readings": join(o["readings"]), "forbidden": join(o["forbidden"]),
            "note": o.get("note", ""), "value": "", "generated": "", "suggested": "",
            "dropped": "", "verdicts": "",
        }


def write(path: Path, cols: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, src in SOURCES.items():
        rows = [json.loads(line) for line in src.open(encoding="utf-8")]
        sents = [sentence_row(r) for r in rows]
        spans = [s for r in rows for s in span_rows(r)]
        write(OUT / f"{name}_sentences.csv", SENTENCE_COLS, sents)
        write(OUT / f"{name}_spans.csv", SPAN_COLS, spans)
        n_fact = sum(s["role"] == "fact" for s in spans)
        print(f"{name}: {len(sents)} sentences, {n_fact} facts + {len(spans) - n_fact} other spans -> {OUT}")


if __name__ == "__main__":
    main()
