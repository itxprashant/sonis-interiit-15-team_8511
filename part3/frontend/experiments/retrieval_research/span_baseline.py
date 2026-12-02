"""Run the existing regex reader on the research spans with fixed source tags.

This is a span-level incumbent control, not an end-to-end tagger/transliterator
evaluation. Outputs are predictions for independent judgment, never training
targets. Exceptions retain the raw span and remain in the denominator.
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import time
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.common.reading.render import render

from .campaign import write_json
from .llm import request_hash, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit("use a new immutable output directory")
    rows = read(a.inputs)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("nonempty unique input spans required")
    cfg = {"system": "regex_fixed_span_tags", "purpose": "incumbent_control_not_supervision",
               "input_sha256": sha(a.inputs), "git_sha": subprocess.check_output(
                   ["git", "rev-parse", "HEAD"], text=True).strip(),
               "tag_source": "frozen_corpus_open_model_tags_not_human_gold",
               "transliteration": "identity_for_unexpanded_source_words", "seed": 4}
    predictions, errors = [], []
    start = time.perf_counter()
    for row in rows:
        labels = [f"{'B' if i == 0 else 'I'}-{row['tag']}.{row['lang']}" for i, _ in enumerate(row["orig"].split())]
        trace = {}
        try:
            text = render(row["orig"], labels, row["pair"], trace=trace)
        except Exception as error:  # noqa: BLE001 - a failing item is recorded, the run goes on
            text = row["orig"]
            errors.append({"id": row["id"], "error": f"{type(error).__name__}: {error}"})
        predictions.append({"id": row["id"], "texts": [text], "scores": [0.0], "trace": trace,
                                "request_sha256": request_hash({"config": cfg, "row": row, "labels": labels})})
    elapsed = time.perf_counter()-start
    write(a.out / "predictions.jsonl", predictions)
    write(a.out / "errors.jsonl", errors)
    write_json(a.out / "manifest.json", dict(cfg, n=len(rows), errors=len(errors), seconds=elapsed,
               predictions_sha256=sha(a.out / "predictions.jsonl"),
               pairs=dict(collections.Counter(r["pair"] for r in rows))))
    print(json.dumps({"n": len(rows), "errors": len(errors), "seconds": elapsed,
                         "correctness": "not scored; requires independent judgments"}))


if __name__ == "__main__":
    main()
