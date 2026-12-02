"""Reconstruct the seven previously published amounts and blind their complete replies."""
from __future__ import annotations

import argparse
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.anchor_boundary_baseline import HASHES
from frontend.experiments.pronunciation_editor.tamil_full_frontend import fingerprint
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_scaled_rupees import matches, variants

TRACE = "5046f3e438880c08bc30145a73d7ac6f720699b6d76a6a0fdd8783fd033843fe"


def prepare(source, trace, out):
    if sha(trace) != TRACE or out.exists():
        raise ValueError("original reviewed trace and new output required")
    replies = {}
    for split in HASHES:
        f = source / (split + ".jsonl")
        if sha(f) != HASHES[split]:
            raise ValueError("source changed")
        replies.update({(split,r["raw_text_sha256"]):" ".join(r["words"]) for r in read(f) if r["pair"] == "ta-en"})
    inputs, targets = {}, []
    for row in read(trace):
        raw = replies[row["split"],row["reply_sha256"]]
        match, = [m for m in matches(raw) if list(m.span()) == row["source_bounds"]]
        for fmt, mutation, text, span, record in variants(raw, match):
            key = fingerprint(text)
            receipt = row["conditions"][fmt + ":" + mutation]
            if (receipt["reply_sha256"],receipt["bounds"],receipt["fact"]) != (key,list(span),record):
                raise ValueError("source-bound pair differs")
            inputs[key] = {"id": key, "text": text}
            targets.append({"id": key, "source": row["reply_sha256"], "split": row["split"], "bounds": list(span),
                                "original_bounds": row["source_bounds"], "notation": fmt, "mutation": mutation, "fact": record})
    if len(targets) != 28:
        raise ValueError("incomplete")
    out.mkdir(parents=True)
    write(out/"sources.jsonl", [inputs[k] for k in sorted(inputs)])
    write(out/"targets.jsonl", targets)
    report = {"originals": 7, "targets": 28, "unique_replies": len(inputs), "trace_sha256": TRACE,
                  "sources_sha256": sha(out/"sources.jsonl"), "targets_sha256": sha(out/"targets.jsonl")}
    write_json(out/"manifest.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "trace", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    a=p.parse_args()
    print(prepare(a.source,a.trace,a.out))
