"""Blind every exposed Tamil validation reply eligible for at least one integer edit."""
import argparse
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.anchor_boundary_baseline import HASHES
from frontend.experiments.pronunciation_editor.tamil_full_frontend import fingerprint
from frontend.experiments.pronunciation_editor.tamil_reader_union import proposals
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha


def build(src, out):
    if out.exists() or sha(src) != HASHES["validation"]:
        raise ValueError("frozen previously exposed validation file and new output required")
    inputs = {r["raw_text_sha256"]:" ".join(r["words"]) for r in read(src) if r["pair"]=="ta-en"}
    if len(inputs)!=361 or any(fingerprint(s)!=k for k,s in inputs.items()):
        raise ValueError("raw source mismatch")
    rows, n = [], 0
    for k,s in sorted(inputs.items()):
        count = sum(p["type"]=="integer" for p in proposals(s))
        if count:
            rows.append({"id": k, "text": s})
            n += count
    if (len(rows),n)!=(69,104):
        raise ValueError("not the complete original natural eligibility set")
    out.mkdir(parents=True)
    write(out/"sources.jsonl",rows)
    receipt={"n": len(rows), "eligible_sites": n, "source_sha": sha(out/"sources.jsonl"), "validation_sha": HASHES["validation"]}
    write_json(out/"manifest.json",receipt)
    return receipt


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();print(build(a.src,a.out))
