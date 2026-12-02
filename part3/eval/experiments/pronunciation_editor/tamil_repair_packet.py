"""Make the source-only packet for the post-repair Tamil MuRIL run."""
from __future__ import annotations

import argparse
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.tamil_full_frontend import (
    fingerprint,
    sources,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

NATURAL = "3babea1771d010dbce38684d3c8461529c5ad82233225b54571a68c6aa5acb25"
DECIMALS = "f63478f5e37f30ed18d81cb585a0f2f31acd6fc8e9888d97c55d24e69bca21bb"


def build(natural, decimals, out):
    if out.exists() or sha(decimals) != DECIMALS:
        raise ValueError("fresh output and frozen decimal targets required")
    rows = sources(natural, NATURAL)
    targets = read(decimals)
    if len(rows) != 27 or len(targets) != 288:
        raise ValueError("unexpected packet sizes")
    rows += [{"id": fingerprint(r["input"]), "text": r["input"]} for r in targets]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate source")
    out.mkdir(parents=True)
    path = out / "sources.jsonl"
    write(path, sorted(rows, key=lambda r: r["id"]))
    digest = sha(path)
    write_json(out / "manifest.json", {"sources_sha256": digest, "n": len(rows),
               "previous_natural_sha": NATURAL, "local_decimal_targets_sha": DECIMALS})
    return digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("natural", "decimals", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    print(build(a.natural, a.decimals, a.out))
