"""Freeze the team's E5 source-span signal on an allocated GPU.

Adapts exp13 retrieve.py's query prefix, mean pooling and 48-token limit. Only
written spans are encoded; no teacher reading or judgment is an encoder input.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from frontend.retrieval.bank import EmbeddingIndex, surface_hash

from .campaign import write_json
from .llm import load_jsonl, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="retriever")
    p.add_argument("--batch-size", type=int, default=128)
    a = p.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit("CUDA allocation required")
    torch.manual_seed(4)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    model_path = Path(manifest["models"][a.model])
    rows = {}
    for path in a.inputs:
        for row in load_jsonl(path):
            source = {"id": row["id"], "orig": row["orig"]}
            if row["id"] in rows and rows[row["id"]] != source:
                raise ValueError("conflicting written spans share an ID")
            rows[row["id"]] = source
    rows = [rows[k] for k in sorted(rows)]
    if not rows or a.batch_size < 1:
        raise ValueError("nonempty inputs and positive batch size required")
    cfg = {"model": str(model_path), "input_hashes": {str(p): sha(p) for p in a.inputs},
               "model_files": {p.name: sha(p) for p in sorted(model_path.iterdir()) if p.suffix in
                            (".json", ".bin", ".safetensors", ".model") or p.name in ("vocab.txt", "merges.txt")},
               "max_length": 48, "prefix": "query: ", "pooling": "attention_mask_mean_then_L2",
               "dtype": "float32", "batch_size": a.batch_size, "seed": 4, "git_sha": manifest["git_sha"],
               "versions": {name: metadata.version(name) for name in ("torch", "transformers")}}
    sidecar = a.out.with_suffix(".config.json")
    if a.out.exists():
        if not sidecar.exists() or json.loads(sidecar.read_text()) != cfg:
            raise ValueError("existing embeddings have a different configuration")
        index = EmbeddingIndex(a.out)
        for row in rows:
            index.vector(row)
        return
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(sidecar, cfg)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True, dtype=torch.float32).to("cuda").eval()
    start, vectors = time.monotonic(), []
    with torch.inference_mode():
        for at in range(0, len(rows), a.batch_size):
            part = rows[at:at+a.batch_size]
            batch = tok(["query: "+r["orig"] for r in part], padding=True, truncation=True,
                        max_length=48, return_tensors="pt").to("cuda")
            hidden = model(**batch).last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
            vectors.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
    tmp = a.out.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, ids=np.array([r["id"] for r in rows]),
                            texts_sha256=np.array([surface_hash(r["orig"]) for r in rows]),
                            vectors=np.concatenate(vectors),
                            metadata=json.dumps(cfg, ensure_ascii=False, sort_keys=True))
    tmp.replace(a.out)
    write_json(a.out.with_suffix(".metrics.json"), {"n": len(rows), "seconds": time.monotonic()-start,
               "embeddings_sha256": sha(a.out), "peak_memory_bytes": torch.cuda.max_memory_allocated(),
               "gpu": torch.cuda.get_device_name(), "source_only": True})


if __name__ == "__main__":
    main()
