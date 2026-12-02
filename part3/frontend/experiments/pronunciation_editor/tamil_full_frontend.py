"""Run the actual no-fallback Tamil text frontend on a source-only reply pack."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.common.reading.pipeline import detag
from frontend.common.reading.render import _join_spans, sweep, tidy
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rejoin(items):
    return tidy(sweep(_join_spans([i["part"] for i in items])))


def sources(path, expected):
    rows = read(path)
    if sha(path) != expected or not rows or any(
            set(r) != {"id", "text"} or r["id"] != fingerprint(r["text"]) or not r["text"].strip() for r in rows):
        raise ValueError("complete blinded source file with pinned hash required")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate raw reply")
    return rows


def run(path, digest, xlit, out):
    import torch

    from frontend.common.reading.pipeline import build_frontend
    rows = sources(path, digest)
    if not torch.cuda.is_available() or not os.environ.get("JOB_ID"):
        raise RuntimeError("GPU allocation required")
    if out.exists() and any(out.iterdir()):
        raise ValueError("fresh output required")
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    tag = Path(m["models"]["legacy_tagger"])
    enc = Path(m["models"]["encoder"])
    weights = list(xlit.rglob("indicxlit.pt"))
    if len(weights) != 1:
        raise ValueError("one IndicXlit checkpoint required")
    xroot = weights[0].parent.parent
    files = [tag / "model.pt", tag / "meta.json", tag / "tokenizer.json", enc / "config.json",
             weights[0], xroot / "corpus-bin/dict.en.txt", xroot / "corpus-bin/dict.hi.txt"]
    enc_weights = [p for p in enc.iterdir() if p.name in ("model.safetensors", "pytorch_model.bin")]
    if not enc_weights:
        raise ValueError("missing public MuRIL checkpoint")
    files += enc_weights
    assets = {str(p): sha(p) for p in files}
    if assets[str(tag / "model.pt")] != "ad23a4a6e2966b0215703b9e0e80449e9a5935daa5c50688db72285eb95910a5":
        raise ValueError("practical tagger checkpoint differs from the incumbent")
    torch.manual_seed(4)
    fe = build_frontend(str(tag), str(xlit), mlm=str(enc), encoder=str(enc), device="cuda")
    if fe.escalator is not None or fe.translit.mlm is None:
        raise ValueError("expected actual no-fallback frontend and spelling reranker")
    begin = time.monotonic()
    labels = fe.tagger.tag([r["text"].split() for r in rows], ["ta-en"] * len(rows))
    recs = []
    for row, words in zip(rows, labels, strict=True):
        raw = row["text"]
        if len(words) != len(raw.split()):
            raise ValueError("tagger dropped a word")
        trace = {}
        tagged, facts = fe.render_labels(raw, "ta-en", words, trace=trace)
        parts = trace["source_items"]
        if (rejoin(parts) != tagged or not parts or any(not 0 <= i["start"] < i["end"] <= len(raw) for i in parts)
                or any(l["end"] > r["start"] for l, r in itertools.pairwise(parts))):
            raise ValueError("source-part replay differs from the actual full frontend: " + row["id"])
        recs.append({"id": row["id"], "word_labels": words, "items": parts, "tagged": tagged, "plain": detag(tagged), "facts": facts})
    # Exercise the ordinary public entry point as well as the trace path.
    for i in sorted({0, len(rows)//2, len(rows)-1}):
        if fe.speak(rows[i]["text"], "ta-en") != recs[i]["plain"]:
            raise ValueError("public frontend and traced baseline disagree")
    target = out / "frontend.jsonl"
    write(target, recs)
    report = {"job_id": os.environ["JOB_ID"], "git_sha": m["git_sha"], "archive": m["code_archive_sha256"],
                  "source_sha256": digest, "predictions_sha256": sha(target), "n": len(rows), "model_files": assets,
                  "xlit_beam": fe.translit.k, "xlit_mlm_weight": fe.translit.lam, "seed": 4,
                  "public_speak_checks": len({0, len(rows)//2, len(rows)-1}), "rejoined": len(rows),
                  "mode": "MuRIL V2 CRF + IndicXlit + public MuRIL MLM + regex; no LLM fallback",
                  "seconds": round(time.monotonic()-begin, 3), "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                  "opened_heldout": False, "listener_ratings": 0}
    write_json(out / "report.json", report)
    print(json.dumps({k: report[k] for k in ("job_id","n","seconds","public_speak_checks")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("sources", "xlit", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--source-sha", required=True)
    a = p.parse_args()
    run(a.sources, a.source_sha, a.xlit, a.out)
