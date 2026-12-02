"""Existing task-trained MuRIL tagger as a stronger, frozen editor control.

Uses the same exact executor/requested language, isolating grouping/type choice.
The incumbent weights are inference-only and never become editor initialization
or supervision. This is not the entire production transliteration/TTS pipeline.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.report import (
    paired_interval,
    prediction,
    report,
)
from frontend.common.labels import runs
from frontend.editor.facts import plans
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

TAG_TO_OPERATION = {"MONEY": "MONEY", "CARDINAL": "QUANTITY", "PHONE": "DIGITS", "ID": "DIGITS", "ORDINAL": "ORDINAL"}


def choose(row, labels, *, fixes):
    text = row["text"]
    choices = plans(text, row["lang"])
    words = list(re.finditer(r"\S+", text))
    if len(words) != len(labels):
        raise ValueError("tagger did not return every source word")
    if fixes:
        complete = [p for p in choices if p["operation"] in ("MONEY", "ORDINAL")]
        if complete:
            return max(complete, key=lambda p: p["end"]-p["start"])
    allowed = []
    for a, b, tag, _ in runs(labels):
        operation = TAG_TO_OPERATION.get(tag)
        for p in choices:
            if p["operation"] != operation:
                continue
            covered = [i for i, w in enumerate(words) if w.end() > p["start"] and w.start() < p["end"]]
            if covered == list(range(a, b)):
                allowed.append(p)
    return max(allowed, key=lambda p: p["end"]-p["start"]) if allowed else choices[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--editor-run", type=Path, required=True)
    p.add_argument("--confirmed-editor-out", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=("validation", "confirmation"), default=["validation"])
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("new immutable baseline output required")
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    if "confirmation" in a.splits:
        if a.confirmed_editor_out is None:
            raise ValueError("editor confirmation must have completed before this baseline reads its inputs")
        contract = json.loads((a.confirmed_editor_out/"evaluation_contract.json").read_text())
        completed = json.loads((a.confirmed_editor_out/"comparison.json").read_text())
        if (completed["contract_sha256"] != sha(a.confirmed_editor_out/"evaluation_contract.json")
                or completed["parity_sha256"] != sha(a.confirmed_editor_out/"validation_parity.json")
                or contract["confirmation_sha256"] != sha(a.data_dir/"confirmation.pairs.jsonl")
                or completed["no_fitting_or_selection_on_confirmation"] is not True):
            raise ValueError("confirmation freeze/parity/data contract does not match")
    directory = Path(manifest["models"]["legacy_tagger"])
    assets = [x for x in directory.iterdir() if x.is_file() and (x.suffix in (".pt", ".json", ".txt", ".model"))]
    cfg = {"git_sha": manifest["git_sha"], "checkpoint": str(directory), "checkpoint_files": {x.name: sha(x) for x in sorted(assets)},
               "public_encoder_config": manifest["models"]["encoder"], "use": "frozen_incumbent_inference_only",
               "features": "source_whitespace_words; no targets", "executor": "same_exact_source_editor",
               "requested_language": "shared_with_editor; predicted_language_not_penalized_in_this_control", "seed": 4,
               "scope": "grouping_and_type_control_not_full_production_frontend"}
    write_json(a.out/"config.json", cfg)
    import torch

    from tagger.muril import MurilTagger
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.manual_seed(4)
    tagger = MurilTagger(directory, encoder=manifest["models"]["encoder"], device="cuda")
    for split in a.splits:
        pairs = read(a.data_dir/(split+".pairs.jsonl"))
        rows = [r for pair in pairs for r in (pair["original"], pair["mutation"])]
        if len(rows) != 720 or len({r["id"] for r in rows}) != 720 or any(r["split"] != split for r in rows):
            raise ValueError("complete same split required")
        torch.cuda.synchronize(); start = time.perf_counter()
        labels = tagger.tag([r["text"].split() for r in rows], ["ta-en" if r["lang"] == "ta" else "hi-en" for r in rows])
        torch.cuda.synchronize(); elapsed = time.perf_counter()-start
        predictions, results = {}, {}
        for name, fixes in [("incumbent", False), ("incumbent_fixes", True)]:
            predictions[name] = [dict(prediction(row, choose(row, lab, fixes=fixes)), tagger_labels=lab)
                                 for row, lab in zip(rows, labels)]
            write(a.out/(split+"_"+name+".jsonl"), predictions[name])
            results[name] = report(pairs, predictions[name])
        contrasts = {}
        for arm in ("original", "augmentation", "consistency"):
            path = a.editor_run/arm/"validation_predictions.jsonl" if split == "validation" else a.confirmed_editor_out/(arm+".jsonl")
            editor = read(path)
            interval = paired_interval(pairs, editor, predictions["incumbent_fixes"])
            interval.update(selected_validation_descriptive=split == "validation",
                            scope="frozen_incumbent_shared_executor_control")
            contrasts[arm+"_minus_incumbent_fixes"] = interval
        write_json(a.out/(split+"_comparison.json"), {"reports": results, "contrasts": contrasts,
                   "input_sha256": sha(a.data_dir/(split+".pairs.jsonl")), "configuration_sha256": sha(a.out/"config.json"),
                   "tagger_seconds": elapsed, "rows": len(rows), "peak_gpu_bytes": torch.cuda.max_memory_allocated()})
        print(json.dumps({"split": split, "scores": {k: v["slices"]["all"] for k, v in results.items()}, "contrasts": contrasts}), flush=True)


if __name__ == "__main__":
    main()
