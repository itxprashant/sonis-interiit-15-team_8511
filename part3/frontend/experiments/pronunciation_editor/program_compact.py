"""Compress three frozen wide heads and replay every audited cached source row."""
from __future__ import annotations

import argparse
import json
import os
import time
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import write
from eval.experiments.pronunciation_editor.compact_report import (
    reference_gate,
    summarize,
)
from eval.experiments.pronunciation_editor.report import prediction
from frontend.editor.group_program import build, descriptors
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .compact_basis import ARMS, COUNTS, POLICY, RUNTIME_FILES, TOLERANCE, compress
from .compact_inputs import arguments, bind_inputs


def load_features(directory, prepared, rows, expected_sha):
    import torch
    path = directory / "cache/features.pt"
    if sha(path) != expected_sha:
        raise ValueError("allocated tensor cache hash changed")
    cached = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    expected_fields = {"hidden", "logits"}
    if set(cached) not in (expected_fields, expected_fields | {"descriptors", "source_tokens", "source_mask"}):
        raise ValueError("known complete frozen feature schema required")
    values = {k: cached[k].to("cuda") for k in expected_fields}
    if (values["hidden"].shape != (len(prepared), 5120) or values["logits"].shape != (len(prepared), 10)
            or any(not torch.isfinite(v).all() for v in values.values())):
        raise ValueError("complete finite historical prefix states and logits required")
    vectors = [descriptors({k: rows[p["id"]][k] for k in ("text", "lang")}, p["plans"]) for p in prepared]
    if any(len(v) > 10 for v in vectors):
        raise ValueError("no source choice may be truncated")
    values["descriptors"] = torch.tensor([v + [[0.] * 11] * (10 - len(v)) for v in vectors],
                                         dtype=torch.float32, device="cuda")
    if "descriptors" in cached and not torch.equal(values["descriptors"].cpu(), cached["descriptors"]):
        raise ValueError("source-derived descriptors differ from the audited exposed tensor cache")
    return values


def predict(model, cohorts, prepared, features):
    import torch
    indices = {phase: {p["id"]: i for i, p in enumerate(rows)} for phase, rows in prepared.items()}
    result = {}
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        for name, rows in cohorts.items():
            phase = "old" if name.startswith("old_") else "exposed"
            values, entries = features[phase], []
            for at in range(0, len(rows), 128):
                part = rows[at:at + 128]
                ids = [indices[phase][r["id"]] for r in part]
                scores = model(values["hidden"][ids], values["logits"][ids], values["descriptors"][ids])
                for row, i, vector in zip(part, ids, scores):
                    choices = prepared[phase][i]["plans"]
                    logits = vector[:len(choices)]
                    if not torch.isfinite(logits).all():
                        raise ValueError("finite complete legal logits required")
                    pick = int(logits.argmax())
                    entries.append(dict(prediction(row, choices[pick]), pick=pick, logits=logits.tolist()))
            result[name] = entries
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("new immutable compression replay output required")
    if not os.environ.get("JOB_ID") or not os.environ.get("RESEARCH_MANIFEST"):
        raise RuntimeError("allocated campaign job required for tensor loading and compression")
    start = time.perf_counter()
    cohorts, prepared, references, proof, bindings = bind_inputs(args)
    binding_seconds = time.perf_counter() - start
    if {k: metadata.version(k) for k in ("torch", "transformers")} != bindings["versions"]:
        raise ValueError("original allocated numerical libraries required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(4); torch.cuda.manual_seed_all(4)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "inputs.json", bindings)
    write_json(args.out / "basis.json", proof)
    rows = {r["id"]: r for part in cohorts.values() for r in part}
    directories = {"old": args.index_run, "exposed": args.transfer_run / "exposed"}
    features = {phase: load_features(directory, prepared[phase], rows, bindings["caches"][phase]["cache_sha256"])
                for phase, directory in directories.items()}
    originals, timings = {}, {}
    for arm in ARMS:
        model = build(5120, rank=256).eval()
        model.load_state_dict(torch.load(args.training_run / arm / "head.pt", map_location="cuda", weights_only=True))
        originals[arm], seconds = predict(model, cohorts, prepared, features)
        timings[arm] = {"original_cached_replay_seconds": seconds}
        del model
    # No transformed checkpoint is made until every original saved validation
    # and exposed logit has reproduced with the historical cohort batch sizes.
    gate = reference_gate(references, originals)
    write_json(args.out / "original_reference_gate.json", gate)
    print(json.dumps({"original_reference_gate": gate["all_checks_pass"], "rows": gate["referenced_prediction_rows"]}), flush=True)
    comparisons, checks = {}, {}
    (args.out / "heads").mkdir()
    plan_table = {p["id"]: p["plans"] for entries in prepared.values() for p in entries}
    for arm in ARMS:
        state = torch.load(args.training_run / arm / "head.pt", map_location="cuda", weights_only=True)
        torch.cuda.synchronize(); then = time.perf_counter()
        compact = compress(state, proof)
        torch.cuda.synchronize()
        timings[arm]["transform_seconds"] = time.perf_counter() - then
        path = args.out / "heads" / (arm + ".pt")
        torch.save({k: v.cpu() for k, v in compact.items()}, path)
        reloaded = torch.load(path, map_location="cuda", weights_only=True)
        if set(reloaded) != set(compact) or any(not torch.equal(reloaded[k], v) for k, v in compact.items()):
            raise ValueError("compact checkpoint must reload exactly")
        model = build(5120, rank=7).eval()
        model.load_state_dict(reloaded)
        predictions, seconds = predict(model, cohorts, prepared, features)
        timings[arm]["compact_cached_replay_seconds"] = seconds
        checks[arm] = {"checkpoint_roundtrip_exact": True, "original_parameters": sum(v.numel() for v in state.values()),
            "compact_parameters": sum(p.numel() for p in model.parameters()), "original_sha256": bindings["original_head_sha256"][arm],
            "compact_sha256": sha(path), "original_bytes": (args.training_run / arm / "head.pt").stat().st_size,
            "compact_bytes": path.stat().st_size}
        comparisons[arm] = {}
        for name, entries in predictions.items():
            values = [{"id": a["id"], "original": a, "compact": b,
                "copy_index": next(i for i, p in enumerate(plan_table[a["id"]]) if p["operation"] == "COPY")}
                for a, b in zip(originals[arm][name], entries)]
            comparisons[arm][name] = values
            write(args.out / f"comparisons/{arm}/{name}.jsonl", values)
        print(json.dumps({"compressed": arm, "parameters": checks[arm]["compact_parameters"], "rows": sum(COUNTS.values())}), flush=True)
        del state, compact, reloaded, model
    comparison, failures = summarize(cohorts, comparisons)
    write(args.out / "failures.jsonl", failures)
    write_json(args.out / "transform_checks.json", checks)
    files = ["inputs.json", "basis.json", "original_reference_gate.json", "failures.jsonl", "transform_checks.json"]
    files.extend(f"heads/{arm}.pt" for arm in ARMS)
    files.extend(f"comparisons/{arm}/{name}.jsonl" for arm in ARMS for name in COUNTS)
    result = {"policy": POLICY, "complete": True, "no_fitting": True, "no_model_selection": True,
        "relative_logit_tolerance": TOLERANCE, "comparison": comparison,
        "artifacts": {file: sha(args.out / file) for file in files},
        "runtime_sources": {p: sha(ROOT / p) for p in RUNTIME_FILES}, "git_sha": manifest["git_sha"],
        "backbone_not_loaded": True, "fresh_data_read": False, "original_corpus_holdout_read": False,
        "posthoc_on_exposed_data": True, "seed": 4,
        "metrics": {"metadata_binding_seconds": binding_seconds, "by_arm": timings,
            "total_seconds_before_final_write": time.perf_counter() - start,
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
            "scope": "cached_head_forward_and_CPU_execution_excludes_backbone_not_end_to_end_latency"}}
    write_json(args.out / "report.json", result)
    print(json.dumps({"complete": True, "admission": comparison["admission"], "totals": comparison["all"]}), flush=True)


if __name__ == "__main__":
    main()
