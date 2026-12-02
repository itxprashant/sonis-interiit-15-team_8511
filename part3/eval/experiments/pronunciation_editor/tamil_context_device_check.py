"""Verify the independent CPU extraction against all frozen cluster role choices."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.pronunciation_editor.tamil_context_encoder import KINDS
from frontend.experiments.pronunciation_editor.tamil_full_frontend import fingerprint
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_context_features import load_both
from .tamil_context_report import LEDGER, fit_heads


def choices(logits, empty):
    def threshold(x):
        p = expit(x)
        return np.where(p >= .7, 1, np.where(p <= .3, -1, 0))
    absolute = threshold(logits)
    supported = threshold(logits - logits[empty])
    return absolute, np.where(absolute == supported, absolute, 0)


def run(camp):
    pack = camp / "diagnostics/tamil_context_pack_v1"
    actual = camp / "diagnostics/tamil_context_actual_v1"
    cpu = camp / "diagnostics/tamil_context_cpu_validation_v1"
    pilot = camp / "runs/tamil_context_probe_pilot_01"
    full = camp / "runs/tamil_context_probe_full_01"
    receipt, index, gpu, _ = load_both(pilot, full, pack)
    def records(path):
        return json.loads(path.read_text())
    local, primary = records(cpu / "report.json"), records(actual / "report.json")
    if (local["feature_sha"] != sha(cpu / "cpu_features.npz") or
            local["model_sha"] != receipt["model_sha"] or
            local["source_sha"] != receipt["source_sha"] or
            primary["feature_sha"] != receipt["features_sha"] or
            primary["model_sha"] != sha(actual / "heads.json") or
            LEDGER != sha(pack / "ledger.jsonl")):
        raise ValueError("cross-device provenance mismatch")
    with np.load(cpu / "cpu_features.npz", allow_pickle=False) as z:
        feats = z["features"]
        if z["ids"].tolist() != list(index) or feats.shape != gpu.shape or feats.dtype != gpu.dtype:
            raise ValueError("cross-device context order, shape or type differs")
    if not np.isfinite(feats).all():
        raise ValueError("nonfinite local features")
    ledger = read(pack / "ledger.jsonl")
    _, local_logits = fit_heads(feats, index, ledger)
    empty = index[fingerprint("[MASK]")]
    archived = records(actual / "heads.json")
    checks = {}
    for j, kind in enumerate(KINDS):
        w = np.asarray(archived[kind]["weights"])
        original = gpu[:, j].astype(np.float64) @ w + archived[kind]["bias"]
        ported = feats[:, j].astype(np.float64) @ w + archived[kind]["bias"]
        if abs(original[empty] - archived[kind]["empty_logit"]) > 1e-8:
            raise ValueError("archived classifier does not replay on the cluster features")
        diff = np.abs(feats[:, j].astype(np.float64) - gpu[:, j])
        base_choices = choices(original, empty)
        def compare(other):
            matches = choices(other, empty)
            return {"max_logit_difference": float(np.max(np.abs(other-original))),  # noqa: B023 - closure left as written (frozen study)
                        "posterior_choices_changed": int(np.count_nonzero(matches[0] != base_choices[0])),  # noqa: B023 - closure left as written (frozen study)
                        "agreement_choices_changed": int(np.count_nonzero(matches[1] != base_choices[1]))}  # noqa: B023 - closure left as written (frozen study)
        checks[kind] = {"max_feature_difference": float(diff.max()), "mean_feature_difference": float(diff.mean()),
                            "archived_head_on_cpu": compare(ported), "independently_refitted_cpu_head": compare(local_logits[kind])}
    result = {"gpu_job": receipt["job"], "n_contexts": len(index), "cpu_and_gpu_model": receipt["model_sha"],
                  "gpu_feature_sha": receipt["features_sha"], "cpu_feature_sha": local["feature_sha"],
                  "primary_head_sha": primary["model_sha"], "ledger_sha": LEDGER, "checks": checks}
    write_json(cpu / "cross_device.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, required=True)
    print(json.dumps(run(p.parse_args().campaign), indent=2))
