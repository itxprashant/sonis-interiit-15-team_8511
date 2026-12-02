"""Supply the known authored role to the unmodified executor to localize remaining errors."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.pronunciation_editor.tamil_reader_support import fit_support
from frontend.experiments.pronunciation_editor.tamil_reader_union import render
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_context_report import FRESH, FRONT
from .tamil_reader_report import FROZEN_MODEL, ROLE_SOURCE, TARGETS, bind, verdict


def run(root):
    camp = root / "outputs/retrieval_research"
    diag = camp / "diagnostics"
    roles = root / "dataset_generation/data/pronunciation_editor/out/tamil_reader_roles_v1"
    fresh = diag / "tamil_context_pack_v1"
    fit = diag / "tamil_reader_fit_v1/model.json"
    if (sha(fresh / "fresh.jsonl") != FRESH or sha(fit) != FROZEN_MODEL or
            sha(roles / "development.jsonl") != TARGETS["development"]):
        raise ValueError("authored targets or original model changed")
    model = json.loads(fit.read_text())
    model["support"] = fit_support(roles / "train.jsonl", model["phrases"])
    authored = {
        "fresh": {r["id"]: [{"role": r["role"], "digits": r["digits"], "bounds": r["span"]}]
                  for r in read(fresh / "fresh.jsonl")},
        "development": {r["id"]: r["targets"] for r in read(roles / "development.jsonl")},
    }
    result = {}
    for cohort, path, source, pin in (
        ("fresh", "tamil_practical_context_fresh_01", fresh / "fresh_sources.jsonl", FRONT),
        ("development", "tamil_practical_reader_full_01", roles / "sources.jsonl", ROLE_SOURCE),
    ):
        texts, bases, rr = bind(camp / "runs" / path, source, pin)
        if not set(authored[cohort]).issubset(texts):
            raise ValueError("missing labeled practical outputs")
        counts, statuses, failures = Counter(), Counter(), []
        for idx, targets in authored[cohort].items():
            integers = [t for t in targets if t["role"] in ("ID", "Q")]
            expected = {tuple(t["bounds"]): t["role"] for t in integers}
            if not expected or len(expected) != len(integers):
                raise ValueError("missing or duplicate known integer role")
            out = render(texts[idx], bases[idx], "date_licensed", model,
                         context_selector=lambda _, a, b: (expected.get((a, b)), None))  # noqa: B023 - closure left as written (frozen study)
            actions = {tuple(d["bounds"]): d["status"] for d in out["decisions"] if d["offer"] == "integer"}
            passed = []
            for t in integers:
                status, got = verdict(texts[idx], out, t)
                action = actions.get(tuple(t["bounds"]), "no_proposal")
                statuses[action] += 1
                counts[t["role"] + ":" + status] += 1
                passed.append(status == "proved")
                if not passed[-1]:
                    failures.append({"id": idx, "text": texts[idx], "target": t, "status": status, "action": action, "got": got})
            counts["all_targets"] += all(passed)
            counts["replies"] += 1
        result[cohort] = {"job": rr["job_id"], "predictions": rr["predictions_sha256"], "counts": dict(counts),
                              "actions": dict(statuses), "failed_targets": failures}
    write_json(diag / "tamil_context_executor_check_v1/report.json",
               {"oracle_uses_authored_roles": True, "trained_model_accuracy": False, "cohorts": result})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    for key, row in run(parser.parse_args().root.resolve()).items():
        print(key, row["counts"], row["actions"])
