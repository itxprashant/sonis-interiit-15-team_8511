import json

import pytest

from dataset_generation.data.retrieval_research.supervision import (
    candidate_judging,
    read,
    with_fact_comparison,
    write,
)
from frontend.experiments.retrieval_research.agentic_cycle import comparison
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import request_hash, sha
from frontend.experiments.retrieval_research.source_baseline import joint_candidates
from frontend.retrieval.constraints import CONSTRAINT_VERSION

from .joint_report import audit
from .judge_controls import make, score


def answers(requests, indices):
    predictions = []
    for request in requests:
        data = json.loads(request["messages"][1]["content"])
        labels = [chr(65+i) for i, original in enumerate(request["order"]) if original in indices[request["id"]]]
        obj = {"source_facts": "fixture", "candidate_facts": {c["candidate_id"]: "fixture" for c in data["candidates"]},
                   "usable": True, "acceptable": labels}
        predictions.append({"id": request["id"], "request_sha256": request_hash(request), "texts": [json.dumps(obj)]})
    return predictions


@pytest.fixture(params=["fact_comparison_v2", "fact_comparison_v3"])
def completed(tmp_path, request):
    policy = request.param
    controls, expected = make()
    controls = [with_fact_comparison(r, policy=policy) for r in controls]
    control_dir, judge, data = tmp_path/"controls", tmp_path/"judge", tmp_path/"pending"
    write(control_dir/"control_requests.jsonl", controls)
    write(control_dir/"control_expected.jsonl", expected)
    cp = answers(controls, {r["id"]: r["acceptable"] for r in expected})
    write(judge/"controls.jsonl", cp)
    source = {"id": "amount", "orig": "8 डॉलर", "words": ["8", "डॉलर"], "lang": "hi", "tag": "MONEY",
                  "pair": "hi-en", "split": "validation", "raw_text_sha256": "source", "reply_id": "reply", "level": "new_value"}
    rows, predictions = joint_candidates([source], [dict(source, cands=["आठ रुपये डॉलर"])])
    write(tmp_path/"predictions.jsonl", predictions)
    candidate_judging(rows, tmp_path/"predictions.jsonl", data)
    requests = [with_fact_comparison(r, policy=policy) for r in read(data/"candidate_judge_requests.jsonl")]
    write(data/"factual_requests.jsonl", requests)
    write(judge/"judgments.jsonl", answers(requests, {"amount": [1]}))
    cfg = {"model": "gemma/fixture", "model_configs": {}, "model_weights": {"fixture": "hash"}, "tokenizer_files": {},
               "versions": {"test": "fixture"}, "git_sha": "fixture", "fix_mistral_regex": False, "use_cache": True,
               "requests_sha256": sha(control_dir/"control_requests.jsonl")}
    write_json(judge/"controls.config.json", cfg)
    write_json(judge/"judgments.config.json", dict(cfg, requests_sha256=sha(data/"factual_requests.jsonl")))
    calibration = dict(score(controls, expected, cp, constrained=True), passed=True, config=cfg,
                       label_policy=CONSTRAINT_VERSION, requests_sha256=sha(control_dir/"control_requests.jsonl"),
                       expected_sha256=sha(control_dir/"control_expected.jsonl"), prediction_sha256=sha(judge/"controls.jsonl"))
    write_json(judge/"calibration.json", calibration)
    write_json(judge/"supervision_ready.json", {"n": 1, "model": cfg["model"], "git_sha": cfg["git_sha"],
               "requests_sha256": sha(data/"factual_requests.jsonl"), "prediction_sha256": sha(judge/"judgments.jsonl"),
               "calibration_sha256": sha(judge/"calibration.json"), "label_policy": CONSTRAINT_VERSION})
    preparation = tmp_path/"preparation.json"
    write_json(preparation, {"git_sha": "fixture", "judge_policy": policy, "decisions_sha256": sha(data/"unlabeled_decisions.jsonl"),
                                "requests_sha256": sha(data/"factual_requests.jsonl")})
    return data/"unlabeled_decisions.jsonl", data/"factual_requests.jsonl", judge, control_dir, "source_preserving", preparation


def test_complete_joint_run_is_admissible_without_writing_labels(completed):
    rows, evidence = audit(*completed)
    assert len(rows) == evidence["requested"] == evidence["judged_requests"] == 1
    assert evidence["calibration"]["correct"] == evidence["calibration"]["n"] == 30
    assert "acceptable" not in rows[0]


def test_a_changed_policy_requires_both_new_requests_and_new_calibration(completed):
    _, _, _, controls, _, _preparation = completed
    requests = read(controls/"control_requests.jsonl")
    policy = requests[0]["judge_policy"]
    other = "fact_comparison_v3" if policy == "fact_comparison_v2" else "fact_comparison_v2"
    requests = [with_fact_comparison(r, policy=other) for r in requests]
    (controls/"control_requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in requests))
    with pytest.raises(ValueError, match="prompt policies must match"):
        audit(*completed)


def test_multiple_systems_require_complete_frozen_mappings_and_support_matched_contrasts(completed):
    pending, requests, judge, controls, _, preparation = completed
    rows = read(pending)
    rows[0]["system_readings"]["routed"] = rows[0]["system_readings"]["source_preserving"]
    pending.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in rows))
    prepared = json.loads(preparation.read_text())
    write_json(preparation, dict(prepared, decisions_sha256=sha(pending)))
    systems = ["source_preserving", "routed"]
    admitted, _ = audit(pending, requests, judge, controls, systems, preparation)
    for invalid in (["source_preserving"], systems+systems, systems+["missing"]):
        with pytest.raises(ValueError, match="declared challengers"):
            audit(pending, requests, judge, controls, invalid, preparation)
    labeled = [dict(admitted[0], acceptable=[1])]
    report = comparison(labeled, 1, systems, 20, contrasts=[("routed", "source_preserving")],
                        include_last_fallback=False)
    assert set(report["slices"]["all"]) == {"regex", *systems}
    assert report["paired"]["all"]["routed - source_preserving"]["delta"] == 0
    assert "round2 - round1" not in report["paired"]["all"]


@pytest.mark.parametrize("mutation,match", [
    ("missing_prediction", "complete prediction"),
    ("duplicate_prediction", "duplicate prediction"),
    ("wrong_request", "different request"),
    ("changed_source", "exact source"),
    ("changed_runtime", "configuration differs"),
    ("heldout", "validation decisions"),
    ("swapped_systems", "frozen preparation"),
])
def test_joint_admission_refuses_incomplete_or_misaligned_artifacts(completed, mutation, match):
    pending, _, judge, _, _, preparation = completed
    if mutation in ("missing_prediction", "duplicate_prediction", "wrong_request"):
        path = judge/"judgments.jsonl"
        rows = read(path)
        if mutation == "missing_prediction":
            rows = []
        elif mutation == "duplicate_prediction":
            rows *= 2
        else:
            rows[0]["request_sha256"] = "different"
        path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in rows))
    elif mutation in ("changed_source", "heldout", "swapped_systems"):
        rows = read(pending)
        if mutation == "swapped_systems":
            readings = rows[0]["system_readings"]
            readings["regex"], readings["source_preserving"] = readings["source_preserving"], readings["regex"]
        else:
            rows[0]["words" if mutation == "changed_source" else "split"] = ["different sentence"] if mutation == "changed_source" else "heldout"
        pending.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in rows))
        if mutation != "swapped_systems":
            # Even a self-consistent preparation cannot relabel another source
            # or admit held-out rows through this exploratory reporter.
            prepared = json.loads(preparation.read_text())
            write_json(preparation, dict(prepared, decisions_sha256=sha(pending)))
    else:
        path = judge/"judgments.config.json"
        cfg = json.loads(path.read_text())
        cfg["versions"] = {"test": "different"}
        write_json(path, cfg)
    with pytest.raises(ValueError, match=match):
        audit(*completed)
