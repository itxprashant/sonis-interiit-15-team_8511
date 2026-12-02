import json
from types import SimpleNamespace

import pytest

from dataset_generation.data.retrieval_research.supervision import (
    candidate_judging,
    read,
    write,
)

from . import agentic_cycle
from .agentic import synthesis_requests
from .llm import request_hash


def example(identity="train", split="train"):
    return {"id": identity, "split": split, "orig": "3 kg", "tag": "MEASURE", "lang": "en", "pair": "hi-en",
                "words": ["3", "kg"], "raw_text_sha256": identity, "reply_id": identity, "family": "kg",
                "level": "seen", "reading": "three kilograms", "review_status": "accepted",
                "provenance": {"raw": "public_corpus", "closed_model_review": False,
                                "reading_teacher": "mistral/test", "reading_teacher_open": True,
                                "reading_judge": "gemma/test", "reading_judge_open": True}}


def test_empty_first_round_still_receives_training_feedback(tmp_path):
    row = example()
    feedback = [{"id": row["id"], "lang": "en", "tag": "MEASURE", "issue": "uncovered"}]
    synthesis_requests([row], tmp_path, previous=[], feedback=feedback)
    payload = json.loads(read(tmp_path/"synthesis_requests.jsonl")[0]["messages"][1]["content"])
    assert payload["previous_rules"] == []
    assert payload["feedback"] == feedback
    with pytest.raises(ValueError, match="nontraining"):
        synthesis_requests([row], tmp_path/"invalid", previous=[], feedback=[dict(feedback[0], id="validation")])


def test_joint_comparison_keeps_uncovered_grammar_in_denominator(tmp_path):
    row = example("validation", "validation")
    rows, predictions = agentic_cycle.validation_candidates([row], {"round1": [], "round2": []},
                                                           [dict(row, cands=["three kilograms"])])
    path = tmp_path/"predictions.jsonl"
    write(path, predictions)
    candidate_judging(rows, path, tmp_path/"pending")
    labeled = [dict(read(tmp_path/"pending/unlabeled_decisions.jsonl")[0], acceptable=[0])]
    report = agentic_cycle.comparison(labeled, requested=2, round_names=["round1", "round2"], resamples=20)
    assert report["unusable_or_invalid"] == 1
    assert report["slices"]["all"]["round2"]["abstained"] == 1
    assert report["slices"]["all"]["round2"]["accuracy"] == 0
    assert report["slices"]["all"]["final_with_regex_fallback"]["accuracy"] == 1
    assert report["correct_of_requested"]["regex"] == .5
    with pytest.raises(ValueError, match="different source"):
        agentic_cycle.validation_candidates([row], {}, [dict(row, orig="4 kg", cands=["four kilograms"])])


def test_failed_critique_calibration_cannot_start_revision_or_validation(tmp_path, monkeypatch):
    models = {}
    for name, family in (("baseline", "mistral"), ("judge_gemma31", "gemma4")):
        path = tmp_path/name
        path.mkdir()
        (path/"config.json").write_text(json.dumps({"model_type": family}))
        models[name] = str(path)
    manifest = tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"models": models, "git_sha": "fixture", "remote_workspace": str(tmp_path)}))
    monkeypatch.setenv("RESEARCH_MANIFEST", str(manifest))
    raw, out, data = tmp_path/"raw", tmp_path/"out", tmp_path/"data"
    row = example()
    write(raw/"train.jsonl", [row])
    write(raw/"validation.jsonl", [example("validation", "validation")])
    checked = tmp_path/"checked.jsonl"
    write(checked, [row])
    incumbent, controls, expected = [tmp_path/name for name in ("incumbent.jsonl", "controls.jsonl", "expected.jsonl")]
    for path in (incumbent, controls, expected):
        write(path, [])
    calls = []

    def process(argv, **kwargs):
        calls.append(argv[2])
        if argv[2].endswith(".llm"):
            request = read(argv[argv.index("--requests")+1])[0]
            rule = {"pattern": "{n} kg", "style": "cardinal", "before": "", "after": "kilograms",
                        "singular_after": "kilogram", "evidence_ids": [row["id"]]}
            write(argv[argv.index("--output")+1], [{"id": request["id"], "request_sha256": request_hash(request),
                                                       "texts": [json.dumps({"rules": [rule]})], "scores": [0.0]}])
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(agentic_cycle.subprocess, "run", process)
    monkeypatch.setattr("sys.argv", ["agentic_cycle", "--inputs", str(raw), "--checked-train", str(checked),
                       "--incumbent-decisions", str(incumbent), "--data-dir", str(data), "--out", str(out),
                       "--control-requests", str(controls), "--control-expected", str(expected)])
    with pytest.raises(SystemExit, match="round1_critique_judgments failed"):
        agentic_cycle.main()
    assert calls == ["frontend.experiments.retrieval_research.llm", "frontend.experiments.retrieval_research.judge"]
    assert not (out/"round2").exists()
    assert not (out/"rules_freeze.json").exists()
    assert not (data/"validation").exists()
