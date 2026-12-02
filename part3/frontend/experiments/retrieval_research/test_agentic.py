import json

import pytest

from dataset_generation.data.retrieval_research.supervision import read

from .agentic import compile_responses, render, synthesis_requests, validate_rules


def rule(pattern="{n} kg", **kwargs):
    return dict(pattern=pattern, style="cardinal", before="", after="kilograms", singular_after="kilogram", evidence_ids=["a"], **kwargs)


def test_literal_rules_preserve_values_and_abstain_on_leading_zeroes():
    rules = validate_rules({"rules": [rule()]}, "en", "MEASURE", {"a"})
    row = {"orig": "3 kg", "lang": "en", "tag": "MEASURE"}
    assert render(rules, row) == "three kilograms"
    assert render(rules, dict(row, orig="4 kg")) == "four kilograms"
    assert render(rules, dict(row, orig="1 kg")) == "one kilogram"
    assert render(rules, dict(row, orig="03 kg")) is None
    assert render(rules, dict(row, orig="3 mg")) is None


def test_contradictory_rules_abstain_and_unknown_evidence_is_rejected():
    wrong = rule()
    wrong["after"] = "grams"
    rules = validate_rules({"rules": [rule(), wrong]}, "en", "MEASURE", {"a"})
    assert render(rules, {"orig": "3 kg", "lang": "en", "tag": "MEASURE"}) is None
    with pytest.raises(ValueError, match="evidence"):
        validate_rules({"rules": [rule()]}, "en", "MEASURE", {"other"})


def test_repair_cannot_be_trained_on_validation(tmp_path):
    with pytest.raises(ValueError, match="training"):
        synthesis_requests([{"id": "a", "split": "validation"}], tmp_path)


def test_compile_cannot_reuse_a_response_from_an_earlier_prompt(tmp_path):
    task = {"id": "en_measure", "lang": "en", "tag": "MEASURE", "allowed_evidence": ["a"], "request_sha256": "new",
                "evidence": {"a": {"orig": "3 kg", "lang": "en", "tag": "MEASURE"}}}
    prediction = {"id": task["id"], "texts": [json.dumps({"rules": [rule()]})], "request_sha256": "old"}
    compile_responses([task], [prediction], tmp_path / "rejected")
    assert read(tmp_path / "rejected/rules.jsonl") == []
    assert "different synthesis request" in read(tmp_path / "rejected/compile_status.jsonl")[0]["error"]
    compile_responses([task], [dict(prediction, request_sha256="new")], tmp_path / "accepted")
    assert len(read(tmp_path / "accepted/rules.jsonl")) == 1


def compilation_case(rules):
    task = {"id": "en_measure", "lang": "en", "tag": "MEASURE", "allowed_evidence": ["a"], "request_sha256": "request",
                "evidence": {"a": {"orig": "3 kg", "lang": "en", "tag": "MEASURE"}}}
    response = {"id": task["id"], "texts": [json.dumps({"rules": rules})], "request_sha256": "request"}
    return task, response


def test_individual_admission_preserves_valid_rule_without_relaxing_citations(tmp_path):
    bad = dict(rule(), evidence_ids=["not-in-training"])
    task, response = compilation_case([bad, rule(), rule("{n} mg")])
    compile_responses([task], [response], tmp_path/"old")
    assert read(tmp_path/"old/rules.jsonl") == []
    compile_responses([task], [response], tmp_path/"new", admission="rule")
    assert len(read(tmp_path/"new/rules.jsonl")) == 1
    status = read(tmp_path/"new/compile_status.jsonl")[0]
    assert [r["index"] for r in status["rejected"]] == [0, 2]
    assert "ineligible evidence" in status["rejected"][0]["error"]
    assert "cited source" in status["rejected"][1]["error"]


@pytest.mark.parametrize("change", ["request", "oversized", "malformed"])
def test_individual_admission_does_not_salvage_an_invalid_response(tmp_path, change):
    task, response = compilation_case([rule()])
    if change == "request":
        response["request_sha256"] = "wrong"
    elif change == "oversized":
        response["texts"] = [json.dumps({"rules": [rule()]*25})]
    else:
        response["texts"] = ['{"rules": ['+json.dumps(rule())]
    compile_responses([task], [response], tmp_path, admission="rule")
    assert read(tmp_path/"rules.jsonl") == []
    assert read(tmp_path/"compile_status.jsonl")[0]["status"] == "invalid"


def test_individual_admission_requires_complete_unique_predictions_and_new_outputs(tmp_path):
    task, response = compilation_case([rule()])
    for predictions in ([], [response, response], [dict(response, id="other")]):
        with pytest.raises(ValueError, match="complete unique"):
            compile_responses([task], predictions, tmp_path, admission="rule")
    compile_responses([task], [response], tmp_path, admission="rule")
    with pytest.raises(ValueError, match="overwritten"):
        compile_responses([task], [response], tmp_path, admission="rule")


def test_individually_valid_but_conflicting_rules_still_abstain(tmp_path):
    task, response = compilation_case([rule(), dict(rule(), after="grams")])
    compile_responses([task], [response], tmp_path, admission="rule")
    rules = read(tmp_path/"rules.jsonl")
    assert len(rules) == 2
    assert render(rules, task["evidence"]["a"]) is None
