import pytest

from dataset_generation.data.retrieval_research.supervision import (
    accepted_indices,
    candidate_judging,
    decisions,
    judge_request,
    parse_object,
    read,
    response_indices,
    write,
)


def test_judgments_map_back_from_blind_order_and_accept_multiple_readings():
    row = {"id": "a", "words": ["Pay", "250", "today"], "orig": "250", "tag": "MONEY", "lang": "en"}
    req = judge_request(row, ["two hundred fifty", "two fifty", "twenty five"])
    accepted = accepted_indices('{"usable": true, "acceptable": ["A", "B"]}', req)
    assert accepted == sorted(req["order"][:2])
    assert accepted_indices('{"usable": true, "acceptable": []}', req) == []
    assert accepted_indices('{"usable": true, "acceptable": [99]}', req) is None
    assert accepted_indices('{"usable": true, "acceptable": [0]}', req) is None
    assert accepted_indices('{"usable": true, "acceptable": ["Z"]}', req) is None
    assert accepted_indices('{"usable": false, "acceptable": []}', req) is None
    assert accepted_indices('{"usable": true, "acceptable": [true]}', req) is None


def test_explanatory_or_partial_json_does_not_become_a_label():
    assert parse_object('```json\n{"usable": false}\n```') == {"usable": False}
    assert parse_object('probably correct {"usable": true}') is None
    assert parse_object('{"usable":') is None


def test_judgment_cannot_be_reused_for_a_different_candidate_prompt():
    with pytest.raises(ValueError, match="different request"):
        response_indices({"texts": ['{"usable":true,"acceptable":["A"]}'],"request_sha256": "wrong"},
                         {"id": "x", "order": [0], "messages": []})


def test_prepared_artifacts_are_immutable_but_idempotent(tmp_path):
    path = tmp_path / "requests.jsonl"
    write(path, [{"id": "x", "text": "three"}])
    write(path, [{"id": "x", "text": "three"}])
    with pytest.raises(ValueError, match="overwrite"):
        write(path, [{"id": "x", "text": "four"}])


def test_empty_generation_remains_a_failed_decision_in_the_denominator(tmp_path):
    row = {"id": "x", "split": "validation", "orig": "3", "tag": "CARDINAL", "lang": "en", "pair": "hi-en", "words": ["Three", "items"]}
    pred = tmp_path / "pred.jsonl"
    write(pred, [{"id": "x", "texts": [""], "scores": [0], "request_sha256": "generation"}])
    candidate_judging([row], pred, tmp_path)
    requests = tmp_path / "candidate_judge_requests.jsonl"
    assert read(requests) == []
    judges = tmp_path / "judges.jsonl"
    write(judges, [])
    out = tmp_path / "labeled"
    out.mkdir()
    decisions(read(tmp_path/"unlabeled_decisions.jsonl"), requests, judges, out)
    kept = read(out/"validation.jsonl")
    assert len(kept) == 1 and kept[0]["acceptable"] == [] and kept[0]["cands"] == []
