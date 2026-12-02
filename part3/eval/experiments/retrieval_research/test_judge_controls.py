import json

import pytest

from dataset_generation.data.retrieval_research.supervision import (
    response_indices,
    with_fact_comparison,
)
from frontend.experiments.retrieval_research.llm import request_hash

from .judge_controls import (
    composite,
    extended,
    make,
    money_precision,
    passes,
    phone_mutations,
    score,
    structures,
    surface_variants,
)


def predictions(requests, expected, forced_a=False):
    targets = {r["id"]: r["acceptable"] for r in expected}
    return [{"id": r["id"], "request_sha256": request_hash(r), "texts": [json.dumps({"usable": True,
                 "acceptable": ["A"] if forced_a else [chr(65+i) for i, original in enumerate(r["order"]) if original in targets[r["id"]]]})]} for r in requests]


def test_fresh_control_suite_catches_position_bias_and_reject_all():
    requests, expected = extended()
    assert len(requests) == 132
    assert {len(r["acceptable"]) for r in expected} == {0, 1, 2}
    assert passes(score(requests, expected, predictions(requests, expected)))
    biased = score(requests, expected, predictions(requests, expected, forced_a=True))
    assert not passes(biased)
    assert biased["false_accepts"] > 0 and biased["inconsistent_order_pairs"] > 0
    rejecting = predictions(requests, expected)
    for row in rejecting:
        row["texts"] = ['{"usable": true, "acceptable": []}']
    assert not passes(score(requests, expected, rejecting))


def test_structural_controls_exercise_all_other_pilot_tags():
    requests, expected = structures()
    tags = {json.loads(r["messages"][1]["content"])["tag_hint"] for r in requests}
    assert tags == {"DATETIME", "RANGE", "ORDINAL", "FRACTION"}
    assert len(requests) == len({r["id"] for r in requests}) == 90
    assert passes(score(requests, expected, predictions(requests, expected), constrained=True))
    assert not passes(score(requests, expected, predictions(requests, expected, forced_a=True), constrained=True))


def test_control_scores_cannot_reinterpret_different_requests():
    requests, expected = make()
    preds = predictions(requests, expected)
    requests[0]["order"].reverse()
    with pytest.raises(ValueError, match="different request"):
        score(requests, expected, preds)


def test_money_controls_cannot_be_passed_by_accepting_all_or_by_the_phone_guard():
    requests, expected = money_precision()
    assert len(requests) == len({r["id"] for r in requests}) == 72
    assert {len(r["acceptable"]) for r in expected} == {0, 1, 2}
    assert passes(score(requests, expected, predictions(requests, expected), constrained=True))
    assert not passes(score(requests, expected, predictions(requests, expected, forced_a=True)))
    accepts_all = predictions(requests, expected)
    for row in accepts_all:
        row["texts"] = ['{"usable": true, "acceptable": ["A", "B"]}']
    raw = score(requests, expected, accepts_all)
    guarded = score(requests, expected, accepts_all, constrained=True)
    assert raw["false_accepts"] == guarded["false_accepts"] == 48
    assert not passes(guarded)


def test_surface_controls_require_accepting_equivalent_facts_without_ignoring_value_changes():
    from frontend.retrieval.constraints import norm
    requests, expected = surface_variants()
    assert len(requests) == len({r["id"] for r in requests}) == 96
    targets = {r["id"]: r["acceptable"] for r in expected}
    correct = predictions(requests, expected)
    assert passes(score(requests, expected, correct, constrained=True))
    for request in requests:
        if targets[request["id"]] == [0, 1]:
            texts = [r["reading"] for r in json.loads(request["messages"][1]["content"])["candidates"]]
            assert norm(texts[0]) == norm(texts[1])
    # False rejects alone can break supervision, even without any false accept.
    too_strict = predictions(requests, expected)
    for pred in too_strict:
        payload = json.loads(pred["texts"][0])
        payload["acceptable"] = payload["acceptable"][:1]
        pred["texts"] = [json.dumps(payload)]
    failed = score(requests, expected, too_strict, constrained=True)
    assert failed["false_accepts"] == 0
    assert failed["correct"] == 72
    assert not passes(failed)
    accepts_all = predictions(requests, expected)
    for pred in accepts_all:
        pred["texts"] = ['{"usable": true, "acceptable": ["A", "B"]}']
    assert not passes(score(requests, expected, accepts_all, constrained=True))


def test_fact_prompt_versions_mapping_without_reusing_old_judgments():
    requests, expected = make()
    original = requests[0]
    old_prediction = predictions(requests, expected)[0]
    new = with_fact_comparison(original)
    assert "judge_policy" not in original
    assert new["order"] == original["order"]
    assert new["messages"][1] == original["messages"][1]
    with pytest.raises(ValueError, match="different request"):
        response_indices(old_prediction, new)
    new_prediction = dict(old_prediction, request_sha256=request_hash(new))
    assert response_indices(new_prediction, new) is None  # evidence fields required


def test_semantic_prompt_never_reuses_v2_verdicts_or_omits_fact_evidence():
    requests, expected = make()
    old = with_fact_comparison(requests[0])
    new = with_fact_comparison(old, policy="fact_comparison_v3")
    assert old["messages"][1] == new["messages"][1]
    assert old["order"] == new["order"]
    pred = dict(predictions(requests, expected)[0], request_sha256=request_hash(old))
    with pytest.raises(ValueError, match="different request"):
        response_indices(pred, new)
    assert response_indices(dict(pred, request_sha256=request_hash(new)), new) is None
    with pytest.raises(ValueError, match="unknown"):
        with_fact_comparison(old, policy="unversioned")


def test_a_large_easy_suite_cannot_hide_surface_rejections():
    requests, expected = composite()
    assert len(requests) == 540
    preds = predictions(requests, expected)
    for p in preds:
        if p["id"].startswith("surface_variants:"):
            obj = json.loads(p["texts"][0])
            obj["acceptable"] = obj["acceptable"][:1]
            p["texts"] = [json.dumps(obj)]
    report = score(requests, expected, preds, constrained=True)
    assert report["correct"] == 516  # 95.56% overall conceals 75% surface accuracy.
    assert report["false_accepts"] == 0
    assert passes({k: v for k, v in report.items() if k != "by_suite"})
    assert not passes(report)
    assert passes(score(requests, expected, predictions(requests, expected), constrained=True))
    fresh, targets = surface_variants(fresh=True)
    assert len(fresh) == 96 and not ({r["id"] for r in fresh} & {r["id"] for r in requests})
    assert passes(score(fresh, targets, predictions(fresh, targets), constrained=True))


def test_composite_guard_removes_only_proven_phone_contradictions():
    requests, expected = phone_mutations()
    assert len(requests) == 120
    preds = predictions(requests, expected)
    for pred in preds:
        pred["texts"] = ['{"usable": true, "acceptable": ["A", "B"]}']
    raw = score(requests, expected, preds)
    guarded = score(requests, expected, preds, constrained=True)
    assert raw["false_accepts"] == 96
    assert guarded["correct"] == 120 and guarded["false_accepts"] == 0
    # An unusable model response stays unusable, even when digits can be parsed.
    preds[0]["texts"] = ['{"usable": false, "acceptable": []}']
    assert score(requests, expected, preds, constrained=True)["invalid_or_unusable"] == 1
    # The same guard cannot hide the model's non-phone value errors.
    cardinal_requests, cardinal_expected = make()
    biased = predictions(cardinal_requests, cardinal_expected, forced_a=True)
    assert not passes(score(cardinal_requests, cardinal_expected, biased, constrained=True))
