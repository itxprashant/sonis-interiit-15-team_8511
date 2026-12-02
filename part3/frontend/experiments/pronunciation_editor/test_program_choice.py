import copy
import json

import pytest

from frontend.experiments.retrieval_research.llm import request_hash

from .program_choice import request, selected_plan


def test_program_prompt_and_plan_order_ignore_all_gold_and_pair_fields():
    row = {"id": "a", "text": "This is the code 00804, not the count.", "lang": "en"}
    original = request(row)
    annotated = dict(row, target_operation="QUANTITY", target_fact={"sentinel": "DO_NOT_ENCODE"}, context_template="secret", kind="quantity")
    assert original == request(annotated)
    assert "DO_NOT_ENCODE" not in json.dumps(original)
    renamed = request(dict(annotated, id="another"))
    assert original["messages"] == renamed["messages"] and original["legal_plans"] == renamed["legal_plans"]


def test_malformed_answers_fail_closed_but_different_request_hashes_are_rejected():
    req = request({"id": "a", "text": "count 00804", "lang": "en"})
    response = {"request_sha256": request_hash(req), "texts": ['{"plan": 0}']}
    assert selected_plan(req, response) == (req["legal_plans"][0], True)
    for text in ['{"plan": true}', '{"plan": 9}', '{"plan": 0, "extra": 1}', '{"plan":0,"plan":1}', 'maybe 0', 'null']:
        wrong = dict(response, texts=[text])
        p, valid = selected_plan(req, wrong)
        assert not valid and p["operation"] == "COPY"
    wrong = copy.deepcopy(response); wrong["request_sha256"] = "different"
    with pytest.raises(ValueError, match="different request"):
        selected_plan(req, wrong)
