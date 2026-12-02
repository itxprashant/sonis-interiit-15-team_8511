import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dataset_generation.data.pronunciation_editor.build import pair
from frontend.experiments.pronunciation_editor.backbone_control import (
    decoded_prediction,
    infer,
    source_requests,
)
from frontend.experiments.retrieval_research.llm import request_hash


def test_backbone_requests_cannot_read_targets_or_template_metadata():
    p = pair(804, "hi", "money", "validation", 7)
    old = source_requests([p])
    poisoned = deepcopy(p)
    for side in ("original", "mutation"):
        poisoned[side].update(target_fact=None, target_span=[0, 0], target_operation="COPY",
                              context_template="poison", asserted_role_position="poison", kind="poison", provenance={})
    assert source_requests([poisoned]) == old
    for req in old:
        data = json.loads(req["messages"][1]["content"])
        assert set(data) == {"source", "reading_language", "edits"}
        assert all(set(p) == {"index", "operation", "start", "end", "source"} for p in data["edits"])


def test_invalid_json_stays_a_failure_even_when_source_rules_could_supply_a_plan():
    p = pair(804, "en", "money", "validation", 7)
    row = p["original"]; req = source_requests([p])[0]
    bad = {"texts": ['{"plan": true}'], "request_sha256": request_hash(req)}
    for fixes in (False, True):
        pred = decoded_prediction(row, req, bad, fixes=fixes)
        assert pred["plan"]["operation"] == "COPY" and not pred["response_valid"] and not pred["complete_edit"]
    index = next(i for i, plan in enumerate(req["legal_plans"]) if plan["operation"] == "QUANTITY" and plan["scale"] == 1)
    valid = {"texts": [json.dumps({"plan": index})], "request_sha256": request_hash(req)}
    raw = decoded_prediction(row, req, valid)
    fixed = decoded_prediction(row, req, valid, fixes=True)
    assert raw["response_valid"] and not raw["complete_edit"]
    assert fixed["response_valid"] and fixed["complete_edit"]


def test_changed_prepared_manifest_is_rejected_before_model_loading(tmp_path):
    (tmp_path/"manifest.json").write_text('{}\n')
    with pytest.raises(ValueError, match="submission-pinned"):
        infer(SimpleNamespace(data=tmp_path, data_sha="wrong"))
