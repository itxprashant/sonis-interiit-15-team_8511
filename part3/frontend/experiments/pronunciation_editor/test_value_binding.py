import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dataset_generation.data.pronunciation_editor.build import pair
from frontend.editor.facts import realize

from .value_binding import infer, pair_audit, request, source_requests


@pytest.mark.parametrize("lang", ("en", "hi", "ta"))
@pytest.mark.parametrize("kind", ("money", "identifier", "quantity", "ordinal"))
def test_value_mutations_have_identical_messages_but_retain_exact_execution(lang, kind):
    p = pair(804, lang, kind, "validation", 7)
    audit = pair_audit(p)
    left, right = (request(p[side], "masked") for side in ("original", "mutation"))
    if lang == "en" and kind == "ordinal":
        # This construction changes 8041st to 8043rd: suffix evidence must stay.
        assert not audit["invariant_eligible"] and not audit["masked_messages_identical"]
        assert left["messages"] != right["messages"]
    else:
        assert audit["invariant_eligible"] and audit["masked_messages_identical"]
        assert left["messages"] == right["messages"]
    assert left["legal_plans"] != right["legal_plans"]
    for side, masked in zip(("original", "mutation"), (left, right)):
        row = p[side]; surface = request(row, "surface")
        assert masked["legal_plans"] == surface["legal_plans"]
        content = json.loads(masked["messages"][1]["content"])
        assert set(content) == {"source", "reading_language", "edits"}
        assert all(set(o) == {"index", "operation", "group", "source"} for o in content["edits"])
        assert not any(c.isdecimal() for c in content["source"])
        chosen = next(plan for plan in masked["legal_plans"] if plan["fact"] == row["target_fact"]
                      and plan["operation"] == row["target_operation"]
                      and [plan["start"],plan["end"]] == row["target_span"])
        assert realize(row["text"], lang, chosen) != row["text"]
        if kind == "identifier":
            assert chosen["fact"]["digits"] == row["text"][chosen["start"]:chosen["end"]]


def test_context_remains_visible_and_gold_metadata_cannot_change_requests():
    p = pair(804, "hi", "context", "validation", 7)
    assert not pair_audit(p)["masked_messages_identical"]
    before = source_requests([p]); poison = deepcopy(p)
    for side in ("original", "mutation"):
        poison[side].update(target_fact=None, target_operation="COPY", target_span=[0,0],
            context_template="poison", asserted_role_position="poison", kind="poison", provenance={})
    assert source_requests([poison]) == before


def test_blinding_preserves_currency_scale_and_attached_ordinal_suffix():
    for text, expected in (("Approve ₹2.5 cr today.", "Approve ₹<NUM> cr today."),
                           ("Use 804th row.", "Use <NUM>th row."),
                           ("804வது இடம்", "<NUM>வது இடம்")):
        req = request({"id": "example", "text": text, "lang": "ta"}, "masked")
        assert json.loads(req["messages"][1]["content"])["source"] == expected


def test_pinned_data_rejected_before_any_tensor_import(tmp_path):
    (tmp_path/"manifest.json").write_text('{}\n')
    with pytest.raises(ValueError, match="submission-pinned"):
        infer(SimpleNamespace(data=tmp_path, data_sha="wrong"))
