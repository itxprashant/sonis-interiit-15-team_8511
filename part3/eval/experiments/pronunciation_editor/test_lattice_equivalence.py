import pytest

from frontend.editor.facts import fact

from .lattice_equivalence import inspect_row


def test_other_operation_can_preserve_currency_through_untouched_source_words():
    text = "Pay 2.5 लाख रुपये."
    row = {"id": "money", "text": text, "lang": "hi", "target_fact": fact("money", 250000, currency="INR"),
               "target_operation": "MONEY", "target_span": [4, len(text) - 1]}
    index, evidence = inspect_row(row)
    assert len(index["canonical_indices"]) == 1
    alternatives = [e for e in evidence if e["default_literal_equivalent"] and e["operation_differs"]]
    assert alternatives and all(e["candidate"]["operation"] == "QUANTITY" for e in alternatives)
    assert all(e["fact_record_differs"] and e["group_differs"] for e in alternatives)
    assert all(e["candidate_realizations"]["literal"] in e["accepted_realizations"] for e in alternatives)


def test_copied_native_scale_has_positive_proof_but_unchanged_abbreviation_is_unverified():
    for unit, expected in (("हजार", True), ("k", False)):
        text = f"Count 2.5 {unit}."
        row = {"id": unit, "text": text, "lang": "hi", "target_fact": fact("quantity", 2500),
                   "target_operation": "QUANTITY", "target_span": [6, len(text) - 1]}
        index, _ = inspect_row(row)
        assert bool(index["additional_literal_indices"]) is expected
    with pytest.raises(ValueError):
        inspect_row(dict(row, target_fact=fact("quantity", 2501)))


@pytest.mark.parametrize("value, equivalent", [(14011, True), (14012, False)])
def test_ordinal_suffix_copy_requires_an_actual_positive_execution_proof(value, equivalent):
    text = f"Choose the {value}th position."
    row = {"id": "ordinal", "text": text, "lang": "en", "target_fact": fact("ordinal", value),
               "target_operation": "ORDINAL", "target_span": [text.index(str(value)), text.index(" position")]}
    index, evidence = inspect_row(row)
    assert bool(index["additional_literal_indices"]) is equivalent
    if equivalent:
        assert any(e["candidate"]["operation"] == "QUANTITY" for e in evidence)
