import pytest

from .incumbent import choose


def test_incumbent_type_and_group_control_has_no_access_to_targets():
    row = {"text": "code 0804", "lang": "en", "target_fact": {"wrong": True}}
    assert choose(row, ["EN", "B-ID.en"], fixes=False)["fact"]["digits"] == "0804"
    assert choose(row, ["EN", "B-CARDINAL.en"], fixes=False)["fact"]["numerator"] == 804
    assert choose(row, ["B-ID.en", "I-ID.en"], fixes=False)["operation"] == "COPY"
    assert choose({"text": row["text"], "lang": row["lang"]}, ["EN", "B-ID.en"], fixes=False) == choose(
        row, ["EN", "B-ID.en"], fixes=False)
    with pytest.raises(ValueError, match="every source word"):
        choose(row, ["EN"], fixes=True)


def test_same_straightforward_source_fixes_are_available_to_the_incumbent():
    row = {"text": "pay ₹ 2.5 cr now", "lang": "en"}
    labels = ["EN", "EN", "B-CARDINAL.en", "EN", "EN"]
    assert choose(row, labels, fixes=False)["operation"] == "QUANTITY"
    selected = choose(row, labels, fixes=True)
    assert selected["operation"] == "MONEY" and selected["fact"]["numerator"] == 25000000
