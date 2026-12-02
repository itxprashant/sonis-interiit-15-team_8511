import pytest

from frontend.editor.facts import plans

from .nearest_context import choose


def test_role_cue_can_override_zero_bias_without_reading_target_fields():
    row = {"text": "The count is 00804", "lang": "en", "target_operation": "DIGITS", "target_fact": {"wrong": True}}
    fallback = next(p for p in plans(row["text"], row["lang"]) if p["operation"] == "DIGITS")
    answer = choose(row, fallback)
    assert answer["operation"] == "QUANTITY" and answer["fact"]["numerator"] == 804
    assert answer == choose({"text": row["text"], "lang": "en"}, fallback)


def test_ties_keep_the_incumbent_and_role_cues_cannot_erase_explicit_currency():
    row = {"text": "code 00804 count", "lang": "en"}
    fallback = plans(row["text"], row["lang"])[0]
    assert choose(row, fallback) == fallback
    money = {"text": "the code cost ₹2.5 cr", "lang": "en"}
    assert choose(money, plans(money["text"], "en")[0])["operation"] == "MONEY"
    with pytest.raises(ValueError, match="legal plan"):
        choose(row, {"operation": "DIGITS", "start": 0, "end": 100})
