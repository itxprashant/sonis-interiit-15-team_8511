from .positional_context import choose


def test_positional_controls_use_source_order_even_when_it_conflicts_with_labels():
    row = {"text": "The item count was removed; 00804 belongs to the reference code.", "lang": "en"}
    assert choose(row, "first")["operation"] == "QUANTITY"
    assert choose(row, "last")["operation"] == "DIGITS"
    poisoned = dict(row, target_operation="QUANTITY", target_fact=None, context_template="reverse", kind="quantity")
    assert choose(row, "last") == choose(poisoned, "last")


def test_positional_controls_keep_explicit_currency_grouping():
    row = {"text": "The code and count fields are unrelated to ₹2.5 cr.", "lang": "en"}
    for position in ("first", "last"):
        selected = choose(row, position)
        assert selected["operation"] == "MONEY"
        assert selected["fact"]["currency"] == "INR"
