from fractions import Fraction

import pytest

from dataset_generation.data.pronunciation_editor.build import build, pair
from frontend.editor.facts import (
    exact_number,
    fact,
    plans,
    projection_ids,
    realize,
    transform_record,
)


def chosen(text, operation, span=None):
    return next(p for p in plans(text, "en") if p["operation"] == operation and (
        span is None or [p["start"], p["end"]] == span))


def test_money_edits_preserve_currency_context_and_exact_change():
    a, b = "Keep  ₹2.5 cr, please.", "Keep  ₹7.5 cr, please."
    x = chosen(a, "MONEY", [6, 13]); y = chosen(b, "MONEY", [6, 13])
    assert x["fact"] == fact("money", 25000000, currency="INR")
    assert y["fact"] == fact("money", 75000000, currency="INR")
    assert transform_record(x["fact"], {"kind": "value", "ratio": "3"}) == y["fact"]
    assert realize(a, "en", x) == "Keep  two point five crore rupees, please."
    expanded = realize(a, "en", x, style="expanded")
    assert expanded == "Keep  two crore fifty lakh rupees, please."
    assert expanded != realize(a, "en", x)  # Equivalent facts need not have equal output strings.
    with pytest.raises(ValueError, match="legal plan"):
        realize(b, "en", x)


def test_identifier_extra_zero_and_context_operation_are_not_conflated():
    a = chosen("code 0804", "DIGITS"); b = chosen("code 00804", "DIGITS")
    assert realize("code 00804", "en", b) == "code zero zero eight zero four"
    assert a["fact"] != b["fact"]
    assert transform_record(a["fact"], {"kind": "leading_zero"}) == b["fact"]
    q = chosen("count 0804", "QUANTITY")
    assert q["fact"] == fact("quantity", 804)
    assert realize("count 0804", "en", q) == "count eight hundred four"
    assert transform_record(a["fact"], {"kind": "context", "digits": "0804"}) == q["fact"]


def test_exact_arithmetic_and_unsupported_structures_do_not_silently_round():
    assert exact_number("0.01544") == Fraction(193, 12500)
    assert exact_number("१२,३४,५६७.०९") == Fraction(123456709, 100)
    for invalid in ("12,34", "1.2.3", "-3", "1e6", "1234567890123"):
        with pytest.raises(ValueError):
            exact_number(invalid)
    with pytest.raises(ValueError, match="one numerical"):
        plans("pay 3 or 4", "en")
    for source in ("pay -5", "code AB0804", "weigh 23kg"):
        with pytest.raises(ValueError, match="outside"):
            plans(source, "en")


def test_fact_and_operation_projection_align_context_intervention():
    p = pair(823, "ta", "context", "train", 0)
    a, b = [plans(p[k]["text"], "ta") for k in ("original", "mutation")]
    for ops in (False, True):
        ai, bi, n = projection_ids(a, b, p["relation"], operations=ops)
        left = next(i for i, x in enumerate(a) if x["fact"] == p["original"]["target_fact"])
        right = next(i for i, x in enumerate(b) if x["fact"] == p["mutation"]["target_fact"])
        assert ai[left] == bi[right] and n > 1


def test_constructed_pairs_stay_in_one_split_and_values_are_globally_disjoint(tmp_path):
    import json
    out = tmp_path/"version"
    manifest = build(out, 4, 2, 2)
    seen = set()
    for split in ("train", "validation", "confirmation"):
        rows = [json.loads(l) for l in (out/(split+".pairs.jsonl")).read_text().splitlines()]
        stems = {p["original"]["stem_id"] for p in rows}
        assert not stems & seen
        seen |= stems
        for p in rows:
            assert p["original"]["family_id"] == p["mutation"]["family_id"] == p["id"]
            assert transform_record(p["original"]["target_fact"], p["relation"]) == p["mutation"]["target_fact"]
            assert p["original"]["split"] == p["mutation"]["split"] == split
        assert manifest["files"][split]["pairs"] == len(rows)
    with pytest.raises(ValueError, match="immutable"):
        build(out)
