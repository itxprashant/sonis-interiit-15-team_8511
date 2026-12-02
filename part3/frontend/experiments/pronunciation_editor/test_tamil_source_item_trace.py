import itertools

from frontend.common.reading.pipeline import Frontend
from frontend.common.reading.render import _join_spans, sweep, tidy


def test_full_trace_keeps_character_offsets_after_the_renderer_splits_an_attached_suffix():
    raw = "ID 00804; ₹2.5 கோடிக்கு அளித்தார்."
    labels = ["EN", "B-ID.en", "B-MONEY.ta", "I-MONEY.ta", "TA"]
    fe = Frontend(lambda *args: labels)
    original = fe(raw, "ta-en")
    trace = {}
    assert fe.render_labels(raw, "ta-en", labels, trace=trace) == original
    observed = trace["source_items"]
    assert tidy(sweep(_join_spans([v["part"] for v in observed]))) == original[0]
    assert raw[observed[0]["start"]:observed[0]["end"]] == "ID"
    assert any("00804" in raw[v["start"]:v["end"]] for v in observed)
    assert all(a["end"] <= b["start"] for a, b in itertools.pairwise(observed))
