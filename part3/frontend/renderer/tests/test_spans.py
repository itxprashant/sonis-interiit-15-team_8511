"""The subclass distribution a span carries (the trace's ``sub``): a value the tagger attached with its probability, or the default."""
from frontend.renderer.spans import from_labels


def test_value_with_probability_is_the_attribute():
    s = from_labels(["10th"], ["B-ORDINAL.hi~obl"], "hi-en", attr_p=[0.8]).spans[0]
    assert s.sub == {"ORDINAL.default": 0.2, "ORDINAL.obl": 0.8} and s.attr == "obl"


def test_a_guess_below_the_threshold_names_no_value():
    s = from_labels(["10th"], ["B-ORDINAL.hi"], "hi-en", attr_p=[0.3]).spans[0]
    assert s.sub == {"ORDINAL.default": 1.0} and s.attr is None


def test_subheads_beyond_the_v6_three_keep_their_value():
    s = from_labels(["25m"], ["B-MEASURE.hi~minute"], "hi-en", attr_p=[0.9]).spans[0]
    assert s.attr == "minute"
    s = from_labels(["25m"], ["B-MEASURE.hi~minute"], "hi-en").spans[0]
    assert s.attr == "minute" and s.attr_p("minute") == 1.0
