from fractions import Fraction

from .tamil_scaled_rupees import evaluate, matches, variants


def test_narrow_positive_group_keeps_order_other_fact_and_punctuation():
    text = "ID 00804; கட்டணம் ரூ. 2.9 கோடி, முடிந்தது."
    contact, = matches(text)
    cases = list(variants(text, contact))
    assert len(cases) == 4
    for notation, setting, reply, (a, b), fact in cases:
        assert reply[:a] == "ID 00804; கட்டணம் " and reply[b:] == ", முடிந்தது."
        assert Fraction(fact["numerator"], fact["denominator"]) == (29_000_000 if setting == "original" else 28_000_000)
        report = evaluate(reply, (a, b), fact)
        assert report["practical_reader_chunks"]["correct"]
        assert report["editor_chunks"]["correct"] == (notation == "symbol")
        assert report["practical_reader_given_span"]["candidates"][0]["spoken_group"].endswith("ரூபாய்")


def test_does_not_admit_a_prefix_of_a_compound_or_inflected_amount():
    for text in ["ரூ.2 கோடியை", "ரூ. 2 லட்சத்திற்கு", "−ரூ. 8 கோடி", "Aரூ. 5 கோடி", "ரூ. 2 கோடி / kg",
                 "ரூ. 2 கோடி 30 லட்சம்", "ரூ. 2 கோடி முதல்", "ரூ. 5,32 கோடி", "ரூ. 2 கோடி-ரூ. 4 கோடி",
                 "ரூ. 2.5 லட்சம்per", "ரூ. 2,34,5 கோடி"]:
        assert not list(matches(text)), text
    for text in ("ரூ9,50,000 லட்சம்.", "ரூ.2.125 கோடி!"):
        assert len(list(matches(text))) == 1
