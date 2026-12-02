import pytest

from frontend.common.reading.tags.source_money import read_source_numbers


def read(text, lang="hi", tag="MONEY"):
    return read_source_numbers({"orig": text, "lang": lang, "tag": tag})


def test_preserves_written_currency_scale_and_every_decimal_digit():
    assert read("12.00450 अरब डॉलर") == "बारह दशमलव शून्य शून्य चार पाँच शून्य अरब डॉलर"
    assert read("७.०९० करोड़ रूपये") == "सात दशमलव शून्य नौ शून्य करोड़ रूपये"
    assert read("20.050060 கோடி ரூபாயாக", "ta") == (
        "இருபது புள்ளி பூஜ்யம் ஐந்து பூஜ்யம் பூஜ்யம் ஆறு பூஜ்யம் கோடி ரூபாயாக")
    assert read("8 अरब अमेरिकी डॉलर, 3 अरब यूरो") == "आठ अरब अमेरिकी डॉलर, तीन अरब यूरो"


def test_expands_separate_amounts_and_units_without_inventing_currency():
    assert read("12,500 रुपये प्रति 10 ग्राम") == "बारह हज़ार पाँच सौ रुपये प्रति दस ग्राम"
    assert read("1,25,000 डॉलर") == read("125,000 डॉलर") == "एक लाख पच्चीस हज़ार डॉलर"
    assert read("௫௦ டொலருக்கும்", "ta") == "ஐம்பது டொலருக்கும்"


@pytest.mark.parametrize("surface", [
    "₹ 12", "$12 डॉलर", "12 USD", "रु 12", "रुप. 12", "12 रुप.", "12 रुपये.",
    "12", "डॉलर", "-12 डॉलर", "+12 डॉलर", "12–14 डॉलर", "12/14 डॉलर", "12:14 डॉलर",
    "12e3 डॉलर", "12% डॉलर", "16, 842 करोड़ रूपये", "1,23 डॉलर", "1,,234 डॉलर",
    "12,34,56 डॉलर", "01 डॉलर", "00.50 डॉलर", ".5 डॉलर", "12. डॉलर", "1.2.3 डॉलर",
    "१२ கோடி", "12 \u093fडॉलर", "1000000000000 डॉलर", "1." + "0"*33 + " डॉलर",
])
def test_abstains_on_unsupported_or_ambiguous_input(surface):
    assert read(surface) is None


def test_scope_and_tamil_abbreviation_abstention():
    assert read("रू 12") is None
    assert read("ரூ. 12 கோடி", "ta") is None
    assert read("12 கோடி", "hi") is None
    assert read("12 dollars", "en") is None
    assert read("12 अरब डॉलर", tag="MEASURE") is None


def test_route_flag(monkeypatch):
    from frontend.common.reading import route
    from frontend.common.reading.tokens import pretokenize
    raw = "वर्ष के लिए 1986.80 करोड़ रुपए रखे गए"
    labs = ["HI"] * 3 + ["B-MONEY.hi", "I-MONEY.hi", "I-MONEY.hi"] + ["HI"] * 2
    off = route.to_reader_labels(pretokenize(raw), labs, "hi-en")
    monkeypatch.setenv("RIME_SOURCE_READER", "1")
    on = route.to_reader_labels(pretokenize(raw), labs, "hi-en")
    assert off[1][3] == "B-AMT.hi" and off[0][3]["text"] == "1986.80"
    assert on[0][3]["text"] == "एक हज़ार नौ सौ छियासी दशमलव आठ शून्य करोड़ रुपए" and on[1][3] == "HI"
