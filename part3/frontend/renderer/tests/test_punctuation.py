"""Punctuation the renderer must keep (eval/experiments/punct_audit/README.md: causes 1-5, golden tests G1-G15).

The bridge pauses at the marks of the spoken text (minor: , ; : - and brackets; major: . ! ? । and line breaks), so a mark the renderer
drops is a pause lost. Labels are v7 style per whitespace word; written for the audit, not training data.
"""
import pytest

from frontend.renderer.render import render


def r(text, labels, pair="hi-en"):
    return render(text, labels.split(), pair)


CASES = [
    # id, pair, input, labels, expected
    ("G1", "hi-en", "Ye Govt. Next baat", "HI B-SHORT.hi HI HI", "Ye Government. Next baat"),
    ("G2", "hi-en", "ABC Pvt. Ltd. Next baat", "HI B-SHORT.hi I-SHORT.hi HI HI", "ABC Private Limited. Next baat"),
    ("G3", "hi-en", "Dr. Mehta ne Govt. ne kaha", "B-TITLE.hi HI HI B-SHORT.hi HI HI", "Doctor Mehta ne Government ne kaha"),
    ("G4", "hi-en", "Wait 10 mins. Never mind.", "EN B-MEASURE.en I-MEASURE.en EN EN", "Wait ten minutes. Never mind."),
    ("G5", "hi-en", "Wait 10 mins. ke baad aana", "EN B-MEASURE.en I-MEASURE.en HI HI HI", "Wait ten minutes ke baad aana"),
    ("G6a", "hi-en", "rate 9.1% p.a. Next baat", "HI B-MEASURE.hi I-MEASURE.hi HI HI", None),
    ("G6b", "hi-en", "rate 9.1% p.a. ke hisaab se", "HI B-MEASURE.hi I-MEASURE.hi HI HI HI", None),
    ("G7", "hi-en", "Aapka (₹500) Next ek aur baat", "HI B-MONEY.hi HI HI HI HI", "Aapka (पाँच सौ रुपये) Next ek aur baat"),
    ("G8", "hi-en", "Aapka (bhai) Next ek aur baat", "HI HI HI HI HI HI", "Aapka (bhai) Next ek aur baat"),
    ("G9", "hi-en", "Wo 'Current Affair' dekha", "HI HI HI HI", "Wo 'Current Affair' dekha"),
    ("G10", "hi-en", "Train (स्टेशन कोड:MAS) se chali", "HI HI B-LETTERS.hi HI HI", None),
    ("G11", "hi-en", "Wait... Next baat", "HI HI HI", "Wait... Next baat"),
    ("G12", "hi-en", "Aapka “10 mins” Next ek aur baat", "HI B-MEASURE.hi I-MEASURE.hi HI HI HI HI", "Aapka “दस मिनट” Next ek aur baat"),
    ("G13", "hi-en", "Aapka bill due hai\nPlease pay today", "HI HI HI HI HI HI HI", "Aapka bill due hai। Please pay today।"),   # expected differs from the README: the last line ends a sentence too, as in sanitize._breaks
    ("G14", "hi-en", "pay Rs. 500. Next baat", "HI B-MONEY.hi I-MONEY.hi HI HI", "pay पाँच सौ रुपये। Next baat"),
    ("G15", "ta-en", "உங்க KYC pending. Next இன்னொரு விஷயம்", "TA TA TA TA TA TA", "உங்க KYC pending. Next இன்னொரு விஷயம்"),
    # a company ending inside a NAME (the tagger's Reliance Industries Ltd., 2 Dec): its dot is no full stop before a lowercase word
    ("G16", "hi-en", "Reliance Industries Ltd. ka dividend", "B-NAME.en I-NAME.en I-NAME.en HI HI", "Reliance Industries Ltd ka dividend"),
    ("G17", "hi-en", "Infosys Ltd. Next baat", "B-NAME.en I-NAME.en HI HI", "Infosys Ltd। Next baat"),
    ("G18", "ta-en", "Leyland Motors Ltd. la panam varum", "B-NAME.en I-NAME.en I-NAME.en TA TA TA", "Leyland Motors Ltd la panam varum"),
    ("G19", "hi-en", "Ramesh Jr. ka account", "B-NAME.hi I-NAME.hi HI HI", "रमेश Jr ka account"),
]


@pytest.mark.parametrize("gid,pair,text,labels,want", [c for c in CASES if c[4] is not None], ids=lambda x: x if isinstance(x, str) and x.startswith("G") else None)
def test_golden(gid, pair, text, labels, want):
    assert r(text, labels, pair) == want


def test_g6_pa_stop_only_before_a_sentence_start():
    a = r("rate 9.1% p.a. Next baat", "HI B-MEASURE.hi I-MEASURE.hi HI HI")
    b = r("rate 9.1% p.a. ke hisaab se", "HI B-MEASURE.hi I-MEASURE.hi HI HI HI")
    assert a.split(" Next")[0].endswith(("सालाना।", "सालाना."))
    assert "सालाना।" not in b and "सालाना." not in b


def test_g10_bracket_kept_outside_the_reading():
    got = r("Train (स्टेशन कोड:MAS) se chali", "HI HI B-LETTERS.hi HI HI")
    assert got.startswith("Train (") and ") se chali" in got and "M A S" in got


def test_ellipsis_is_one_mark_in_both_pairs():
    assert "।।" not in r("Wait... Next baat", "HI HI HI")
    assert "।।" not in r("thayu... baat", "HI HI", "ta-en") and "..." in r("thayu... baat", "TA TA", "ta-en")


def test_brackets_and_quotes_around_plain_words_and_facts_ta():
    assert r("உங்க (bill) pending", "TA TA TA") == "உங்க (bill) pending"
    assert r("உங்க “bill” pending", "TA TA TA") == "உங்க “bill” pending"
    assert r("நீங்க [₹500] கட்டணும்", "TA B-MONEY.ta TA").count("[") == 1


def test_curly_closing_quote_does_not_break_a_multiword_fact():
    got = r("Aapka “10 mins” Next ek aur baat", "HI B-MEASURE.hi I-MEASURE.hi HI HI HI HI")
    assert "“" in got and "”" in got and "mins" not in got


def test_line_break_direct_call_keeps_word_count_and_existing_mark():
    assert r("Aapka bill due hai.\nPlease pay", "HI HI HI HI HI HI") == "Aapka bill due hai। Please pay।"


def test_wc61_quoted_merchant_descriptor():
    """WC-61: the quotes around 'Zomato*Order 9981' stay balanced and the star joining two words is not spoken"""
    from frontend.planner import render as prender
    out = prender("merchant 'Zomato*Order 9981' ke naam se", ["EN", "EN", "B-ID.hi", "HI", "HI", "HI"], "hi-en", None, None)
    assert "*" not in out and "'Zomato Order" in out and out.count("'") == 2


def test_year_apostrophe_on_an_untagged_year_is_dropped():
    from frontend.planner import render
    out = render("flight 12 Nov '26 ko hai", ["EN", "B-DATETIME.hi", "I-DATETIME.hi", "HI", "HI", "HI"], "hi-en", None, None)
    assert "'" not in out


def test_tamil_code_digit_takes_the_glued_ending(monkeypatch):
    monkeypatch.setenv("RIME_CODES", "native")          # native code digits (the ablation since 30 Nov)
    from frontend.planner import render
    assert "ஒன்றா" in render("Ticket P1-ஆ raise", ["EN", "B-ID.en", "EN"], "ta-en", None, None)
