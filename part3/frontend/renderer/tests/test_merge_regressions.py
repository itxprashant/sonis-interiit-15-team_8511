"""Four readings the endterm merge check found changed (30 Nov, gold tags on eval/data/clean): each is pinned here.
A dotted abbreviation and an all-caps SHORT span still take the English table; a Tamil number word with a compound tail and
the percent word still join a glued ending; a name as written is never joined."""
import pytest

from frontend.planner import render


@pytest.mark.parametrize("text, labels, pair, want", [
    ("phir Khasra No. 45/2, Ward 9", ["HI", "HI", "HI", "B-ID.en", "HI", "B-CARDINAL.hi"], "hi-en", "Khasra Number"),
    ("REF 9536945201@ybl check", ["B-ABBREVIATION.hi", "B-EMAIL.en", "EN"], "hi-en", "Reference"),
    ("bonus 10 percent-ஆ கிடைக்கும்", ["EN", "B-MEASURE.ta", "I-MEASURE.ta", "TA"], "ta-en", "சதவீதமா"),
    ("1961-ல் கண்டுபிடிக்கப்பட்டது", ["B-DATETIME.ta", "TA"], "ta-en", "அறுபத்தொன்றில்"),
])
def test_merge_regressions(text, labels, pair, want):
    assert want in render(text, labels, pair, None, None)


def test_a_written_name_is_not_joined():
    out = render("அட்ரின் கமாருல்(Mohd Ashrof", ["B-NAME.ta", "I-NAME.ta", "I-NAME.en"], "ta-en", None, None)
    assert "கமாருல்" in out


def test_a_sentence_final_hindi_word_with_a_stop_is_not_an_abbreviation():
    out = render("Milte hain tab.", ["HI", "HI", "HI"], "hi-en", None, None)
    assert "tablet" not in out.lower()
