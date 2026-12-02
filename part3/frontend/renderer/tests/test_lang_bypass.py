"""No word gets an English short-form reading when the tagger reads it as Hindi / Tamil (homograph audit, 30 Nov):
tab = तब, Tamil ur = village, Sun / Thu as words. A written abbreviation with a dot still expands. The tagger guard (30 Nov,
renderer/tests/test_tagger_guard.py): a word tagged plain English is the tagger's call too, so "tab" / "Sun" tagged EN stay
words; a weekday is a day only as DATETIME, "tab" a tablet only as SHORT."""
import pytest

from frontend.renderer.render import render


@pytest.mark.parametrize("text, labels, pair, want, not_want", [
    ("tab aapko OTP milega", ["HI", "HI", "EN", "HI"], "hi-en", "tab aapko", "tablet"),
    ("Tab tak aap ruko", ["B-SHORT.hi", "HI", "HI", "HI"], "hi-en", "Tab tak", "Tablet"),
    ("Ur la irukken", ["B-SHORT.ta", "TA", "TA"], "ta-en", "Ur la", "Your"),
    ("Sun lijiye ji", ["HI", "HI", "HI"], "hi-en", "Sun lijiye", "रविवार"),
    ("Thu neenga", ["TA", "TA"], "ta-en", "Thu neenga", "Thursday"),
    ("tab aapko OTP milega", ["EN", "HI", "EN", "HI"], "hi-en", "tab aapko", "tablet"),
    ("Sun liya maine", ["EN", "HI", "HI"], "hi-en", "Sun liya", "रविवार"),
])
def test_tagger_language_wins(text, labels, pair, want, not_want):
    out = render(text, labels, pair, None, None)
    assert want in out and not_want not in out


@pytest.mark.parametrize("text, labels, pair, want", [
    ("tab aapko OTP milega", ["B-SHORT.en", "HI", "EN", "HI"], "hi-en", "tablet"),
    ("Sh. Sharma ji", ["B-SHORT.hi", "B-NAME.hi", "HI"], "hi-en", "Shri"),
    ("Govt. ne bola", ["B-SHORT.hi", "HI", "HI"], "hi-en", "Government"),
    ("delivery Sun ko hogi", ["EN", "B-DATETIME.hi", "HI", "HI"], "hi-en", "रविवार"),
])
def test_english_or_dotted_still_expands(text, labels, pair, want):
    assert want in render(text, labels, pair, None, None)
