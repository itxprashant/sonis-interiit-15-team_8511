"""An h:mm the tagger left plain is a clock time, unless an hours word follows it (then a duration)."""
import pytest

from frontend.renderer.render import render


@pytest.mark.parametrize("text, labels, want", [
    ("meeting 4:30 pe hai", ["EN", "HI", "HI", "HI"], "साढ़े चार बजे"),
    ("4:30 ghante lagenge", ["HI", "HI", "HI"], "चार घंटे तीस मिनट"),
    ("2:30 hrs lagega", ["HI", "HI", "HI"], "दो घंटे तीस मिनट"),
    ("5 km door hai", ["HI", "HI", "HI", "HI"], "पाँच किलोमीटर"),
])
def test_untagged_clock(text, labels, want):
    assert want in render(text, labels, "hi-en", None, None)
