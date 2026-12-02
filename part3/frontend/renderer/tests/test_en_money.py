"""English amounts (rules/en/money.star), read in an English span of a hi-en reply and in the English-only pair: one minor unit in
the singular (one cent, one paisa, one penny; paise / paisa are said in Hindi, पैसे / पैसा, even in English, since 2 Dec), and an amount under one says its minor unit alone only where that unit names the
currency (rupee, dollar, pound); cents and sen alone do not say which currency, so those keep the major unit."""
import pytest

from frontend.renderer.pipeline import SpanFrontend

CASES = [
    ("$1.01", "one dollar one cent"),
    ("$0.75", "seventy five cents"),
    ("$0.01", "one cent"),
    ("$2.50", "two dollars fifty cents"),
    ("Rs. 1.01", "one rupee one पैसा"),
    ("Rs. 0.01", "one पैसा"),
    ("Rs. 0.50", "fifty पैसे"),
    ("Rs. 2.75", "two rupees seventy five पैसे"),
    ("£0.01", "one penny"),
    ("£0.50", "fifty pence"),
    ("£1.01", "one pound one penny"),
    ("€0.50", "zero euros fifty cents"),
    ("€1.01", "one euro one cent"),
    ("¥0.50", "zero Japanese yen fifty sen"),
]


class Labels:
    """the tag seam (decode, tagger/__init__.py) with fixed labels"""
    def __init__(self, labs): self.labs = labs
    def decode(self, word_lists, pairs, ids=None): return [{"labels": self.labs} for _ in word_lists]


@pytest.mark.parametrize("pair", ["hi-en", "en"])
@pytest.mark.parametrize("text,want", CASES, ids=[c[0] for c in CASES])
def test_amount(text, want, pair):
    words = text.split()
    labels = ["B-MONEY.en"] + ["I-MONEY.en"] * (len(words) - 1)
    fe = SpanFrontend(Labels(labels), None, sanitize=False)
    assert fe(text, pair) == want
