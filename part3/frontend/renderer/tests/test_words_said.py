"""pytest frontend/renderer/tests/test_words_said.py: a language's ``words_said`` (rules/en/language.star) is said in its
listed form wherever a span of that language has the word: English paise is पैसे (Member A, 2 Dec)."""
import pytest

from frontend.planner import render
from frontend.renderer.render import detag, say_words


def said(raw, labels, pair):
    return detag(render(raw, labels, pair, v14=True))


@pytest.mark.parametrize("raw,labels,pair,want", [
    ("50 paise", ["B-MONEY.en", "I-MONEY.en"], "en-en", "fifty पैसे"),                       # an English money reading
    ("Rs. 0.01", ["B-MONEY.en", "I-MONEY.en"], "en-en", "one पैसा"),
    ("₹12.50 debit hua", ["B-MONEY.en", "EN", "HI"], "hi-en", "twelve rupees fifty पैसे debit hua"),
    ("Your paise will come back", ["EN"] * 5, "en-en", "Your पैसे will come back"),           # a plain English word
    ("PAISE refund hoga", ["EN", "EN", "HI"], "hi-en", "पैसे refund hoga"),
])
def test_paise_in_english(raw, labels, pair, want):
    assert said(raw, labels, pair) == want


@pytest.mark.parametrize("text", [
    "<en>paisewala app</en>",                  # inside a longer word
    "<en>mail paise@okaxis</en>",              # a handle or email
    "<en>code PAISE2024</en>",                 # glued to digits
    "<hi>paise</hi>",                          # a Hindi span: the transliterator's word, not this policy
])
def test_only_whole_english_words(text):
    assert say_words(text) == text


def test_case_and_punctuation():
    assert say_words("<en>Paise, paisa.</en> <hi>बाकी</hi>") == "<en>पैसे, पैसा.</en> <hi>बाकी</hi>"


def test_name_reader_hand_row():
    from frontend.common import name_reader
    assert name_reader.hand_words()["hi"]["paise"] == "पैसे"   # a NAME-tagged Paise in a Hindi reply too


def test_paise_stays_latin_inside_a_tamil_reply():
    """a Tamil reply never gets Devanagari: an English money reading keeps paise (the Tamil voice reads Latin, not Devanagari)"""
    import tagger
    from frontend.renderer.pipeline import SpanFrontend
    fe = SpanFrontend(tagger.load("rules"))
    assert fe("Rs. 0.50 cashback kidaichirukku", "ta-en") == "fifty paise cashback kidaichirukku"
    assert fe("Rs. 0.50 cashback mila", "hi-en") == "fifty पैसे cashback mila"
    assert say_words("<en>fifty paise</en>", "ta") == "<en>fifty paise</en>" and say_words("<en>fifty paise</en>", "hi") == "<en>fifty पैसे</en>"
