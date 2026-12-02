"""The English-only pair ('en-en') and Bhojpuri ('bho-en'): chosen only by an explicit hint, tagged as 'hi-en' (the
tagger's trained pair) and relabelled; Hindi and Tamil replies are untouched (frontend/renderer/pipeline.py)."""
import pytest

from frontend.renderer.pipeline import (
    EXTRA_PAIRS,
    SpanFrontend,
    pair_of,
    relabel,
    word_need,
)

RAW = "Mr. Sharma, please call 1800 123 4567 before Tue."
HI_LABELS = ["B-TITLE.hi", "B-NAME.hi", "HI", "HI", "B-PHONE.hi", "I-PHONE.hi", "I-PHONE.hi", "HI", "B-DATETIME.hi"]


class Tagger:
    """labels as the trained tagger gives them; records the pairs it was asked with"""
    def __init__(self): self.pairs = []
    def decode(self, word_lists, pairs, ids=None):
        self.pairs += list(pairs)
        return [{"labels": list(HI_LABELS)} for _ in word_lists]


@pytest.mark.parametrize("hint,pair", [("en", "en-en"), ("english", "en-en"), ("EN-EN", "en-en"), ("bho", "bho-en"),
                                       ("Bhojpuri", "bho-en"), ("hi", "hi-en"), (None, "hi-en"), ("ta-en", "ta-en")])
def test_pair_of(hint, pair):
    assert pair_of("aapka order kal aayega", hint) == pair


def test_never_guessed_from_the_script():
    assert pair_of("आपका ऑर्डर कल आएगा") == "hi-en" and pair_of("your order arrives tomorrow") == "hi-en"


def test_relabel():
    assert relabel(HI_LABELS, "en-en") == ["B-TITLE.en", "B-NAME.en", "EN", "EN", "B-PHONE.en", "I-PHONE.en", "I-PHONE.en",
                                           "EN", "B-DATETIME.en"]
    assert relabel(["HI", "B-MONEY.hi", "EN", "B-NAME.en"], "bho-en") == ["BHO", "B-MONEY.bho", "EN", "B-NAME.en"]
    assert relabel(HI_LABELS, "hi-en") == HI_LABELS


def test_english_only_reply():
    t = Tagger()
    out = SpanFrontend(t)(RAW, "en")
    assert t.pairs == ["hi-en"]                                   # tagged as the trained pair
    assert out == "Mister Sharma, please call one eight zero zero, one two three, four five six seven before Tuesday."


def test_hindi_reply_unchanged_by_the_extra_pairs():
    out = SpanFrontend(Tagger())(RAW, "hi-en")
    assert "शर्मा" in out and "मंगलवार" in out                    # the Hinglish reading, as before


def test_bhojpuri_words_are_transliterated():
    """rules/bho declares the translit policy (as hi / ta do), so the Devanagari forms LiveXlit computes for BHO words are used"""
    deva = {"aapke": "आपके", "khate": "खाते", "mein": "में", "jama": "जमा"}

    class Translit:                                       # the Transliterator interface LiveXlit uses
        def reply(self, words, need):
            return [deva.get(w, w) if n else None for w, n in zip(words, need)]

    class Tags:
        def decode(self, word_lists, pairs, ids=None):
            return [{"labels": ["HI", "HI", "HI", "B-MONEY.hi", "I-MONEY.hi", "HI"]} for _ in word_lists]

    fe = SpanFrontend(Tags(), Translit(), name_translit=lambda core, lang: core, sanitize=False)
    assert fe("aapke khate mein Rs. 500 jama", "bho") == "आपके खाते में पाँच सौ रुपया जमा"


def test_word_need():
    assert word_need(["call", "kal"], ["EN", "EN"], "en-en") == [None, None]
    assert word_need(["kal", "call"], ["BHO", "EN"], "bho-en") == ["hi", None]    # Bhojpuri words: the Devanagari transliterator
    assert word_need(["kal", "call"], ["HI", "EN"], "hi-en") == ["hi", None]


def test_extra_pairs_are_explicit():
    assert set(EXTRA_PAIRS.values()) == {"en-en", "bho-en"}


def test_bhojpuri_reads_with_its_own_book():
    """rules/bho is not in index.star: only a bho-en reply sees it, so Hindi and Tamil never see its lexicons"""
    from frontend.renderer.engine import engine, reading
    assert "bho" not in engine().languages
    with reading("bho-en"):
        assert "bho" in engine().languages
    with reading("hi-en"):
        assert "bho" not in engine().languages
    assert "bho" not in engine().languages


class Fixed:
    """the trained tagger's Hindi labels for one Devanagari reply"""
    def __init__(self, labels): self.labels, self.pairs = labels, []
    def decode(self, word_lists, pairs, ids=None):
        self.pairs += list(pairs)
        return [{"labels": list(self.labels)} for _ in word_lists]


def test_bhojpuri_reply():
    raw = "मंदिर 1998 में बनल, ₹500 लागल।"
    labels = ["HI", "B-DATETIME.hi", "HI", "HI", "B-MONEY.hi", "HI"]
    t = Fixed(labels)
    bho = SpanFrontend(t)(raw, "bho")
    assert t.pairs == ["hi-en"]
    assert "उन्नीस सौ अट्ठानवे" in bho and "पाँच सौ रुपया" in bho        # the generated Bhojpuri's year and rupee word
    assert "<" not in bho and "bho" not in bho                             # its language tags are stripped (scripts.CODES)
    hi = SpanFrontend(Fixed(labels))(raw, "hi-en")
    assert "पाँच सौ रुपये" in hi                                          # Hindi as before


@pytest.mark.parametrize("written,said", [("Rs. 0.50", "fifty पैसे"), ("₹1.50", "one rupee fifty पैसे"),   # paise: words_said
                                          ("$0.01", "one cent"), ("$1.25", "one dollar twenty five cents")])
def test_english_amounts_under_and_at_one(written, said):
    from frontend.planner import render
    from frontend.renderer.render import detag
    labels = [f"{'B' if i == 0 else 'I'}-MONEY.en" for i in range(len(written.split()))]
    assert detag(render(written, labels, "en-en", v14=True)) == said


@pytest.mark.parametrize("y,said", [(1906, "nineteen oh six"), (1900, "nineteen hundred"), (2005, "two thousand five"),
                                    (2025, "twenty twenty five"), (1001, "ten oh one"), (3000, "three thousand")])
def test_english_years(y, said):
    from frontend.common.reading.verbalisers import english as E
    assert E.year(y)[0] == said
