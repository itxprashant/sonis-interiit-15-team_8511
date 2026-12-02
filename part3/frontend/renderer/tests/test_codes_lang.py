"""Letter + digit codes in a Hindi or Tamil reply: the digits follow the reply's language like a digit-only code's
(coach S4 -> S चार, not S four); the letters keep their English names. Unchanged: digit-only codes, ID.model, English replies."""
import pytest


@pytest.fixture(autouse=True)
def _native_codes(monkeypatch):
    """these cases are the RIME_CODES=native reading (a code's digits in the reply's language); the default since 30 Nov is
    English digit words (chosen on dev-R hold by ear)"""
    monkeypatch.setenv("RIME_CODES", "native")

from frontend.renderer.render import render


def read(spec, pair):
    """spec: space separated word§LABEL"""
    words, labels = zip(*(t.rsplit("§", 1) for t in spec.split()))
    return render(" ".join(words), list(labels), pair, None, None)


@pytest.mark.parametrize("spec,pair,want", [
    # the target: letter + digit
    ("coach§EN S4§B-ID.hi hai§HI", "hi-en", "coach S चार hai"),
    ("B03§B-ID.hi hai§HI", "hi-en", "B शून्य तीन hai"),
    ("WL§B-ID.hi 12§I-ID.hi hai§HI", "hi-en", "W L बारह hai"),
    ("class§EN 2A§B-ID.hi hai§HI", "hi-en", "class दो A hai"),
    ("seat§EN 23A§B-ID.hi~as_number hai§HI", "hi-en", "seat तेईस A hai"),
    ("coach§EN S4§B-ID.en hai§HI", "hi-en", "coach S चार hai"),                 # an English-tagged code inside a Hindi reply
    ("coach§EN S4§B-ID.ta உள்ளது§TA", "ta-en", "coach S நான்கு உள்ளது"),
    ("B03§B-ID.ta உள்ளது§TA", "ta-en", "B பூஜ்யம் மூன்று உள்ளது"),
    ("WL§B-ID.ta 12§I-ID.ta உள்ளது§TA", "ta-en", "W L பன்னிரண்டு உள்ளது"),
    ("class§EN 2A§B-ID.ta உள்ளது§TA", "ta-en", "class இரண்டு A உள்ளது"),
    # unchanged controls: digit-only codes, a model number, a house number, an English reply
    ("order§EN 1234§B-ID.hi hai§HI", "hi-en", "order एक दो तीन चार hai"),
    ("order§EN 1234§B-ID.ta உள்ளது§TA", "ta-en", "order ஒன்று இரண்டு மூன்று நான்கு உள்ளது"),
    ("flat§EN 12/7§B-ID.hi~address hai§HI", "hi-en", "flat बारह बाय सात hai"),
])
def test_code_digits_follow_the_reply_language(spec, pair, want):
    got = read(spec, pair)
    assert got.replace("seat बीस तीन", "seat बीस तीन") == want or got.split() == want.split(), got


# --- the code reader takes its words from the rule files (WP3): no per-language table in codes.py
def test_digit_cardinal_plus_come_from_the_rule_files():
    from frontend.renderer import codes
    from frontend.renderer.engine import engine
    E = engine()
    for lang in ("en", "hi", "ta", "te"):
        n = E.numerals(lang)
        assert codes._digit(lang, 7) == n.digit(7)
        assert codes._card(lang)(21) == n.cardinal(21)
        assert codes._plus(lang) == E.term(lang, "plus")
    assert codes._digit("xx", 7) == "seven"                      # an unknown language reads English


def test_say_named_code_is_the_telugu_reader():
    from frontend.renderer import codes
    assert codes.say_named_code("+919876543210", [3, 10], "te").startswith("ప్లస్ ")
    assert codes.say_named_code("PNR1234", None, "te") is not None   # every letter has a name
    assert codes.say_named_code("*121#", None, "te") is None          # USSD stays English
    assert codes.say_named_code("S4", None, "hi") is None             # no letter names declared: not this reader
    assert not hasattr(__import__("frontend.renderer.rules.te.functions", fromlist=["x"]), "say_code_te")


def test_a_language_with_letter_names_reads_codes_by_rule_files_only():
    from frontend.renderer.engine import engine
    E = engine()
    assert E.policy("te", "letter_names")["Y"] == "వై"
    assert not E.policy("hi", "letter_names")
