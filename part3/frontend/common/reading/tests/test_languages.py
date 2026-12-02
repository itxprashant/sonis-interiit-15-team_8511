"""The language layer (``frontend/common/reading/languages``): every registered language fills the whole interface, its written
cues reach the shared patterns, and a reading goes through the language's own reader."""
import re

import pytest

from frontend.common.reading import languages, readings
from frontend.common.reading import parse as P
from frontend.common.reading.languages import base, cues
from frontend.common.reading.rulebook import rulebook


@pytest.mark.parametrize("code", languages.CODES)
def test_language_fills_the_interface(code):
    L = languages.get(code)
    assert L.code == code
    assert all(callable(getattr(L.read, r, None)) for r in base.READERS)
    assert set(L.words.written) <= set(cues.CUES)
    assert set(L.words.standalone_symbols) == set(languages.get("en").words.standalone_symbols)
    for name in ("cardinal", "ordinal", "quantity", "digits", "point_digits"):
        assert callable(getattr(L.numbers, name))


def test_native_languages_have_a_script_and_digits():
    for L in languages.NATIVE:
        lo, hi = L.script
        assert lo < hi and L.digit_zero is not None and lo <= L.digit_zero <= hi


def test_every_cue_key_is_documented_and_used():
    for key, (where, what) in cues.CUES.items():
        assert where and what, key
    used = {k for L in languages.LANGUAGES.values() for k in L.words.written}
    assert used == set(cues.CUES), sorted(set(cues.CUES) - used)


def test_written_cues_reach_the_shared_patterns():
    for L in languages.LANGUAGES.values():
        for w in L.words.written.get("range_joiner", ()):
            assert w in P.RANGE_WORD
        ordinal_rule = next(r for r in rulebook().parse_rules("NUM", "plain") if r.id == "num.ordinal")
        for w in L.words.written.get("ordinal_suffix", ()):
            assert w in ordinal_rule.rx.pattern


@pytest.mark.parametrize("code,spec,want", [
    ("hi", {"type": "amount", "v": 2.5, "scale": "crore"}, "ढाई करोड़ रुपये"),
    ("en", {"type": "amount", "v": 1, "scale": None}, "one rupee"),                       # English override
    ("ta", P.parse_fact("AMT", "₹500/kg"), "ஒரு கிலோ ஐந்நூறு ரூபாய்"),                      # Tamil price order
    ("hi", {"type": "time", "h": 22, "m": 15}, "रात सवा दस बजे"),                            # Hindi override
    ("ta", {"type": "num", "n": 3, "to": 5}, "மூன்று முதல் ஐந்து"),                         # shared composition
])
def test_reading_goes_through_the_language(code, spec, want):
    assert readings.canonical(spec, code) == want


def test_pair_helpers():
    assert languages.of_pair(None).code == languages.DEFAULT_PAIR[:2]
    assert languages.of_pair("ta-en").code == "ta"
    assert languages.guess_native("நாளை 5 மணிக்கு") == "ta"
    assert languages.guess_native("kal 5 baje") == languages.DEFAULT_PAIR[:2]
    assert re.fullmatch(languages.native_class(), "ह") and re.fullmatch(languages.native_class(), "த")
