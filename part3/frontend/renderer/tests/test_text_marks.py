"""WP6: the sentence marks, short-form word lists and glued endings that were hard-coded in render.py, tokens.py,
short_forms.py, plain.py and sanitize.py now come from the rule book (rules/<code>/text.star) and the script registry. Each
moved set equals the Python original it replaced, element for element."""
import re

from frontend.common import scripts, short_forms
from frontend.common.reading import tokens
from frontend.renderer.engine import engine

CUES = {"a/c", "acct", "account", "mob", "mobile", "ph", "phone", "contact", "tel", "roll", "flat", "house", "plot",
        "room", "seat", "reg", "registration", "ref", "reference", "order", "ticket", "policy", "case", "complaint",
        "serial", "sr", "sl", "invoice", "bill", "cust", "customer", "consumer", "vehicle", "aadhaar", "aadhar", "pan",
        "folio", "card", "claim", "application", "booking", "form", "token", "pnr", "id", "txn", "transaction",
        "receipt", "challan", "cheque", "chq", "model", "part", "item", "volume", "vol"}
CONTINUES = {"ने", "को", "से", "में", "पर", "का", "की", "के", "तक", "भी", "ही", "है", "हैं", "था", "थी", "थे", "और", "या", "व",
             "एवं", "लिए", "बाद", "पहले", "बीच", "द्वारा", "वाला", "वाली", "वाले", "तो", "जो", "कि", "भर", "में।",
             "மற்றும்", "அல்லது", "பின்", "பிறகு", "முன்", "வரை", "முதல்", "தான்", "கூட", "உம்"}
FINAL = {"govt", "ltd", "inc", "corp", "co", "etc", "approx", "incl", "excl"}


def test_word_lists_equal_the_old_python_sets():
    assert set(scripts.lex_rows("short_cue")) == CUES
    assert set(scripts.lex_rows("abbr_final")) == FINAL
    assert short_forms.final_abbr() == FINAL
    assert set(scripts.lex_rows("sentence_continuer")) == CONTINUES
    assert set(scripts.lex_rows("sentence_continuer", "hi")) | set(scripts.lex_rows("sentence_continuer", "ta")) == CONTINUES
    assert set(scripts.lex_rows("dotted_abbr")) == {"cr", "rs", "no", "nos"}
    assert set(scripts.lex_rows("abbr_kept_dot")) == {"p.a", "a.m", "p.m", "cr"}
    assert set(scripts.lex_rows("dotted_abbr_unit")) == {"p.a", "a.m", "p.m", "e.g", "i.e", "etc"}
    assert set(scripts.lex_rows("unit_dot")) == {"sq.ft", "sq.m", "sq", "ft", "hrs", "mins", "secs", "kms", "kgs", "ltr", "gm", "mg", "ml", "yrs", "approx"}


def test_glued_endings_equal_the_table():
    from frontend.common.reading import tables
    g = tables.glued_suffixes()
    assert set(scripts.lex_rows("glued_ending", "ta")) == g["ta_roman"]
    assert set(scripts.lex_rows("glued_ending", "hi")) == g["hi_roman"]


def test_sentence_marks_from_the_registry():
    assert set(scripts.sentence_marks()) == set(".।")
    assert set(scripts.mark_class(",", dot=False).replace("\\", "")) == set(",।")
    assert re.fullmatch("[" + scripts.mark_class("!?") + "]", "।") and not re.fullmatch("[" + scripts.mark_class("!?", dot=False) + "]", ".")
    assert tokens.split_punct("(₹500।") == ("(", "₹500", "।")


def test_translit_languages_are_declared_not_listed():
    assert scripts.translit_langs() == ("hi", "ta")
    assert scripts.label_set() == tuple(c.upper() for c in engine().languages)
    assert scripts.of_pair("ta-en") == "ta"


def test_english_plain_terms():
    from frontend.renderer import plain
    assert plain.social("#Dhoni") == "hashtag Dhoni" and plain.social("@sachin_rt") == "at sachin rt"


def test_native_word_continues_a_sentence():
    assert not short_forms.starts_sentence("ने")
    assert not short_forms.starts_sentence("வரை")
    assert short_forms.starts_sentence("आज")
    assert short_forms.starts_sentence("Next")
