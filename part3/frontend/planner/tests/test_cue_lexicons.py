"""The planner's cue words live in the rule book (rules/<lang>/planner.star). Every moved set equals the Python frozenset it
replaced (snapshot taken before the move: cue_sets_snapshot.json), the lookups behave as the old helpers did, and the Tamil
`h:mm மணி நேரம்` branch of D7 is reached through the language's `duration_style`."""
import json
import re
from pathlib import Path

import pytest

from frontend.planner import cues as C
from frontend.planner import plan
from frontend.renderer.engine import engine

with open(Path(__file__).with_name("cue_sets_snapshot.json"), encoding="utf-8") as handle:
    SNAP = json.load(handle)
E = engine()
LEXICON = {"ADDRESS": "cue_address", "BANK": "cue_bank", "MEDICAL": "cue_medical", "TRAIN": "cue_train", "RUN": "cue_run",
           "LEDGER": "cue_ledger", "MONEY_WORD": "cue_money_word", "DOC_NOUN": "cue_doc_noun", "INSTITUTION": "cue_institution",
           "STEPS": "cue_steps", "PRODUCT": "cue_product", "MEDICINE": "cue_medicine", "COUNT_NOUN": "cue_count_noun",
           "BRAND": "cue_brand", "MODEL_SUFFIX": "cue_model_suffix", "LABEL_WORDS": "cue_label_word", "DUR_UNIT_H": "duration_hour",
           "DUR_UNIT_M": "duration_minute", "NUMBER_WORDS": "cue_number_word", "MINIMUM_NOUN": "cue_minimum_noun",
           "DISTRICT_NOUN": "cue_district_noun", "ID_CUE": "cue_id", "HEAD_COUNT": "cue_head_count", "TOTAL_WORD": "cue_total",
           "TIME_CUE": "cue_time", "AFTER_NUMBER_UNIT": "cue_unit_after_number", "MONTHS": "cue_month",
           "RANGE_JOIN": "cue_range_join", "DURATION_CUE": "cue_duration", "FUNCTION_EXTRA": "cue_function_extra"}


def old_stem_in(word, lex):                      # the helper the planner used before the move (cues.stem_in)
    if word in lex: return True
    if word and not word.isascii():
        return any(len(x) > 2 and not x.isascii() and word.startswith(x) for x in lex)
    return False


def rows(name):
    return {k for k in E.lexicons[name][0] if " " not in k}


@pytest.mark.parametrize("old,name", sorted(LEXICON.items()))
def test_lexicon_equals_the_old_set(old, name):
    assert rows(name) == set(SNAP[old])


def test_function_words_and_never_name_tables():
    assert C.function_table() | rows("cue_function_extra") == set(SNAP["FUNCTION"])
    assert C.never_name() == set(SNAP["BHOJPURI_FUNCTION"])


def test_clock_words_and_small_sets():
    assert rows("cue_clock_word") == {"am", "pm", "a.m", "p.m", "baje", "bajkar", "बजे", "மணிக்கு", "மணி"}
    assert rows("after_unit_stop") == {"tak", "se", "pe", "par", "ko", "at", "by", "until", "till", "baje", "onwards"}
    assert rows("cue_ledger_slot") == {"cr", "entry", "entries", "amount", "balance", "mark", "marked", "likha", "written"}
    assert rows("clock_unit_glued") == {"hrs", "hr", "hours", "hour", "h", "mins", "min"}
    assert rows("cue_suffix_word_cs") == {"Pro", "Plus", "Max", "Ultra", "Lite", "Mini", "Neo", "Prime", "Air", "Note", "Edge", "Fold", "Flip", "FE", "SE", "5G", "PRO", "PLUS", "MAX", "ULTRA"}


@pytest.mark.parametrize("old,name", sorted(LEXICON.items()))
def test_cue_stem_rule_equals_stem_in(old, name):
    lex = frozenset(SNAP[old])
    probes = set(lex) | {w + "க்கு" for w in lex} | {w + "-ல" for w in lex} | {w + "ों" for w in lex} | {"xyz", "", "மணிக்", "பதி"}
    probes |= {w[:-1] for w in lex if len(w) > 3}
    langs = E.cue_langs("hi-en")
    for w in probes:
        assert E.cue(name, w, True, langs) == old_stem_in(w, lex), (name, w)
        assert E.cue(name, w, False, langs) == (w in lex), (name, w)


def test_ending_lexicons_equal_the_old_regex():
    old = re.compile(r"^-((க்கு|கு|ற்கு)(?!ள்)|ku|kku|ko|tak|को|तक)")
    def new(tail):
        body = tail[1:] if tail.startswith("-") else ""
        return E.cue("ending_at_cs", body) and not E.cue("ending_within_cs", body)
    for t in ["-க்கு", "-கு", "-ற்கு", "-க்குள்", "-குள்", "-ற்குள்", "-க்குளம்", "-ku", "-kku", "-ko", "-tak", "-को", "-तक", "-KU", "-ke",
              "-", "", "க்கு", "-ல", "-க்கும்", "-tak.", "-kooo", "-க்குள்ள", "-ற்குள்ளே", "-ள்"]:
        assert new(t) == bool(old.match(t)), t


def test_hours_word_of_plain_equals_the_old_regex():
    old = re.compile(r"hrs?\.?|hours?|ghante|ghanta|घंटे|घंटा|மணிநேரம்")
    for w in ["hr", "hrs", "hr.", "hrs.", "hour", "hours", "ghante", "ghanta", "घंटे", "घंटा", "மணிநேரம்", "HRS", "Hours", "h", "ghanton", "mins", "", "hour."]:
        assert bool(w and E.lexicon_has("hours_word_cs", w)) == bool(old.fullmatch(w)), w


def test_suffix_words_equal_the_old_regex():
    old = re.compile(r"^(?:Pro|Plus|Max|Ultra|Lite|Mini|Neo|Prime|Air|Note|Edge|Fold|Flip|FE|SE|5G|PRO|PLUS|MAX|ULTRA)\+?$|^\+$")
    from frontend.planner.plan import Ctx, _suffix_word
    ctx = Ctx(["x"], ["HI"], "hi-en")
    for w in ["Pro", "Pro+", "Plus", "Max", "SE", "se", "pro", "air", "Air", "5G", "5g", "+", "++", "Pro++", "FE+", "", "Galaxy", "ULTRA", "Ultra+"]:
        assert _suffix_word(ctx, w) == bool(old.match(w)), w


# ---- the Tamil D7 branch is reached through `duration_style` ----------------------------------------------------------------

TA = ["EN", "B-DATETIME.ta", "I-DATETIME.ta", "I-DATETIME.ta", "TA"]


def test_tamil_phrase_is_a_data_row_and_the_style_is_a_language_policy():
    assert E.phrase("duration_hour", ["மணி", "நேரம்", "ஆகும்"], 0)[1] == 2
    assert E.policy("ta", "duration_style") == "time"
    assert E.policy("hi", "duration_style") == "measure" and E.policy("en", "duration_style") == "measure"


def test_tamil_time_branch_fires():
    ta = ["EN", "B-MEASURE.ta", "I-MEASURE.ta", "I-MEASURE.ta", "TA"]
    p = plan(["flight", "1:10", "மணி", "நேரம்", "ஆகும்"], ta, "ta-en")
    assert [d["decision"] for d in p.decisions] == ["D7"] and p.decisions[0]["why"] == ["unit:மணி நேரம்"]
    assert p.words == ["flight", "1:10", "ஆகும்"] and p.labels[1] == "B-DATETIME.ta"      # not a half hour: the unit words go
    q = plan(["flight", "1:30", "மணி", "நேரம்", "ஆகும்"], ta, "ta-en")
    assert q.words == ["flight", "1:30", "மணி", "நேரம்", "ஆகும்"] and q.labels[1:4] == ["B-DATETIME.ta", "I-DATETIME.ta", "I-DATETIME.ta"]


def test_without_the_style_the_branch_is_silent(monkeypatch):
    monkeypatch.setitem(E.languages["ta"], "duration_style", "measure")
    p = plan(["flight", "1:10", "மணி", "நேரம்", "ஆகும்"], ["EN", "B-MEASURE.ta", "I-MEASURE.ta", "I-MEASURE.ta", "TA"], "ta-en")
    assert p.decisions == []


# ---- planner lines per language (golden) ---------------------------------------------------------------------------------------

GOLDEN = [   # (words, labels, pair, planned text, decisions): what the planner said before the cues moved into the rule book
    ('passbook mein Dr entry dekhiye', ['EN', 'HI', 'B-ABBREVIATION.en', 'EN', 'HI'], 'hi-en', 'passbook mein debit entry dekhiye', ['D13']),
    ('खाते का Dr entry दिखाइए', ['HI', 'HI', 'B-ABBREVIATION.en', 'EN', 'HI'], 'hi-en', 'खाते का debit entry दिखाइए', ['D13']),
    ('kaam mein 2:15 ghante lagenge', ['EN', 'HI', 'B-DATETIME.hi', 'I-DATETIME.hi', 'HI'], 'hi-en', 'kaam mein 2 hours 15 minutes lagenge', ['D7']),
    ('पूरा 2.30 घंटे लगेगा', ['HI', 'B-DATETIME.hi', 'I-DATETIME.hi', 'HI'], 'hi-en', 'पूरा 2 hours 30 minutes लगेगा', ['D7']),
    ('Sunday ko 10k दौड़ hai', ['EN', 'HI', 'B-CARDINAL.hi', 'HI', 'HI'], 'hi-en', 'Sunday ko 10 km दौड़ hai', ['D12']),
    ('min 5 मिनट', ['B-ABBREVIATION.en', 'B-CARDINAL.hi', 'HI'], 'hi-en', 'minimum 5 मिनट', ['D13']),
    ('एक min बाद', ['HI', 'B-ABBREVIATION.hi', 'HI'], 'hi-en', 'एक मिनट बाद', ['D13']),
    ('एक min बाद', ['HI', 'B-ABBREVIATION.en', 'HI'], 'hi-en', 'एक minutes बाद', ['D13']),
    ('कुल 45000 लोग आए', ['HI', 'B-ID.hi', 'HI', 'HI'], 'hi-en', 'कुल 45000 लोग आए', ['D17']),
    ('सुबह 9.30 बजे', ['HI', 'B-CARDINAL.hi', 'HI'], 'hi-en', 'सुबह 9.30 बजे', ['D18']),
    ('முகவரி Park St. தெரு', ['TA', 'B-NAME.en', 'B-ABBREVIATION.en', 'TA'], 'ta-en', 'முகவரி Park Street தெரு', ['D13']),
    ('ஐந்து min ஆகும்', ['TA', 'B-ABBREVIATION.ta', 'TA'], 'ta-en', 'ஐந்து நிமிடம் ஆகும்', ['D13']),
    ('ஐந்து min ஆகும்', ['TA', 'B-ABBREVIATION.en', 'TA'], 'ta-en', 'ஐந்து minutes ஆகும்', ['D13']),
    ('flight 2:15 hrs ஆகும்', ['EN', 'B-DATETIME.ta', 'I-DATETIME.ta', 'TA'], 'ta-en', 'flight 2 hours 15 minutes ஆகும்', ['D7']),
    ('flight 2:15 hrs காத்திருக்க', ['EN', 'B-DATETIME.ta', 'I-DATETIME.ta', 'TA'], 'ta-en', 'flight 2 hours 15 minutes காத்திருக்க', ['D7']),
    ('flight 1:10 மணி நேரம் ஆகும்', ['EN', 'B-MEASURE.ta', 'I-MEASURE.ta', 'I-MEASURE.ta', 'TA'], 'ta-en', 'flight 1:10 ஆகும்', ['D7']),
    ('flight 1:30 மணி நேரம் ஆகும்', ['EN', 'B-MEASURE.ta', 'I-MEASURE.ta', 'I-MEASURE.ta', 'TA'], 'ta-en', 'flight 1:30 மணி நேரம் ஆகும்', ['D7']),
    ('மொத்தம் 12000 பேர்', ['TA', 'B-ID.ta', 'TA'], 'ta-en', 'மொத்தம் 12000 பேர்', ['D17']),
    ('காலை 2.45 மணிக்கு', ['TA', 'B-CARDINAL.ta', 'TA'], 'ta-en', 'காலை 2.45 மணிக்கு', ['D18']),
    ('flight 6:30 hrs-க்கு கிளம்பும்', ['EN', 'B-DATETIME.ta', 'I-DATETIME.ta', 'TA'], 'ta-en', 'flight 6:30 hrs-க்கு கிளம்பும்', []),
    ('Dolo 650 tab', ['B-NAME.en', 'B-CARDINAL.hi', 'EN'], 'hi-en', 'Dolo 650 tab', ['D14']),
]


@pytest.mark.parametrize("text,labels,pair,want,decisions", GOLDEN)
def test_golden(text, labels, pair, want, decisions):
    p = plan(text.split(), labels, pair)
    assert " ".join(p.words) == want and [d["decision"] for d in p.decisions] == decisions
    assert len(p.words) == len(p.labels) == len(p.src)
