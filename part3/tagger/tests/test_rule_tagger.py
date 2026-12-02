"""Rules-only tagger: hand-made lines (none from eval or dev-R), one per rule, checked against the v16 label format."""
import re

import pytest

from shared.tags_v7 import LEAVES
from tagger.rule_tagger import RuleTagger
from tagger.v7 import V7Tagger

# (pair, text, {word index: expected leaf}) -- every leaf appears at least once across both pairs
CASES = [
    ("hi-en", "Aapka balance ₹4,500 hai", {2: "MONEY"}),
    ("hi-en", "Meeting 15 Nov ko 6:30 PM par hai", {1: "DATETIME", 2: "DATETIME", 4: "DATETIME", 5: "DATETIME"}),
    ("hi-en", "Call kijiye 98765 43210 par", {2: "PHONE", 3: "PHONE"}),
    ("hi-en", "Order ORD-4417 dispatch ho gaya", {1: "ID"}),
    ("hi-en", "Mail karein sneha@okaxis par", {2: "EMAIL"}),
    ("hi-en", "Interest 7.5% hai aur ghar 5 kg door hai", {1: "MEASURE", 5: "MEASURE", 6: "MEASURE"}),
    ("hi-en", "Aapke paas 12 points hain", {2: "CARDINAL"}),
    ("hi-en", "Offer 10-12 Dec tak hai aur 5 se 8 din lagenge", {1: "RANGE", 2: "RANGE", 6: "RANGE", 7: "RANGE", 8: "RANGE"}),
    ("hi-en", "Aapki 4th kist baaki hai", {1: "ORDINAL"}),
    ("hi-en", "Aapka 3/4 hissa baaki hai", {1: "FRACTION"}),
    ("hi-en", "Score 187/4 raha aur ratio 16:9 hai", {1: "SCORE", 5: "SCORE"}),
    ("hi-en", "Aapka OTP bhejiye aur PIN badlein", {1: "LETTERS"}),
    ("hi-en", "Dr. Mehta se milna hai", {0: "TITLE", 1: "NAME"}),
    ("hi-en", "Report Dr. dikha raha hai", {1: "SHORT"}),
    ("hi-en", "Txn complete ho gaya hai", {0: "SHORT"}),
    ("ta-en", "உங்கள் balance ₹500 இருக்கு", {2: "MONEY"}),
    ("ta-en", "Appointment 15 Nov 6:30 PM-க்கு இருக்கு", {1: "DATETIME", 2: "DATETIME", 3: "DATETIME", 4: "DATETIME"}),
    ("ta-en", "Mr. Kumar உங்களுக்கு call பண்ணுவார்", {0: "TITLE", 1: "NAME"}),
    ("ta-en", "உங்க 3ஆம் installment இருக்கு", {1: "ORDINAL"}),
    ("ta-en", "உங்க KYC pending இருக்கு", {1: "LETTERS"}),
]


def labels(pair, text):
    return RuleTagger().decode([text.split()], [pair])[0]["labels"]


@pytest.mark.parametrize("pair,text,want", CASES)
def test_rules_fire_as_declared(pair, text, want):
    got = labels(pair, text)
    for i, leaf in want.items():
        assert re.fullmatch(rf"[BI]-{leaf}\.(hi|ta|en)", got[i]), (text, i, got)


def test_every_leaf_appears():
    seen = set()
    for pair, text, _ in CASES:
        seen |= {m[1] for lab in labels(pair, text) if (m := re.fullmatch(r"[BI]-([A-Z]+)\.[a-z]+", lab))}
    assert seen == set(LEAVES)


def test_label_format_and_length():
    for pair, text, _ in CASES:
        words = text.split()
        got = labels(pair, text)
        assert len(got) == len(words)
        for lab in got:
            assert re.fullmatch(r"HI|EN|TA|[BI]-({})\.(hi|ta|en)".format("|".join(LEAVES)), lab), lab


def test_adjacent_spans_stay_separate():
    got = labels("hi-en", "Aapka OTP UPI mein aaya")                 # two LETTERS words, two spans
    assert got[1].startswith("B-LETTERS") and got[2].startswith("B-LETTERS")


def test_plain_words_take_their_script_language():
    assert labels("hi-en", "आपका order आ गया") == ["HI", "EN", "HI", "HI"]
    assert labels("ta-en", "உங்கள் order வந்தது") == ["TA", "EN", "TA"]


def test_languages_of_spans():
    got = labels("hi-en", "Dr. Mehta ka OTP 4821 hai")
    assert got[0].endswith(".en") and got[1].endswith(".hi") and got[3].endswith(".en") and got[4].endswith(".en")


def test_a_cue_word_inside_a_number_span_makes_it_native():
    assert labels("hi-en", "Delivery kal 5 baje hogi")[2:4] == ["B-DATETIME.hi", "I-DATETIME.hi"]
    assert labels("hi-en", "Delivery 5 se 8 din mein hogi")[1].endswith(".hi")
    assert labels("hi-en", "Meeting 6:30 PM par hai")[1].endswith(".en")


def test_interface_matches_v7tagger():
    t = RuleTagger()
    assert t.name == "rules"
    words = [["Aapka", "OTP", "4821", "hai"], ["Total", "₹500", "hai"]]
    pairs = ["hi-en", "hi-en"]
    got = t.decode(words, pairs)
    assert [set(g) for g in got] == [{"labels", "attrs", "attr_p", "conf"}] * 2
    assert all(len(g["labels"]) == len(g["attrs"]) == len(g["attr_p"]) == len(g["conf"]) == len(w) for g, w in zip(got, words))
    assert all(a is None for g in got for a in g["attrs"] + g["attr_p"])
    assert all(isinstance(c, float) for g in got for c in g["conf"])    # the renderer takes min(conf)
    assert t.tag(words, pairs) == [g["labels"] for g in got]
    labs, conf = t.tag(words, pairs, batch=8, conf=True)
    assert labs == [g["labels"] for g in got] and conf == [g["conf"] for g in got]
    assert t.decode(words, pairs, ids=["a", "b"]) == got                  # the tag seam: ids are for stored results only
    for m in ("decode", "tag"):
        assert callable(getattr(V7Tagger, m))


def test_empty_reply():
    assert RuleTagger().tag([[]], ["hi-en"]) == [[]]
