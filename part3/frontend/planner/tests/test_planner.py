"""Planner decisions on hand-written contexts (not dev-R / eval rows), the no-edit identity, and what the span renderer says after a rewrite."""
import pytest

from frontend.planner import plan, render


def P(text, labels, pair="hi-en"):
    p = plan(text.split(), labels, pair)
    return " ".join(p.words), [d["meaning"] for d in p.decisions]


@pytest.mark.parametrize("text,labels,pair,want,meaning", [
    ("passbook mein Dr entry dekhiye", ["EN", "HI", "B-ABBREVIATION.en", "EN", "HI"], "hi-en", "passbook mein debit entry dekhiye", "debit"),
    ("ghar Lake View Dr. par hai", ["HI", "B-NAME.en", "I-NAME.en", "B-ABBREVIATION.en", "HI", "HI"], "hi-en", "ghar Lake View Drive par hai", "drive"),
    ("office Park St. wali building", ["EN", "B-NAME.en", "B-ABBREVIATION.en", "HI", "EN"], "hi-en", "office Park Street wali building", "street"),
    ("documents Nashik Dt. office bhejiye", ["EN", "B-NAME.hi", "B-ABBREVIATION.en", "EN", "HI"], "hi-en", "documents Nashik District office bhejiye", "district"),
    ("Sunday ko 10k race hai", ["EN", "HI", "B-CARDINAL.hi", "EN", "HI"], "hi-en", "Sunday ko 10 km race hai", "km"),
    ("Sunday ko 5k run hai", ["EN", "HI", "B-MONEY.hi", "EN", "HI"], "hi-en", "Sunday ko 5 km run hai", "km"),          # the tagger said money
    ("kaam mein 2:15 ghante lagenge", ["EN", "HI", "B-DATETIME.hi", "I-DATETIME.hi", "HI"], "hi-en", "kaam mein 2 hours 15 minutes lagenge", "duration"),
    ("min balance 500 rakhiye", ["B-ABBREVIATION.en", "EN", "B-CARDINAL.hi", "HI"], "hi-en", "minimum balance 500 rakhiye", "minimum"),
])
def test_decisions(text, labels, pair, want, meaning):
    got, ms = P(text, labels, pair)
    assert got == want and ms == [meaning]


@pytest.mark.parametrize("text,labels", [
    ("Dr. Sharma se miliye", ["B-TITLE.en", "B-NAME.hi", "HI", "HI"]),                 # doctor: the renderer's default
    ("St. Xavier's College mein", ["B-ABBREVIATION.en", "B-NAME.en", "EN", "HI"]),     # saint
    ("order Dt. 12-03-2026 ka", ["EN", "B-ABBREVIATION.en", "B-DATETIME.hi", "HI"]),   # dated
    ("gate se 40m door", ["EN", "HI", "B-MEASURE.hi", "HI"]),                          # metres
    ("train 10:30 baje aayegi", ["EN", "B-DATETIME.hi", "I-DATETIME.hi", "HI"]),         # clock time, no unit
    ("Sorry Aarti, St. Jude's college", ["EN", "B-NAME.hi", "B-ABBREVIATION.en", "EN", "EN"]),
    ("flight 6:30 hrs-க்கு கிளம்பும்", ["EN", "B-DATETIME.ta", "I-DATETIME.ta", "TA"]),      # a time point, not a duration
    ("aapka DD Dt. 12 March ka", ["HI", "B-LETTERS.en", "B-ABBREVIATION.en", "B-DATETIME.hi", "I-DATETIME.hi", "HI"]),
    ("second attempt mein 3/4 aaya", ["EN", "EN", "HI", "B-FRACTION.hi", "HI"]),         # the tagger said fraction
    ("aapka BP 140/90 hai", ["HI", "EN", "B-SCORE.hi", "HI"]),                         # slash scores: the SCORE leaf + relation
    ("test mein score 7/10 aaya", ["EN", "HI", "EN", "B-SCORE.hi~out_of", "HI"]),
    ("rider 12m mein aa jayega", ["EN", "B-MEASURE.hi~minute", "HI", "HI", "HI"]),     # 25m / 5k: MEASURE.glued
    ("Sunday ko 10k steps chalo", ["EN", "HI", "B-CARDINAL.hi", "EN", "HI"]),           # a count, also near a run word
    ("passbook mein Dr entry dekhiye", ["EN", "HI", "EN", "EN", "HI"]),                # D13 only on a tagged word: plain Dr stays
    ("office Park St wali building", ["EN", "B-NAME.en", "HI", "HI", "EN"]),
    ("do min ruko", ["HI", "EN", "HI"]),
    ("passbook mein DR entry dekhiye", ["EN", "HI", "B-LETTERS.en", "EN", "HI"]),      # letters without a dot: the tagger spelled it
])
def test_defaults_untouched(text, labels):
    got, ms = P(text, labels)
    assert got == text and ms == []


def test_tamil_glued_and_duration():
    got, ms = P("statement-ல Drனு போட்டிருக்கு", ["EN", "B-ABBREVIATION.en", "TA"], "ta-en")
    assert got == "statement-ல debitனு போட்டிருக்கு" and ms == ["debit"]
    p = plan(["பயணம்", "1:10", "மணி", "நேரம்", "ஆகும்"], ["TA", "B-DATETIME.ta", "B-DATETIME.ta", "I-DATETIME.ta", "TA"], "ta-en")
    assert p.words == ["பயணம்", "1:10", "ஆகும்"] and p.labels[1] == "B-DATETIME.ta"


def test_src_maps_kept_words_only():
    p = plan(["Sunday", "ko", "10k", "race", "hai"], ["EN", "HI", "B-CARDINAL.hi", "EN", "HI"], "hi-en")
    assert p.src == [0, 1, None, None, 3, 4]


def test_no_edit_is_byte_identical():
    from frontend.renderer.render import render as span_render
    for text, labels in [("aapka order 25 tarikh ko aayega", ["HI", "EN", "B-DATETIME.hi", "I-DATETIME.hi", "HI", "HI"]),
                         ("Dr. Sharma se miliye", ["B-TITLE.en", "B-NAME.hi", "HI", "HI"])]:
        assert render(text, labels, "hi-en") == span_render(text, labels, "hi-en")


@pytest.mark.parametrize("text,labels,pair,says", [
    ("Sunday ko 5k run hai", ["EN", "HI", "B-MONEY.hi", "EN", "HI"], "hi-en", "किलोमीटर"),
    ("passbook mein Dr entry dekhiye", ["EN", "HI", "B-ABBREVIATION.en", "EN", "HI"], "hi-en", "debit"),
    ("kaam mein 2:15 ghante lagenge", ["EN", "HI", "B-DATETIME.hi", "I-DATETIME.hi", "HI"], "hi-en", "पंद्रह"),
])
def test_span_renderer_reads_the_rewrite(text, labels, pair, says):
    out = render(text, labels, pair)
    assert out != text and says in out, out


@pytest.mark.parametrize("text,labels,says", [                                     # why D9 and D12's m / million paths went
    ("aapka BP 140/90 hai", ["HI", "EN", "B-SCORE.hi", "HI"], "बाय"),
    ("match mein team 180/6 par thi", ["EN", "HI", "EN", "B-SCORE.hi~for", "HI", "HI"], "पर"),
    ("rider 12m mein aa jayega", ["EN", "B-MEASURE.hi~minute", "HI", "HI", "HI"], "मिनट"),
])
def test_span_renderer_reads_without_the_planner(text, labels, says):
    out = render(text, labels, "hi-en")
    assert says in out and plan(text.split(), labels, "hi-en").decisions == [], out


# D14 product, model and medicine names: the number becomes ID.en~model (read in English as the name says it); the words stay
@pytest.mark.parametrize("text,labels,pair,span", [
    ("mera Galaxy S23 Ultra garam ho raha hai", ["HI", "EN", "B-ID.en", "EN", "HI", "HI", "HI", "HI"], "hi-en", (2, 4)),      # brand + suffix word
    ("Pixel 8 ka camera accha hai", ["EN", "B-CARDINAL.hi", "HI", "EN", "HI", "HI"], "hi-en", (1, 2)),                        # brand before it
    ("Tab. Crocin 650 subah lijiye", ["B-ABBREVIATION.en", "B-NAME.en", "B-CARDINAL.hi", "HI", "HI"], "hi-en", (2, 3)),      # medicine form word
    ("Airbus A320neo se jaana hai", ["EN", "B-ID.en", "HI", "HI", "HI"], "hi-en", (1, 2)),                                     # glued suffix
    ("என் iPhone 14 Pro வேலை செய்யவில்லை", ["TA", "EN", "B-CARDINAL.ta", "EN", "TA", "TA"], "ta-en", (2, 4)),
])
def test_model_names(text, labels, pair, span):
    p = plan(text.split(), labels, pair)
    i, j = span
    assert p.words == text.split() and [d["meaning"] for d in p.decisions] == ["model"]
    assert p.labels[i:j] == ["B-ID.en~model"] + ["I-ID.en~model"] * (j - i - 1)


@pytest.mark.parametrize("text,labels", [
    ("Paracetamol 10 tablets lijiye", ["EN", "B-CARDINAL.hi", "EN", "HI"]),                       # a count after the name
    ("mera iPhone 2019 mein liya tha", ["HI", "EN", "B-CARDINAL.hi", "HI", "HI", "HI"]),           # a year, no model suffix
    ("I have 2 Pro tips for you", ["EN", "EN", "B-CARDINAL.en", "EN", "EN", "EN", "EN"]),          # no name before it
    ("meri Swift MH12 AB 1234 hai", ["HI", "EN", "B-ID.en", "I-ID.en", "I-ID.en", "HI"]),          # a piece of a vehicle number
    ("Samsung ka 2 saal warranty", ["EN", "HI", "B-CARDINAL.hi", "HI", "EN"]),                      # the brand is not next to it
    ("chawal 6 se 8 kg lijiye", ["HI", "B-RANGE.hi", "I-RANGE.hi", "I-RANGE.hi", "I-RANGE.hi", "HI"]),
])
def test_model_names_untouched(text, labels):
    got, ms = P(text, labels)
    assert got == text and ms == []


@pytest.mark.parametrize("text,labels,pair,says", [
    ("Pixel 8 ka camera accha hai", ["EN", "B-CARDINAL.hi", "HI", "EN", "HI", "HI"], "hi-en", "Pixel eight ka"),
    ("Tab. Crocin 650 காலையில் சாப்பிடுங்க", ["B-ABBREVIATION.en", "B-NAME.en", "B-CARDINAL.ta", "TA", "TA"], "ta-en", "Crocin six fifty"),
])
def test_span_renderer_reads_a_model(text, labels, pair, says):
    out = render(text, labels, pair)
    assert says in out, out
