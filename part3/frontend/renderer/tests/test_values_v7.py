"""The tagger's v7 context values (shared/tags_v7.py) through the whole renderer: SCORE.relation, ORDINAL.obl / date, ID.address,
EMAIL.person, MEASURE.glued, and the reading conventions (vehicle numbers, two-digit years). Each value is read in hi, ta and
en, and the same span with no value keeps today's reading."""
import pytest

from frontend.renderer.render import render

HI_NAMES = {"sneha": "स्नेहा", "iyer": "अय्यर", "priya": "प्रिया"}
TA_NAMES = {"sneha": "ஸ்னேஹா", "iyer": "ஐயர்"}


def read(spec, pair="hi-en", names=None):
    """spec: space separated word§LABEL (the label may carry ~value)"""
    words, labels = zip(*(t.rsplit("§", 1) for t in spec.split()))
    translit = (lambda core, lang: names.get(core, core)) if names is not None else None
    return render(" ".join(words), list(labels), pair, None, translit, v14=False)


@pytest.mark.parametrize("spec,pair,want", [
    # SCORE.relation: the tagger's value replaces the guess from the separator
    ("187/4§B-SCORE.hi~for hai§HI", "hi-en", "एक सौ सत्तासी पर चार hai"),
    ("187/4§B-SCORE.ta~for hai§TA", "ta-en", "நூற்று எண்பத்தேழுக்கு நான்கு hai"),
    ("187/4§B-SCORE.en~for was§EN", "hi-en", "one hundred eighty seven for four was"),
    ("8/10§B-SCORE.hi~out_of hai§HI", "hi-en", "आठ बटा दस hai"),
    ("8/10§B-SCORE.ta~out_of hai§TA", "ta-en", "பத்துக்கு எட்டு hai"),
    ("8/10§B-SCORE.en~out_of was§EN", "hi-en", "eight out of ten was"),
    ("16/9§B-SCORE.hi~by hai§HI", "hi-en", "सोलह बाय नौ hai"),                    # no value: सोलह पर नौ
    ("16/9§B-SCORE.hi hai§HI", "hi-en", "सोलह पर नौ hai"),
    ("16/9§B-SCORE.ta~by hai§TA", "ta-en", "பதினாறு by ஒன்பது hai"),
    ("16/9§B-SCORE.en~by was§EN", "hi-en", "sixteen by nine was"),
    ("265/8§B-SCORE.hi~by hai§HI", "hi-en", "दो सौ पैंसठ बाय आठ hai"),              # the tagger's value is trusted, no 'x/8 is wickets' guess
    ("265/8§B-SCORE.hi hai§HI", "hi-en", "दो सौ पैंसठ पर आठ hai"),
    ("16:9§B-SCORE.hi~ratio hai§HI", "hi-en", "सोलह अनुपात नौ hai"),
    ("16:9§B-SCORE.ta~ratio hai§TA", "ta-en", "பதினாறுக்கு ஒன்பது hai"),
    ("16:9§B-SCORE.en~ratio was§EN", "hi-en", "sixteen to nine was"),
    ("3:2§B-SCORE.hi~versus se§HI", "hi-en", "तीन दो se"),                            # no value: तीन अनुपात दो
    ("3:2§B-SCORE.hi se§HI", "hi-en", "तीन अनुपात दो se"),
    ("3:2§B-SCORE.ta~versus hai§TA", "ta-en", "மூன்று இரண்டு hai"),
    ("3:2§B-SCORE.en~versus was§EN", "hi-en", "three two was"),
    ("130/85§B-SCORE.en by§EN", "hi-en", "one thirty by eighty five by"),           # a blood-pressure shape reads by with no value
    # ORDINAL.obl and ORDINAL.date
    ("10th§B-ORDINAL.hi~obl floor§HI par§HI", "hi-en", "दसवें floor par"),
    ("10th§B-ORDINAL.hi floor§HI hai§HI", "hi-en", "दसवां floor hai"),
    ("1st§B-ORDINAL.hi~obl din§HI", "hi-en", "पहले din"),
    ("4th§B-ORDINAL.hi~obl din§HI", "hi-en", "चौथे din"),
    ("20th§B-ORDINAL.hi~date ko§HI", "hi-en", "बीस तारीख ko"),
    ("20th§B-ORDINAL.hi ko§HI", "hi-en", "बीसवां ko"),
    ("20th§B-ORDINAL.ta~date அன்று§TA", "ta-en", "இருபதாம் தேதி அன்று"),
    ("20th§B-ORDINAL.ta அன்று§TA", "ta-en", "இருபதாவது அன்று"),
    ("20th§B-ORDINAL.en~date ki§EN", "hi-en", "twentieth ki"),
    # ID.address: read in the span's reading language, the numbers in its words
    ("ghar§HI 122/79§B-ID.hi~address par§HI", "hi-en", "ghar एक सौ बाईस बाय उनासी par"),
    ("வீடு§TA 122/79§B-ID.ta~address இல்§TA", "ta-en", "வீடு நூற்று இருபத்திரண்டு by எழுபத்தொன்பது இல்"),
    ("house§EN 122/79§B-ID.en~address par§HI", "hi-en", "house one twenty two by seventy nine par"),
    ("ghar§HI 122/79§B-ID.hi~address par§HI", "ta-en", "ghar one twenty two by seventy nine par"),   # a Hindi span in a Tamil reply is read in English
    ("ghar§HI 122/79§B-ID.hi par§HI", "hi-en", "ghar one twenty two by seventy nine par"),         # no value: a code, in English
    # MEASURE.glued
    ("25m§B-MEASURE.hi~metre mein§HI", "hi-en", "पच्चीस मीटर mein"),                 # no value: पच्चीस मिनट mein
    ("25m§B-MEASURE.hi mein§HI", "hi-en", "पच्चीस मिनट mein"),
    ("25m§B-MEASURE.hi~minute door§HI", "hi-en", "पच्चीस मिनट door"),                 # no value: पच्चीस मीटर door
    ("25§B-MEASURE.hi~minute m§I-MEASURE.hi mein§HI", "hi-en", "पच्चीस मिनट mein"),    # spaced: metres with no value
    ("25§B-MEASURE.hi m§I-MEASURE.hi mein§HI", "hi-en", "पच्चीस मीटर mein"),
    ("25m§B-MEASURE.ta~minute ku§TA", "ta-en", "இருபத்தைந்து நிமிடங்கள் ku"),
    ("25m§B-MEASURE.ta~metre ku§TA", "ta-en", "இருபத்தைந்து மீட்டர் ku"),
    ("25m§B-MEASURE.en~minute later§EN", "hi-en", "twenty five minutes later"),
    ("25m§B-MEASURE.en~metre away§EN", "hi-en", "twenty five metres away"),
    ("5k§B-MEASURE.en~km run§EN", "hi-en", "five kilometres run"),
    ("5§B-MEASURE.en~km k§I-MEASURE.en run§EN", "hi-en", "five kilometres run"),
    ("5k§B-MEASURE.en views§EN", "hi-en", "five thousand views"),                    # no value: a thousand
    ("5§B-MEASURE.en k§I-MEASURE.en views§EN", "hi-en", "five thousand views"),
    ("22k§B-MEASURE.hi~karat gold§EN", "hi-en", "बाईस कैरेट gold"),
    ("22§B-MEASURE.ta~karat k§I-MEASURE.ta தங்கம்§TA", "ta-en", "இருபத்திரண்டு கேரட் தங்கம்"),
    ("22k§B-MEASURE.en~karat gold§EN", "hi-en", "twenty two karat gold"),
    ("22k§B-MEASURE.en gold§EN", "hi-en", "twenty two karat gold"),                    # audit 2 Dec item 12, Member A: a gold word next is karat
    ("2L§B-MEASURE.hi~litre doodh§HI", "hi-en", "दो लीटर doodh"),
    ("2L§B-MEASURE.ta~litre பால்§TA", "ta-en", "இரண்டு லிட்டர் பால்"),
    ("2L§B-MEASURE.en~litre milk§EN", "hi-en", "two litres milk"),
    # conventions: two-digit years, vehicle numbers
    ("batch§HI '26§B-DATETIME.hi mein§HI", "hi-en", "batch छब्बीस mein"),
    ("batch§TA '26§B-DATETIME.ta", "ta-en", "batch இருபத்தாறு"),
    ("batch§EN '26,§B-DATETIME.en", "hi-en", "batch twenty six,"),
    ("Dec§B-DATETIME.hi '26§I-DATETIME.hi mein§HI", "hi-en", "दिसंबर छब्बीस mein"),
    ("Dec§B-DATETIME.en 2026§I-DATETIME.en", "hi-en", "December twenty twenty six"),
    # a code's digits in English digit words (RIME_CODES=en, the default since 30 Nov); every digit one by one after the letters
    ("MH12§B-ID.en AB§I-ID.en 1234§I-ID.en", "hi-en", "M H one two, A B, one two three four"),
    ("UP80§B-ID.en AB§I-ID.en 1234§I-ID.en", "hi-en", "U P eight zero, A B, one two three four"),
    ("MH§B-ID.en 12§I-ID.en AB§I-ID.en 1234§I-ID.en", "hi-en", "M H, one two, A B, one two three four"),
    ("MH12AB1234§B-ID.en", "hi-en", "M H one two A B one two three four"),
])
def test_value(spec, pair, want):
    assert read(spec, pair) == want


def test_codes_in_native_digits_is_the_ablation(monkeypatch):
    # RIME_CODES=native: the 29 Nov reading, a code's digits in the reply's own digit words (the rule book's reads_codes;
    # a hand-made plate and phone number); the default (en) says them in English digit words
    assert read("MH12AB1234§B-ID.en", "hi-en") == "M H one two A B one two three four"
    assert read("98765§B-PHONE.en par§HI", "hi-en").startswith("nine eight seven six five")
    monkeypatch.setenv("RIME_CODES", "native")
    assert read("MH12AB1234§B-ID.en", "hi-en") == "M H एक दो A B एक दो तीन चार"
    assert read("98765§B-PHONE.en par§HI", "hi-en").startswith("नौ आठ सात छह पाँच")


def test_email_person_hi():
    # the name pieces of the local part are names (native script), separators and digits keep their reading, the host is never a name
    assert read("sneha.iyer@okaxis§B-EMAIL.en~person par§HI", "hi-en", HI_NAMES) == "स्नेहा dot अय्यर at ok axis par"
    assert read("priya_k@gmail.com§B-EMAIL.en~person par§HI", "hi-en", HI_NAMES) == "प्रिया underscore K at gmail dot com par"
    assert read("priya123@ybl§B-EMAIL.en~person par§HI", "hi-en", HI_NAMES) == "प्रिया one two three at Y B L par"


def test_email_person_ta_and_en_reply():
    assert read("sneha.iyer@okaxis§B-EMAIL.en~person ko§TA", "ta-en", TA_NAMES) == "ஸ்னேஹா dot ஐயர் at ok axis ko"
    assert read("sneha.iyer@okaxis§B-EMAIL.en~person ko§EN", "hi-en", {}) == "sneha dot iyer at ok axis ko"     # no native form: stays Latin


def test_email_host_is_never_a_name():
    names = {"gmail": "जीमेल", "okaxis": "ओकेएक्सिस"}
    assert read("sneha@gmail.com§B-EMAIL.en~person par§HI", "hi-en", names) == "sneha at gmail dot com par"


@pytest.mark.parametrize("spec", ["sneha.iyer@okaxis§B-EMAIL.en par§HI", "sneha.iyer@okaxis§B-EMAIL.en~default par§HI"])
def test_email_without_value_is_unchanged(spec):
    assert read(spec, "hi-en", HI_NAMES) == "sneha dot iyer at ok axis par"
