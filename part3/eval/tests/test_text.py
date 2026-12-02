"""eval.scoring.text.appears_in: spelling folds equate the SAME words only (positives), and never a different value (negatives)."""
import pytest

from eval.scoring import text as T
from eval.scoring.text import appears_in, contained, fold_words, norm


@pytest.fixture
def conventions():
    T.CONVENTIONS = True
    yield
    T.CONVENTIONS = False

SAME = [   # (reading, text): one set of words, spelled two ways
    ("இரண்டாயிரத்து இருபத்தி நான்கு", "இரண்டாயிரத்து இருபத்துநான்கு"),            # 2024: spaced / fused tens
    ("இரண்டாயிரத்து இருபத்தி ஆறு", "இரண்டாயிரத்து இருபத்தாறு"),                  # 2026: vowel sandhi
    ("ஐம்பத்து ஒன்று நிமிடம்", "ஐம்பத்தொன்று நிமிடம்"),
    ("ஐம்பத்து இரண்டாயிரத்து நானூற்று இரண்டு", "ஐம்பத்திரண்டாயிரத்து நானூற்று இரண்டு"),
    ("தொண்ணூற்று ஒன்பது ரூபாய்", "தொண்ணூற்றொன்பது ரூபாய்"),
    ("நூற்று பதினைந்து", "நூற்றுப் பதினைந்து"),                                  # sandhi consonant
    ("ஆயிரத்து தொள்ளாயிரத்து ஐம்பது", "ஆயிரத்துத் தொள்ளாயிரத்து ஐம்பது"),
    ("ஆயிரம் முதல் ஆயிரத்து ஐநூறு", "ஆயிரம் முதல் ஆயிரத்து ஐந்நூறு"),            # spelling variants
    ("ஐயாயிரம் ரூபாய்", "ஐந்தாயிரம் ரூபாய்"), ("நாலரை மணிக்கு", "நான்கரை மணிக்கு"),
    ("பத்து முதல் பதிமூன்று", "பத்து முதல் பதின்மூன்று"), ("பூஜ்ஜியம்", "பூஜ்யம்"),
    ("ரூபாயிலிருந்து", "ரூபாய்லிருந்து"), ("ரூபாய் லிருந்து", "ரூபாய்லிருந்து"),
    ("छियालीस लाख चवालीस रुपये", "छियालीस लाख चौवालीस रुपये"), ("तीस हज़ार", "तीस हजार"), ("पाँच", "पांच"),
]
SUFFIX = [("दो से तीन days", "दो से तीन daysக்கு"), ("lakh", "lakhs"), ("முக்கால்", "முக்காலுக்கும்")]   # directional: the text word carries a suffix
DIFFERENT = [   # a fold must never equate these
    ("பத்து ஒன்பது", "பத்தொன்பது"),                    # 10 9 vs 19
    ("இருபது ஐந்து", "இருபத்தைந்து"),                    # 20 5 vs 25
    ("முப்பது இரண்டு", "முப்பத்திரண்டு"),
    ("இரண்டாயிரத்து இருபத்தி நான்கு", "இரண்டாயிரத்து இருபத்தாறு"),
    ("ஐந்து", "ஐம்பது"), ("நூறு", "நூற்று"),
    ("six", "sixty"), ("nine", "ninety"), ("seven", "seventeen"), ("four", "fourteen"), ("eight", "eighty"),
    ("चवालीस", "चौंतीस"), ("पाँच", "पचास"),
    ("दो", "दोपहर"), ("दो बजे", "दोपहर बजे"),                      # a Hindi last word is not the start of another word
    ("पाँच बजे", "साढ़े पाँच बजे"),                                  # 5:00 is not 5:30
    ("vikram at oksbi", "vikram at okaxis"), ("meena at upi", "meena at ybl"), ("meena at ok s b i", "meena at ok h d f c bank"),
    ("a m", "p m"), ("nine am", "nine pm"),
]
RANGE_SAME = [   # RANGE facts only (loose=True): connector, clock word, rupee word and unit language are wording
    ("ten a m to four p m", "ten a m se four p m"), ("दो से तीन दिन", "दो से तीन days"), ("दो से तीन दिन", "दो से तीन din"),
    ("ஆயிரம் ரூபாய் முதல் இரண்டாயிரம் ரூபாய் வரை", "ஆயிரம் ரூபாய் முதல் இரண்டாயிரம் ரூபாய் amount"),
    ("ஐந்து முதல் ஏழு நாட்கள்", "ஐந்துலிருந்து ஏழு daysக்கு"), ("ஐநூறு ரூபாய் முதல் தொள்ளாயிரம் ரூபாய்", "ஐந்நூறு முதல் தொள்ளாயிரம் ரூபாய்"),
    ("सुबह ग्यारह से दोपहर एक बजे तक", "सुबह ग्यारह बजे से दोपहर एक बजे"), ("nine to eighteen hours", "nine to eighteen hrs"),
]
RANGE_DIFFERENT = [
    ("five to nine hours", "five to nine days"), ("five to nine hours", "five o clock to nine"),       # the clock misreading is caught by the unit
    ("ग्यारह बजे से दो बजे", "सुबह ग्यारह बजे से दोपहर एक बजे"), ("ten a m to two p m", "ten a m to three p m"),
    ("ten a m to two p m", "two p m to ten a m"),
]   # not covered, by design: "rupees" vs "dollars" after a range (the rupee word is wording in a RANGE; another currency word still has to match)


@pytest.mark.parametrize("reading,text", SAME)
def test_same_words(reading, text):
    assert appears_in(reading, text) and appears_in(text, reading)


UPI = [("meena at ok s b i", "meena at oksbi"), ("meena at o k s b i", "meena at ok s b i"), ("kavya at ok axis", "kavya at okaxis"),
       ("sneha at u p i", "sneha at upi"), ("rahul at o k h d f c bank", "rahul at ok h d f c bank"), ("a at y b l", "a at ybl")]


@pytest.mark.parametrize("reading,text", UPI)
def test_upi_handles_are_one_handle(conventions, reading, text):
    assert appears_in(reading, text) and appears_in(text, reading)


@pytest.mark.parametrize("reading,text", RANGE_SAME)
def test_range_wording_is_free(conventions, reading, text):
    assert appears_in(reading, text, loose=True)


@pytest.mark.parametrize("reading,text", RANGE_DIFFERENT)
def test_range_values_are_not(conventions, reading, text):
    assert not appears_in(reading, text, loose=True)


def test_am_pm_spacing(conventions):
    assert appears_in("nine am to six pm", "nine a m to six p m") and appears_in("nine a m", "nine am")


@pytest.mark.parametrize("reading,text", SUFFIX)
def test_suffix_fuses_onto_the_text_word(reading, text):
    assert appears_in(reading, text)


@pytest.mark.parametrize("reading,text", DIFFERENT)
def test_different_values(reading, text):
    assert not appears_in(reading, text)


def test_folds_are_idempotent_and_symmetric():
    for a, b in SAME:
        fa, fb = fold_words(norm(a).split()), fold_words(norm(b).split())
        assert fold_words(fa) == fa and fold_words(fb) == fb


def test_a_modifier_belongs_to_the_span_before_it():
    """"half G B", "डेढ़ gigabytes": the modifier is the fraction span's, the unit is its own span"""
    assert appears_in("G B", "pack half G B ka") and appears_in("gigabytes", "डेढ़ gigabytes data") and appears_in("किलो", "डेढ़ किलो")
    assert not appears_in("पाँच बजे", "साढ़े पाँच बजे") and not appears_in("तीन लाख", "सवा तीन लाख")


def test_contained_is_word_level():
    assert contained("five thousand", "five thousand rupees")
    assert contained("eight", "eighth attempt")                     # a forbidden word elsewhere in the reply is exempted by an accepted one containing it
    assert contained("இருபத்தி ஆறு", "இருபத்தாறு ரூபாய்")


# ---- the rules: "Script, spelling, spacing and punctuation do not matter"; digits "in either language"; Appendix C allows English in Indian script
SAME_SCRIPT = [("five hundred rupees", "फाइव हंड्रेड रुपीज़"), ("X X X X four five two one", "एक्स एक्स एक्स एक्स फोर फाइव टू वन"), ("a b c dot com", "ए बी सी डॉट com"),
               ("one lakh rupees", "वन लाख रुपए"), ("எக்ஸ் ஒன்பது", "X ஒன்பது"), ("nine eight seven", "நைன் எய்ட் செவன்"), ("பத்து ரூபாய்", "பத்து ரூபா"),
               ("दो सौ रुपये", "दो सौ रुपए"), ("S M S", "SMS"), ("P N R", "पी एन आर"), ("sixteen G B RAM", "sixteen G B ram")]
DIFFERENT_SCRIPT = [("five hundred rupees", "फोर हंड्रेड रुपीज़"), ("X Y", "एक्स जेड"), ("nine eight", "நைன் செவன்"), ("b", "p"), ("d", "t"), ("S M S", "S M T"),
                    ("twenty five", "ट्वेंटी फोर"), ("दो", "दोपहर"), ("eight", "at")]


@pytest.mark.parametrize("reading,text", SAME_SCRIPT)
def test_script_and_spacing_do_not_matter(reading, text):
    assert appears_in(reading, text)


@pytest.mark.parametrize("reading,text", DIFFERENT_SCRIPT)
def test_a_different_word_stays_different(reading, text):
    assert not appears_in(reading, text)


def test_tamil_letter_stands_for_either_english_one():
    assert appears_in("b d", "பி டி") and appears_in("p t", "பி டி") and appears_in("பி", "b") and not appears_in("b", "டி")


def test_digits_in_either_language_only_for_codes():
    assert appears_in("four five two zero", "चार पांच दो ज़ीरो", digits="id") and appears_in("नौ आठ", "nine eight", digits="id")
    assert appears_in("ஒன்பது எட்டு", "nine எட்டு", digits="id")
    assert not appears_in("four five two zero", "चार पांच दो एक", digits="id")
    assert not appears_in("five hundred", "पांच hundred")                # an amount is not digit by digit


def test_hindi_et_is_eight_in_a_code_and_at_in_an_address():
    assert appears_in("nine eight", "नाइन एट", digits="id") and appears_in("rahul at ybl", "rahul एट ybl", digits="email")
    assert appears_in("rahul at the rate ybl", "rahul एट द रेट ybl")


@pytest.mark.parametrize(("en", "spellings"), [("thirty", "திர்டி தர்ட்டி थிர்டி"), ("forty", "ஃபோர்டி ஃபார்ட்டி போர்டி ஃபார்டி"),
                                                ("hundred", "ஹண்ட்ரெட் ஹன்ட்ரெட் ஹண்ட्रட்")])
def test_every_tamil_spelling_of_thirty_forty_hundred_folds(en, spellings):
    # these were listed twice in one dict literal, so the first list was dropped (found by ruff F601, 1 Dec)
    for w in spellings.split():
        assert appears_in(f"eight {en} five", f"எய்ட் {w} ஃபைவ்"), w


def test_more_spellings_of_the_same_word():
    assert appears_in("seven november", "सेवेन नोवेम्बर")
    assert appears_in("three point two five lakh rupees", "three point two five lac rupees")
    assert appears_in("zero eight zero", "शून्य आठ झीरो", digits="id")


def test_a_name_in_an_address_in_any_script():
    r = "meena at the rate gmail dot com"
    for said in ("मीना एट द रेट जीमेल डॉट कॉम", "மீனா at the rate gmail dot com"):
        assert appears_in(r, said, digits="email"), said
    assert not appears_in(r, "रीना एट द रेट जीमेल डॉट कॉम", digits="email")
    assert not appears_in("meena one at the rate gmail dot com", "मीना टू एट द रेट जीमेल डॉट कॉम", digits="email")
    assert not appears_in("meena", "मीना")                        # outside an address the sound rule does not apply


def test_to_and_two_share_a_spelling():
    assert appears_in("Monday to Friday", "मंडे टू फ्राइडे")
    assert appears_in("ten to thirteen", "டென் டு தேர்ட்டீன்")
    assert appears_in("two lakh", "टू लाख")
    assert not appears_in("Monday to Friday", "Monday two Friday")


def test_a_tamil_ending_on_the_last_digit():
    assert appears_in("two one zero", "டூ ஒன் ஜீரோவில்", digits="id")
    assert not appears_in("two one zero", "டூ ஒன் ஃபைவ்வில்", digits="id")


def test_an_address_in_tamil_script():
    assert appears_in("meena dot k at gmail dot com", "மீனா டாட் கே அட் ஜிமெயில் டாட் காம்க்கு", digits="email")


def test_appendix_b_id_rules():
    from eval.scoring.text import appears_in as a
    assert a("R J three six T M two two six three", "आर जे थर्टी सिक्स टी एम टू टू सिक्स थ्री", digits="id")     # natural groups of two
    assert a("eight four three zero six zero three", "एट फोर थ्री जीरो सिक्स डैश जीरो थ्री", digits="id")        # a spoken hyphen is a character read
    assert a("R E G seven seven", "आर ई जी हाइफन सात सात", digits="id")                                      # जी is G too
    assert not a("eight eight four one", "eight thousand eight hundred forty one", digits="id")               # a number is not its digits
    assert not a("three six", "thirty seven", digits="id")
    assert not a("three zero", "thirty one", digits="id")


def test_appendix_b_at_the_rate():
    from eval.scoring.text import appears_in as a
    assert a("nine two at y b l", "नाइन टू एट द रेट वाई बी एल", digits="email")
    assert a("meena at u p i", "मीना एट यूपीआई", digits="email")
    assert not a("meena at u p i", "मीना एट जीमेल", digits="email")


def test_day_as_ordinal_or_cardinal():
    from eval.scoring.text import appears_in as a
    from eval.scoring.text import cardinal_days as d
    assert a(d("twelve november"), d("ट्वेल्थ नोवेंबर"))
    assert a(d("twenty one september"), d("ट्वेंटी फर्स्ट सेप्टेंबर"))
    assert not a(d("eleven november"), d("ट्वेल्थ नोवेंबर"))
    assert d("सेकंड इंस्टॉलमेंट") == "सेकंड इंस्टॉलमेंट"                                                          # not beside a month: stays a word


def test_currency_before_or_after():
    from eval.scoring.text import appears_in as a
    from eval.scoring.text import currency_moved as m
    assert m("ஐந்நூறு ரூபாய்") == "ரூபாய் ஐந்நூறு" and m("rupees two lakh") == "two lakh rupees" and m("two lakh") is None
    assert a(m("one hundred rupees"), "rupee one hundred") and not a(m("one hundred rupees"), "dollars one hundred")


def test_hindi_ordinal_day():
    from eval.scoring.text import appears_in as a
    from eval.scoring.text import cardinal_days as d
    assert a(d("सत्रह दिसंबर"), d("सत्रहवीं दिसंबर")) and a(d("तीन मार्च"), d("तीसरे मार्च"))
    assert not a(d("सत्रह दिसंबर"), d("अठारहवीं दिसंबर"))
    assert d("तीसवां साल") == "तीसवां साल"


def test_digit_words_in_other_scripts():
    from eval.scoring.text import appears_in as a
    assert a("seven five nine", "செவென் फைவ் नைன்", digits="id") and not a("seven five nine", "செவென் फைவ் எட்டு", digits="id")
