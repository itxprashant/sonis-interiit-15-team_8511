"""End-term renderer fixes (docs/plans/endterm_tagger_renderer_fixes.md): R1 fraction amounts with kitchen units, R2 Devanagari
unit abbreviations, R3 LETTERS stay letters, R7 a RANGE whose joiner is not a range word."""
import pytest

from frontend.renderer.render import render


def read(spec, pair="hi-en"):
    """spec: space separated word§LABEL"""
    words, labels = zip(*(t.rsplit("§", 1) for t in spec.split()))
    return render(" ".join(words), list(labels), pair, None, None)


M = "B-MEASURE.hi"
I = "I-MEASURE.hi"
MT, IT = "B-MEASURE.ta", "I-MEASURE.ta"


@pytest.mark.parametrize("spec,pair,want", [
    # R1: a fraction amount with a kitchen unit
    (f"कटोरी§HI में§HI 1/4§{M} कप§{I} दूध§HI डालीं।§HI", "hi-en", "कटोरी में एक चौथाई कप दूध डालीं।"),
    (f"add§EN 1/4§{M} cup§{I} milk§EN", "hi-en", "add एक चौथाई कप milk"),
    (f"दूध§HI 6§{M} 1/2§{I} कप§{I} चाहिए§HI", "hi-en", "दूध साढ़े छह कप चाहिए"),
    (f"2/3§{M} cup§{I} चीनी§HI", "hi-en", "दो तिहाई कप चीनी"),
    (f"1/2§{M} चम्मच§{I} नमक§HI", "hi-en", "आधा चम्मच नमक"),
    (f"1/4§{MT} கப்§{IT} தண்ணீர்§TA", "ta-en", "கால் கப் தண்ணீர்"),
    (f"3§{MT} 1/2§{IT} கப்§{IT} சர்க்கரை§TA", "ta-en", "மூன்றரை கப் சர்க்கரை"),
    (f"2§{MT} 1/2§{IT} cup§{IT} sugar§TA", "ta-en", "இரண்டரை கப் sugar"),
    # an unknown unit word after a fraction: still a fraction, the word as written
    (f"दूध§HI 1/4§{M} डिब्बा§{I}", "hi-en", "दूध एक चौथाई डिब्बा"),
    (f"3§{MT} 1/2§{IT} டப்பா§{IT}", "ta-en", "மூன்றரை டப்பா"),
    (f"1/4§{M} zzword§{I}", "hi-en", "एक चौथाई zzword"),
    # unchanged: the fraction alone, a whole-number amount with the new units
    ("1/4§B-FRACTION.hi कप§HI", "hi-en", "एक चौथाई कप"),
    (f"2§{M} कप§{I} चाय§HI", "hi-en", "दो कप चाय"),
    (f"3§{M} glass§{I} पानी§HI", "hi-en", "तीन गिलास पानी"),
    # R2: Devanagari abbreviations are expanded
    (f"रिपोर्ट§HI में§HI 33§{M} किमी§{I} लिखल§HI बा।§HI", "hi-en", "रिपोर्ट में तैंतीस किलोमीटर लिखल बा।"),
    (f"33§{M} km§{I}", "hi-en", "तैंतीस किलोमीटर"),
    (f"5§{M} सेमी§{I}", "hi-en", "पाँच सेंटीमीटर"),
    (f"7§{M} मिमी§{I}", "hi-en", "सात मिलीमीटर"),
    (f"250§{M} मिली§{I}", "hi-en", "दो सौ पचास मिलीलीटर"),
    (f"5§{M} किग्रा§{I}", "hi-en", "पाँच किलो"),
    (f"500§{M} ग्रा§{I}", "hi-en", "पाँच सौ ग्राम"),
    (f"50§{M} मिग्रा§{I}", "hi-en", "पचास मिलीग्राम"),
    (f"33§{M} किलोमीटर§{I}", "hi-en", "तैंतीस किलोमीटर"),                       # a full Devanagari word is still as written
    # R3: letters stay letters
    ("ई§HI CBSE§B-LETTERS.en के§HI कार्ड§HI ह।§HI", "hi-en", "ई C B S E के कार्ड ह।"),
    ("இது§TA CBSE§B-LETTERS.en கார்டு§TA", "ta-en", "இது C B S E கார்டு"),
    ("ई§HI UPSC§B-LETTERS.en पास§HI", "hi-en", "ई U P S C पास"),
    ("ई§HI OTP§B-LETTERS.en आया§HI", "hi-en", "ई O T P आया"),
    ("STATEMENT§B-LETTERS.en भेजा§HI", "hi-en", "statement भेजा"),                     # shouted English words stay as before
    # R7: a RANGE whose joiner is no range word is read as its parts
    ("20§B-RANGE.hi आ§I-RANGE.hi 6.7§I-RANGE.hi लीटर§I-RANGE.hi", "hi-en", "बीस आ छह दशमलव सात लीटर"),
    ("20§B-RANGE.hi और§I-RANGE.hi 30§I-RANGE.hi किलो§I-RANGE.hi", "hi-en", "बीस और तीस किलो"),
    ("20§B-RANGE.hi and§I-RANGE.hi 30§I-RANGE.hi kg§I-RANGE.hi", "hi-en", "बीस and तीस किलो"),
    ("20§B-RANGE.ta மற்றும்§I-RANGE.ta 30§I-RANGE.ta லிட்டர்§I-RANGE.ta", "ta-en", "இருபது மற்றும் முப்பது லிட்டர்"),
    ("₹20§B-RANGE.hi आ§I-RANGE.hi ₹30§I-RANGE.hi", "hi-en", "बीस रुपये आ तीस रुपये"),
    ("5§B-RANGE.hi आ§I-RANGE.hi 6§I-RANGE.hi", "hi-en", "पाँच आ छह"),
    ("20§B-RANGE.hi से§I-RANGE.hi 30§I-RANGE.hi लीटर§I-RANGE.hi", "hi-en", "बीस से तीस लीटर"),   # a real joiner is unchanged
])
def test_endterm(spec, pair, want):
    assert read(spec, pair) == want
