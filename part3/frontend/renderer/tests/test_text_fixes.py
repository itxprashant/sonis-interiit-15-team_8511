"""Text fixes of the 30 Nov bug list: Tamil sandhi only on the renderer's own stems, the full stop after a dotted unit or
abbreviation, and 'Ms.' read as 'Miz'."""
import pytest

from frontend.common.reading.verbalisers.tamil import apply_sandhi
from frontend.planner import render as prender
from frontend.renderer.render import render


def read(spec, pair="hi-en", planner=False):
    """spec: space separated word§LABEL"""
    words, labels = zip(*(t.rsplit("§", 1) for t in spec.split()))
    return (prender if planner else render)(" ".join(words), list(labels), pair, None, None)


M, I = "B-MEASURE.hi", "I-MEASURE.hi"
MT, IT = "B-MEASURE.ta", "I-MEASURE.ta"


# ---------------------------------------------------------------------------------------------- 1. Tamil sandhi
@pytest.mark.parametrize("word", ["டைம்ல", "ரூம்க்கு", "டீம்ஓட", "புல்", "டீம்ஆ", "ஃபுல்லு"])
def test_sandhi_leaves_words_as_written(word):
    assert apply_sandhi(word) == word
    assert read(word + "§TA வா§TA", "ta-en") == word + " வா"


@pytest.mark.parametrize("glued,want", [
    ("நிமிடம்க்கு", "நிமிடத்துக்கு"), ("நிமிடம்ல", "நிமிடத்துல"), ("பூஜ்யம்ஓட", "பூஜ்யத்தோட"),
    ("இருபது நிமிடம்க்குள்ள", "இருபது நிமிடத்துக்குள்ள"), ("ஐந்துஓட", "ஐந்தோட"), ("ஒன்றுஐ", "ஒன்றை"), ("ஆயிரம்ஆ", "ஆயிரமா"),
])
def test_sandhi_joins_renderer_stems(glued, want):
    assert apply_sandhi(glued) == want


def test_sandhi_in_a_reading():
    assert read(f"10§{MT} நிமிடம்க்கு§{IT} வா§TA", "ta-en") == "பத்து நிமிடத்துக்கு வா"
    assert read(f"டைம்ல§TA 10§{MT} நிமிடம்க்கு§{IT}", "ta-en") == "டைம்ல பத்து நிமிடத்துக்கு"


# ------------------------------------------------------------------------ 2. full stop after a dotted unit / abbreviation
@pytest.mark.parametrize("spec,pair,want", [
    # a dotted unit is read as the unit; the dot is the full stop when a sentence starts after it
    (f"10§{M} mins.§{I} Never§EN mind§EN", "hi-en", "दस मिनट। Never mind"),
    (f"5§{M} kms.§{I} Then§EN go§EN", "hi-en", "पाँच किलोमीटर। Then go"),
    (f"1200§{M} sq.ft.§{I} Great§EN", "hi-en", "एक हज़ार दो सौ स्क्वायर फीट। Great"),
    (f"2§{M} hrs.§{I} Okay§EN", "hi-en", "दो घंटे। Okay"),
    (f"30§{M} secs.§{I} Okay§EN", "hi-en", "तीस सेकंड। Okay"),
    (f"10§{M} mins.§{I}", "hi-en", "दस मिनट।"),                                   # end of text
    (f"10§{M} mins.§{I} आप§HI आराम§HI करें§HI", "hi-en", "दस मिनट। आप आराम करें"),    # a native sentence start
    (f"10§{MT} mins.§{IT} Never§EN mind§EN", "ta-en", "பத்து நிமிடங்கள். Never mind"),
    (f"10§{MT} mins.§{IT} வாங்க§TA", "ta-en", "பத்து நிமிடங்கள். வாங்க"),
    # an abbreviation of the plain words
    ("Govt.§EN Hello§EN there§EN", "hi-en", "Government. Hello there"),
    ("ask§EN the§EN Govt.§EN", "hi-en", "ask the Government."),
    ("Pvt.§EN Ltd.§EN Next§EN", "hi-en", "Private Limited. Next"),
    ("Govt.§EN Hello§EN", "ta-en", "Government. Hello"),
    (f"5§{M} cr.§{I} Hello§EN", "hi-en", "पाँच करोड़। Hello"),
    (f"rate§EN 8%§{M} p.a.§{I} Next§EN", "hi-en", "rate आठ प्रतिशत सालाना। Next"),
    ("shaam§EN 5§B-DATETIME.hi p.m.§I-DATETIME.hi Okay§EN", "hi-en", "shaam पाँच बजे। Okay"),
    # controls: the dot inside a sentence stays quiet
    (f"10§{M} mins.§{I} ke§HI baad§HI", "hi-en", "दस मिनट ke baad"),
    (f"10§{M} mins.§{I} के§HI बाद§HI", "hi-en", "दस मिनट के बाद"),
    (f"10§{M} mins.§{I} then§EN go§EN", "hi-en", "दस मिनट then go"),
    ("Govt.§EN ne§HI kaha§HI", "hi-en", "Government ne kaha"),
    ("Pvt.§EN Ltd.§EN ने§HI कहा§HI", "hi-en", "Private Limited ने कहा"),
    (f"8%§{M} p.a.§{I} ke§HI liye§HI", "hi-en", "आठ प्रतिशत सालाना ke liye"),
    ("Pvt.§EN Ltd.§EN", "hi-en", "Private Limited."),
    (f"10§{M} mins§{I} Never§EN", "hi-en", "दस मिनट Never"),                    # no dot, no stop
    (f"10§{M} mins.§{I} वाले§HI", "hi-en", "दस मिनट वाले"),
])
def test_abbreviation_dot(spec, pair, want):
    assert read(spec, pair) == want


def test_abbreviation_dot_through_the_planner():
    assert read(f"10§{M} mins.§{I} Never§EN mind§EN", planner=True) == "दस मिनट। Never mind"
    assert read("Govt.§EN Hello§EN there§EN", planner=True) == "Government. Hello there"


# ------------------------------------------------------------------------------------------------------- 3. Ms.
@pytest.mark.parametrize("spec,pair,want", [
    ("Ms.§B-TITLE Rao§B-NAME आए§HI", "hi-en", "Miz Rao आए"),
    ("Ms.§EN Zainab§EN Khan§EN 9:15§B-DATETIME.hi tak§HI", "hi-en", "Miz Zainab Khan सवा नौ बजे tak"),
    ("Ms.§B-TITLE Nandhini§B-NAME வந்தாங்க§TA", "ta-en", "Miz Nandhini வந்தாங்க"),
    ("Ms.§EN Divya§EN வரணும்§TA", "ta-en", "Miz Divya வரணும்"),
    # controls: the other titles are unchanged
    ("Mrs.§EN Rao§EN आए§HI", "hi-en", "Missus Rao आए"),
    ("Prof.§EN Rao§EN आए§HI", "hi-en", "Professor Rao आए"),
    ("Mr.§EN Balaji§EN வந்தாங்க§TA", "ta-en", "Mister Balaji வந்தாங்க"),
])
def test_ms(spec, pair, want):
    assert read(spec, pair) == want


# ------------------------------------------------------------------- 4. a case ending glued onto a short form, said once
# the SHORT resolver re-read the raw word and put its ending back, and the span put its own copy on too (1 Dec, phase-4 bench:
# "Department லல"); dev-R had "transaction க்குக்கு". A trailing comma doubled with it; a Latin ending (-ko) was not split.
@pytest.mark.parametrize("spec,pair,want", [
    ("உங்க§TA file§EN Dept.-ல§B-SHORT.en இருக்கு.§TA", "ta-en", "உங்க file Department ல இருக்கு."),
    ("Form§EN Govt.-க்கு§B-SHORT.en அனுப்பிட்டோம்.§TA", "ta-en", "Form Government க்கு அனுப்பிட்டோம்."),
    ("Form§EN Govt.-க்கு,§B-SHORT.en அனுப்பிட்டோம்.§TA", "ta-en", "Form Government க்கு, அனுப்பிட்டோம்."),
    ("Form§EN Govtக்கு§B-SHORT.en அனுப்பிட்டோம்.§TA", "ta-en", "Form Government க்கு அனுப்பிட்டோம்."),
    ("Aapka§HI form§EN Govt.-ko§B-SHORT.en bheja.§HI", "hi-en", "Aapka form Government ko bheja।"),
    ("Aapka§HI form§EN Govt.-को§B-SHORT.en bheja.§HI", "hi-en", "Aapka form Government को bheja।"),
    # controls: no ending, and a form the planner reads (St.), are unchanged
    ("Form§EN Govt.§B-SHORT.en அனுப்பிட்டோம்.§TA", "ta-en", "Form Government அனுப்பிட்டோம்."),
    ("Anna§EN Salai§EN St.-ல§B-SHORT.en இருக்கு.§TA", "ta-en", "Anna Salai Street ல இருக்கு."),
])
def test_short_form_ending_once(spec, pair, want):
    assert read(spec, pair) == want
