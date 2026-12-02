"""Time ranges with one AM/PM, a joiner word between two times or dates, and a range tagged DATETIME (the span the DATETIME grammar
failed on was spelled letter by letter by the baseline)."""
import pytest

from frontend.renderer.render import baseline_reading, render


def read(spec, pair="hi-en"):
    """spec: space separated word§LABEL"""
    words, labels = zip(*(t.rsplit("§", 1) for t in spec.split()))
    return render(" ".join(words), list(labels), pair, None, None)


R, RI = "B-RANGE.hi", "I-RANGE.hi"
RT, RTI = "B-RANGE.ta", "I-RANGE.ta"
D, DI = "B-DATETIME.hi", "I-DATETIME.hi"
DT, DTI = "B-DATETIME.ta", "I-DATETIME.ta"
DE, DEI = "B-DATETIME.en", "I-DATETIME.en"


@pytest.mark.parametrize("spec,pair,want", [
    # 1. the shared AM/PM: the first time takes the period that keeps it before the second
    (f"10-2§{R} PM§{RI}", "hi-en", "सुबह दस बजे से दोपहर दो बजे तक"),
    (f"11-1§{R} PM§{RI}", "hi-en", "सुबह ग्यारह बजे से दोपहर एक बजे तक"),
    (f"9-1§{R} pm§{RI}", "hi-en", "सुबह नौ बजे से दोपहर एक बजे तक"),
    (f"10-2§{RT} PM§{RTI}", "ta-en", "காலை பத்து மணி முதல் மதியம் இரண்டு மணி வரை"),
    (f"11-1§{RT} PM§{RTI}", "ta-en", "காலை பதினொரு மணி முதல் மதியம் ஒரு மணி வரை"),
    # unchanged: the first time is before the second already
    (f"7-9§{R} PM§{RI}", "hi-en", "शाम सात बजे से रात नौ बजे तक"),
    (f"4-7§{R} PM§{RI}", "hi-en", "शाम चार से सात बजे तक"),
    (f"7-9§{RT} PM§{RTI}", "ta-en", "மாலை ஏழு மணி முதல் இரவு ஒன்பது மணி வரை"),
    (f"10§{R} बजे§{RI} से§{RI} 2§{RI} बजे§{RI}", "hi-en", "दस से दो बजे तक"),
    # 2. the joiner word between two times or dates is said
    (f"10§{D} बजे§{DI} और§{DI} 2§{DI} बजे§{DI}", "hi-en", "दस बजे और दो बजे"),
    (f"10§{D} बजे§{DI} aur§{DI} 2§{DI} बजे§{DI}", "hi-en", "दस बजे और दो बजे"),
    (f"10§{DT} மணி§{DTI} மற்றும்§{DTI} 2§{DTI} மணி§{DTI}", "ta-en", "பத்து மணி மற்றும் இரண்டு மணி"),
    (f"15§{DT} Nov§{DTI} மற்றும்§{DTI} 20§{DTI} Nov§{DTI}", "ta-en", "நவம்பர் பதினைந்து மற்றும் நவம்பர் இருபது"),
    (f"15§{DE} Nov§{DEI} and§{DEI} 20§{DEI} Nov§{DEI}", "hi-en", "fifteenth November and twentieth November"),
    (f"10§{D} बजे§{DI} और§{DI} 2§{DI} बजे§{DI} और§{DI} 5§{DI} बजे§{DI}", "hi-en", "दस बजे और दो बजे और पाँच बजे"),
    # unchanged: no joiner, a range joiner is not kept as a joiner
    (f"15§{D} Nov§{DI} 4:30§{DI} बजे§{DI}", "hi-en", "पंद्रह नवंबर साढ़े चार बजे"),
    (f"15§{D} Nov§{DI} से§{DI} 20§{DI} Nov§{DI}", "hi-en", "पंद्रह से बीस नवंबर"),
    # 3. a range tagged DATETIME is read as a range, a date with a word inside is read as a date and a time
    (f"10§{DE} AM§{DEI} to§{DEI} 2§{DEI} PM§{DEI}", "hi-en", "ten A M to two P M"),
    (f"10§{DT} AM§{DTI} to§{DTI} 2§{DTI} PM§{DTI}", "ta-en", "காலை பத்து மணி முதல் மதியம் இரண்டு மணி வரை"),
    (f"15§{D} Nov§{DI} को§{DI} 4:30§{DI} बजे§{DI}", "hi-en", "पंद्रह नवंबर को साढ़े चार बजे"),
])
def test_reading(spec, pair, want):
    assert read(spec, pair) == want


def test_baseline_keeps_words():
    assert baseline_reading("to Nov me") == "to Nov me"
    assert baseline_reading("10 AM to 2 pm") == "10 A M to 2 P M"        # am / pm are said as letters, like the DATETIME reader
    assert baseline_reading("NASA") == "N A S A"                       # capitals that are no word are still spelled
    assert baseline_reading("qg") == "Q G"
