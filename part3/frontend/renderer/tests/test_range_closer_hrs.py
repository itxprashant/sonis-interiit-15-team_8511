"""Two end-term fixes. (1) A time range closes with तक / வரை unless the reply already closes or frames it right after the span
(तक, के बीच, के दौरान, இடையே, வரை, வரைக்கும், மணிக்குள்); a बजे written after the span is not said twice. (2) A clock written `hh:mm hrs`
that the tagger called DATETIME stays a clock (D7 makes it a length of time only next to a wait / total / delay cue); an untagged `h:mm`
is never a length of time."""
import pytest

from frontend.planner import render as prender
from frontend.renderer.render import render


def spec(s):
    words, labels = zip(*(t.rsplit("§", 1) for t in s.split()))
    return " ".join(words), list(labels)


def both(s, pair):
    raw, labels = spec(s)
    return render(raw, labels, pair, None, None), prender(raw, labels, pair, None, None)


def planned(s, pair):
    raw, labels = spec(s)
    return prender(raw, labels, pair, None, None)


R, RI = "B-RANGE.hi", "I-RANGE.hi"
D, DI = "B-DATETIME.hi", "I-DATETIME.hi"
DT, DTI = "B-DATETIME.ta", "I-DATETIME.ta"


@pytest.mark.parametrize("s,pair,want", [
    # --- hi-en targets: no तक before के बीच / के दौरान, one तक, one बजे
    (f"2§{R} से§{RI} 5§{RI} बजे§{RI} के§HI बीच§HI", "hi-en", "दो से पाँच बजे के बीच"),
    (f"2§{R} से§{RI} 5§{RI} बजे§{RI} के§HI दौरान§HI", "hi-en", "दो से पाँच बजे के दौरान"),
    (f"3§{D} pm§{DI} से§{DI} 5§{DI} pm§{DI} ke§HI beech§HI", "hi-en", "दोपहर तीन बजे से शाम पाँच बजे ke beech"),
    (f"3§{D} pm§{DI} से§{DI} 5§{DI} pm§{DI} ke§HI dauran§HI", "hi-en", "दोपहर तीन बजे से शाम पाँच बजे ke dauran"),
    (f"रात§HI 10§{R} से§{RI} सुबह§{RI} 6§{RI} बजे§HI तक§HI", "hi-en", "रात दस बजे से सुबह छह बजे तक"),   # audit 2 Dec item 14, Member A
    (f"रात§HI 10§{D} से§{DI} सुबह§{DI} 6§{DI} बजे§HI तक§HI", "hi-en", "रात दस बजे से सुबह छह बजे तक"),   # audit 2 Dec item 14, Member A
    (f"रात§HI 10§{R} से§{RI} सुबह§{RI} 6§{RI} बजे§{RI} तक§HI", "hi-en", "रात दस बजे से सुबह छह बजे तक"),   # audit 2 Dec item 14, Member A
    # --- hi-en controls: the तक is still added when nothing closes the range, and an explicit one is kept once
    (f"3§{D} pm§{DI} से§{DI} 5§{DI} pm§{DI}", "hi-en", "दोपहर तीन बजे से शाम पाँच बजे तक"),
    (f"2§{R} से§{RI} 5§{RI} बजे§{RI}", "hi-en", "दो से पाँच बजे तक"),
    (f"2§{R} से§{RI} 5§{RI} बजे§{RI} तक§HI", "hi-en", "दो से पाँच बजे तक"),
    (f"3§{D} pm§{DI} से§{DI} 5§{DI} pm§{DI} तक§HI", "hi-en", "दोपहर तीन बजे से शाम पाँच बजे तक"),
    # --- ta-en targets: no வரை before இடையே, once before வரை / வரைக்கும் / மணிக்குள்
    (f"மாலை§TA 4§{DT} மணி§{DTI} முதல்§{DTI} இரவு§{DTI} 7§{DTI} மணி§{DTI} இடையே§TA", "ta-en", "மாலை நான்கு மணி முதல் இரவு ஏழு மணி இடையே"),   # audit 2 Dec item 14, Member A
    (f"மாலை§TA 4§{DT} மணி§{DTI} முதல்§{DTI} இரவு§{DTI} 7§{DTI} மணி§{DTI} இடையில்§TA", "ta-en", "மாலை நான்கு மணி முதல் இரவு ஏழு மணி இடையில்"),   # audit 2 Dec item 14, Member A
    (f"மாலை§TA 4§{DT} மணி§{DTI} முதல்§{DTI} இரவு§{DTI} 7§{DTI} மணி§{DTI} வரைக்கும்§TA", "ta-en", "மாலை நான்கு மணி முதல் இரவு ஏழு மணி வரைக்கும்"),   # audit 2 Dec item 14, Member A
    (f"மாலை§TA 4§{DT} மணி§{DTI} முதல்§{DTI} இரவு§{DTI} 7§{DTI} மணிக்குள்§{DTI}", "ta-en", "மாலை நான்கு மணி முதல் இரவு ஏழு மணிக்குள்"),   # audit 2 Dec item 14, Member A
    (f"3§{DT} முதல்§{DTI} 5§{DTI} pm§{DTI} இடையே§TA", "ta-en", "மதியம் மூன்று மணி முதல் மாலை ஐந்து மணி இடையே"),
    # --- ta-en controls
    (f"3§{DT} முதல்§{DTI} 5§{DTI} pm§{DTI}", "ta-en", "மதியம் மூன்று மணி முதல் மாலை ஐந்து மணி வரை"),
    (f"மாலை§TA 4§{DT} மணி§{DTI} முதல்§{DTI} இரவு§{DTI} 7§{DTI} மணி§{DTI} வரை§TA", "ta-en", "மாலை நான்கு மணி முதல் இரவு ஏழு மணி வரை"),   # audit 2 Dec item 14, Member A
])
def test_range_closer(s, pair, want):
    renderer_alone, with_planner = both(s, pair)
    assert renderer_alone == want and with_planner == want


# ---------------------------------------------------------------------------------------------------------- hh:mm hrs
@pytest.mark.parametrize("s,pair,want", [
    # a clock the tagger tagged DATETIME stays a clock (no cue of a length of time)
    (f"PNR§HI 06:50§{D} hrs§{DI} fare§HI", "hi-en", "PNR छह बजकर पचास मिनट fare"),
    (f"पहुंचेंगे§HI 2:30§{D} hrs§{DI} ke§HI andar§HI", "hi-en", "पहुंचेंगे ढाई बजे ke andar"),
    (f"slot§HI 8:15§{D} hrs§{DI} pe§HI", "hi-en", "slot सवा आठ बजे pe"),
    (f"slot§HI 16:30§{D} hrs§{DI} pe§HI", "hi-en", "slot शाम साढ़े चार बजे pe"),
    (f"boarding§TA 6:45§{DT} hrs-க்கு§{DTI}", "ta-en", "boarding ஆறு மணி நாற்பத்தைந்து நிமிடத்துக்கு"),
    # controls: a wait / total / delay cue keeps the length of time, a MEASURE tag is still a length of time
    (f"Wait§EN time§EN 1:30§{D} hrs§{DI} rahega§HI", "hi-en", "Wait time एक घंटे तीस मिनट rahega"),
    (f"total§EN 1:30§{D} hrs§{DI} ka§HI time§HI lagega§HI", "hi-en", "total एक घंटे तीस मिनट ka time lagega"),
    ("aap§HI 2:15§B-MEASURE.hi ghante§I-MEASURE.hi ruko§HI", "hi-en", "aap दो घंटे पंद्रह मिनट ruko"),
    (f"procedure§TA 1:30§{DT} hrs§{DTI} ஆகும்§TA", "ta-en", "procedure ஒரு மணி நேரம் முப்பது நிமிடங்கள் ஆகும்"),
    # an untagged h:mm is a clock reading, never a length of time; a ratio and a minutes:seconds stay as they were
    ("meeting§HI 4:30§HI ko§HI", "hi-en", "meeting साढ़े चार बजे ko"),
    ("kal§HI 4:30§HI baje§HI", "hi-en", "kal साढ़े चार बजे"),
    ("meeting§TA 4:30§TA மணிக்கு§TA", "ta-en", "meeting நான்கரை மணிக்கு"),
    ("ratio§HI 16:9§HI", "hi-en", "ratio सोलह: नौ"),
    ("aap§HI 4:30§HI mins§HI", "hi-en", "aap चार मिनट तीस सेकंड"),
])
def test_clock_hrs(s, pair, want):
    assert planned(s, pair) == want


@pytest.mark.parametrize("s,pair", [
    (f"PNR§HI 06:50§{D} hrs§{DI} fare§HI", "hi-en"),
    (f"पहुंचेंगे§HI 2:30§{D} hrs§{DI} ke§HI andar§HI", "hi-en"),
])
def test_clock_hrs_is_not_a_duration(s, pair):
    out = planned(s, pair)
    assert "घंटे" not in out and "hour" not in out
