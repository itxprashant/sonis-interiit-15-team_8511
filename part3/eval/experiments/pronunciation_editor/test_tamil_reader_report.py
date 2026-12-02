from frontend.common.reading.pipeline import detag

from frontend.experiments.pronunciation_editor.tamil_full_frontend import rejoin

from .tamil_reader_report import integer_forms, locate_output, money_forms, verdict


def item(start,end,lang,text):
    return {"start": start,"end": end,"part": [lang,text,False],"kind": lang}


def emitted(items):
    return {"items": items,"plain": detag(rejoin(items))}


def test_uses_the_local_occurrence_and_accepts_alternate_digit_readings():
    raw="00804; 00804."
    out=emitted([item(0,6,"en","zero zero eight zero four;"),item(7,13,"ta","எண்ணூற்று நான்கு.")])
    a={"bounds": [0,5],"digits": "00804","role": "ID"};b={"bounds": [7,12],"digits": "00804","role": "ID"}
    assert verdict(raw,out,a)[0]=="proved"
    assert verdict(raw,out,b)[0]=="opposite_role"
    assert "oh oh eight oh four" in integer_forms("00804")["ID"]
    assert locate_output(raw,out,[7,12])=="எண்ணூற்று நான்கு"


def test_currency_cannot_be_implied_from_an_unrelated_word():
    good=money_forms("2.5","கோடி",25_000_000,1)
    assert "இரண்டரை கோடி ரூபாய்" in good and "rupees two point five crore" in good
    assert "இரண்டரை கோடி" not in good and "இரண்டரை லட்சம் ரூபாய்" not in good
