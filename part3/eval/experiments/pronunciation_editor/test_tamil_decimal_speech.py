from decimal import Decimal

import pytest

from eval.experiments.pronunciation_editor.tamil_decimal_speech import decode_words
from eval.experiments.pronunciation_editor.tamil_reader_report import money_forms
from frontend.common.reading.parse import parse_fact
from frontend.common.reading.readings import canonical
from frontend.common.reading.verbalisers.english import format_decimal


@pytest.mark.parametrize(("surface","expected"),[
    ("ரூ. 2.125 கோடி",21_250_000),("₹2.005 லட்சம்",200_500),
    ("₹1.999 கோடி",19_990_000),("ரூ. 2.499 கோடி",24_990_000),
])
def test_tamil_spoken_scaled_amount_decodes_to_the_written_value(surface,expected):
    got=canonical(parse_fact("AMT",surface),"ta")
    assert decode_words(got)==Decimal(expected)


def test_wrong_half_and_wrong_point_are_not_accepted_alternatives():
    assert "இரண்டரை கோடி ரூபாய்" not in money_forms("2.499","கோடி",24_990_000,1)
    assert "இரண்டு புள்ளி ஒன்று இரண்டு கோடி ரூபாய்" not in money_forms("2.125","கோடி",21_250_000,1)
    assert "இரண்டரை கோடி ரூபாய்" in money_forms("2.5","கோடி",25_000_000,1)


def test_shared_spelling_retains_internal_zero_and_currency_minor_units():
    assert format_decimal(Decimal("0.0001000"))=="0.0001" and format_decimal(1000)=="1000"
    assert canonical(parse_fact("AMT","₹1.999 cr"),"en")=="one point nine nine nine crore rupees"
    assert "नौ नौ नौ" in canonical(parse_fact("AMT","₹1.999 cr"),"hi")
    assert parse_fact("AMT","₹2.05")["paise"]==5
