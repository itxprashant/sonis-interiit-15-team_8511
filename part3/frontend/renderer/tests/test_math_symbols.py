"""Unicode math symbols and fractions the renderer reads as words (comparisons ≥ ≤ ≠ and ÷, superscript units, vulgar fractions,
the fraction slash). Hindi and Tamil say a comparison after the number (अठारह या उससे ज़्यादा), English before it
(``table("comparison")`` of each language, rules/<code>/language.star)."""
import pytest

from frontend.renderer.render import render


def read(spec, pair="hi-en"):
    """spec: space separated word§LABEL"""
    words, labels = zip(*(t.rsplit("§", 1) for t in spec.split()))
    return render(" ".join(words), list(labels), pair, None, None)


N, M, I, MO = "B-CARDINAL.hi", "B-MEASURE.hi", "I-MEASURE.hi", "B-MONEY.hi"
NT, MT, IT = "B-CARDINAL.ta", "B-MEASURE.ta", "I-MEASURE.ta"
NE, ME, IE = "B-CARDINAL.en", "B-MEASURE.en", "I-MEASURE.en"


@pytest.mark.parametrize("spec,pair,want", [
    # comparisons: hi and ta after the number, en before it
    (f"umar§HI ≥§HI 18§{N} honi§HI chahiye§HI", "hi-en", "umar अठारह या उससे ज़्यादा honi chahiye"),
    (f"EMI§EN ≤§EN ₹5,000§{MO}", "hi-en", "EMI पाँच हज़ार रुपये या उससे कम"),
    (f"balance§EN ≠§EN 0§{N}", "hi-en", "balance शून्य के बराबर नहीं"),
    (f"umar§HI ≥§HI 18§{M} saal§{I} hona§HI chahiye§HI", "hi-en", "umar अठारह साल या उससे ज़्यादा hona chahiye"),
    (f"umar§HI ≥18§{N} hai§HI", "hi-en", "umar अठारह या उससे ज़्यादा hai"),
    (f"umar§HI ≥§HI 18,§{N}", "hi-en", "umar अठारह या उससे ज़्यादा,"),
    (f"வயது§TA ≥§TA 18§{NT}", "ta-en", "வயது பதினெட்டு அல்லது அதற்கு மேல்"),
    (f"வயது§TA ≤§TA 18§{NT}", "ta-en", "வயது பதினெட்டு அல்லது அதற்குக் குறைவு"),
    (f"பணம்§TA ≠§TA 0§{NT}", "ta-en", "பணம் பூஜ்யம் அல்ல"),
    (f"age§EN ≥§EN 18§{NE} years§EN", "en", "age greater than or equal to eighteen years"),
    ("fee§EN ≤§EN ₹5,000§B-MONEY.en" , "en", "fee less than or equal to five thousand rupees"),
    (f"x§EN ≠§EN 0§{NE}", "en", "x not equal to zero"),
    # a comparison with no number after it is said where it stands
    ("a§EN ≥§EN b§EN", "hi-en", "a greater than or equal to b"),
    (f"100§{N} ÷§HI 4§{N} =§HI 25§{N}", "hi-en", "एक सौ भाग चार बराबर है पच्चीस"),
    (f"100§{NT} ÷§TA 4§{NT}", "ta-en", "நூறு வகுத்தல் நான்கு"),
    (f"100§{NE} ÷§EN 4§{NE}", "en", "one hundred divided by four"),
    # superscript units
    (f"area§EN 1200§{M} ft²§{I} hai§HI", "hi-en", "area एक हज़ार दो सौ वर्ग फ़ुट hai"),
    (f"12§{M} m²§{I}", "hi-en", "बारह वर्ग मीटर"),
    (f"12§{M} cm²§{I}", "hi-en", "बारह वर्ग सेंटीमीटर"),
    (f"2§{M} km²§{I}", "hi-en", "दो वर्ग किलोमीटर"),
    (f"3§{M} m³§{I}", "hi-en", "तीन घन मीटर"),
    (f"1200§{MT} ft²§{IT}", "ta-en", "ஆயிரத்து இருநூறு சதுர அடி"),
    (f"12§{MT} m²§{IT}", "ta-en", "பன்னிரண்டு சதுர மீட்டர்"),
    (f"1200§{ME} ft²§{IE}", "en", "one thousand two hundred square feet"),
    # vulgar fractions, glued mixed fractions, the fraction slash
    (f"1⅓§{M} ghante§{I}", "hi-en", "एक और एक तिहाई घंटे"),
    ("1¾§B-FRACTION.hi", "hi-en", "पौने दो"),
    ("⅕§B-FRACTION.hi", "hi-en", "एक बटा पाँच"),
    ("⅜§B-FRACTION.ta", "ta-en", "எட்டில் மூன்று"),
    ("⅓§B-FRACTION.en", "en", "one third"),
    ("⅔§B-FRACTION.en", "en", "two thirds"),
    ("1⅓§B-FRACTION.en", "en", "one and one third"),
    ("1¼§B-FRACTION.en", "en", "one and a quarter"),
    ("⅞§B-FRACTION.en", "en", "seven eighths"),
    (f"3⁄4§{MT} கப்§{IT}", "ta-en", "முக்கால் கப்"),
    ("3∕4§B-FRACTION.hi", "hi-en", "तीन चौथाई"),
    # unchanged
    ("½§B-FRACTION.hi", "hi-en", "आधा"),
    ("¼§B-FRACTION.hi", "hi-en", "एक चौथाई"),
    ("¾§B-FRACTION.ta", "ta-en", "முக்கால்"),
    ("1½§B-FRACTION.hi", "hi-en", "डेढ़"),
    ("2¼§B-FRACTION.hi", "hi-en", "सवा दो"),
    ("½§B-FRACTION.en", "en", "half"),
    (f"20§{M} °C§{I}", "hi-en", "बीस डिग्री सेल्सियस"),
    ("5-7§B-RANGE.hi", "hi-en", "पाँच से सात"),
    ("5–7§B-RANGE.hi", "hi-en", "पाँच से सात"),
    (f"a§EN ≈§EN 5§{N}", "hi-en", "a ≈ पाँच"),
])
def test_math_symbols(spec, pair, want):
    assert read(spec, pair) == want


def test_spaced_mixed_vulgar_fraction():
    from frontend.planner import render
    assert render("2 ½ kg chawal", ["B-MEASURE.hi", "I-MEASURE.hi", "I-MEASURE.hi", "HI"], "hi-en", None, None).startswith("ढाई किलो")
    assert "½" not in render("2 ½ கிலோ", ["B-MEASURE.ta", "I-MEASURE.ta", "I-MEASURE.ta"], "ta-en", None, None)
