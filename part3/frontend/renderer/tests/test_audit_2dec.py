"""Golden tests for the fixes of the 2 Dec audit of the shipped hi-en / ta-en path (renderer rules, engine, planner, sanitizer, fallback choices; LOGBOOK 2026-12-02 "Audit fixes").
Each row: the reply, its gold labels (one per word), the pair, the spoken text. Read through the shipped planner + span renderer
with the rules alone (RIME_SENSE=0)."""
import pytest

from frontend.planner import render


@pytest.fixture(autouse=True)
def _rules_only(monkeypatch):
    monkeypatch.setenv("RIME_SENSE", "0")


CASES = [
    ('0.00005', 'B-CARDINAL.ta', 'ta-en', 'பூஜ்யம் புள்ளி பூஜ்யம் பூஜ்யம் பூஜ்யம் பூஜ்யம் ஐந்து'),
    ('14:30 hrs', 'B-MEASURE.ta I-MEASURE.ta', 'ta-en', 'பதினான்கு மணி நேரம் முப்பது நிமிடம்'),
    ('10004/12', 'B-ID.hi~address', 'hi-en', 'एक शून्य शून्य शून्य चार, एक दो'),
    ('Flat 14/7', 'EN B-ID.en~address', 'hi-en', 'Flat fourteen by seven'),
    ('5 * 3 = 15 hota hai.', 'B-CARDINAL.hi HI B-CARDINAL.hi HI B-CARDINAL.hi HI HI', 'hi-en', 'पाँच गुणा तीन बराबर है पंद्रह hota hai।'),
    ('₹131.1205', 'B-MONEY.hi', 'hi-en', 'एक सौ इकतीस दशमलव एक दो शून्य पाँच रुपये'),
    ('₹131.1205', 'B-MONEY.en', 'hi-en', 'one hundred thirty one point one two zero five rupees'),
    ('₹131.1205', 'B-MONEY.ta', 'ta-en', 'நூற்று முப்பத்தொன்று புள்ளி ஒன்று இரண்டு பூஜ்யம் ஐந்து ரூபாய்'),
    ('$10.005', 'B-MONEY.hi', 'hi-en', 'दस दशमलव शून्य शून्य पाँच डॉलर'),
    ('₹10.50', 'B-MONEY.hi', 'hi-en', 'दस रुपये पचास पैसे'),
    ('500 try karo', 'B-MONEY.hi HI HI', 'hi-en', 'पाँच सौ रुपये try karo'),
    ('500 TRY', 'B-MONEY.en I-MONEY.en', 'hi-en', 'five hundred Turkish lira'),
    ('₹500 रुका हुआ है', 'B-MONEY.hi HI HI HI', 'hi-en', 'पाँच सौ रुपये रुका हुआ है'),
    ('₹500 sarkari fee hai', 'B-MONEY.hi HI EN HI', 'hi-en', 'पाँच सौ रुपये sarkari fee hai'),
    ("₹500 won't work", 'B-MONEY.en EN EN', 'hi-en', "five hundred rupees won't work"),
    ('₹500 ரூம் வாடகை', 'B-MONEY.ta TA TA', 'ta-en', 'ஐந்நூறு ரூபாய் ரூம் வாடகை'),
    ('500 rupaye', 'B-MONEY.hi I-MONEY.hi', 'hi-en', 'पाँच सौ रुपये'),
    ('50 cents', 'B-MONEY.ta I-MONEY.ta', 'ta-en', 'ஐம்பது சென்ட்'),
    ('₹1', 'B-MONEY.ta', 'ta-en', 'ஒரு ரூபாய்'),
    ('$1.50', 'B-MONEY.ta', 'ta-en', 'ஒரு டாலர் ஐம்பது சென்ட்'),
    ('₹0.50', 'B-MONEY.hi', 'hi-en', 'पचास पैसे'),
    ('₹0.50', 'B-MONEY.ta', 'ta-en', 'ஐம்பது பைசா'),
    ('SGD 497', 'B-LETTERS.en B-MONEY.en', 'hi-en', 'S G D four hundred ninety seven'),
    ('₹-500/-', 'B-MONEY.hi', 'hi-en', 'माइनस पाँच सौ रुपये'),
    ('- ₹500', 'B-MONEY.hi I-MONEY.hi', 'hi-en', 'माइनस पाँच सौ रुपये'),
    ('>₹50,000 மேல போனா', 'B-MONEY.ta TA TA', 'ta-en', 'ஐம்பதாயிரம் ரூபாய்க்கு மேல போனா'),
    ('>10 kg எடை', 'B-MEASURE.ta I-MEASURE.ta TA', 'ta-en', 'பத்து கிலோக்கு மேல் எடை'),
    ('4K TV le lo', 'B-MEASURE.hi EN HI HI', 'hi-en', 'चार K TV le lo'),
    ('20m during call', 'B-MEASURE.en EN EN', 'hi-en', 'twenty minutes during call'),
    ('5 min agent se baat', 'B-MEASURE.en I-MEASURE.en EN HI HI', 'hi-en', 'five minutes agent se baat'),
    ('00:45 மணிக்கு', 'B-DATETIME.ta I-DATETIME.ta', 'ta-en', 'இரவு பன்னிரண்டு நாற்பத்தைந்து மணிக்கு'),
    ('पौने 1 बजे', 'B-DATETIME.hi I-DATETIME.hi I-DATETIME.hi', 'hi-en', 'पौने एक बजे'),
    ('17OCT26 தேதிக்குள்ள', 'B-DATETIME.en TA', 'ta-en', 'seventeenth October twenty twenty six தேதிக்குள்ள'),
    ('15 Nov तारीख तक', 'B-DATETIME.hi I-DATETIME.hi I-DATETIME.hi HI', 'hi-en', 'पंद्रह नवंबर तारीख तक'),
    ('23/06/2027 தேதி 2:50 மணிக்கு', 'B-DATETIME.ta I-DATETIME.ta I-DATETIME.ta I-DATETIME.ta', 'ta-en', 'இரண்டாயிரத்து இருபத்தேழு ஜூன் இருபத்துமூன்றாம் தேதி இரண்டு ஐம்பது மணிக்கு'),
    ('ஜூன் 13-ஆம் தேதி', 'B-DATETIME.ta I-DATETIME.ta I-DATETIME.ta', 'ta-en', 'ஜூன் பதின்மூன்றாம் தேதி'),
    ('9-12 மணி', 'B-RANGE.ta I-RANGE.ta', 'ta-en', 'ஒன்பது முதல் பன்னிரண்டு மணி வரை'),
    ('5-லிருந்து 7 மணிக்கு technician', 'B-RANGE.ta I-RANGE.ta I-RANGE.ta TA', 'ta-en', 'ஐந்து முதல் ஏழு மணிக்கு technician'),
    ('2000ஆம் ஆண்டு', 'B-DATETIME.ta TA', 'ta-en', 'இரண்டாயிரமாம் ஆண்டு'),
    ('1000th', 'B-ORDINAL.ta', 'ta-en', 'ஆயிரமாவது'),
    ('2000s', 'B-DATETIME.ta', 'ta-en', 'இரண்டாயிரங்கள்'),
    ('FY 1999-00', 'B-DATETIME.en I-DATETIME.en', 'hi-en', 'nineteen ninety nine to two thousand'),
    ('FY 2000-01', 'B-DATETIME.en I-DATETIME.en', 'hi-en', 'two thousand to two thousand one'),
    ('FY 2024-25', 'B-DATETIME.en I-DATETIME.en', 'hi-en', 'twenty twenty four twenty five'),
    ('2004-2005', 'B-RANGE.ta', 'ta-en', 'இரண்டாயிரத்து நான்கு முதல் இரண்டாயிரத்து ஐந்து'),
    ('20:45 IST', 'B-DATETIME.en I-DATETIME.en', 'hi-en', 'twenty forty five I S T'),
    ('-5 to -2 °C', 'B-RANGE.hi I-RANGE.hi I-RANGE.hi I-RANGE.hi', 'hi-en', 'माइनस पाँच से माइनस दो डिग्री सेल्सियस'),
    ('24th date-க்குள்ள', 'B-DATETIME.ta I-DATETIME.ta', 'ta-en', 'இருபத்துநான்காம் தேதி date க்குள்ள'),
    ('Aapka ticket #TKT8841 confirm', 'HI HI B-ID.en HI', 'hi-en', 'Aapka ticket number T K T eight eight four one confirm'),
    ('E-KYC complete karo', 'B-LETTERS.en EN HI', 'hi-en', 'E K Y C complete karo'),
    ('பி.ப. 3 மணிக்கு', 'B-SHORT.ta B-DATETIME.ta I-DATETIME.ta', 'ta-en', 'பிற்பகல் மூன்று மணிக்கு'),
    ('MEENA.K@OKICICI pe bhejo', 'B-EMAIL.en HI HI', 'hi-en', 'meena dot K at ok I C I C I pe bhejo'),
    ('Aapka Dr. शर्मा se appointment hai', 'HI B-TITLE.en B-NAME.hi HI EN HI', 'hi-en', 'Aapka Doctor शर्मा se appointment hai'),
    ('St. ஜோசப் college', 'B-SHORT.en B-NAME.ta EN', 'ta-en', 'Saint ஜோசப் college'),
    ('Address hai MG St. Mumbai', 'HI HI EN B-SHORT.en EN', 'hi-en', 'Address hai MG Street Mumbai'),
    ('Lake View Dr kal', 'EN EN B-SHORT.en HI', 'hi-en', 'Lake View Drive kal'),
    ('10-15 km jaana hai', 'HI EN HI HI', 'hi-en', 'दस से पंद्रह किलोमीटर jaana hai'),
    # item 14 (re-applied, Member A): a period word written on the second end is said
    ('கடை காலை 10 மணி முதல் மதியம் 1 மணி வரை', 'TA TA B-RANGE.ta I-RANGE.ta I-RANGE.ta I-RANGE.ta I-RANGE.ta I-RANGE.ta I-RANGE.ta', 'ta-en', 'கடை காலை பத்து மணி முதல் மதியம் ஒரு மணி வரை'),
    ('दुकान सुबह 10 से दोपहर 2 बजे तक खुली है', 'HI HI B-RANGE.hi I-RANGE.hi I-RANGE.hi I-RANGE.hi I-RANGE.hi HI HI HI', 'hi-en', 'दुकान सुबह दस बजे से दोपहर दो बजे तक खुली है'),
    # item 12 karat half (re-applied, Member A): a gold word next to 22K
    ('22K gold chain', 'B-MEASURE.en EN EN', 'hi-en', 'twenty two karat gold chain'),
    ('22k सोना', 'B-MEASURE.hi HI', 'hi-en', 'बाईस कैरेट सोना'),
    ('22K தங்கம்', 'B-MEASURE.ta TA', 'ta-en', 'இருபத்திரண்டு கேரட் தங்கம்'),
    # planner (D7, D12, D13, D14)
    ('0:15 hrs', 'B-MEASURE.ta I-MEASURE.ta', 'ta-en', 'பதினைந்து நிமிடங்கள்'),
    ('0:15 hrs', 'B-MEASURE.hi I-MEASURE.hi', 'hi-en', 'पंद्रह मिनट'),
    ('1:10 மணி நேரம் ஆகும்', 'B-DATETIME.ta I-DATETIME.ta I-DATETIME.ta TA', 'ta-en', 'ஒரு மணி பத்து நிமிடம் ஆகும்'),
    ('Hello Dr. kaise ho', 'EN B-TITLE.en HI HI', 'hi-en', 'Hello Doctor kaise ho'),
    ('AAP St. Jude se baat kariye', 'HI B-SHORT.en B-NAME.en HI HI HI', 'hi-en', 'AAP Saint Jude se baat kariye'),
    ('Samsung 3 din mein dega', 'EN B-CARDINAL.hi HI HI HI', 'hi-en', 'Samsung तीन din mein dega'),
    ('iPhone 15 order karo', 'EN B-CARDINAL.en EN HI', 'hi-en', 'iPhone fifteen order karo'),
    ('5k log run mein aaye', 'B-MEASURE.hi HI EN HI HI', 'hi-en', 'पाँच हज़ार log run mein aaye'),
    ('5k log run mein aaye', 'HI HI EN HI HI', 'hi-en', 'पाँच हज़ार log run mein aaye'),
]


@pytest.mark.parametrize("raw,labels,pair,want", CASES)
def test_audit_2dec(raw, labels, pair, want):
    assert render(raw, labels.split(), pair, None, None) == want


@pytest.mark.parametrize("text,want", [
    ("இன்னும் ~ ஒரு மணி நேரம் ஆகும்.", "இன்னும் ~ ஒரு மணி நேரம் ஆகும்."),     # a lone ~ is "about" (WC-63)
    ("5 * 3 = 15 hota hai.", "5 * 3 = 15 hota hai."),                          # * between two numbers is times
    ("Note * yeh zaroori hai", "Note yeh zaroori hai"),                        # a stray * still goes
])
def test_sanitizer_keeps_words(text, want):
    from frontend.common.sanitize import sanitize
    assert sanitize(text) == want


def test_fallback_choices_offer_the_open_readings():
    from frontend.fallback.choices import letters_options, options
    req = lambda s, tag, pair="hi-en": {"words": s.split(), "start": 0, "end": len(s.split()), "tag": tag, "pair": pair, "reason": "parse"}
    assert "twenty minutes" in options(req("20m", "MEASURE"))
    assert "five kilometres" in options(req("5k", "MEASURE"))
    assert "January twenty twenty five" in options(req("Jan 25", "DATETIME"))
    assert "seventeen fourteen to eighteen" in options(req("17:14-18", "RANGE"))
    assert letters_options("B-") == ["B negative"]
