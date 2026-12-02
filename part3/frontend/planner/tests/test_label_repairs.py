"""Planner D15-D18 (label repairs, docs/plans/endterm_tagger_renderer_fixes.md R4-R6): each decision with target and contrast cases,
and what the span renderer then says."""
import pytest

from frontend.planner import plan, render


def P(text, labels, pair="hi-en"):
    p = plan(text.split(), labels, pair)
    return p.labels, [d["decision"] for d in p.decisions]


def R(text, labels, pair="hi-en"):
    return render(text, labels, pair, None, None)


# ---- D15 mixed fraction ----
def test_d15_mixed_fraction():
    labs, ds = P("3 1/2 kilo chawal", ["B-CARDINAL.hi", "B-FRACTION.hi", "EN", "HI"])
    assert labs[:2] == ["B-FRACTION.hi", "I-FRACTION.hi"] and ds == ["D15"]
    assert R("3 1/2 kilo aaya", ["B-CARDINAL.hi", "B-FRACTION.hi", "EN", "HI"]).startswith("साढ़े तीन")
    assert "आधा" not in R("3 1/2 aaya", ["B-CARDINAL.hi", "B-FRACTION.hi", "HI"])


@pytest.mark.parametrize("text,labels", [
    ("5 5/2 aaya", ["B-CARDINAL.hi", "B-FRACTION.hi", "HI"]),            # improper
    ("3, 1/2 aaya", ["B-CARDINAL.hi", "B-FRACTION.hi", "HI"]),           # a list: punctuation between
    ("3 aur 1/2 aaya", ["B-CARDINAL.hi", "HI", "B-FRACTION.hi", "HI"]),  # a word between
    ("3 1/2 aaya", ["B-FRACTION.hi", "I-FRACTION.hi", "HI"]),            # already one span
    ("2 4/4 aaya", ["B-CARDINAL.hi", "B-FRACTION.hi", "HI"]),            # a = b
])
def test_d15_untouched(text, labels):
    assert P(text, labels)[1] == []


# ---- D16 Bhojpuri function words ----
def test_d16_bhojpuri_function_word_is_plain():
    labs, ds = P("रउआ कहाँ जाइब", ["B-NAME.hi", "B-NAME.hi", "HI"])
    assert labs == ["HI", "HI", "HI"] and ds == ["D16", "D16"]
    labs, ds = P("सुनील बा आइल", ["B-NAME.hi", "I-NAME.hi", "B-NAME.hi"])
    assert labs == ["B-NAME.hi", "HI", "HI"] and ds == ["D16", "D16"]
    labs, _ = P("राम आ श्याम", ["B-NAME.hi", "I-NAME.hi", "I-NAME.hi"])            # a piece left behind starts its own span
    assert labs == ["B-NAME.hi", "HI", "B-NAME.hi"]


@pytest.mark.parametrize("text,labels", [
    ("आशा जी आईं", ["B-NAME.hi", "HI", "HI"]),                        # a name stays a name
    ("किरण से मिलिए", ["B-NAME.hi", "HI", "HI"]),
    ("Asha ko bataiye", ["B-NAME.en", "HI", "HI"]),
    ("रउआ कहाँ बानी", ["HI", "HI", "HI"]),                              # already plain
])
def test_d16_untouched(text, labels):
    assert P(text, labels)[1] == []


# ---- D17 head count ----
@pytest.mark.parametrize("text,labels,pair,want", [
    ("गाँव में 12000 लोग रहते हैं", ["HI", "HI", "B-ID.hi", "HI", "HI", "HI"], "hi-en", "B-CARDINAL.hi"),
    ("कुल 45000 आए", ["HI", "B-ID.hi", "HI"], "hi-en", "B-CARDINAL.hi"),
    ("about 5000 students joined", ["EN", "B-ID.en", "EN", "EN"], "hi-en", "B-CARDINAL.en"),
    ("total 20000 votes", ["EN", "B-ID.en", "EN"], "hi-en", "B-CARDINAL.en"),
    ("அங்கே 15000 பேர் வந்தாங்க", ["TA", "B-ID.ta", "TA", "TA"], "ta-en", "B-CARDINAL.ta"),
    ("மொத்தம் 30000 இருக்கு", ["TA", "B-ID.ta", "TA"], "ta-en", "B-CARDINAL.ta"),
])
def test_d17_count(text, labels, pair, want):
    labs, ds = P(text, labels, pair)
    assert ds == ["D17"] and want in labs


@pytest.mark.parametrize("text,labels", [
    ("order 76729 ready hai", ["EN", "B-ID.hi", "EN", "HI"]),
    ("OTP 58656 hai", ["EN", "B-ID.hi", "HI"]),
    ("order 76729 ke 12000 log", ["EN", "B-ID.hi", "HI", "B-ID.hi", "HI"]),   # a cue within 3 words before
    ("PIN 12345 लोग", ["EN", "B-ID.hi", "HI"]),                                # cue before wins
    ("code 0123 log", ["EN", "B-ID.hi", "HI"]),
    ("ID 12345 hai", ["EN", "B-ID.hi", "HI"]),
    ("12345 hai aapka", ["B-ID.hi", "HI", "HI"]),                              # no count noun, no total word
    ("ref AB1234 log", ["EN", "B-ID.hi", "HI"]),                               # letters
    ("total 1800 rupees ka", ["EN", "B-ID.hi", "EN", "HI"]),                  # a total before money
    ("kul 123456 log", ["HI", "B-ID.hi", "HI"]),                               # six digits
])
def test_d17_untouched(text, labels):
    assert not any(d == "D17" for d in P(text, labels)[1])


# ---- D18 dotted clock ----
@pytest.mark.parametrize("text,labels,pair", [
    ("train 2.45 baje aayegi", ["EN", "B-CARDINAL.hi", "HI", "HI"], "hi-en"),
    ("आज 2.45 बजे आना", ["HI", "B-CARDINAL.hi", "HI", "HI"], "hi-en"),
    ("meeting 4.30 PM ko hai", ["EN", "B-CARDINAL.hi", "EN", "HI", "HI"], "hi-en"),
    ("सुबह 6.15 उठना", ["HI", "B-CARDINAL.hi", "HI"], "hi-en"),
    ("shaam 7.05 ko", ["HI", "B-CARDINAL.hi", "HI"], "hi-en"),
    ("timing 10.30 se 12.45", ["EN", "B-CARDINAL.hi", "HI", "B-CARDINAL.hi"], "hi-en"),
    ("2.45 se 4.30 khula hai", ["B-CARDINAL.hi", "HI", "B-CARDINAL.hi", "HI", "HI"], "hi-en"),
    ("காலை 9.30 க்கு வாங்க", ["TA", "B-CARDINAL.ta", "TA", "TA"], "ta-en"),
])
def test_d18_clock(text, labels, pair):
    labs, ds = P(text, labels, pair)
    assert "D18" in ds and "B-DATETIME" in " ".join(labs)


def test_d18_reading():
    out = R("train 2.45 baje aayegi", ["EN", "B-CARDINAL.hi", "HI", "HI"])
    assert "पौने तीन" in out and "दशमलव" not in out
    assert "दशमलव" not in R("2.45 se 4.30 khula hai", ["B-CARDINAL.hi", "HI", "B-CARDINAL.hi", "HI", "HI"])


@pytest.mark.parametrize("text,labels", [
    ("price ₹2.45 hai", ["EN", "B-MONEY.hi", "HI"]),
    ("weight 2.45 kg hai", ["EN", "B-CARDINAL.hi", "EN", "HI"]),
    ("2.45 lakh baje", ["B-CARDINAL.hi", "HI", "HI"]),                      # a unit wins over the cue
    ("Rs 2.45 baje", ["EN", "B-CARDINAL.hi", "HI"]),
    ("rating 4.5 hai", ["EN", "B-CARDINAL.hi", "HI"]),
    ("score 2.45 aaya", ["EN", "B-CARDINAL.hi", "HI"]),                       # no cue
    ("2.75 baje", ["B-CARDINAL.hi", "HI"]),  # minutes > 59
])
def test_d18_untouched(text, labels):
    ds = P(text, labels)[1]
    assert "D18" not in ds


# ---- D14 cue: a NAME read in English before the number (NAME = any proper noun, plan #9) ----
@pytest.mark.parametrize("text, labels", [
    ("Dolo 650 subah lijiye", ["B-NAME.en", "B-CARDINAL.hi", "HI", "HI"]),
    ("Pantop 40 khali pet lena hai", ["B-NAME.en", "B-CARDINAL.hi", "HI", "HI", "HI", "HI"]),
])
def test_d14_name_before(text, labels):
    new, decisions = P(text, labels)
    assert "D14" in decisions and new[1].startswith("B-ID.en~model")


@pytest.mark.parametrize("text, labels", [
    ("Rahul 25 saal ka hai", ["B-NAME.hi", "B-CARDINAL.hi", "HI", "HI", "HI"]),       # a person read in Hindi: no cue
    ("Dolo 10 tablets lijiye", ["B-NAME.en", "B-CARDINAL.hi", "EN", "HI"]),           # a count after the name
])
def test_d14_name_before_untouched(text, labels):
    assert "D14" not in P(text, labels)[1]


# ---- D19-D25 shape repairs (1 Dec): a label the words cannot have ----
@pytest.mark.parametrize("text,labels,pair,dec,says", [
    ("Max. data use karna hai", ["B-NAME.en", "EN", "EN", "HI", "HI"], "hi-en", "D19", "Maximum data"),
    ("Supdt. ke saath hai", ["B-NAME.en", "HI", "HI", "HI"], "hi-en", "D19", "Superintendent"),
    ("Vill. office jaiye", ["B-NAME.en", "EN", "HI"], "hi-en", "D19", "Village office"),
    ("Dr. ne bola", ["B-NAME.en", "HI", "HI"], "hi-en", "D19", "Doctor ne"),
    ("Dr. Vasuki se baat", ["B-NAME.en", "B-NAME.en", "HI", "HI"], "hi-en", "D19", "Doctor"),
    ("Phase II mein", ["EN", "B-ID.en", "HI"], "hi-en", "D20", "Phase two"),
    ("23RD floor", ["B-ID.en", "EN"], "hi-en", "D21", "twenty third"),
    ("RJ se baat", ["B-NAME.en", "HI", "HI"], "hi-en", "D23", "R J"),
    ("pnr check karo", ["EN", "EN", "HI"], "hi-en", "D23", "P N R"),
    ("4 lakh 50 Thousand hai", ["B-MONEY.hi", "I-MONEY.hi", "B-MONEY.hi", "I-MONEY.hi", "HI"], "hi-en", "D24", "चार लाख पचास हज़ार रुपये"),
    ("ठीक बा, 13447 आ 497 ग्राम एकदम सही बा।", ["HI", "HI", "B-ID.en", "HI", "B-MEASURE.hi", "I-MEASURE.hi", "HI", "HI", "HI"], "hi-en", "D17",
     "तेरह हज़ार"),
])
def test_shape_repairs(text, labels, pair, dec, says):
    assert dec in P(text, labels, pair)[1]
    assert says in R(text, labels, pair)


@pytest.mark.parametrize("text,labels", [
    ("Rahul. aap kaun", ["B-NAME.hi", "HI", "HI"]),                   # a name ending a sentence
    ("Max se baat karo", ["B-NAME.en", "HI", "HI", "HI"]),            # Max, no dot: a name
    ("order 13447 aur 2 items", ["EN", "B-ID.en", "HI", "B-CARDINAL.en", "EN"]),   # an ID cue before it
    ("3/4 kg", ["B-MEASURE.hi", "I-MEASURE.hi"]),
    ("½ hissa", ["B-FRACTION.hi", "HI"]),
    ("⅐ hissa", ["B-FRACTION.hi", "HI"]),
    ("2 ⅜ hissa", ["B-FRACTION.hi", "I-FRACTION.hi", "HI"]),
    ("1⁄2 hissa", ["B-FRACTION.hi", "HI"]),
    ("UPI ID dijiye", ["B-LETTERS.en", "B-LETTERS.en", "HI"]),
    ("Om se baat", ["B-NAME.hi", "HI", "HI"]),
    ("flat II wala", ["EN", "B-ID.en", "HI"]),                         # no heading word before the numeral
])
def test_shape_repairs_untouched(text, labels):
    assert P(text, labels)[1] == []


def test_shape_repairs_switch(monkeypatch):
    monkeypatch.setenv("RIME_SHAPE_REPAIRS", "0")
    assert P("Phase II mein", ["EN", "B-ID.en", "HI"])[1] == []



# ---- the same repairs done by the rule book's class chains (no planner): run with the planner's repairs off
@pytest.mark.parametrize("text,labels,says", [
    ("car HR 26 EB 9290 hai", ["EN", "B-DATETIME.en", "I-DATETIME.en", "I-DATETIME.en", "I-DATETIME.en", "HI"], "H R, two six, E B, nine two nine zero"),
    ("gaadi KA-01-F-5678 hai", ["HI", "B-DATETIME.en", "HI"], "K A, zero one, F, five six seven eight"),
    ("tank 12 m³ hai", ["EN", "B-FRACTION.hi", "I-FRACTION.hi", "HI"], "बारह घन मीटर"),
    ("tank 12m³ hai", ["EN", "B-FRACTION.hi", "HI"], "बारह घन मीटर"),
    ("bukhar 36.6 ℃ hai", ["HI", "B-FRACTION.hi", "I-FRACTION.hi", "HI"], "छत्तीस दशमलव छह डिग्री सेल्सियस"),
    ("plot ½ m² hai", ["EN", "B-FRACTION.hi", "I-FRACTION.hi", "HI"], "आधा वर्ग मीटर"),
    ("½ hissa", ["B-FRACTION.hi", "HI"], "आधा hissa"),                                   # a real fraction stays one
    ("2 1/2 kilo", ["B-FRACTION.hi", "I-FRACTION.hi", "HI"], "ढाई"),
    ("aur do baje wale", ["HI", "B-DATETIME.hi", "I-DATETIME.hi", "HI"], "do baje"),     # a date / time the grammar reads is no vehicle
])
def test_chain_repairs_in_rules(monkeypatch, text, labels, says):
    monkeypatch.setenv("RIME_SHAPE_REPAIRS", "0")
    assert says in R(text, labels)



# ---- C2f-warm + repairs, 18 losses (1 Dec): the ones the planner / tables settle ----
@pytest.mark.parametrize("text,labels,pair,dec,says", [
    ("Kal ki run 42:18 me poori hui", ["HI", "HI", "EN", "B-DATETIME.hi", "HI", "HI", "HI"], "hi-en", "D27", "बयालीस मिनट अठारह सेकंड"),
    ("Aapne 5km 32:15 me poora kiya", ["HI", "B-MEASURE.hi", "B-DATETIME.hi", "HI", "HI", "HI"], "hi-en", "D27", "बत्तीस मिनट पंद्रह सेकंड"),
    ("यह ट्रेन मुंबई छ. शिवाजी टर्मिनस", ["HI", "HI", "HI", "B-NAME.hi", "I-NAME.hi", "HI"], "hi-en", "D19", "छत्रपति शिवाजी"),
    ("Dr. Vasuki se baat", ["B-NAME.en", "I-NAME.en", "HI", "HI"], "hi-en", "D19", "Doctor"),
    ("aapke palm grove Dr. Wale flat se", ["HI", "EN", "EN", "B-TITLE.en", "HI", "EN", "HI"], "hi-en", "D19", "Drive"),
    ("10:40 ke baad RJ Naved ke show me", ["B-DATETIME.hi", "HI", "HI", "B-NAME.en", "I-NAME.en", "HI", "EN", "HI"], "hi-en", "D23", "R J"),
    ("UPI arjun89@upi / net banking-ல pay", ["B-LETTERS.en", "B-EMAIL.en", "I-EMAIL.en", "EN", "EN", "EN"], "ta-en", "D26", "U P I or net banking"),
    ("எண்ணுக்கு call / email பண்ணுங்க", ["TA", "B-EMAIL.en", "I-EMAIL.en", "EN", "TA"], "ta-en", "D26", "call or email"),
    ("ठीक बा, 5956 आ साथे में 7.8 लीटर एकदम सही बा।", ["HI", "HI", "B-ID.en", "HI", "HI", "HI", "B-MEASURE.hi", "I-MEASURE.hi", "HI", "HI", "HI"], "hi-en", "D17",
     "पाँच हज़ार नौ सौ छप्पन"),
])
def test_c2f_loss_repairs(text, labels, pair, dec, says):
    assert dec in P(text, labels, pair)[1]
    assert says in R(text, labels, pair)


@pytest.mark.parametrize("text,labels", [
    ("long run Sunday 6:15 AM", ["EN", "EN", "EN", "B-DATETIME.en", "I-DATETIME.en"]),     # a clock after the run word
    ("run subah 6:15 baje", ["EN", "HI", "B-DATETIME.hi", "I-DATETIME.hi"]),
    ("meeting 42:18 pe", ["EN", "B-DATETIME.hi", "HI"]),                                    # no run word
    ("Dr. Diya Bhardwaj se milo", ["B-TITLE.en", "B-NAME.hi", "I-NAME.hi", "HI", "HI"]),   # Diya is a name (also a Hindi verb)
])
def test_c2f_loss_repairs_untouched(text, labels):
    assert P(text, labels)[1] == []


def test_kmpl_unit():
    assert "கிலோமீட்டர் ஒரு லிட்டர்" in R("புது model 18.5 kmpl mileage தரும்", ["TA", "EN", "B-MEASURE.ta", "I-MEASURE.ta", "EN", "TA"], "ta-en")
    assert "kilometres per litre" in R("mileage 18.5 kmpl hai", ["EN", "B-MEASURE.en", "I-MEASURE.en", "HI"])


# ---- 1 Dec audit: the shape repairs on correct labels (each case below was rewritten wrongly before the fix) ----
@pytest.mark.parametrize("text,labels,pair", [
    ("Aapki ride 9:45 pe aayegi", ["HI", "EN", "B-DATETIME.hi", "HI", "HI"], "hi-en"),          # D27: a clock postposition
    ("The event starts at 7:30", ["EN", "EN", "EN", "EN", "B-DATETIME.en"], "hi-en"),          # D27: `at`
    ("Race 6:45 par start hogi", ["EN", "B-DATETIME.hi", "HI", "EN", "HI"], "hi-en"),
    ("Fitness class 6:15 ko hai", ["EN", "EN", "B-DATETIME.hi", "HI", "HI"], "hi-en"),
    ("Ride 9:45 se pehle aayegi", ["EN", "B-DATETIME.hi", "HI", "HI", "HI"], "hi-en"),
    ("Bonus 50k milega, meeting 14:30 pe hai", ["EN", "B-MONEY.hi", "HI", "EN", "B-DATETIME.hi", "HI", "HI"], "hi-en"),
    ("உங்கள் ride 9:45 க்கு வரும்", ["TA", "EN", "B-DATETIME.ta", "TA", "TA"], "ta-en"),
    ("Seat 1045 and 2 bags allowed", ["EN", "B-ID.en", "EN", "B-CARDINAL.en", "EN", "EN"], "hi-en"),   # D17: a seat keeps its number
    ("Room 1203 aur 2 din", ["EN", "B-ID.en", "HI", "B-CARDINAL.hi", "HI"], "hi-en"),
    ("Train 12951 aur 2 ghante late", ["EN", "B-ID.en", "HI", "B-MEASURE.hi", "I-MEASURE.hi", "EN"], "hi-en"),
    ("JIO recharge karo", ["B-NAME.en", "EN", "HI"], "hi-en"),                                  # D23: a brand said as a word
    ("OLA se jaana hai", ["B-NAME.en", "HI", "HI", "HI"], "hi-en"),
    ("RAM ji aaye", ["B-NAME.hi", "HI", "HI"], "hi-en"),
    ("Loan 20 lakh, 50 hazaar hai", ["EN", "B-MONEY.hi", "I-MONEY.hi", "B-MONEY.hi", "I-MONEY.hi", "HI"], "hi-en"),   # D24: a comma
])
def test_shape_repairs_leave_correct_labels(text, labels, pair):
    assert P(text, labels, pair)[1] == []


def test_d23_still_spells_known_acronyms():
    assert P("SBI se loan lo", ["B-NAME.en", "HI", "EN", "HI"])[1] == ["D23"]


# ---- D28 + rules/common/MEASURE.star "dims": dimensions with a length unit (1 Dec) ----
S_ = lambda n, c, l="en": [f"B-{c}.{l}"] + [f"I-{c}.{l}"] * (n - 1)


@pytest.mark.parametrize("text,labels,says", [
    ("dimensions 40 x 30 x 20 cm.", ["EN"] + S_(5, "SCORE") + ["EN"], "forty by thirty by twenty centimetres"),
    ("dimensions 40x30x20 cm.", ["EN"] + S_(1, "SCORE") + ["EN"], "forty by thirty by twenty centimetres"),
    ("kamra 12 ft. x 10 ft.", ["HI"] + S_(2, "MEASURE", "hi") + ["B-SCORE.en"] + S_(2, "MEASURE", "hi"), "बारह बाई दस फ़ीट"),
    ("size 40 x 30 x 20 cm", ["EN", "B-CARDINAL.en", "EN", "B-CARDINAL.en", "EN", "B-CARDINAL.en", "EN"], "forty by thirty by twenty centimetres"),
])
def test_d28_dimensions(text, labels, says):
    assert "D28" in P(text, labels)[1] and says in R(text, labels)


def test_d28_product_is_a_measure_read_times():
    labs = ["HI", "B-CARDINAL.hi", "EN"] + S_(2, "MEASURE", "hi")                                  # 2 x 500 mg: a measure, 'times'
    assert "D28" in P("dawa 2 x 500 mg", labs)[1] and "दो into पाँच सौ मिलीग्राम" in R("dawa 2 x 500 mg", labs)   # eval gold: x is "into" in a Hindi reply


@pytest.mark.parametrize("text,labels,says", [
    ("support 24x7 hai", ["EN"] + S_(1, "SCORE", "hi") + ["HI"], "चौबीस सात"),
    ("lambai 5 cm.", ["HI"] + S_(2, "MEASURE", "hi"), "पाँच सेंटीमीटर"),
])
def test_d28_untouched(text, labels, says):
    assert "D28" not in P(text, labels)[1] and says in R(text, labels)


@pytest.mark.parametrize("text,labels,says", [
    ("box 20 x 10 x 5 cm.", ["HI"] + S_(6, "MEASURE", "hi"), "बीस बाई दस बाई पाँच सेंटीमीटर"),
    ("kamra 12 ft. x 10 ft.", ["HI"] + S_(5, "MEASURE", "hi"), "बारह बाई दस फ़ीट"),
    ("Box size 30 x 20 x 15 cm.", ["EN", "EN"] + S_(6, "MEASURE", "ta"), "முப்பது பை இருபது பை பதினைந்து சென்டிமீட்டர்"),
])
def test_dims_rule(monkeypatch, text, labels, says):
    monkeypatch.setenv("RIME_SHAPE_REPAIRS", "0")
    assert says in R(text, labels, "ta-en" if "_ta" in str(labels) or ".ta" in labels[-1] else "hi-en")



# ---- D29 (amounts split), D30 (number + unit word), feet + inch, dotted area units (1 Dec, measure-variant probe) ----
@pytest.mark.parametrize("text,labels,dec,says", [
    ("total is ₹2,499 (₹1,999 + ₹500 delivery),", ["EN", "EN"] + S_(4, "MONEY") + ["EN"], "D29", "rupees (one thousand nine hundred ninety nine rupees plus five hundred rupees"),
    ("wazan 5 CM hai.", ["HI", "B-CARDINAL.hi", "B-LETTERS.en", "HI"], "D30", "पाँच सेंटीमीटर"),
    ("lambai 20 MP.", ["HI", "B-CARDINAL.hi", "B-LETTERS.en"], "D30", "बीस मेगापिक्सल"),
    ("wazan 220 V hai.", ["HI"] + S_(2, "MONEY", "hi") + ["HI"], "D30", "वोल्ट"),
])
def test_d29_d30(text, labels, dec, says):
    assert dec in P(text, labels)[1] and says in R(text, labels)


@pytest.mark.parametrize("text,labels", [
    ("flat 3 BHK hai", ["EN", "B-CARDINAL.hi", "B-LETTERS.en", "HI"]),
    ("5 G network", ["B-CARDINAL.en", "B-LETTERS.en", "EN"]),
    ("₹500 aur ₹200", ["B-MONEY.hi", "HI", "B-MONEY.hi"]),
    ("Rs 2,499 hai", ["B-MONEY.hi", "I-MONEY.hi", "HI"]),
])
def test_d29_d30_untouched(text, labels):
    assert not {"D29", "D30"} & set(P(text, labels)[1])


@pytest.mark.parametrize("text,labels,says", [
    ("wazan 5 ft 8 in hai.", ["HI"] + S_(4, "MEASURE", "hi") + ["HI"], "पाँच फ़ीट आठ इंच"),
    ("plot 1200 sq. ft. hai.", ["EN"] + S_(3, "MEASURE", "hi") + ["HI"], "वर्ग फ़ुट"),
])
def test_measure_rule_forms(text, labels, says):
    assert says in R(text, labels)


# ---- 2 Dec review: D30 leaves a one-letter v / w that is a score or wickets, reads a voltage / wattage ----
@pytest.mark.parametrize("text,labels", [
    ("Match 1 v 1 tha", ["EN", "B-CARDINAL.en", "B-LETTERS.en", "B-CARDINAL.en", "HI"]),
    ("India 3 V 2 Pakistan", ["EN", "B-CARDINAL.en", "B-LETTERS.en", "B-CARDINAL.en", "EN"]),
    ("Bumrah ne 5 W liye", ["B-NAME.en", "HI", "B-CARDINAL.hi", "B-LETTERS.en", "HI"]),
])
def test_d30_leaves_scores_and_wickets(text, labels):
    assert "D30" not in P(text, labels)[1]


def test_d30_still_reads_a_voltage():
    assert "D30" in P("charger 45 W ka hai", ["EN", "B-CARDINAL.hi", "B-LETTERS.en", "HI", "HI"])[1]

