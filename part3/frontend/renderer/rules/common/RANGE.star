load("//lib/shapes.star", "range_of")

# RANGE: the two ends of one range with everything they share; the joining word is inside the span (prompt v5a). A range is
# defined once (lib/shapes.star range_of) and taken over every kind of end, in this order: money, a measure or percentage,
# a time, a date, a financial year (2015-16 is its own shape), a weekday, an ordinal, a plain number.
klass("RANGE", chain = ["grammar", "grammar:DATETIME", "grammar:SCORE", "grammar:CARDINAL", "trim", "parts:MEASURE+CARDINAL+MONEY+DATETIME", "llm", "baseline"])

for x in ["AMOUNT_WRITTEN", "TIME", "QUANTITY_UNIT", "DATE", "WEEKDAY", "ORDINAL"]:   # TIME first: 9-12 மணி is a clock range (மணி is also the hour of a duration chain)
    range_of(rule, "RANGE", x)
rule("RANGE", ref("FY"), id = "fy")
range_of(rule, "RANGE", "DECADE")                                     # 1940கள் முதல் 1960கள், 1980s-1990s
# a slash between a bare number and a scaled one is a range (1.5/2 lakhs): the bare end takes the other's scale
rule("RANGE", seq(bind("lo", ref("NUMBER")), glued(lit("/")), glued(bind("hi", ref("SCALED")))), id = "slash_scaled",
     when = 'lo["n"] < hi["n"]', value = 'range_(lo, hi, "-")',
     examples = [example("1.5/2 lakhs", "RANGE", says = {"hi": "डेढ़ से दो लाख"})])
range_of(rule, "RANGE", "QUANTITY", ordered = True)
# hours that wrap past noon (opening hours: 10 se 2, 9 முதல் 1, Mon-Fri 9-6): a falling pair of clock hours read as two numbers;
# with a dash only from 7 on, since a small falling pair (3-1) is a score
rule("RANGE", seq(bind("lo", ref("NUMBER")), bind("j", alt(lex("range_joiner"), lex("range_dash"))), bind("hi", ref("NUMBER"))),
     id = "hours_wrapped", value = 'range_(lo, hi, j)',
     when = 'is_int(lo.get("n")) and is_int(hi.get("n")) and not lo.get("scale") and not hi.get("scale") and 1 <= hi["n"] < lo["n"] <= 12 and (j != "-" or lo["n"] >= 7)',
     examples = [example("10 se 2", "RANGE", says = {"hi": "दस से दो"}), example("9-6", "RANGE", says = {"ta": "ஒன்பது முதல் ஆறு"})])
# a range of negative values with a joiner word (-5 to -2 °C, -10 से 5 डिग्री): a minus glued to either end
rule("SIGNED_NUMBER", seq(lit("-"), glued(bind("x", ref("NUMBER")))), id = "neg", value = 'merge(x, {"neg": True})')
rule("SIGNED_NUMBER", ref("NUMBER"), id = "plain")
rule("SIGNED_QUANTITY_UNIT", seq(lit("-"), glued(bind("x", ref("QUANTITY_UNIT")))), id = "neg", value = 'merge(x, {"neg": True})')
rule("SIGNED_QUANTITY_UNIT", ref("QUANTITY_UNIT"), id = "plain")
rule("RANGE", seq(bind("lo", ref("SIGNED_NUMBER")), bind("j", lex("range_joiner")), bind("hi", ref("SIGNED_QUANTITY_UNIT"))), id = "signed_joined",
     when = 'lo.get("neg") or hi.get("neg")', value = 'range_(lo, hi, j)',
     examples = [example("-5 to -2 °C", "RANGE", says = {"hi": "माइनस पाँच से माइनस दो डिग्री सेल्सियस"})])
# an ordinal day, then a date (3rd-5th March): the first day takes the month of the second
rule("RANGE", seq(bind("lo", ref("DAY_ONLY")), bind("j", alt(lex("range_joiner"), lex("range_dash"))), bind("hi", ref("DATE"))),
     id = "day_to_date", value = 'range_(without(lo, "mo", "y"), hi, j)',
     examples = [example("3rd-5th March", "RANGE", says = {"hi": "तीन से पाँच मार्च", "ta": "மார்ச் மூன்று முதல் ஐந்து"})])

examples(example("₹2-3 lakh", "RANGE", says = {"hi": "दो से तीन लाख रुपये"}),
         example("₹500-1000", "RANGE", says = {"hi": "पाँच सौ से एक हज़ार रुपये"}),
         example("4-7 PM", "RANGE", says = {"en": "four to seven P M"}),
         example("10-2 PM", "RANGE", says = {"hi": "सुबह दस बजे से दोपहर दो बजे तक", "ta": "காலை பத்து மணி முதல் மதியம் இரண்டு மணி வரை"}),
         example("11-1 PM", "RANGE", says = {"hi": "सुबह ग्यारह बजे से दोपहर एक बजे तक"}),
         example("7-9 PM", "RANGE", says = {"hi": "शाम सात बजे से रात नौ बजे तक"}),
         example("10-12 Nov", "RANGE", says = {"hi": "दस से बारह नवंबर"}),
         example("10-15%", "RANGE", says = {"hi": "दस से पंद्रह प्रतिशत"}),
         example("4 se 7 baje", "RANGE", says = {"hi": "चार से सात बजे तक"}),
         example("₹1,500 - ₹2,000", "RANGE", says = {"ta": "ஆயிரத்து ஐந்நூறு ரூபாய் முதல் இரண்டாயிரம் ரூபாய்", "hi": "एक हज़ार पाँच सौ से दो हज़ार रुपये"}),
         example("3pm-5pm", "RANGE", says = {"ta": "மதியம் மூன்று மணி முதல் மாலை ஐந்து மணி வரை"}),
         example("4-7 PM", "RANGE", says = {"ta": "மாலை நான்கு முதல் ஏழு மணி வரை"}),
         example("2-3 months", "RANGE", says = {"ta": "இரண்டு முதல் மூன்று months"}),
         example("10k to 15k", "RANGE", says = {"ta": "பத்தாயிரம் முதல் பதினைந்தாயிரம்"}),
         example("5 lakhs to 7 lakhs", "RANGE", says = {"hi": "पाँच लाख से सात लाख"}),
         example("5-10 kg", "RANGE", says = {"ta": "ஐந்து முதல் பத்து கிலோ"}),
         example("10am to 2:30", "RANGE", says = {"en": "ten A M to two thirty P M"}),
         example("2-3 din", "RANGE", says = {"hi": "दो से तीन दिन"}),
         example("2015-16", "RANGE", says = {"en": "twenty fifteen sixteen"}),
         example("7-லிருந்து 16 Nov", "RANGE", value = {"kind": "range", "of": "date",
                                                         "lo": {"kind": "date", "d": 7, "mo": 11}, "hi": {"kind": "date", "d": 16, "mo": 11}}))

# a joiner that is no range word (Bhojpuri आ, और, and) is not a range: the `parts` link of the chain reads the two parts
# (frontend/renderer/tests/test_endterm_fixes.py; the examples here must parse as a RANGE)

# a range of months (मार्च-जून, Jan to Mar): each end a month alone
rule("MONTH_ALONE", bind("mo", lex("month")), id = "month", value = 'date(None, mo["mo"], None)')
rule("RANGE", seq(bind("lo", ref("MONTH_ALONE")), bind("j", alt(lex("range_joiner"), lex("range_dash"))), bind("hi", ref("MONTH_ALONE"))),
     id = "month_joined", value = "range_(lo, hi, j)",
     examples = [example("मार्च-जून", "RANGE", says = {"hi": "मार्च से जून"}), example("Jan-Mar", "RANGE", says = {"en": "January to March"})])
