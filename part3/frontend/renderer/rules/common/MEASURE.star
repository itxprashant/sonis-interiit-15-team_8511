load("//lib/shapes.star", "marked")

# MEASURE: a number with a unit of measurement, percent or duration; the unit is inside the span (prompt v5a). A unit keeps
# a Tamil case ending (5 நாள்ல). Value: measure {n, scale, unit, unit_written}, a chain of durations (seq), or a rate.
klass("MEASURE", chain = ["grammar", "grammar:RANGE", "grammar:CARDINAL", "grammar:SHORT_SENSE", "trim", "llm", "baseline"], absorb = ["hour_after"])

rule("UNIT", lex("unit"), id = "word")
rule("UNIT", lex("unit_cs"), id = "case_sensitive")
rule("UNIT", seq(bind("u", lex("unit")), glued(lit("."))), id = "dotted", value = "u")      # 12 ft. x 10 ft: a dotted unit inside a span

rule("QUANTITY_UNIT", seq(bind("q", ref("QUANTITY")), bind("u", ref("UNIT"))), id = "quantity", value = "measure(q, u)",
     examples = [example("5kg", "MEASURE", says = {"hi": "पाँच किलो", "en": "five kilos"}),
                 example("50 g", "MEASURE", says = {"hi": "पचास ग्राम"}),
                 example("20m", "MEASURE", says = {"hi": "बीस मिनट", "ta": "இருபது நிமிடங்கள்"}, after = "mein"),
                 example("20m", "MEASURE", says = {"hi": "बीस मीटर"}, after = "door"),
                 example("2 qtl", "MEASURE", says = {"hi": "दो क्विंटल"}),
                example("1200 ft²", "MEASURE", says = {"hi": "एक हज़ार दो सौ वर्ग फ़ुट", "ta": "ஆயிரத்து இருநூறு சதுர அடி", "en": "one thousand two hundred square feet"}),
                example("12 m²", "MEASURE", says = {"hi": "बारह वर्ग मीटर", "en": "twelve square metres"}),
                example("3 m³", "MEASURE", says = {"hi": "तीन घन मीटर", "en": "three cubic metres"}),
                 example("150 cc", "MEASURE", says = {"hi": "एक सौ पचास सीसी", "ta": "நூற்று ஐம்பது cc"}),
                 example("11 g/dl", "MEASURE", says = {"en": "eleven grams per decilitre"}),
                 example("7.25%", "MEASURE", says = {"hi": "सवा सात प्रतिशत", "en": "seven point two five percent"}),
                 example("2.5 lakh acres", "MEASURE", value = {"kind": "measure", "n": 2.5, "scale": "lakh", "unit": "acre",
                                                                "unit_written": "acres"})])
# 5k, 21k: the tagger called it a measure, so the k is a distance (a run), not a thousand
rule("QUANTITY_UNIT", seq(bind("q", ref("QUANTITY")), glued(bind("u", lex("k_distance")))), id = "k_distance",
     value = "measure(q, u)", examples = [example("21k", "MEASURE", says = {"en": "twenty one kilometres"})])
# seconds glued to a decimal (52.3s, 0-100 in 8.5s); a whole number with s stays as it was (iPhone 5s)
rule("QUANTITY_UNIT", seq(bind("q", ref("QUANTITY")), glued(bind("u", lex("seconds_glued")))), id = "seconds_glued",
     when = 'not is_int(q.get("n"))', value = "measure(q, u)",
     examples = [example("52.3s", "MEASURE", says = {"en": "fifty two point three seconds"})])
# inches written with a double prime (55" TV)
rule("QUANTITY_UNIT", seq(bind("q", ref("QUANTITY")), glued(bind("u", lex("inch_mark")))), id = "inch_mark", value = "measure(q, u)",
     examples = [example('55"', "MEASURE", says = {"en": "fifty five inches"})])
rule("QUANTITY_UNIT", seq(bind("q", ref("FRACTION_FORM")), bind("u", ref("UNIT"))), id = "fraction", value = "measure(q, u)")
# a unit the table does not know after a fraction (1/4 डिब्बा): the fraction is still read as a fraction, the word as written
rule("QUANTITY_UNIT", seq(bind("q", ref("FRACTION_FORM")), spaced(bind("w", typed("any_word")))), id = "fraction_unknown_unit",
     value = 'measure(q, {"unit": w, "written": w})',
     examples = [example("1/4 डिब्बा", "MEASURE", says = {"hi": "एक चौथाई डिब्बा"}),
                 example("3 1/2 டப்பா", "MEASURE", says = {"ta": "மூன்றரை டப்பா"})])
rule("QUANTITY_UNIT", seq(bind("f", lex("fraction_word_alone")), bind("u", ref("UNIT"))), id = "fraction_word",
     when = '"q" in unit_flags(u["unit"])', value = 'measure(num(f["frac"]), u)')

# a number written as a word before a unit (do min, bees min): the tagger called it a measure
rule("QUANTITY_UNIT", seq(bind("w", lex("word_number")), spaced(bind("u", ref("UNIT")))), id = "number_word",
     value = 'measure(num(w["n"]), u)', examples = [example("bees min", "MEASURE", says = {"hi": "बीस मिनट"})])
# a duration written like a clock (4:15 hrs, 1:10 மணி நேரம்): hours and minutes
rule("QUANTITY_UNIT", seq(bind("c", ref("HM")), bind("u", ref("UNIT"))), id = "clock_duration",
     when = 'c["sep"] == ":" and u["unit"] in ("hour", "hourc")', value = '{"kind": "duration", "h": c["h"], "m": c["m"], "unit_written": u["written"]}')

# A quantity per unit: 1.5GB/day, 100 per day, 8% p.a. (per_period is 'per' and the unit in one word).
rule("RATE", seq(bind("m", ref("QUANTITY_UNIT")), alt(lit("/"), lex("per_word")), bind("u", lex("per_unit"))), id = "per_unit",
     value = "rate(m, u)", examples = [example("1.5GB/day", "MEASURE", says = {"en": "one point five GB per day"}),
                                       example("60 km/h", "MEASURE", says = {"hi": "साठ किलोमीटर प्रति घंटा"})])
rule("RATE", seq(bind("q", ref("QUANTITY")), lit("/"), bind("u", lex("per_unit"))), id = "number_per_unit",
     value = "rate(q, u)", examples = [example("72 /min", "MEASURE", says = {"hi": "बहत्तर प्रति मिनट", "ta": "எழுபத்திரண்டு ஒரு நிமிடத்துக்கு"})])
# a pace (6:27/km): minutes and seconds per unit
rule("RATE", seq(bind("c", ref("HM")), lit("/"), bind("u", lex("per_unit"))), id = "pace", when = 'c["sep"] == ":" and c["m"] < 60',
     value = 'rate({"kind": "seq", "items": [measure(num(c["h"]), {"unit": "minute"}), measure(num(c["m"]), {"unit": "second"})]}, u)',
     examples = [example("6:27/km", "MEASURE", says = {"en": "six minutes twenty seven seconds per kilometre"})])
rule("RATE", seq(bind("m", ref("QUANTITY_UNIT")), bind("u", lex("per_period"))), id = "per_period", value = "rate(m, u)",
     examples = [example("8% p.a.", "MEASURE", says = {"en": "eight percent per annum"})])

# N x N [x N] unit (1 Dec): always a MEASURE; the word between the numbers depends on the unit. A length (lexicon dim_unit) is a size:
# 'by' (40 x 30 x 20 cm: forty by thirty by twenty centimetres, बीस बाई दस बाई पाँच सेंटीमीटर); any other unit is a product: 'times'
# (2 x 500 mg: two times five hundred milligrams; a Hindi / Tamil reply says 'into', the eval gold's preferred reading: दो into
# चार सौ पचहत्तर एम एल, 2 Dec). The unit is said once, at the end. The taggers call `40 x 30 x 20` a SCORE and leave
# the unit outside it; the planner joins them (D28).
lexicon("dim_unit", ["mm", "cm", "meter", "km", "inch", "feet", "yard", "mile"])
# a time unit after x is a course (Omez 20 1-0-0 x 5 days: for five days), not a product: no 'times' reading
lexicon("dim_not_times", ["second", "minute", "hour", "hourc", "day", "week", "month", "year"])
rule("DIM_STEP", seq(bind("s", lex("score_sep")), bind("n", typed("snum"))), id = "step", when = 's in ("x", "×")', value = '["x", n]')
rule("TIMES_STEP", seq(bind("s", lex("score_sep")), bind("n", typed("snum"))), id = "step", when = 's in ("x", "×")', value = '["×p", n]')
rule("MEASURE_FORM", seq(bind("a", typed("snum")), bind("rest", many(ref("DIM_STEP"), min = 1, max = 2)), bind("u", ref("UNIT"))), id = "dims",
     when = 'in_lex("dim_unit", u["unit"])',
     value = '{"kind": "dims", "dims": score(a, rest), "unit": u["unit"], "unit_written": u["written"]}',
     examples = [example("20 x 10 x 5 cm", "MEASURE", says = {"en": "twenty by ten by five centimetres", "hi": "बीस बाई दस बाई पाँच सेंटीमीटर"}),
                 example("20x10 cm", "MEASURE", says = {"en": "twenty by ten centimetres"})])
rule("MEASURE_FORM", seq(bind("a", typed("snum")), bind("rest", many(ref("TIMES_STEP"), min = 1, max = 2)), bind("u", ref("UNIT"))), id = "times",
     when = 'not in_lex("dim_unit", u["unit"]) and not in_lex("dim_not_times", u["unit"])',
     value = '{"kind": "dims", "dims": score(a, rest), "unit": u["unit"], "unit_written": u["written"]}',
     examples = [example("2 x 500 mg", "MEASURE", says = {"en": "two times five hundred milligrams", "hi": "दो into पाँच सौ मिलीग्राम"})])
rule("MEASURE_FORM", seq(bind("m1", ref("QUANTITY_UNIT")), bind("s", lex("score_sep")), bind("m2", ref("QUANTITY_UNIT"))), id = "dims_units",
     when = 's in ("x", "×") and m1.get("unit") == m2.get("unit") and m1.get("kind") == "measure" and m2.get("kind") == "measure" and in_lex("dim_unit", m2["unit"])',
     value = '{"kind": "dims", "dims": score(m1["n"], [["x", m2["n"]]]), "unit": m2["unit"], "unit_written": m2.get("unit_written")}',
     examples = [example("12 ft x 10 ft", "MEASURE", says = {"en": "twelve by ten feet"})])
# 5 ft 8 in: feet, then inches written `in` (only after feet: `in` alone is a word)
lexicon("inch_short", ["in", "in."])
rule("MEASURE_FORM", seq(bind("m1", ref("QUANTITY_UNIT")), bind("q", ref("QUANTITY")), lex("inch_short")), id = "feet_inches",
     when = 'm1.get("unit") == "feet"', value = '{"kind": "seq", "items": [m1, measure(q, {"unit": "inch", "written": "in"})]}',
     examples = [example("5 ft 8 in", "MEASURE", says = {"en": "five feet eight inches"})])
rule("MEASURE_FORM", ref("RATE"), id = "rate")
# 1h 30m, 2h45m: an m right after an hours value is minutes, not metres (slip probe, 1 Dec)
HM_WHEN = 'm1.get("unit") in ("hour", "hourc") and m2.get("unit") == "meter" and (m2.get("unit_written") or "").lower() == "m"'
HM_VALUE = '{"kind": "seq", "items": [m1, merge(m2, {"unit": "minute", "unit_written": None})]}'
rule("MEASURE_FORM", seq(bind("m1", ref("QUANTITY_UNIT")), bind("m2", ref("QUANTITY_UNIT"))), id = "hours_minutes", when = HM_WHEN, value = HM_VALUE,
     examples = [example("1h 30m", "MEASURE", says = {"en": "one hour thirty minutes"})])
rule("MEASURE_FORM", seq(bind("m1", ref("QUANTITY_UNIT")), glued(bind("m2", ref("QUANTITY_UNIT")))), id = "hours_minutes_glued", when = HM_WHEN, value = HM_VALUE)
rule("MEASURE_FORM", bind("parts", many(ref("QUANTITY_UNIT"), min = 2, max = 3)), id = "chain",
     value = '{"kind": "seq", "items": parts}')                                  # 1 மணி 43 நிமிடங்கள் · 2 hours 30 minutes
rule("MEASURE_FORM", ref("QUANTITY_UNIT"), id = "one")
# minutes and seconds written like a clock (4:12 min): four minutes twelve seconds
rule("MEASURE_FORM", seq(bind("c", ref("HM")), bind("u", ref("UNIT"))), id = "clock_minutes",
     when = 'c["sep"] == ":" and u["unit"] == "minute"',
     value = '{"kind": "seq", "items": [measure(num(c["h"]), u), measure(num(c["m"]), {"unit": "second"})]}',
     examples = [example("4:12 min", "MEASURE", says = {"en": "four minutes twelve seconds"})])
# a clock-shaped duration whose unit the tagger left outside the span (4:15 | மணி நேரம்)
rule("MEASURE_FORM", bind("c", ref("HM")), id = "clock_bare", when = 'c["sep"] == ":"',
     value = '{"kind": "duration", "h": c["h"], "m": c["m"], "bare": True}',
     examples = [example("4:15", "MEASURE", says = {"ta": "நான்கு மணி பதினைந்து நிமிடம்"}, after = "மணி நேரம்")])
marked(rule, "MEASURE", "MEASURE_FORM")

# MEASURE.glued of the tagger: N and one unit letter m / k / l is read as the unit the tagger names. Without a value 25m is minutes
# before a duration word and metres otherwise, 5k a thousand, 22k kilometres.
examples(
    example("25m", "MEASURE", attr = "minute", says = {"hi": "पच्चीस मिनट", "ta": "இருபத்தைந்து நிமிடங்கள்", "en": "twenty five minutes"}, after = "door"),
    example("25m", "MEASURE", attr = "metre", says = {"hi": "पच्चीस मीटर", "ta": "இருபத்தைந்து மீட்டர்", "en": "twenty five metres"}, after = "mein"),
    example("25m", "MEASURE", says = {"hi": "पच्चीस मिनट", "en": "twenty five minutes"}, after = "mein"),
    example("5k", "MEASURE", attr = "km", says = {"hi": "पाँच किलोमीटर", "ta": "ஐந்து கிலோமீட்டர்", "en": "five kilometres"}, after = "views"),
    example("22k", "MEASURE", attr = "karat", says = {"hi": "बाईस कैरेट", "ta": "இருபத்திரண்டு கேரட்", "en": "twenty two karat"}),
    example("2L", "MEASURE", attr = "litre", says = {"hi": "दो लीटर", "ta": "இரண்டு லிட்டர்", "en": "two litres"}),
    example("2.5 l", "MEASURE", attr = "litre", says = {"hi": "ढाई लीटर", "en": "two point five litres"}),
)

# kitchen units after a fraction, and Devanagari unit abbreviations (measure_units.tsv `X!`) expanded
examples(
    example("1/4 cup", "MEASURE", says = {"hi": "एक चौथाई कप", "ta": "கால் கப்"}),
    example("1/4 कप", "MEASURE", says = {"hi": "एक चौथाई कप"}),
    example("6 1/2 कप", "MEASURE", says = {"hi": "साढ़े छह कप"}),
    example("3 1/2 கப்", "MEASURE", says = {"ta": "மூன்றரை கப்"}),
    example("33 किमी", "MEASURE", says = {"hi": "तैंतीस किलोमीटर"}),
    example("250 मिली", "MEASURE", says = {"hi": "दो सौ पचास मिलीलीटर"}),
    example("2 सेमी", "MEASURE", says = {"hi": "दो सेंटीमीटर"}),
    example("5 किग्रा", "MEASURE", says = {"hi": "पाँच किलो"}),
)
