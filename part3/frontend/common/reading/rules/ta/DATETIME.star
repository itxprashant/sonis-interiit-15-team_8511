load("//lib/shapes.star", "MONTH_WORD")

# DATETIME: clock times with மணி and the part of the day first (மாலை நான்கரை மணி); dates month first (நவம்பர் பதினைந்து).
cue("clock_word", ["மணி", "மணிக்கு", "மணிக்குள்", "மணிக்குள்ள", "மணியளவில்"])
cue("clock_mark", ["மணி"])
cue("night_word", ["இரவு"])
cue("date_noun", ["தேதி"])
cue("year_before", ["ஆண்டு"])
cue("year_after", ["ஆம் ஆண்டு", "ஆம்", "ஆண்டு"])

reader("clock", args = ["h", "m"], cases = [
    case(when = "m == 0", say = "{hour_word(h)} மணி"),
    case(when = "m == 30", say = "{half_hour_word(h)} மணி"),
    case(say = "{hour_word(h)} மணி {cardinal(m)} நிமிடம்"),
])

reader("time", cases = [
    case(let = {"pre": '(daypart(h if h > 12 else h % 12 + (12 if ap == "pm" else 0)) if ap or h > 12 else "")'},
         value = "pre + use('clock', h % 12 or 12, m)"),
])

YEAR = '{" " + cardinal(y) if y else ""}'
reader("date", cases = [case(say = "{month_name(mo)} {cardinal(d)}" + YEAR)])
reader("date_month_year", cases = [case(say = "{month_name(mo)}" + YEAR)])
reader("date_day_range", cases = [case(say = "{month_name(mo)} {cardinal(d)} முதல் {cardinal(to_d)}" + YEAR)])

YEARISH = '(spec.get("year") or (d is None and mo is None and y))'
reader("date_special", cases = [
    case(when = "decade", say = "{cardinal(y)}கள்"),
    case(when = YEARISH + " and to_y and to_y == y + 1", say = "{cardinal(y)} {cardinal(to_y % 100)}"),
    case(when = YEARISH + " and to_y", say = "{cardinal(y)} முதல் {cardinal(to_y)}"),
    case(when = YEARISH, say = "{cardinal(y)}"),
    case(say = '{month_name(mo) + " " if mo else ""}{ordinal_date(d)} தேதி' + YEAR),
])

# A date written in digits (27.10.2023) the Tamil way: month, ordinal day, தேதி, year; before a written தேதியில the year
# comes first and the written word closes the date. Called by context.fact_in_context.
reader("date_numeric", args = ["spec", "tedhi"], cases = [
    case(when = "tedhi", say = '{cardinal(y) + " " if y else ""}{month_name(mo)} {ordinal_date(d)}'),
    case(say = "{month_name(mo)} {ordinal_date(d)} தேதி" + YEAR),
])

# ------------------------------------------------------------------------------------------------- written shapes
# Tamil ordinal dates, tried after the weekday and two-date rules (orders 10, 20) of common/DATETIME.star:
# 8ஆம் தேதி [March [2027]], 8-ம் March, ஜனவரி 5-ஆம் தேதி.
ORD_SFX = r"(?:\s*-?\s*(?:ஆம்|ம்|ஆவது|வது))"
ORD_DATE = '{"type": "date", "d": int(%s), "mo": %s, "y": int(%s) if %s else None, "ord": True}'

parse_rule(kind = "DATE", stage = "pre", id = "ta.date.day_tedhi", order = 30,
           match = r"(\d{1,2})" + ORD_SFX + r"?\s*தேதி(?:\s+(" + MONTH_WORD + r"))?(?:\s*,?\s*(\d{4}))?",
           when = "1 <= int(g1) <= 31 and (g2 is None or month_number(g2))",
           value = ORD_DATE % ("g1", "month_number(g2) if g2 else None", "g3", "g3"),
           examples = ["8ஆம் தேதி", "8ஆம் தேதி March 2027"])
parse_rule(kind = "DATE", stage = "pre", id = "ta.date.day_month", order = 31,
           match = r"(\d{1,2})" + ORD_SFX + r"\s*(?:தேதி)?\s*(" + MONTH_WORD + r")(?:\s*,?\s*(\d{4}))?",
           when = "1 <= int(g1) <= 31 and month_number(g2)",
           value = ORD_DATE % ("g1", "month_number(g2)", "g3", "g3"),
           examples = ["8-ம் March"])
parse_rule(kind = "DATE", stage = "pre", id = "ta.date.month_day", order = 32,
           match = r"(" + MONTH_WORD + r")\s+(\d{1,2})" + ORD_SFX + r"\s*(?:தேதி)?(?:\s*,?\s*(\d{4}))?",
           when = "1 <= int(g2) <= 31 and month_number(g1)",
           value = ORD_DATE % ("g2", "month_number(g1)", "g3", "g3"),
           examples = ["ஜனவரி 5-ஆம் தேதி"])
