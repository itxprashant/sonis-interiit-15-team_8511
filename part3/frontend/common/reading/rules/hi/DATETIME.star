# DATETIME: clock times (साढ़े चार बजे, the part of the day first) and dates (पंद्रह अगस्त: cardinal day, then month).
cue("clock_word", ["baje", "bje", "बजे", "bajhe", "baj", "bajey"])      # bajhe, baj: found by the questionnaire (corpus answers)
cue("clock_mark", ["baje", "बजे", "bajhe", "bajey"])
cue("night_word", ["रात", "raat"])
cue("date_noun", ["तारीख", "tareekh", "tarikh"])
cue("year_before", ["सन", "साल", "वर्ष"])
cue("year_after", [r"ई\.?", "में"])
cue("fy_word", ["वित्त वर्ष"])

# चार बजे, साढ़े चार बजे, डेढ़ बजे, सवा चार बजे, पौने पाँच बजे, चार बजकर दस मिनट
reader("clock", args = ["h", "m"], cases = [
    case(when = "m == 0", say = "{cardinal(h)} बजे"),
    case(when = "m == 30", value = '{1: "डेढ़ बजे", 2: "ढाई बजे"}.get(h, "साढ़े " + cardinal(h) + " बजे")'),
    case(when = "m == 15", say = "सवा {cardinal(h)} बजे"),
    case(when = "m == 45", say = "पौने {cardinal(h % 12 + 1)} बजे"),
    case(say = "{cardinal(h)} बजकर {cardinal(m)} मिनट"),
])

reader("time", cases = [
    case(when = "h > 12", value = "use('clock', h - 12, m)"),
    case(when = "ap", say = "{daypart(h, ap)} {use('clock', h, m)}"),
    case(value = "use('clock', h, m)"),
])

YEAR = '{" " + cardinal(y) if y else ""}'
reader("date", cases = [case(say = "{cardinal(d)} {month_name(mo)}" + YEAR)])
reader("date_month_year", cases = [case(say = "{month_name(mo)}" + YEAR)])
reader("date_day_range", cases = [case(say = "{cardinal(d)} से {cardinal(to_d)} {month_name(mo)}" + YEAR)])

# decades (उन्नीस सौ नब्बे के दशक), years (in hundreds), financial years, a day with no month (पाँच तारीख)
YEARISH = '(spec.get("year") or (d is None and mo is None and y))'
reader("date_special", cases = [
    case(when = "decade", say = "{year(y)} के दशक"),
    case(when = YEARISH + " and to_y and to_y == y + 1", say = "{year(y)} {cardinal(to_y % 100)}"),
    case(when = YEARISH + " and to_y", say = "{year(y)} से {year(to_y)}"),
    case(when = YEARISH, say = "{year(y)}"),
    case(say = '{cardinal(d)} {month_name(mo) if mo else "तारीख"}{" " + year(y) if y else ""}'),
])
