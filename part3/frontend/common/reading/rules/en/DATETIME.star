# DATETIME: clock times and dates.
cue("clock_word", ["o'?clock"])
cue("night_word", ["night"])
cue("year_before", ["year"])
cue("year_after", ["AD", "CE"])
cue("fy_word", ["FY", r"F\.Y\.", "AY"])

# four o'clock, four thirty, four oh five
reader("clock", args = ["h", "m"], cases = [
    case(when = "m == 0", say = "{cardinal(h)} o'clock"),
    case(say = "{cardinal(h)} {'oh ' + cardinal(m) if m < 10 else cardinal(m)}"),
])

# 12-hour times with A M / P M; a 24-hour time as written (sixteen thirty; + 'hours' when written with hrs).
HOURS = 'cardinal(h) + " " + ("hundred" if m == 0 else ("oh " + cardinal(m) if m < 10 else cardinal(m)))'
reader("time", cases = [
    case(when = "hrs and not ap", value = HOURS + ' + " hours"'),
    case(when = "h > 12", value = HOURS),
    case(when = "ap", let = {"base": "use('clock', h, m)"},
         value = '''(base.replace(" o'clock", "") if m == 0 else base) + (" A M" if ap == "am" else " P M")'''),
    case(value = "use('clock', h, m)"),
])

YEAR = '{" " + year(y)[0] if y else ""}'
reader("date", cases = [case(say = "{ordinal(d)} {month_name(mo)}" + YEAR)])                 # fifteenth August twenty twenty five
reader("date_month_year", cases = [case(say = "{month_name(mo)}" + YEAR)])
reader("date_day_range", cases = [case(say = "{ordinal(d)} to {ordinal(to_d)} {month_name(mo)}" + YEAR)])

# decades (nineteen nineties), years and financial years (twenty twenty four twenty five), a day with no month
YEARISH = '(spec.get("year") or (d is None and mo is None and y))'
reader("date_special", cases = [
    case(when = "decade", let = {"w": "year(y)[0]"}, value = 'w[:-1] + "ies" if w.endswith("y") else w + "s"'),
    case(when = YEARISH + " and to_y and to_y == y + 1", say = "{year(y)[0]} {cardinal(to_y % 100)}"),
    case(when = YEARISH + " and to_y", say = "{year(y)[0]} to {year(to_y)[0]}"),
    case(when = YEARISH, say = "{year(y)[0]}"),
    case(say = '{ordinal(d)}{" " + month_name(mo) if mo else ""}' + YEAR),
])
