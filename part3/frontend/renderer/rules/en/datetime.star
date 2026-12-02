# Clock times, dates, years.
reader("clock", args = ["h", "m"], cases = [
    case(when = "m == 0", say = "{cardinal(h)} o'clock"),
    case(say = "{cardinal(h)} {'oh ' + cardinal(m) if m < 10 else cardinal(m)}"),
])
HOURS = 'cardinal(h) + " " + ("hundred" if m == 0 else ("oh " + cardinal(m) if m < 10 else cardinal(m)))'
NOON = '(cardinal(h % 12 or 12) + ("" if m == 0 else " " + ("oh " + cardinal(m) if m < 10 else cardinal(m))))'
reader("time", cases = [
    case(when = "bare_clock and not ap", value = NOON),                       # the first end of a range: 'four' to seven P M
    case(when = "hrs", value = HOURS + ' + " hours"'),                         # 16:30 hrs, 2300 hrs
    case(when = 'part in ("noon", "night") and h == 12 and m == 0', value = '"twelve " + ("noon" if part == "noon" else "midnight")'),   # 12 noon, 12 midnight
    case(when = "h == 0 and not ap", value = 'use("clock", 12, m).replace(" o\'clock", "") + " A M"'),
    case(when = "h > 12", value = HOURS),                                       # 16:30: as written
    case(when = "ap", value = NOON + ' + (" A M" if ap == "am" else " P M")'),
    case(value = "use('clock', h, m)"),
])
YEAR = '{" " + (cardinal(y) if y < 100 else year(y)[0]) if y else ""}'
reader("date", cases = [
    case(when = "d and mo and noun", say = "{ordinal(d)} {month_name(mo)}" + YEAR + " {noun}"),   # 17OCT26 தேதிக்குள்ள: the written noun kept
    case(when = "d and mo", say = "{ordinal(d)} {month_name(mo)}" + YEAR),
    case(when = "mo", say = "{month_name(mo)}" + YEAR),                         # a card expiry, Nov 2026
    case(say = "{ordinal(d)}"),                                                 # a day with no month
])
# a joiner written between two parts (ten and two P M): the word as written
reader("joiner", cases = [case(value = "word")])
reader("day", cases = [case(say = "{ordinal(d)}")])
reader("year", cases = [case(say = "{year(y)[0]}")])
reader("decade", cases = [case(let = {"w": "year(y)[0]"}, value = 'w[:-1] + "ies" if w.endswith("y") else w + "s"')])
reader("fy", cases = [case(when = "to_y % 100 < 10", say = "{year(y)[0]} to {year(to_y)[0]}"),     # 2000-01: not "two thousand one"
                       case(say = "{year(y)[0]} {cardinal(to_y % 100)}")])
reader("weekday", cases = [
    case(when = "nth", value = 'join(each("ordinal", nth), " and ") + " " + weekday_name(wd)'),
    case(say = "{weekday_name(wd)}"),
])
