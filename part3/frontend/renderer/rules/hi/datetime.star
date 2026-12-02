# Clock times (साढ़े चार बजे; the part of the day first: शाम सात बजे) and dates (पंद्रह अगस्त: cardinal day, then month).
reader("clock", args = ["h", "m"], cases = [
    case(when = "m == 0", say = "{cardinal(h)} बजे"),
    case(when = "m == 30", value = '{1: "डेढ़ बजे", 2: "ढाई बजे"}.get(h, "साढ़े " + cardinal(h) + " बजे")'),
    case(when = "m == 15", say = "सवा {cardinal(h)} बजे"),
    case(when = "m == 45", say = "पौने {cardinal(h % 12 + 1)} बजे"),
    case(say = "{cardinal(h)} बजकर {cardinal(m)} मिनट"),
])
# The part of the day is said for am / pm and 24-hour times, unless the reply already wrote one just before (रात 9 बजे).
# A part written inside the span is said as written (raat 2 baje: रात दो बजे; 12 noon: दोपहर बारह बजे), also when the word before
# is one (सुबह 10 से दोपहर 2 बजे: the second end keeps दोपहर).
reader("time", cases = [
    case(when = "bare_clock", value = 'cardinal(h % 12 or 12) if m == 0 else use("clock", h % 12 or 12, m)'),
    case(when = 'part and (period or not prev_in("period"))', say = '{part_word(part)} {use("clock", h % 12 or 12, m)}'),
    case(when = '(ap or h > 12 or h == 0) and not prev_in("period")',
         say = '{daypart(h % 12 or 12, ap or ("pm" if h >= 12 else "am"))} {use("clock", h % 12 or 12, m)}'),
    case(say = '{use("clock", h % 12 or 12, m)}'),
])
# the part of the day of a time (a range says it once when both ends share it)
reader("part", args = ["t"], cases = [
    case(when = 't.get("part")', value = 'part_word(t["part"])'),
    case(when = 't.get("ap")', value = 'daypart(t["h"] % 12 or 12, t["ap"])'),
    case(value = '""'),
])
YEAR = '{" " + year(y) if y else ""}'
reader("date", cases = [
    case(when = "d and mo and noun", say = "{cardinal(d)} {month_name(mo)}" + YEAR + " {noun}"),  # 15 Nov तारीख: the written noun kept
    case(when = "d and mo", say = "{cardinal(d)} {month_name(mo)}" + YEAR),
    case(when = "mo", say = "{month_name(mo)}" + YEAR),
    case(when = 'not noun and next_in("date_noun")', say = "{cardinal(d)}"),      # the reply writes the noun next
    case(say = "{cardinal(d)} तारीख"),
])
# a joiner written between two parts (दस बजे और दो बजे): the word as written, aur in Devanagari
reader("joiner", cases = [case(value = '{"aur": "और"}.get(word.lower(), word)')])
reader("day", cases = [case(say = "{cardinal(d)}")])
reader("year", cases = [case(say = "{year(y)}")])
reader("decade", cases = [case(say = "{year(y)} के दशक")])
reader("fy", cases = [case(when = "to_y % 100 < 10", say = "{year(y)} से {year(to_y)}"),          # 2000-01: not "दो हज़ार एक"
                       case(say = "{year(y)} {cardinal(to_y % 100)}")])
reader("weekday", cases = [
    case(when = "nth", value = 'join(each("ordinal_obl", nth), " और ") + " " + weekday_name(wd)'),
    case(say = "{weekday_name(wd)}"),
])
