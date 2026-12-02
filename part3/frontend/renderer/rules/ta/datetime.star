# Clock times with மணி and the part of the day first (மாலை நான்கரை மணி); a written case ending stays (நான்கு மணிக்கு);
# dates month first (நவம்பர் பதினைந்து); a date written in digits the Tamil way (month, ordinal day, தேதி).
reader("clock", args = ["h", "m"], cases = [
    case(when = "m == 0", say = "{hour_word(h)} மணி"),
    case(when = "m == 30", say = "{half_hour_word(h)} மணி"),
    case(say = "{hour_word(h)} மணி {cardinal(m)} நிமிடம்"),
])
# the part of the day is not said again after the reply's own period word, unless the time wrote its own (காலை 10 மணி முதல் மதியம் 1 மணி)
reader("time", cases = [
    case(when = "bare_clock", value = 'cardinal(h % 12 or 12) if m == 0 else use("clock", h % 12 or 12, m)'),
    # a duration written like a clock (4:15 மணி நேரம்): hours and minutes, the clock word taken in
    case(when = 'clock == "மணி" and not bare_clock and fullmatch("நேரம்.*", next() or "")', value = 'use("clock", h, m)'),
    # h:mm with a written clock word (7:15 மணிக்கு): the minutes before the clock word, which keeps its ending: ஏழு பதினைந்து மணிக்கு
    case(when = 'clock and m not in (0, 30) and not bare_clock',
         let = {"pre": 'part_ta(part, h, ap) if period or not prev_in("period") else ""'},
         value = 'join([pre, hour_word(h % 12 or 12), cardinal(m), clock])'),
    case(let = {"pre": 'part_ta(part, h, ap) if period or not prev_in("period") else ""',
                "said": 'use("clock", h % 12 or 12, m)'},
         value = 'join([pre, with_ending(said, clock, "மணி")])'),
])
YEAR = '{" " + cardinal(y) if y else ""}'
reader("date", cases = [
    case(when = 'numeric and d and mo and (next_starts("date_noun") or matches("[0-9] *தேதி", written))', say = '{cardinal(y) + " " if y else ""}{month_name(mo)} {ordinal_date(d)}{" " + noun if noun else ""}'),
    case(when = "numeric and d and mo", say = "{month_name(mo)} {ordinal_date(d)} தேதி" + YEAR),
    case(when = "noun and mo and ordinal", say = "{month_name(mo)} {ordinal_date(d)}" + YEAR + " {noun}"),   # ஜூன் 13-ஆம் தேதி
    case(when = "noun and mo", say = "{month_name(mo)} {cardinal(d)}" + YEAR + " {noun}"),       # ஆகஸ்ட் பன்னிரண்டு ... தேதிக்குள்
    case(when = "noun and ordinal", say = "{ordinal_date(d)} {noun}"),                          # 8ஆம் தேதி: எட்டாம் தேதி
    case(when = "noun", say = "{cardinal(d)} {noun}"),                                          # 18 தேதி: பதினெட்டு தேதி
    case(when = "d and mo", say = "{month_name(mo)} {cardinal(d)}" + YEAR),
    case(when = "mo", say = "{month_name(mo)}" + YEAR),
    case(when = 'next_starts("date_noun")', say = "{ordinal_date(d)}"),
    case(say = "{ordinal_date(d)} தேதி"),
])
# a joiner written between two parts (பத்து மணி மற்றும் இரண்டு மணி): the word as written
reader("joiner", cases = [case(value = "word")])
reader("day", cases = [case(say = "{cardinal(d)}")])
# a year keeps the words written with it: 2015ஆம் / 2019 ஆம் ஆண்டு are ordinal (இரண்டாயிரத்துப் பத்தொன்பதாம் ஆண்டு),
# 2019 ஆண்டு keeps its ஆண்டு
reader("year", cases = [
    case(when = 'ordinal or matches("^(ஆம்|ம்)", after or "")', value = 'join([ordinal_date(y), "ஆண்டு" if matches("ஆண்டு", after or "") else ""])'),
    case(when = "after", value = "join([cardinal(y), after])"),
    case(say = "{cardinal(y)}"),
])
reader("decade", cases = [case(say = '{re_sub("ம்$", "ங்", cardinal(y))}கள்')])      # 1990s: ...தொண்ணூறுகள்; 2000s: இரண்டாயிரங்கள்
reader("fy", cases = [case(when = "to_y % 100 < 10", say = "{cardinal(y)} முதல் {cardinal(to_y)}"),   # 2000-01: not one year
                       case(say = "{cardinal(y)} {cardinal(to_y % 100)}")])
reader("weekday", cases = [
    case(when = "nth", value = 'join(each("ordinal", nth), " மற்றும் ") + " " + weekday_name(wd)'),
    case(say = "{weekday_name(wd)}"),
])
