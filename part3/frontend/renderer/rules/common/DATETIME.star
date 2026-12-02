load("//lib/shapes.star", "range_of")

# DATETIME: a calendar date, a clock time or a year; clock words and AM/PM are inside the span (prompt v5a). The tag leaves
# open which of these it is: the alternatives of DATETIME below decide, in this order:
#   1. a time with a colon or a clock cue (4:30, 9 baje, 4 PM, 16:30 hrs, saade 4 baje)
#   2. a date (15/08/2025, 15 Nov, Nov 15, 2025-08-15, 8ஆம் தேதி, 5 tareekh)
#   3. a month with a year (Nov 2026, Dec '26, a card expiry 11/26)
#   4. a financial year, a decade, a year (FY 2024-25, 1990s, 2019)
#   5. a time written h.mm with no cue (4.30; 15.11 is a date, by 2)
#   6. a day of the week, and a bare day of the month
#   7. a date and a time together (15 Nov 4:30 PM)
klass("DATETIME", chain = ["grammar", "grammar:RANGE", "grammar:VEHICLE", "trim", "llm", "baseline"], absorb = ["clock_word", "date_noun"])

# ------------------------------------------------------------------------------------------------------------- times
rule("HM", seq(bind("h", typed("hour")), glued(bind("s", alt(lit(":"), lit(".")))), glued(bind("m", typed("min2")))), id = "hm",
     value = '{"h": h, "m": m, "sep": s}')
rule("CLOCK_CUE", lex("clock_word"), id = "word")
rule("AMPM", lex("ampm"), id = "word")

# h:mm or h.mm, with what may stand around it: a period word (subah, காலை), am / pm before (மு.ப) or after, a clock word.
rule("TIME", seq(opt(bind("p", lex("period"))), opt(bind("a0", lex("ampm"))), bind("c", ref("HM")), opt(bind("w", ref("CLOCK_CUE"))),
                 opt(bind("a", ref("AMPM"))), opt(bind("w2", ref("CLOCK_CUE"))), opt(bind("p2", lex("period")))),
     id = "hm_cued", when = 'c["sep"] == ":" or w or w2 or a or a0',
     value = 'time(c["h"], c["m"], (a or a0 or {}).get("ap"), w or w2, period = p or p2)',
     examples = [example("4:30", "DATETIME", says = {"hi": "साढ़े चार बजे", "en": "four thirty"}),
                 example("4.30 PM", "DATETIME", says = {"en": "four thirty P M"}),
                 example("7:30 बजे", "DATETIME", says = {"hi": "साढ़े सात बजे"})])
# the clock word before the hour (காலை மணி 9): a time, not a day of the month
rule("TIME", seq(opt(bind("p", lex("period"))), bind("w", ref("CLOCK_CUE")), bind("h", typed("hour"))), id = "cue_first",
     value = "time(h, 0, None, w, period = p)", examples = [example("காலை மணி 9", "DATETIME", says = {"ta": "காலை ஒன்பது மணி"})])
# an hour with a cue: 9 baje, 4 PM, 9am, 7 மணிக்கு, subah 6 baje
rule("TIME", seq(opt(bind("p", lex("period"))), opt(bind("a0", lex("ampm"))), bind("h", typed("hour")), opt(bind("w", ref("CLOCK_CUE"))),
                 opt(bind("a", ref("AMPM"))), opt(bind("w2", ref("CLOCK_CUE"))), opt(bind("p2", lex("period")))),
     id = "hour_cued", when = "w or w2 or a or a0 or p or p2",                      # raat 9, 12 noon, 12 midnight: a written part of the day
     value = 'time(h, 0, (a or a0 or {}).get("ap"), w or w2, period = p or p2)',
     examples = [example("9 baje", "DATETIME", says = {"hi": "नौ बजे"}), example("4 PM", "DATETIME", says = {"en": "four P M"}),
                 example("7 மணிக்கு", "DATETIME", says = {"ta": "ஏழு மணிக்கு"}),
                 example("12 noon", "DATETIME", says = {"hi": "दोपहर बारह बजे", "ta": "மதியம் பன்னிரண்டு மணி", "en": "twelve noon"}),
                 example("raat 2 baje", "DATETIME", says = {"hi": "रात दो बजे"})])
# a 24-hour time with hrs: 16:30 hrs, 2300 hrs (14 hrs alone is a duration: MEASURE)
rule("TIME", seq(bind("c", ref("HM")), lex("hrs_word")), id = "hm_hrs", when = 'c["sep"] == ":"',
     value = 'time(c["h"], c["m"], hrs = True)', examples = [example("16:30 hrs", "DATETIME", says = {"en": "sixteen thirty hours"})])
rule("TIME", seq(bind("h", typed("hh")), glued(bind("m", typed("min2"))), lex("hrs_word")), id = "hhmm_hrs",
     value = "time(h, m, hrs = True)", examples = [example("2300 hrs", "DATETIME", says = {"en": "twenty three hundred hours"})])
# a fraction word before the hour (saade 4 baje = 4:30, paune 5 = 4:45, dedh baje = 1:30)
rule("TIME", seq(opt(bind("p", lex("period"))), bind("f", lex("fraction_word")), bind("h", typed("hour")), opt(bind("w", ref("CLOCK_CUE"))),
                 opt(bind("a", ref("AMPM")))),
     id = "fraction_word", when = "1 <= h <= 12",
     value = 'time((h - 1 or 12) if f["frac"] < 0 else h, {0.5: 30, 0.25: 15, -0.25: 45}[f["frac"]], (a or {}).get("ap"), w, period = p)',   # paune 1 = 12:45, not 0:45 (night)
     examples = [example("saade 4 baje", "DATETIME", says = {"hi": "साढ़े चार बजे"}),
                 example("पौने 1 बजे", "DATETIME", says = {"hi": "पौने एक बजे"})])
rule("TIME", seq(bind("f", lex("fraction_word_alone")), bind("w", ref("CLOCK_CUE"))), id = "fraction_word_alone",
     value = 'time(int(f["frac"]), 30, None, w)', examples = [example("dedh baje", "DATETIME", says = {"hi": "डेढ़ बजे"})])
# h.mm with no cue: a time when it cannot be a day and a month (4.30, 16.30); 15.11 is a date
rule("TIME_UNCUED", bind("c", ref("HM")), id = "hm", when = 'c["h"] <= 12 or c["m"] > 12',
     value = 'time(c["h"], c["m"])')

# ------------------------------------------------------------------------------------------------------------- dates
rule("DSEP", alt(lit("/"), lit("-"), lit(".")), id = "sep")
rule("YEAR_ANY", typed("year4"), id = "four")
rule("YEAR_ANY", typed("yy"), id = "two", value = "full_year(int(text))")
# an apostrophe year ('26) is the two-digit number, said as it is written (twenty six), not 2026
rule("YEAR_ANY", seq(alt(lit("'"), lit("’")), glued(bind("y", typed("yy")))), id = "apostrophe", value = "y")

# numeric: d/m/y, d/m, y-m-d (the same separator twice)
rule("DATE", seq(bind("d", typed("day")), glued(bind("s1", ref("DSEP"))), glued(bind("mo", typed("month_num"))),
                 glued(bind("s2", ref("DSEP"))), glued(bind("y", alt(typed("year4"), typed("yy")))), opt(spaced(bind("t", lex("date_noun"))))),
     id = "d_m_y", when = "s1 == s2", value = 'date(d, mo, full_year(y), numeric = True, noun = t and t["written"])',
     examples = [example("15/08/2025", "DATETIME", says = {"en": "fifteenth August twenty twenty five"}),
                 example("15-08-25", "DATETIME", value = {"kind": "date", "d": 15, "mo": 8, "y": 2025, "numeric": True})])
rule("DATE", seq(bind("y", typed("year4")), glued(lit("-")), glued(bind("mo", typed("month_num"))), glued(lit("-")),
                 glued(bind("d", typed("day")))), id = "iso", value = "date(d, mo, y, numeric = True)",
     examples = [example("2025-08-15", "DATETIME", value = {"kind": "date", "d": 15, "mo": 8, "y": 2025, "numeric": True})])
rule("DATE", seq(bind("d", typed("day")), glued(bind("s", alt(lit("/"), lit(".")))), glued(bind("mo", typed("month_num")))), id = "d_m",
     when = 's == "/" or d > 12', value = "date(d, mo, numeric = True)",     # 10.05 is a time (TIME_UNCUED)
     examples = [example("15/08", "DATETIME", says = {"hi": "पंद्रह अगस्त"})])
# words: 15 Nov [2025], 15th of August, 2025, 19-Nov, 15 अगस्त, 8-ம் March, 15nov
rule("DAY", seq(bind("d", typed("day")), opt(seq(opt(lit("-")), lex("ordinal_suffix")))), id = "day", value = "d")
rule("DATE", seq(bind("d", ref("DAY")), opt(lex("of_word")), opt(lit("-")), bind("mo", lex("month")), opt(lit(".")), opt(lit(",")),
                 opt(lit("-")), opt(bind("y", ref("YEAR_ANY"))), opt(bind("t", lex("date_noun")))),
     id = "day_month", value = 'date(d, mo["mo"], y, noun = t and t["written"])',
     examples = [example("15 Nov", "DATETIME", says = {"hi": "पंद्रह नवंबर", "en": "fifteenth November", "ta": "நவம்பர் பதினைந்து"}),
                 example("15th of August, 2025", "DATETIME", value = {"kind": "date", "d": 15, "mo": 8, "y": 2025}),
                 example("19-Nov", "DATETIME", value = {"kind": "date", "d": 19, "mo": 11})])
rule("DATE", seq(bind("d", typed("day")), glued(bind("mo", lex("month"))), opt(bind("y", typed("year4")))), id = "glued_month",
     value = 'date(d, mo["mo"], y)')
# a month, an ordinal day and the date noun (ஜூன் 13-ஆம் தேதி): the ordinal is kept (DAY drops it)
rule("DATE", seq(bind("mo", lex("month")), bind("d", typed("day")), opt(lit("-")), lex("ordinal_suffix"), bind("t", lex("date_noun")),
                 opt(bind("y", typed("year4")))),
     id = "month_ordinal_day_noun", value = 'date(d, mo["mo"], y, noun = t["written"], ordinal = True)',
     examples = [example("ஜூன் 13-ஆம் தேதி", "DATETIME", says = {"ta": "ஜூன் பதின்மூன்றாம் தேதி"})])
rule("DATE", seq(bind("mo", lex("month")), opt(lit(".")), opt(lit("-")), bind("d", ref("DAY")), opt(lit(",")), opt(bind("y", ref("YEAR_ANY"))),
                 opt(bind("t", lex("date_noun")))),
     id = "month_day", value = 'date(d, mo["mo"], y, noun = t and t["written"])',
     examples = [example("Nov 15, 2025", "DATETIME", value = {"kind": "date", "d": 15, "mo": 11, "y": 2025})])
# a day with its date noun (5 tareekh, 8ஆம் தேதி, 8ஆம் தேதி March 2027), the noun's case ending kept
rule("DATE", seq(bind("d", typed("day")), opt(lit("-")), lex("ordinal_suffix"), bind("t", lex("date_noun")), opt(bind("mo", lex("month"))),
                 opt(bind("y", typed("year4")))),
     id = "ordinal_day_noun", value = 'date(d, (mo or {}).get("mo"), y, noun = t["written"], ordinal = True)',
     examples = [example("8ஆம் தேதி", "DATETIME", says = {"ta": "எட்டாம் தேதி"})])
rule("DATE", seq(bind("d", ref("DAY")), bind("t", lex("date_noun")), opt(bind("mo", lex("month"))), opt(bind("y", typed("year4")))),
     id = "day_noun", value = 'date(d, (mo or {}).get("mo"), y, noun = t["written"])',
     examples = [example("5 tareekh", "DATETIME", says = {"hi": "पाँच तारीख"})])
rule("DATE", seq(bind("mo", lex("month")), bind("d", ref("DAY")), bind("t", lex("date_noun")), opt(bind("y", typed("year4")))),
     id = "month_day_noun", value = 'date(d, mo["mo"], y, noun = t["written"])')

rule("MONTH_YEAR", seq(bind("mo", lex("month")), opt(lit(".")), opt(lit(",")), bind("y", alt(typed("year4"), ref("YEAR_ANY")))),
     id = "words", value = 'date(None, mo["mo"], y)', examples = [example("Dec '26", "DATETIME", value = {"kind": "date", "d": None, "mo": 12, "y": 26},
                                          says = {"en": "December twenty six", "hi": "दिसंबर छब्बीस", "ta": "டிசம்பர் இருபத்தாறு"}),
                            example("Dec 2026", "DATETIME", says = {"en": "December twenty twenty six", "hi": "दिसंबर दो हज़ार छब्बीस"})])
rule("MONTH_YEAR", seq(bind("mo", typed("month_num")), glued(lit("/")), glued(bind("y", alt(typed("year4"), typed("yy"))))),
     id = "card_expiry", when = "y > 12 or y >= 1900", value = "date(None, mo, full_year(y))",
     examples = [example("11/26", "DATETIME", value = {"kind": "date", "d": None, "mo": 11, "y": 2026})])

# ------------------------------------------------------------------------------------------------------------- years
rule("YEAR", seq(alt(lit("'"), lit("’")), glued(bind("y", typed("yy")))), id = "short", value = "num(y)",
     examples = [example("'26", "DATETIME", says = {"en": "twenty six", "hi": "छब्बीस", "ta": "இருபத்தாறு"})])
rule("YEAR", seq(opt(lex("year_word_before")), bind("y", typed("year4")), opt(glued(bind("o", lex("ordinal_suffix")))),
                 opt(bind("a", lex("year_word_after")))), id = "year",
     value = '{"kind": "year", "y": y, "ordinal": o is not None, "after": a["written"] if a else None}', examples = [example("2019", "DATETIME", says = {"en": "twenty nineteen"})])
rule("DECADE", seq(bind("y", typed("decade")), opt(glued(alt(lit("'"), lit("’")))), glued(alt(lit("s"), lex("decade_suffix")))), id = "decade",
     value = '{"kind": "decade", "y": y}', examples = [example("1990s", "DATETIME", says = {"en": "nineteen nineties"})])
# 2024-25, FY 2024-2025; a bare 2004-2005 is a range of two years, not a financial year (only after FY / वित्त वर्ष)
rule("FY", seq(opt(bind("w", lex("fy_word"))), bind("a", typed("year4")), lit("-"), bind("b", alt(typed("year4"), typed("yy")))), id = "fy",
     when = "(b if b > 99 else year2(b, a)) == a + 1 and (b <= 99 or w)",
     value = '{"kind": "fy", "y": a, "to_y": b if b > 99 else year2(b, a)}',
     examples = [example("FY 2024-25", "DATETIME", says = {"en": "twenty twenty four twenty five"})])

# ------------------------------------------------------------------------------------------------------------- days
rule("WEEKDAY", seq(bind("w", lex("weekday")), opt(lit("."))), id = "day", value = '{"kind": "weekday", "wd": w["wd"]}',
     examples = [example("Sat", "DATETIME", says = {"en": "Saturday"})])
rule("WEEKDAY", seq(bind("ns", many(ref("NTH"), min = 1, max = 3, between = opt(alt(lit("&"), lit(","), lex("and_word"))))),
                    bind("w", lex("weekday"))), id = "nth_day", value = '{"kind": "weekday", "wd": w["wd"], "nth": ns}',
     examples = [example("2nd & 4th Sat", "DATETIME", says = {"en": "second and fourth Saturday"})])
rule("NTH", seq(bind("n", typed("int")), glued(lex("ordinal_suffix"))), id = "nth", value = "n")
rule("DAY_ONLY", bind("d", ref("DAY")), id = "day", value = "date(d)")
range_of(rule, "WEEKDAY_RANGE", "WEEKDAY")                  # Mon-Fri, Sat-Sun

rule("DATETIME_ONE", ref("TIME"), id = "time")
rule("DATETIME_ONE", ref("DATE"), id = "date")
rule("DATETIME_ONE", ref("MONTH_YEAR"), id = "month_year")
rule("DATETIME_ONE", ref("FY"), id = "fy")
rule("DATETIME_ONE", ref("DECADE"), id = "decade")
rule("DATETIME_ONE", ref("YEAR"), id = "year")
rule("DATETIME_ONE", ref("TIME_UNCUED"), id = "time_uncued")
rule("DATETIME_ONE", ref("WEEKDAY"), id = "weekday")
rule("DATETIME_ONE", ref("WEEKDAY_RANGE"), id = "weekday_range")
rule("DATETIME", ref("DATETIME_ONE"), id = "one")
rule("DATETIME", ref("DAY_ONLY"), id = "day_only", examples = [example("15", "DATETIME", value = {"kind": "date", "d": 15, "mo": None})])
# an ISO timestamp (2025-12-05T02:30): the date, then the time on the 24-hour clock (02:30 is at night)
rule("DATETIME", seq(bind("d", ref("DATE")), glued(lit("T")), glued(bind("c", ref("HM")))), id = "iso_timestamp",
     when = 'd.get("y") and c["sep"] == ":"',
     value = '{"kind": "seq", "items": [d, time(c["h"], c["m"], "am" if 1 <= c["h"] < 12 else None, h24 = True)]}',
     examples = [example("2025-12-05T02:30", "DATETIME", says = {"hi": "पाँच दिसंबर दो हज़ार पच्चीस रात ढाई बजे"})])
# a clock time with its time zone (20:45 IST): the zone spelled after the time (rules/en/language.star lexicon timezone)
rule("DATETIME", seq(bind("t", ref("TIME")), bind("z", lex("timezone"))), id = "time_zone",
     value = 'seq_of([t, {"kind": "letters", "words": [z["written"].upper()]}], [])',
     examples = [example("20:45 IST", "DATETIME", says = {"en": "twenty forty five I S T"})])
# Parts written together (15 Nov 4:30 PM, 10 बजे और 2 बजे): a joiner word between two parts is kept (and, और, மற்றும், 15 Nov को 4:30);
# a word that joins the ends of a range (से, तक) is not one: the RANGE grammar reads those.
rule("JOINER", bind("w", lex("and_word")), id = "and", value = "w")
rule("JOINER", bind("w", lex("postposition")), id = "postposition",
     when = 'not in_lex("range_joiner", w["written"]) and not in_lex("range_close", w["written"])', value = "w")
rule("DATETIME", seq(bind("a", ref("DATETIME_ONE")), opt(glued(lit(","))), opt(bind("j", ref("JOINER"))), bind("b", ref("DATETIME_ONE")),
                     opt(glued(lit(","))), opt(bind("k", ref("JOINER"))), bind("c", ref("DATETIME_ONE"))),
     id = "together3", value = "seq_of([a, b, c], [j, k])")
rule("DATETIME", seq(bind("a", ref("DATETIME_ONE")), opt(glued(lit(","))), opt(bind("j", ref("JOINER"))), bind("b", ref("DATETIME_ONE"))),
     id = "together", value = "seq_of([a, b], [j])",
     examples = [example("15 Nov 4:30 PM", "DATETIME", value = {"kind": "seq", "items": [{"kind": "date", "d": 15, "mo": 11},
                                                                                    {"kind": "time", "h": 4, "m": 30, "ap": "pm"}]}),
                 example("15 Nov को 4:30 बजे", "DATETIME", says = {"hi": "पंद्रह नवंबर को साढ़े चार बजे"}),
                 example("10 बजे और 2 बजे", "DATETIME", says = {"hi": "दस बजे और दो बजे"}),
                 example("10 மணி மற்றும் 2 மணி", "DATETIME", says = {"ta": "பத்து மணி மற்றும் இரண்டு மணி"})])

# What a plain word the tagger missed may be read as (PLAIN.star): a cued time, a date, a month with its year.
rule("DATETIME_CUED", ref("TIME"), id = "time")
rule("DATETIME_CUED", ref("DATE"), id = "date")
rule("DATETIME_CUED", ref("MONTH_YEAR"), id = "month_year")
