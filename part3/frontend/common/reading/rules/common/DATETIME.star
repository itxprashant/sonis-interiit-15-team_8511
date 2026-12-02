# DATETIME: the written shapes of dates (reader kind DATE) and clock times (TIME), shared by every language.
# A language's own date shapes (Tamil 8ஆம் தேதி) are in rules/<lang>/DATETIME.star, slotted in by `order`.
#
# Stages run in this order for every fact: pre (first), strict (on the text as written, then cleaned), more.
# A rule: match= regex (full match) on the text `on=` names; when= skips the rule if false; let= names; check= stops the
# stage (no parse) if false; value= the spec. g1, g2 ... are the regex groups.

load("//lib/shapes.star", "MONTH_WORD", "ORD", "date_value")

# ------------------------------------------------------------------------------------------------------------- DATE
# strict: d/m, d/m/y, '15 Aug [2025]', 'Aug 15[, 2025]' (English month words)
parse_rule(kind = "DATE", stage = "strict", id = "date.d_m", order = 10,
           match = r"(\d{1,2})[/.-](\d{1,2})",
           when = "1 <= int(g1) <= 31 and 1 <= int(g2) <= 12",
           value = '{"type": "date", "d": int(g1), "mo": int(g2), "y": None}',
           examples = ["15/08", "15.08"])
parse_rule(kind = "DATE", stage = "strict", id = "date.d_m_y", order = 20,
           match = r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})",
           check = "1 <= int(g1) <= 31 and 1 <= int(g2) <= 12",
           value = date_value("int(g1)", "int(g2)", "int(g3) + 2000 if int(g3) < 100 else int(g3)"),
           examples = ["15/08/2025", "15-08-25"])
parse_rule(kind = "DATE", stage = "strict", id = "date.d_month_en", order = 30, flags = "I",
           match = r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([A-Za-z]+)\.?(?:\s*,?\s*(\d{4}))?",
           when = "english_month(g2)", check = "1 <= int(g1) <= 31",
           value = date_value("int(g1)", "english_month(g2)", "int(g3) if g3 else None"),
           examples = ["15 Aug", "15th of August, 2025"])
parse_rule(kind = "DATE", stage = "strict", id = "date.month_en_d", order = 40, flags = "I",
           match = r"([A-Za-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{4}))?",
           when = "english_month(g1)", check = "1 <= int(g2) <= 31",
           value = date_value("int(g2)", "english_month(g1)", "int(g3) if g3 else None"),
           examples = ["Aug 15", "Nov 15, 2025"])

# more: ISO, native month words, a short run of days, card expiry (on the text with native words in English)
YEAR_2_4 = "(2000 + int(%s) if len(%s) == 2 else int(%s)) if %s else None"
parse_rule(kind = "DATE", stage = "more", id = "date.iso", order = 10, on = "native",
           match = r"(\d{4})-(\d{1,2})-(\d{1,2})",
           when = "1 <= int(g3) <= 31 and 1 <= int(g2) <= 12",
           value = date_value("int(g3)", "int(g2)", "int(g1)"),
           examples = ["2025-08-15"])
parse_rule(kind = "DATE", stage = "more", id = "date.d_month", order = 20, on = "native", flags = "I",
           match = r"(\d{1,2})(?:st|nd|rd|th)?[\s\-.]+(?:of\s+)?([^\d\s,.\-']+)\.?(?:[\s\-,']+(\d{2}|\d{4}))?",
           when = "month_number(g2) and 1 <= int(g1) <= 31",
           value = date_value("int(g1)", "month_number(g2)", YEAR_2_4 % ("g3", "g3", "g3", "g3")),
           examples = ["15 अगस्त", "19-Nov"])
parse_rule(kind = "DATE", stage = "more", id = "date.month_day_range", order = 30, on = "native", flags = "I",
           match = r"([^\d\s,.\-]+)\.?\s+(\d{1,2})<<range_sep>>(\d{1,2})(?:\s*,?\s*(\d{4}))?",
           when = "month_number(g1) and 1 <= int(g2) < int(g3) <= min(31, int(g2) + 10)",      # a short run of days, not a year
           value = '{"type": "date", "d": int(g2), "to_d": int(g3), "mo": month_number(g1), "y": int(g4) if g4 else None}',
           examples = ["Nov 10-12", "மே 23-26"])
parse_rule(kind = "DATE", stage = "more", id = "date.month_d", order = 40, on = "native", flags = "I",
           match = r"([^\d\s,.\-]+)\.?[\s\-]+(\d{1,2})(?:st|nd|rd|th)?(?:[\s,\-']+(\d{2}|\d{4}))?",
           when = "month_number(g1) and 1 <= int(g2) <= 31",
           value = date_value("int(g2)", "month_number(g1)", YEAR_2_4 % ("g3", "g3", "g3", "g3")),
           examples = ["ஆகஸ்ட் 15"])
parse_rule(kind = "DATE", stage = "more", id = "date.day_range_month", order = 50, on = "native", flags = "I",
           match = r"(\d{1,2})<<range_sep>>(\d{1,2})(?:st|nd|rd|th)?\s+([^\d\s,.\-]+)\.?(?:\s*,?\s*(\d{4}))?",
           when = "month_number(g3) and 1 <= int(g1) < int(g2) <= 31",
           value = '{"type": "date", "d": int(g1), "to_d": int(g2), "mo": month_number(g3), "y": int(g4) if g4 else None}',
           examples = ["10-12 Nov", "12 முதல் 14 Dec"])
parse_rule(kind = "DATE", stage = "more", id = "date.card_expiry", order = 60, on = "native",
           match = r"(0?[1-9]|1[0-2])\s*/\s*(\d{2}|20\d{2})",
           when = "len(g2) == 4 or int(g2) > 12",
           value = '{"type": "date", "d": None, "mo": int(g1), "y": int(g2) + 2000 if int(g2) < 100 else int(g2)}',
           examples = ["11/26", "03/2027"])

# pre: days of the week, two full dates, [a language's own shapes at 30-39], month + apostrophe year, financial years,
# decades, bare years, '15nov'
parse_rule(kind = "DATE", stage = "pre", id = "date.weekday", order = 10,
           resolver = "frontend.common.reading.tags.dates:parse_weekday", examples = ["Sat", "Mon-Fri", "2nd & 4th Sat"])
parse_rule(kind = "DATE", stage = "pre", id = "date.until", order = 20,
           resolver = "frontend.common.reading.tags.dates:parse_until", examples = ["15 Jul 1903 - 2 Oct 1975"])
parse_rule(kind = "DATE", stage = "pre", id = "date.month_apostrophe_year", order = 40, on = "native", flags = "I",
           match = r"(?:(\d{1,2})(?:st|nd|rd|th)?[\s\-]+)?(" + MONTH_WORD + r")\.?[\s,]*['’](\d{2})",
           when = "month_number(g2) and (g1 is None or 1 <= int(g1) <= 31)",
           value = '{"type": "date", "d": int(g1) if g1 else None, "mo": month_number(g2), "y": 2000 + int(g3)}',
           examples = ["Dec '26", "09 Dec '26"])
parse_rule(kind = "DATE", stage = "pre", id = "date.financial_year", order = 50, on = "native", flags = "I",
           match = r"(?:<<cue:fy_word>>)?\s*((?:19|20)\d{2})\s*-\s*(\d{2}|(?:19|20)\d{2})",
           let = {"a": "int(g1)", "b": "int(g2) + (int(g1) // 100) * 100 if int(g2) < 100 else int(g2)"},
           value = '{"type": "date", "d": None, "mo": None, "y": a, "to_y": b, "year": True} if b == a + 1 or (b > a and len(g2) == 4) else None',
           examples = ["2024-25", "FY 2024-25", "1940-1960"])
parse_rule(kind = "DATE", stage = "pre", id = "date.decade", order = 60, on = "native",
           match = r"((?:1[1-9]|20)\d)0'?s",
           value = '{"type": "date", "d": None, "mo": None, "y": int(g1) * 10, "year": True, "decade": True}',
           examples = ["1990s"])
parse_rule(kind = "DATE", stage = "pre", id = "date.year", order = 70, on = "native", flags = "I",
           match = r"(?:(?:<<cue:year_before>>)\s+)?((?:1[1-9]|20)\d{2})(?:\s*(?:<<cue:year_after>>))?",
           value = '{"type": "date", "d": None, "mo": None, "y": int(g1), "year": True}',
           examples = ["2019", "सन 1999", "2019 ஆம் ஆண்டு"])
parse_rule(kind = "DATE", stage = "pre", id = "date.glued_month", order = 80, on = "native", flags = "I",
           match = r"(\d{1,2})(?:st|nd|rd|th)?(" + MONTH_WORD + r")(?:\s*,?\s*(\d{4}))?",
           when = "month_number(g2) and 1 <= int(g1) <= 31",
           value = date_value("int(g1)", "month_number(g2)", "int(g3) if g3 else None"),
           examples = ["15nov", "15Nov2026"])

# ------------------------------------------------------------------------------------------------------------- TIME
# strict: H[:MM] with an optional clock word and am/pm. 'hrs' makes a 24-hour time only after minutes (16:30 hrs): 14 hrs
# is a duration (MEASURE). A bare 0 is 12 am.
parse_rule(kind = "TIME", stage = "strict", id = "time.clock", order = 10, flags = "I",
           match = r"(\d{1,2})(?:[:.](\d{2}))?\s*(<<cue:clock_word:latin>>|hrs\.?|hours)?\s*(am|pm|a\.m\.?|p\.m\.?)?\s*(?:<<cue:clock_mark:latin>>)?",
           let = {"hrs": '(g3 or "").lower().rstrip(".") in ("hrs", "hours")', "ap": '(g4 or "").lower().replace(".", "") or None',
                  "h": "int(g1)", "mi": "int(g2 or 0)"},
           check = "not (hrs and g2 is None) and 0 <= h <= 23 and mi < 60 and not (ap and not 1 <= h <= 12)",
           value = 'merge(merge({"type": "time", "h": 12 if h == 0 and not ap else h, "m": mi}, ' +
                   '{"ap": "am" if h == 0 and not ap else ap} if (ap or h == 0) else {}), {"hrs": True} if hrs else {})',
           examples = ["4:30", "4.30 PM", "9 baje", "16:30 hrs"])
# more: a range of two times, or one time with native words and parts of the day
parse_rule(kind = "TIME", stage = "more", id = "time.native_or_range", order = 10,
           resolver = "frontend.common.reading.tags.clock:parse_more", examples = ["सुबह 6 बजे", "4-7 PM", "2300 hrs"])

# A NUM span shaped like a financial year (FY 2024-25) is read as a year range.
parse_rule(kind = "NUM", stage = "pre", id = "num.financial_year", order = 70, on = "ascii", flags = "I",
           match = r"(?:FY|F\.Y\.|AY)?\s*((?:19|20)\d{2})\s*-\s*(\d{2})",
           when = "int(g2) == int(g1) % 100 + 1",
           value = 'parse("DATE", text) or STOP', examples = ["FY 2024-25"])
