# RANGE: two numbers joined by a dash or a joiner word (each language's range_joiner cues). Ranges of money, times, dates
# and percentages are rules of those classes; this file holds the plain number range.

parse_rule(kind = "NUM", stage = "plain", id = "num.range", order = 20, on = "native", flags = "I",
           match = r"(<<num>>)<<range_sep>>(<<num>>)",
           when = 'float(g1.replace(",", "")) < float(g2.replace(",", ""))',
           value = '{"type": "num", "n": number_value(g1), "to": number_value(g2)}', examples = ["3-5", "10 se 15"])
