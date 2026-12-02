# SCORE: numbers read together that are not a range (reader kind NUM with `by`): 24x7, 140/90, 4.5/5, a ratio 3:1.
# A SCORE span itself is read straight to words by tags/score.py with each language's score_join reader.

parse_rule(kind = "NUM", stage = "pre", id = "num.rating", order = 50, on = "ascii",
           match = r"(\d{1,4}(?:\.\d+)?)\s*/\s*(\d{1,3})", when = '"." in g1',
           value = '{"type": "num", "n": float(g1), "by": int(g2)}', examples = ["4.5/5"])
parse_rule(kind = "NUM", stage = "pre", id = "num.ratio", order = 80, on = "ascii",
           match = r"(\d{1,3}):(\d{1,3})", when = "len(g2) == 1 or int(g2) > 59",         # 3:1, 16:9 a ratio; 10:30 is a time
           value = '{"type": "num", "n": int(g1), "by": int(g2), "ratio": True}', examples = ["3:1", "16:9"])
parse_rule(kind = "NUM", stage = "pre", id = "num.over", order = 90, on = "ascii",
           match = r"(\d{1,4})\s*/\s*(\d{1,4})",
           when = 'stage("NUM", "fraction", text) is None and not (g1 == "24" and g2 == "7")',
           value = '{"type": "num", "n": int(g1), "by": int(g2)}', examples = ["140/90", "14/7"])
parse_rule(kind = "NUM", stage = "more", id = "num.times", order = 10, on = "ascii", flags = "I",
           match = r"(\d{1,4})\s*(?:x|×|\*|/)\s*(\d{1,4})",
           when = 'not (text.count("/") and not (g1 == "24" and g2 == "7"))',
           value = '{"type": "num", "n": int(g1), "by": int(g2)}', examples = ["24x7", "24/7", "10x12"])
