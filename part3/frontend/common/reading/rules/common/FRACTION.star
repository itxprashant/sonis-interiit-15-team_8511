# FRACTION: ½ · 1½ · 1/2 · 3/4 · 2 1/2 (reader kind NUM, sub-chain `fraction`, called from NUM more and from SCORE rules).
GLYPHS = {"½": [1, 2], "¼": [1, 4], "¾": [3, 4], "⅓": [1, 3], "⅔": [2, 3]}
FR = '{"type": "num", "n": round(w + a / b, 6), "fr": [w, a, b]}'

parse_rule(kind = "NUM", stage = "fraction", id = "fraction.glyph", order = 10, on = "fraction_slash",
           match = r"(?:(\d{1,3})\s*)?([½¼¾⅓⅔])",
           let = {"w": "int(g1 or 0)", "a": "%r[g2][0]" % GLYPHS, "b": "%r[g2][1]" % GLYPHS},
           value = FR, examples = ["½", "1½"])
parse_rule(kind = "NUM", stage = "fraction", id = "fraction.slash", order = 20, on = "fraction_slash",
           match = r"(?:(\d{1,3})\s+)?(\d)\s*/\s*(\d{1,2})",
           when = "0 < int(g2) < int(g3)",
           let = {"w": "int(g1 or 0)", "a": "int(g2)", "b": "int(g3)"},
           value = FR, examples = ["1/2", "3/4", "2 1/2"])

parse_rule(kind = "NUM", stage = "more", id = "num.fraction", order = 20, on = "ascii", match = r"(?s).*",
           value = 'stage("NUM", "fraction", text)')
