# CARDINAL: plain numbers (reader kind NUM). NUM is also the kind of ordinals, fractions, quantities with units and
# x-by-y: their shapes are in ORDINAL.star, FRACTION.star, MEASURE.star, SCORE.star and RANGE.star, slotted in by `order`.
#
# NUM stages: pre (on ASCII digits) -> strict -> more; `plain` and `fraction` are sub-chains that more calls.
load("//lib/shapes.star", "num_value")

# strict: digits with commas (an integer), or a short decimal
parse_rule(kind = "NUM", stage = "strict", id = "num.decimal", order = 10,
           match = r"\d{1,4}\.\d{1,2}", value = num_value("float(text)"), examples = ["2.5", "101.25"])
parse_rule(kind = "NUM", stage = "strict", id = "num.integer", order = 20,
           match = r"\d[\d,]*",
           value = num_value('int(text.replace(",", ""))') + ' if fullmatch(r"\\d{1,12}", text.replace(",", "")) else None',
           examples = ["7", "1,20,000"])

# pre: a Roman numeral (Class X, Sem VI), scale words (5M users, 2 lakh log), a plus (65+)
ROMAN_UNITS = {"": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9}
parse_rule(kind = "NUM", stage = "pre", id = "num.roman", order = 10, on = "ascii",
           match = r"(?=[IVXivx]{1,6}$)(?!I$)(X{0,3})(IX|IV|V?I{0,3})",
           when = "text and text.isupper()",
           value = num_value("10 * len(g1) + %r[g2]" % ROMAN_UNITS), examples = ["X", "VI", "XIV"])
parse_rule(kind = "NUM", stage = "pre", id = "num.scale_word", order = 40, on = "ascii", flags = "I",
           match = r"(<<num>>)\s*(<<scale:number>>)\b\.?",
           when = 'not (g2.lower() in ("m", "b") and (" " in text or g2.islower()))',    # 5M users yes; 30m no (metres? minutes?)
           let = {"v": 'float(g1.replace(",", ""))', "sc": "scale_multiplier(g2)"},
           value = '{"type": "num", "n": int(v) if is_int(v) else v, "scale_w": sc} if sc in (1000000, 1000000000) ' +
                   'else ({"type": "num", "n": int(round(v * sc))} if abs(v * sc - round(v * sc)) < 1e-6 else STOP)',
           examples = ["5M", "2 lakh", "2.5k"])
parse_rule(kind = "NUM", stage = "pre", id = "num.plus", order = 60, on = "ascii",
           match = r"(\d[\d,]*)\s*\+",
           let = {"inner": 'parse_extended("NUM", g1)'}, check = "inner",
           value = 'merge(inner, {"plus": True})', examples = ["65+", "18+"])

# more: after x-by-y (SCORE), fractions (FRACTION) and units (MEASURE), the plain forms
parse_rule(kind = "NUM", stage = "more", id = "num.plain", order = 40, match = r"(?s).*",
           value = 'stage("NUM", "plain", raw)')

# plain: after ordinals (ORDINAL) and ranges (RANGE): 10k, a negative, Indian / Western commas
parse_rule(kind = "NUM", stage = "plain", id = "num.thousands_k", order = 30, on = "native",
           match = r"(\d+(?:\.\d+)?)\s*([kK])", value = num_value("int(round(float(g1) * 1000))"))   # reached through sub-chains (a unit's number)
parse_rule(kind = "NUM", stage = "plain", id = "num.negative", order = 40, on = "native",
           match = r"-\s*(\d{1,9})", value = num_value("-int(g1)"))
parse_rule(kind = "NUM", stage = "plain", id = "num.grouped", order = 50, on = "native",
           match = r"(\d{1,3}(?:,\d{2,3})+|\d{1,12})(?:\.(\d{1,3}))?", value = num_value("number_value(text)"),
           examples = ["12,000.50"])
