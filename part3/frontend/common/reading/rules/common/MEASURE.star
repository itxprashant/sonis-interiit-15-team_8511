# MEASURE: a number with a unit (5kg), a quantity per unit (1.5GB/day) (reader kind NUM), and percentages (PCT).

# NUM pre: a quantity per unit, a range with a unit
parse_rule(kind = "NUM", stage = "pre", id = "num.per_unit", order = 20, on = "ascii", flags = "I",
           match = r"(.+?)\s*(?:/|<<cue:per_word>>)\s*(<<per_units>>)\.?",
           when = "g1.strip()",
           let = {"inner": 'parse("NUM", g1.strip())'},
           value = 'merge(inner, {"per": g2.lower()}) if inner and inner["type"] == "num" else None',
           examples = ["1.5GB/day"])
parse_rule(kind = "NUM", stage = "pre", id = "num.range_unit", order = 30, on = "ascii", flags = "I",
           match = r"(<<num>>)<<range_sep>>(<<num>>)\s*(<<units>>)\.?",
           let = {"inner": 'parse("NUM", g1 + "-" + g2)'},
           value = 'merge(inner, {"unit": g3.lower()}) if inner and "to" in inner else None', examples = ["20-25°C"])
# NUM more: a number with a unit
parse_rule(kind = "NUM", stage = "more", id = "num.unit", order = 30, on = "ascii", flags = "I",
           match = r"(<<num>>)\s*(<<units>>)\.?",
           let = {"inner": 'stage("NUM", "plain", g1) or parse_strict("NUM", g1)'},
           value = 'merge(inner, {"unit": g2.lower()}) if inner and "to" not in inner else None',
           examples = ["5kg", "2 GB", "48 hrs"])

# PCT
parse_rule(kind = "PCT", stage = "strict", id = "pct.plain", order = 10, flags = "I",
           match = r"([\d.]+)\s*(?:%|percent|per cent|pct)", value = '{"type": "pct", "v": float(g1)}',
           examples = ["7.25%", "18 percent"])
parse_rule(kind = "PCT", stage = "more", id = "pct.per_annum", order = 10, on = "native", flags = "I",
           match = r"(.+?)\s*(?:<<cue:per_annum>>)",
           let = {"inner": 'parse_strict("PCT", g1) or stage("PCT", "more", g1)'}, check = "inner",
           value = 'merge(inner, {"per": "annum"})', examples = ["8% p.a."])
parse_rule(kind = "PCT", stage = "more", id = "pct.range", order = 20, on = "native", flags = "I",
           match = r"(<<num>>)\s*%?\s*(?:-|<<cue:percent_range_joiner>>)\s*(<<num>>)\s*(?:%|percent|per cent|pct)",
           when = 'float(g1.replace(",", "")) < float(g2.replace(",", ""))',
           value = '{"type": "pct", "v": float(g1.replace(",", "")), "to": float(g2.replace(",", ""))}',
           examples = ["10-15%", "3.5%-4%"])
parse_rule(kind = "PCT", stage = "more", id = "pct.native", order = 30, on = "native", flags = "I",
           match = r"(<<num>>)\s*(?:%|percent|per cent|pct|pc)", value = '{"type": "pct", "v": float(g1.replace(",", ""))}',
           examples = ["18 प्रतिशत"])
