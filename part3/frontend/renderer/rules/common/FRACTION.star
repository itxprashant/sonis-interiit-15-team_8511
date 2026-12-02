# FRACTION: a fraction on its own (½, 1½, 1/2, 2 1/2, 3/4). Value: fraction {w, a, b} (whole, numerator, denominator).
# A slash or ratio that is no fraction (1/1, 10/3, 4:1): read as a score or ratio (एक बटा एक, நான்குக்கு ஒன்று), never as bare digits.
klass("FRACTION", chain = ["grammar", "grammar:MEASURE", "grammar:SCORE", "grammar:CARDINAL", "trim", "llm", "baseline"])

rule("FRACTION_FORM", seq(opt(bind("w", typed("int"))), glued(bind("g", typed("glyph")))), id = "glyph",
     value = '{"kind": "fraction", "w": w or 0, "a": g[0], "b": g[1], "n": (w or 0) + g[0] / g[1]}',
     examples = [example("1½", "FRACTION", says = {"hi": "डेढ़", "en": "one and a half"})])
examples(example("½", "FRACTION", says = {"hi": "आधा", "ta": "அரை", "en": "half"}))
examples(example("⅓", "FRACTION", says = {"hi": "एक तिहाई", "ta": "மூன்றில் ஒரு பங்கு", "en": "one third"}),
         example("⅔", "FRACTION", says = {"hi": "दो तिहाई", "en": "two thirds"}),
         example("⅕", "FRACTION", says = {"hi": "एक बटा पाँच", "en": "one fifth"}),
         example("⅞", "FRACTION", says = {"hi": "सात बटा आठ", "en": "seven eighths"}),
         example("1⅓", "FRACTION", says = {"hi": "एक और एक तिहाई", "en": "one and one third"}),
         example("1¾", "FRACTION", says = {"hi": "पौने दो", "en": "one and three quarters"}))  # 3⁄4 and 3∕4 are folded to 3/4 before the grammar (tokens.pre_clean); tests/test_math_symbols.py
rule("FRACTION_FORM", seq(bind("w", typed("int")), spaced(bind("a", typed("int"))), lit("/"), bind("b", typed("int"))),
     id = "mixed", when = "0 < a < b <= 99", value = '{"kind": "fraction", "w": w, "a": a, "b": b, "n": w + a / b}',
     examples = [example("2 1/2", "FRACTION", says = {"hi": "ढाई"})])
rule("FRACTION_FORM", seq(bind("a", typed("int")), lit("/"), bind("b", typed("int"))), id = "slash",
     when = "0 < a < b <= 99", value = '{"kind": "fraction", "w": 0, "a": a, "b": b, "n": a / b}',
     examples = [example("3/4", "FRACTION", says = {"hi": "तीन चौथाई", "en": "three quarters"})])
rule("FRACTION", ref("FRACTION_FORM"), id = "form")
