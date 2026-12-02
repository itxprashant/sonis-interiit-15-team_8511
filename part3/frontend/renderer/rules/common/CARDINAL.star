load("//lib/shapes.star", "marked")

# CARDINAL: any other number (counts, quantities of things, ages, positions, decimals, roman numerals). The number shapes
# here (NUMBER, SCALED, QUANTITY) are what every number class is built from.
klass("CARDINAL", chain = ["grammar", "grammar:SCORE", "grammar:MEASURE", "trim", "llm", "baseline"], absorb = ["hour_after"])   # 132/67 · 4:30 | ghante

# NUMBER: a number as written, an integer (Indian or Western grouping) or a decimal; a Hindi fraction word before an
# integer adds to it (saade 4 = 4.5, paune 5 = 4.75).
rule("NUMBER", bind("n", typed("decimal")), id = "decimal", value = "num(n)",
     examples = [example("2.5", "CARDINAL", value = {"kind": "number", "n": 2.5})])
rule("NUMBER", bind("n", typed("int")), id = "integer", value = "num(n)",
     examples = [example("1,20,000", "CARDINAL", value = {"kind": "number", "n": 120000})])
rule("NUMBER", seq(bind("f", lex("fraction_word")), bind("n", typed("int"))), id = "fraction_word",
     value = 'num(n + f["frac"], said_frac = f["frac"])')

# SCALED: a number and its scale word (2.5 lakh, 10k, 5M, 2,3 million); a scale of a scaled number multiplies (77 हजार
# करोड़); a stand-alone fraction word is a number only before a scale (dedh lakh).
rule("SCALED", seq(bind("q", ref("NUMBER")), bind("s", lex("scale_word"))), id = "word", value = "scaled(q, s)",
     examples = [example("2 lakh", "CARDINAL", value = {"kind": "number", "n": 2, "scale": "lakh"})])
rule("SCALED", seq(bind("q", ref("NUMBER")), glued(bind("s", lex("scale_letter_cs")))), id = "letter", value = "scaled(q, s)",
     examples = [example("10k", "CARDINAL", value = {"kind": "number", "n": 10, "scale": "thousand"})])
rule("SCALED", seq(bind("q", ref("NUMBER")), spaced(bind("s", lex("scale_letter_cs")))), id = "letter_apart",
     when = 's["written"] in ("k", "K")', value = "scaled(q, s)")          # 30 k: a thousand written apart
rule("SCALED", seq(bind("n", typed("eu_decimal")), bind("s", lex("scale_word"))), id = "decimal_comma",
     value = "scaled(num(n), s)")
rule("SCALED", seq(bind("f", lex("fraction_word_alone")), bind("s", lex("scale_word"))), id = "fraction_word",
     value = 'scaled(num(f["frac"]), s)')
rule("SCALED", seq(bind("q", ref("NUMBER")), bind("a", lex("scale_word")), bind("s", lex("scale_word"))), id = "scale_of_scale",
     value = "scale_of_scale(q, a, s)", when = 'a["scale"] in ("thousand", "lakh") and s["scale"] == "crore"',
     examples = [example("77 hazaar crore", "CARDINAL", says = {"hi": "सतहत्तर हज़ार करोड़"}),
                 example("28 लाख करोड़", "CARDINAL", says = {"hi": "अट्ठाईस लाख करोड़"})])

# QUANTITY: a number, scaled or not; scaled parts in descending order add up (4 lakh 50 thousand, 2 லட்சம் 35 ஆயிரம்).
rule("QUANTITY", bind("parts", many(ref("SCALED"), min = 2, max = 4)), id = "compound", value = "compound(parts)",
     examples = [example("4 lakh 50 thousand", "CARDINAL", value = {"kind": "number", "n": 450000})])
rule("QUANTITY", ref("SCALED"), id = "scaled")
rule("QUANTITY", ref("NUMBER"), id = "number")

rule("CARDINAL_FORM", ref("QUANTITY"), id = "quantity")
rule("CARDINAL_FORM", bind("n", typed("roman")), id = "roman", value = "num(n, roman = True)",
     examples = [example("XII", "CARDINAL", value = {"kind": "number", "n": 12, "roman": True})])
marked(rule, "CARDINAL", "CARDINAL_FORM")
