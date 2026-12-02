load("//lib/shapes.star", "marked")

# MONEY: an amount of money; the currency mark or word, the number and the scale word are one span (prompt v5a). A per-unit
# price is one MONEY span too (₹499/month). Value: amount {n, scale, cur, bare, cur_written}, or rate {of: amount, per}.
klass("MONEY", chain = ["source_reader", "grammar", "trim", "llm", "baseline"], absorb = ["currency", "minor_unit"])   # 400 | rupai: the currency word the tagger left out

# AMOUNT_WRITTEN: a currency or a scale is written. The currency before the number, after it, or on both sides
# (Rs 500 रुपये); the "/-" of a rupee amount; the minor unit alone (50 paise).
rule("AMOUNT_WRITTEN", seq(bind("c", lex("currency")), bind("q", ref("QUANTITY")), opt(glued(lit("/-")))), id = "currency_first",
     value = 'merge(amount(q, c), {"cur_first": True})',
     examples = [example("₹2.5 cr", "MONEY", says = {"hi": "ढाई करोड़ रुपये", "en": "two point five crore rupees"}),
                 example("Rs. 1,20,000/-", "MONEY", value = {"kind": "amount", "n": 120000, "cur": "INR", "cur_written": "Rs."}),
                 example("$120", "MONEY", says = {"en": "one hundred twenty dollars"})])
# European grouping with a foreign currency (a dot before three digits is a thousands mark when the currency has no
# 3-decimal minor unit): 780.000.000 TL, 6.800 TL. Before currency_after, whose decimal reading would
# otherwise take 25.000 யூரோக்களுக்கு as 25 (the first parse is read).
rule("AMOUNT_WRITTEN", seq(bind("n", typed("eu_grouped")), bind("c", lex("currency"))), id = "thousands_dots",
     when = 'c["cur"] != "INR" and thousands_dot(n, c)', value = "amount(num(n), c)")
rule("AMOUNT_WRITTEN", seq(bind("q", ref("QUANTITY")), opt(glued(lit("/-"))), bind("c", lex("currency"))), id = "currency_after",
     value = "amount(q, c)", examples = [example("2.5 lakh rupaye", "MONEY", says = {"hi": "ढाई लाख रुपये"}),
                                                           example("3.25 lakh rupaye", "MONEY", says = {"hi": "तीन लाख पच्चीस हज़ार रुपये"})])
rule("AMOUNT_WRITTEN", seq(bind("c", lex("currency")), bind("q", ref("QUANTITY")), bind("c2", lex("currency"))),
     id = "currency_both", when = 'c["cur"] == c2["cur"]', value = 'amount(q, c2 if matches("[஀-௿ऀ-ॿఀ-౿]", c2["written"]) else c)')   # Rs.500 ரூபாய்க்கு: the native word (its ending) is said
rule("AMOUNT_WRITTEN", seq(bind("m", typed("int")), bind("u", lex("minor_unit"))), id = "minor_alone",
     when = "m < 100", value = 'amount(num(0), {"cur": u["cur"]}, minor = m)',
     examples = [example("50 paise", "MONEY", says = {"hi": "पचास पैसे"})])
# in money a scale letter may stand apart from the number (1.75 L, 30 K): it is a scale, not a unit
rule("AMOUNT_WRITTEN", seq(opt(bind("c", lex("currency"))), bind("q", ref("NUMBER")), spaced(bind("s", lex("scale_letter_cs")))),
     id = "scale_letter_apart", value = "amount(scaled(q, s), c)")
# a scale word with no currency (2 lakh, 65k, saade 3 lakh): money by the tag, so rupees (the readers say the currency)
rule("AMOUNT_WRITTEN", seq(bind("q", ref("SCALED")), opt(glued(lit("/-")))), id = "scale_only", value = "amount(q)",   # 78 Cr/-
     examples = [example("92 Lakh/-", "MONEY", says = {"hi": "बानवे लाख रुपये"})])
# the "/-" of a rupee amount with no currency word (49,750/-, 1,00,000/-): rupees (real chat text: 341 of 32,936 forms)
rule("AMOUNT_WRITTEN", seq(bind("q", ref("QUANTITY")), glued(lit("/-"))), id = "slash_dash", value = "amount(q)",
     examples = [example("49,750/-", "MONEY", says = {"hi": "उनचास हज़ार सात सौ पचास रुपये"})])
# an l spaced before the "/-" of a rupee amount is lakh (33 L/-, 98 l/-)
rule("AMOUNT_WRITTEN", seq(bind("q", ref("NUMBER")), spaced(lit("l")), glued(lit("/-"))), id = "l_slash_dash",
     value = 'amount(scaled(q, {"scale": "lakh"}))', examples = [example("98 l/-", "MONEY", says = {"hi": "अट्ठानवे लाख रुपये"})])
# a lower-case l spaced after a rupee amount is lakh (₹47 l); without a currency it may be litres, so not there
rule("AMOUNT_WRITTEN", seq(bind("c", lex("currency")), bind("q", ref("NUMBER")), spaced(lit("l"))), id = "currency_l_apart",
     value = 'amount(scaled(q, {"scale": "lakh"}), c)', examples = [example("₹47 l", "MONEY", says = {"hi": "सैंतालीस लाख रुपये"})])
# a compound amount with no currency (4 lakh 50 thousand, 2 லட்சம் 35 ஆயிரம்): money by the tag, as scale_only
rule("AMOUNT_WRITTEN", bind("parts", many(ref("SCALED"), min = 2, max = 4)), id = "scale_compound",
     when = "compound(parts) is not None", value = "amount(compound(parts))",
     examples = [example("4 lakh 50 Thousand", "MONEY", says = {"hi": "चार लाख पचास हज़ार रुपये"})])

# AMOUNT: also a bare number the tag calls money (EMI 12,000 · fee 500): rupees.
rule("AMOUNT", ref("AMOUNT_WRITTEN"), id = "written")
rule("AMOUNT", bind("q", ref("NUMBER")), id = "bare_number", value = 'merge(amount(q, {"cur": "INR"}), {"bare_number": True})',
     examples = [example("12,000", "MONEY", says = {"hi": "बारह हज़ार रुपये"})])

# A price per unit (₹500/kg, ₹1,200 per month, ₹120 prati kg) and a salary per annum (₹12 LPA, 12 LPA).
rule("PRICE", seq(bind("a", ref("AMOUNT")), alt(lit("/"), lex("per_word")), bind("u", lex("per_unit"))), id = "per_unit",
     value = "rate(a, u)", examples = [example("₹500/kg", "MONEY", says = {"hi": "पाँच सौ रुपये प्रति किलो"})])
rule("PRICE", seq(bind("a", ref("AMOUNT")), bind("u", lex("per_period"))), id = "per_period", value = "rate(a, u)")
rule("PRICE", seq(opt(bind("c", lex("currency"))), bind("q", ref("NUMBER")), lex("lpa")), id = "lpa",
     value = 'rate(amount(merge(q, {"scale": "lakh"}), c), {"unit": "annum"})',
     examples = [example("₹12 LPA", "MONEY", says = {"en": "twelve lakh rupees per annum"})])

rule("MONEY_FORM", ref("PRICE"), id = "price")
rule("MONEY_FORM", ref("AMOUNT"), id = "amount")
rule("MONEY_FORM", seq(bind("c", lex("currency")), lit("-"), bind("q", ref("QUANTITY")), opt(glued(lit("/-")))), id = "minus_after_currency",
     value = 'merge(amount(q, c), {"neg": True})', examples = [example("₹-500/-", "MONEY", says = {"hi": "माइनस पाँच सौ रुपये"})])
marked(rule, "MONEY", "MONEY_FORM")
# a minus spaced before a currency sign (₹1000 - ₹500, - ₹500 in the span): the minus is said, not left as a dash
rule("MONEY_UNMARKED", seq(lit("-"), spaced(bind("x", ref("AMOUNT_WRITTEN")))), id = "minus_spaced", when = 'x.get("cur_first")',
     value = 'merge(x, {"neg": True})', examples = [example("- ₹500", "MONEY", says = {"hi": "माइनस पाँच सौ रुपये"})])
