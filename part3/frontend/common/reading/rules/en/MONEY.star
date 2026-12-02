# MONEY: how English writes money, and how an amount is read.
cue("currency_head", [r"rs\.?", "inr", "rupees?"])
cue("currency_tail", ["rupees?", r"rs\.?"])
cue("currency_cue", [r"\brs\b", r"\brs\.", r"\binr\b", "paise", "paisa"])
cue("currency_written", [r"\brs\b", r"\binr\b", r"\bre\b"])
cue("currency_word", ["rs", "inr", "rupees", "rupee"])
cue("money_cue", [r"\brs\.?", r"\binr\b", "lakh", r"lac\b", r"lacks?\b", "crore", r"\bcr\b", r"\d\s*k\b"])
cue("paise_word", ["paise", "paisa"])
cue("approx_word", [r"approx\.?", "approximately", "around", "about"])

# Rupees and paise; a foreign currency with its minor unit, in millions from a million on (the gold readings say
# 'forty five million Turkish lira', 4 of 4 such amounts); lakh / crore / million amounts ('half a lakh rupees').
# `minor` is the minor unit, written as `sub` (foreign) or `paise` (rupees).
reader("amount", cases = [
    case(when = "cur",
         let = {"minor": "sub or paise or 0", "words": "currency_words(cur)",
                "num": "quantity(v)[0] + ' ' + scale if scale else cardinal_intl(int(v)) if v >= 1000000 else cardinal(int(v))"},
         value = 'join([num + " " + words[0] if v else "", cardinal(minor) + " " + words[1] if minor else ""]) or cardinal(0) + " " + words[0]'),
    case(when = "sub or paise",
         value = '(cardinal(int(v)) + " rupees " if v else "") + cardinal(sub or paise) + " paise"'),
    case(let = {"num": '"half a" if scale and int(v) == 0 and split_decimal(v)[1] == 0.5 else (quantity(v)[0] if scale else cardinal(int(v)))'},
         say = '{num}{" " + scale if scale else ""}{"" if bare else " rupees"}'),
])

# A price per unit: 'five hundred rupees per kilo'.
reader("amount_per", args = ["spec", "core"], cases = [case(say = '{read(core)} per {spec["per"]}')])
