# Amounts: rupees and paise; lakh / crore / million amounts ('two point five crore rupees'); a foreign currency with its
# minor unit; one rupee / one dollar in the singular.
reader("amount", cases = [
    case(when = 'next_starts("currency") and not minor', value = 'use("number", without(v, "kind", "cur", "bare", "bare_number", "cur_written", "cur_first", "scale_as", "scale_stem"))'),
    case(when = "minor and not n", let = {"w": 'currency_words(cur)[1] if cur != "INR" else ("paisa" if minor == 1 else "paise")'},
         say = "{cardinal(minor)} {w}"),
    # a bare number right after a foreign currency word the tagger left out (SGD | 497): no rupees
    case(when = 'bare_number and prev_in("currency") and (lex_value("currency", prev()) or {}).get("cur") not in (None, "INR")',
         value = 'use("number", without(v, "kind", "cur", "bare", "bare_number", "cur_written", "cur_first", "scale_as", "scale_stem"))'),
    case(when = 'cur == "INR"', let = {"num": 'use("number", without(v, "kind", "cur", "bare", "bare_number", "cur_written", "cur_first", "scale_as", "scale_stem"))',
                                       "unit": '"rupee" if n == 1 and not scale else "rupees"',
                                       "split": "not scale and not is_int(n) and minor_fits(n)"},   # ₹131.1205: a decimal number of rupees
         value = 'join([cardinal(minor_of(n)), "paisa" if minor_of(n) == 1 else "paise"]) if split and int(n) == 0 else ' +   # Rs. 0.50: fifty paise
                 '(join([cardinal(int(n)), "rupee" if int(n) == 1 else "rupees", cardinal(minor_of(n)), "paisa" if minor_of(n) == 1 else "paise"]) if split else join([num, unit]))'),
    # a foreign amount of a million or more in millions (validation gold: 4 of 4, e.g. forty five million Turkish lira)
    case(when = 'not scale and is_int(n) and n >= 1000000', value = 'join([cardinal_intl(int(n)), currency_words(cur)[0]])'),
    # under one: the minor unit alone where it names the currency ($0.75 seventy five cents, £0.50 fifty pence); any other keeps
    # its name (€0.50 zero euros fifty cents, ¥0.50 zero Japanese yen fifty sen: cents and sen alone do not say which)
    case(let = {"words": "currency_words(cur)", "split": "not scale and not is_int(n) and minor_fits(n, cur)",
                "one": 'cardinal(minor_of(n, cur)) + " " + ({"pence": "penny"}.get(words[1], re_sub(r"s$", "", words[1])) if minor_of(n, cur) == 1 else words[1])',
                "num": 'use("number", without(v, "kind", "cur", "bare", "bare_number", "cur_written", "cur_first", "scale_as", "scale_stem"))'},
         value = 'one if split and int(n) == 0 and cur in ("USD", "GBP") else ' +
                 'join([cardinal(int(n)), re_sub(r"s$", "", words[0]) if int(n) == 1 else words[0], one]) if split ' +
                 'else join([num, re_sub(r"s$", "", words[0]) if n == 1 and not scale else words[0]])'),
])
