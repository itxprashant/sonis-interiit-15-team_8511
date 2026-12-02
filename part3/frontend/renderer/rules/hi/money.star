# Amounts: रुपये and पैसे; लाख / करोड़ with the idiomatic fractions (ढाई करोड़ रुपये), any other decimal
# as whole rupees (3.25 लाख -> तीन लाख पच्चीस हज़ार रुपये); a scale with no currency written is
# rupees too (5 L -> पाँच लाख रुपये); a foreign currency in its Hindi word.
NUM = 'use("number", without(v, "kind", "cur", "bare", "bare_number", "cur_written", "cur_first", "scale_as", "scale_stem"))'
reader("amount", cases = [
    case(when = 'next_starts("currency") and whole_scaled(n, scale) is not None', value = "cardinal(whole_scaled(n, scale))"),
    case(when = 'next_starts("currency") and not minor', value = NUM),                 # the reply writes the currency next
    case(when = "minor and not n", let = {"w": 'currency_words(cur)[1] if cur != "INR" else "पैसे"'}, say = "{cardinal(minor)} {w}"),
    # a bare number right after a foreign currency word the tagger left out (SGD | 497): no rupees
    case(when = 'bare_number and prev_in("currency") and (lex_value("currency", prev()) or {}).get("cur") not in (None, "INR")', value = NUM),
    # a fraction finer than the minor unit (₹131.1205) is a decimal number; ₹0.50 is its paise alone
    case(when = 'cur == "INR" and not scale and not is_int(n) and minor_fits(n) and int(n) == 0', say = "{cardinal(minor_of(n))} पैसे"),
    case(when = 'cur == "INR" and not scale and not is_int(n) and minor_fits(n)', say = "{cardinal(int(n))} रुपये {cardinal(minor_of(n))} पैसे"),
    case(when = 'cur == "INR" and whole_scaled(n, scale) is not None', say = "{cardinal(whole_scaled(n, scale))} रुपये"),
    case(when = 'cur == "INR"', let = {"num": NUM}, value = 'join([num, "रुपये"])'),
    case(when = "not scale and not is_int(n) and minor_fits(n, cur)", let = {"w": "currency_words(cur)"},
         value = 'join([cardinal(minor_of(n, cur)), w[1]]) if int(n) == 0 else join([cardinal(int(n)), w[0], cardinal(minor_of(n, cur)), w[1]])'),
    case(when = 'matches("[ऀ-ॿ]", cur_written or "")', let = {"num": NUM}, value = 'join([num, cur_written])'),   # अमेरिकी डॉलर as written
    case(let = {"num": NUM}, value = 'join([num, currency_words(cur)[0]])'),
])
