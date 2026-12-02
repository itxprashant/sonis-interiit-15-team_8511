# Amounts: ரூபாய் and பைசா; a scaled decimal as a whole number (₹3.25 cr -> மூன்று கோடியே இருபத்தைந்து லட்சம் ரூபாய் is
# said as its whole rupees); a foreign currency in Tamil when the table has the word (a word written in Tamil is said back
# as written: யூரோக்கள்), else in English.
NUM = 'use("number", without(v, "kind", "cur", "bare", "bare_number", "cur_written", "cur_first", "scale_as", "scale_stem"))'
# the rupee word after the number; a rupee word written after it with a case ending is said as written (ரூபாயை)
TAIL = '" " + (cur_written if (cur_written or "").startswith("ரூபா") and not cur_first else "ரூபாய்")'
reader("amount", cases = [
    # a scale word with a case ending (ரூபாய் 165 கோடியும்): the written order, the ending kept
    case(when = "scale_as", value = 'join([cur_written if cur_first and (cur_written or "").startswith("ரூபா") else "ரூபாய்" if cur_first and cur == "INR" else "", with_ending(' + NUM + ', scale_as, scale_stem), cur_written if cur_written and not cur_first else ""])'),
    case(when = 'next_starts("currency") and whole_scaled(n, scale) is not None', value = "cardinal(whole_scaled(n, scale))"),
    case(when = 'next_starts("currency") and not minor', value = NUM),                 # the reply writes the currency next
    case(when = 'minor and not n and cur == "INR"', say = "{cardinal(minor)} பைசா"),
    case(when = 'minor and not n and foreign_words(cur)[1]', say = "{cardinal(minor)} {foreign_words(cur)[1]}"),   # 50 cents: சென்ட்
    # a bare number right after a foreign currency word the tagger left out (SGD | 497): no rupees
    case(when = 'bare_number and prev_in("currency") and (lex_value("currency", prev()) or {}).get("cur") not in (None, "INR")', value = NUM),
    case(when = 'cur != "INR" and (not foreign_words(cur)[0] or (minor and not n))', value = 'read_in("en", v)'),
    # $1.50: ஒரு டாலர் ஐம்பது சென்ட் when the table has the minor unit (and the fraction fits it)
    case(when = 'cur != "INR" and not scale and not is_int(n) and minor_fits(n, cur) and foreign_words(cur)[1]',
         let = {"w": 'cur_written if matches("[஀-௿]", cur_written) else foreign_words(cur)[0]',
                "major": '"ஒரு" if int(n) == 1 else cardinal(int(n))'},
         value = 'join([cardinal(minor_of(n, cur)), foreign_words(cur)[1]]) if int(n) == 0 else join([major, w, cardinal(minor_of(n, cur)), foreign_words(cur)[1]])'),
    # a foreign amount of a million or more in millions (validation gold: 3 of 4, எழுநூற்று எண்பது மில்லியன் துருக்கிய லிரா)
    case(when = 'cur != "INR" and not scale and is_int(n) and n >= 1000000',
         let = {"w": 'cur_written if matches("[஀-௿]", cur_written) else foreign_words(cur)[0]'},
         value = 'join([cardinal_intl(int(n)), w])'),
    case(when = 'cur != "INR"', let = {"w": 'cur_written if matches("[஀-௿]", cur_written) else foreign_words(cur)[0]'},
         value = 'join([("ஒரு" if n == 1 and not scale else ' + NUM + '), w])'),
    case(when = "whole_scaled(n, scale) is not None", value = "cardinal(whole_scaled(n, scale)) + (" + TAIL + ")"),
    case(when = "scale", value = NUM + " + (" + TAIL + ")"),
    case(when = "not is_int(n) and minor_fits(n) and int(n) == 0", say = "{cardinal(minor_of(n))} பைசா"),   # ₹0.50: ஐம்பது பைசா
    case(when = "not is_int(n) and minor_fits(n)", say = "{cardinal(int(n))} ரூபாய் {cardinal(minor_of(n))} பைசா"),
    case(when = "not is_int(n)", value = NUM + " + (" + TAIL + ")"),                     # ₹131.1205: a decimal number of rupees
    case(value = '("ஒரு" if n == 1 else cardinal(int(n))) + (' + TAIL + ")"),               # ₹1: ஒரு ரூபாய்
])
