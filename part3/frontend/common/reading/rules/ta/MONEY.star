# MONEY: ரூபாய் and பைசா; a scaled decimal as a whole number (₹3.25 cr -> மூன்று கோடியே இருபத்தைந்து லட்சம் ரூபாய்);
# a foreign currency in Tamil when the table has the word, else in English.
cue("currency_head", [r"ரூ\.?"])
cue("currency_tail", ["ரூபாய்", r"ரூ\.?", "rupa", "rps"])      # rupa, rps: found by the questionnaire
cue("currency_cue", ["ரூ", "பைசா"])
cue("currency_written", ["ரூ"])
cue("currency_word", ["ரூ"])
cue("currency_stem", ["ரூபாய்"])
cue("money_cue", ["ரூ", "லட்சம்", "கோடி"])
cue("paise_word", ["பைசா"])

RUPEES = '{"" if bare else " ரூபாய்"}'
reader("amount", cases = [
    case(when = "cur", value = 'foreign_amount(spec) or reader_of("en", "amount")(spec)'),
    case(when = "whole_scaled(v, scale) is not None", say = "{cardinal(whole_scaled(v, scale))}" + RUPEES),
    case(when = 'scale in ("lakh", "crore", "million", "billion")', say = "{quantity(v)[0]} {scale_word(scale)}" + RUPEES),
    case(let = {"minor": "sub or paise or 0"},
         value = 'join([cardinal(int(v)) + " ரூபாய்" if v else "", cardinal(minor) + " பைசா" if minor else ""]) or cardinal(0) + " ரூபாய்"'),
])

# A price per unit in the spoken order 'one kilo, twenty five rupees': ஒரு கிலோ இருபத்தைந்து ரூபாய்.
reader("amount_per", args = ["spec", "core"], cases = [case(say = 'ஒரு {amount_unit_word(spec["per"])} {read(core)}')])
