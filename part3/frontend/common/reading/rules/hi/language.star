# Hindi: the matrix language of hi-en replies (Devanagari, and romanised Hindi in Latin script).

language(
    name = "Hindi",
    script = [0x0900, 0x097F],
    digit_zero = 0x0966,
    full_stop = "।",                        # a Hindi word before a sentence end takes the danda
    untagged_fact_lang = "hi",              # a number the tagger missed is read in Hindi
    words = {
        "decimal_point": "दशमलव",
        "range_to": "से",
        "range_close": "तक",
        "minus": "माइनस",
        "plus": "प्लस",
        "and_": "और",
        "percent": "प्रतिशत",
        "per_annum_pct": "सालाना",
        "per_annum_amount": "प्रति वर्ष",
        "currency_major": "रुपये",
        "currency_minor": "पैसे",
        "currency_tails": ["रुपये"],
        "currency_on_each_end": False,
        "one_before_unit": None,
        "standalone_symbols": {"/": "या", "\\": "या", "+": "और", "~": "लगभग", "=": "बराबर है", "#": "हैश", "@": "at",
                               ":D": "smiling face", ":)": "smiling face"},
    },
)

numerals("frontend.common.reading.verbalisers.hindi")
hook("fact_in_context", "frontend.common.reading.rules.hi.context:fact_in_context")    # ordinal agreement (चौथी EMI)

# Exceptions to the shared composition: a date in 1100-1999 says its year in hundreds (पंद्रह अगस्त उन्नीस सौ सैंतालीस);
# a 24-hour time says the part of the day (22:15 -> रात सवा दस बजे).
reader("override", otherwise = "none", cases = [
    case(when = 'type == "date" and y and 1100 <= y <= 1999 and "to_d" not in spec',
         say = '{read(merge(spec, {"y": None}))} {year(y)}'),
    case(when = 'type == "time" and h > 12 and "to_h" not in spec',
         say = '{daypart(h - 12, "pm")} {use("time", spec)}'),
])
