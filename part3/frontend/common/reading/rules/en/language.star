# English (Indian English): the reading language of codes, and of facts the tagger marks .en in either pair.

language(
    name = "English",
    script = None,                          # Latin: no native script block, no native digits
    words = {
        "decimal_point": "point",
        "range_to": "to",
        "range_close": "",
        "minus": "minus",
        "plus": "plus",
        "and_": "and",
        "percent": "percent",
        "per_annum_pct": "per annum",
        "per_annum_amount": "per annum",
        "currency_major": "rupees",
        "currency_minor": "paise",
        "currency_tails": ["rupees", "rupee"],
        "currency_on_each_end": False,
        "one_before_unit": None,
        "standalone_symbols": {"/": "or", "\\": "or", "+": "plus", "~": "approximately", "=": "equals", "#": "hash",
                               "@": "at", ":D": "smiling face", ":)": "smiling face"},
    },
)

numerals("frontend.common.reading.verbalisers.english")

CURRENCIES = ["rupee", "dollar", "euro", "pound", "dirham", "riyal", "dinar", "franc", "ruble"]

# Exceptions to the shared composition: a whole amount of one takes the singular ('one rupee', 'one dollar').
reader("override", otherwise = "none", cases = [
    case(when = 'type == "amount" and not scale and not (sub or paise) and v == 1 and not extended(spec)',
         value = 're_sub(r"(%s)s$", r"\\1", use("amount", spec))' % "|".join(CURRENCIES)),
])
