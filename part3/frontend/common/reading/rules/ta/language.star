# Tamil: the matrix language of ta-en replies (Tamil script, and romanised Tamil in Latin script).

language(
    name = "Tamil",
    script = [0x0B80, 0x0BFF],
    digit_zero = 0x0BE6,
    untagged_fact_lang = "en",              # a number the tagger missed is read in English
    translit_before_routing = True,         # romanised Tamil words are written in Tamil script before the router sees them
    other_native_as_english = True,         # a fact labelled Hindi in a Tamil reply is read in English
    reads_codes = True,                     # *123# is read with Tamil digit words when the code is read in Tamil
    glues_case_endings = True,              # a unit word followed by a glued case ending is left as written
    keeps_written_currency = True,          # a currency word written in Tamil (யூரோக்கள்) is said back as written
    words = {
        "decimal_point": "புள்ளி",
        "range_to": "முதல்",
        "range_close": "வரை",
        "minus": "மைனஸ்",
        "plus": "பிளஸ்",
        "and_": "மற்றும்",
        "percent": "சதவீதம்",
        "per_annum_pct": "ஆண்டுக்கு",
        "per_annum_amount": "ஒரு வருடத்துக்கு",
        "currency_major": "ரூபாய்",
        "currency_minor": "பைசா",
        "currency_tails": ["ரூபாய்"],
        "currency_on_each_end": True,
        "one_before_unit": "ஒரு",
        "standalone_symbols": {"/": "அல்லது", "\\": "அல்லது", "+": "மற்றும்", "~": "தோராயமாக", "=": "சமமாக", "#": "ஹேஷ்",
                               "@": "at", ":D": "smiling face", ":)": "smiling face"},
    },
)

numerals("frontend.common.reading.verbalisers.tamil")
functions("frontend.common.reading.rules.ta.functions")       # Python helpers: whole_scaled, foreign_amount, hour words, codes

# Python resolvers that need the words around a fact (context.py)
hook("fact_in_context", "frontend.common.reading.rules.ta.context:fact_in_context")   # numeric dates; மணி said once
hook("tidy", "frontend.common.reading.rules.ta.context:tidy")                         # sandhi on the rendered text
hook("split_amounts", "frontend.common.reading.rules.ta.context:split_amounts")       # two amounts the tagger merged
hook("after_time", "frontend.common.reading.rules.ta.context:after_time")             # 4:30 மணிக்கு keeps its ending
hook("after_routing", "frontend.common.reading.rules.ta.context:after_routing")       # 8ஆம் தேதியில் joins its date

reader("override", otherwise = "none", cases = [])
