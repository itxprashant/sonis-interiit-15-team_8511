# English (Indian English): the reading language of codes, and of facts the tagger marks .en in either pair.
language(
    name = "English",
    script = None,
    units_as_written = ["business day", "business days", "working day", "working days", "business hour", "business hours", "working hours", "working hour"],   # a work-day phrase is said as written (2-3 business days)
    units_said = {"kwh": ["kilowatt hour", "kilowatt hours"]},   # the renderer's own reading where units.tsv (shared with the regex renderer) differs
    # a word an English span says in its Hindi form, in any class or as a plain word (render.say_words): the voice says
    # paise as पैसे, never as English "pays" (Member A, 2 Dec); the singular to match
    words_said = {"paise": "पैसे", "paisa": "पैसा"},
    # a symbol standing alone between words, said as a word
    symbols = {"/": "or", "\\": "or", "+": "plus", "~": "approximately", "=": "equals", "#": "hash", "@": "at", "&": "and", "x": "times", "*": "times",
               "≥": "greater than or equal to", "≤": "less than or equal to", "≠": "not equal to", "÷": "divided by"},
    terms = {"to": "to", "and": "and", "minus": "minus", "plus": "plus", "approx": "approximately", "point": "point",
             "per": "per", "per_annum": "per annum", "rupee": "rupee", "rupees": "rupees", "paise": "paise", "paisa": "paisa",
             "am": "A M", "pm": "P M", "hours": "hours", "oclock": "o'clock", "version": "version"},
)
numerals("frontend.common.reading.verbalisers.english")
functions("frontend.renderer.codes")
# a comparison symbol before a number (≥ 18) is said before it, as the symbol's words: greater than or equal to eighteen
table("comparison", {"order": "before", "words": {"≥": "greater than or equal to", "≤": "less than or equal to", "≠": "not equal to"}})

# --- written words of English (merged with every language's rows)
lexicon("currency", {"rs": {"cur": "INR"}, "rs.": {"cur": "INR"}, "inr": {"cur": "INR"}, "rupees": {"cur": "INR"},
                     "rupee": {"cur": "INR"}, "re.": {"cur": "INR"}, "us$": {"cur": "USD"}})
lexicon("scale_letter_cs", {"k": {"scale": "thousand"}, "K": {"scale": "thousand"}, "L": {"scale": "lakh"},
                            "M": {"scale": "million"}, "B": {"scale": "billion"}, "Cr": {"scale": "crore"}})
lexicon("minor_unit", {"paise": {"cur": "INR"}, "paisa": {"cur": "INR"}, "cents": {"cur": "USD"}})
lexicon("per_word", ["per"])
lexicon("per_period", {"p.a.": {"unit": "annum"}, "p.a": {"unit": "annum"}, "pa": {"unit": "annum"}, "per annum": {"unit": "annum"},
                       "annually": {"unit": "annum"}, "per year": {"unit": "annum"}})
lexicon("lpa", ["lpa", "l.p.a.", "l pa", "lakh p.a.", "lakh pa", "lakh per annum"])
lexicon("approx_word", {"approx": {"approx": True}, "approx.": {"approx": True}, "approximately": {"approx": True},
                        "around": {"approx": True}, "about": {"approx": True}})
lexicon("range_joiner", ["to"])
lexicon("address_word", {"st": {"word": "Street"}, "rd": {"word": "Road"}, "dr": {"word": "Drive"}, "ave": {"word": "Avenue"},
                         "ln": {"word": "Lane"}, "blvd": {"word": "Boulevard"}})
# Short forms with more than one meaning; the short_sense reader (lib/readers.star) picks the sense from the words around.
lexicon("short_sense", {"dt": {"key": "dt", "district": "district", "dated": "dated"},
                        "dt.": {"key": "dt", "district": "district", "dated": "dated"},
                        "min": {"key": "min", "minimum": "minimum", "minutes": "minutes"},
                        "min.": {"key": "min", "minimum": "minimum", "minutes": "minutes"},
                        "dr": {"key": "dr", "debit": "debit", "drive": "Drive", "doctor": "Doctor"},
                        "dr.": {"key": "dr", "debit": "debit", "drive": "Drive", "doctor": "Doctor"},
                        "st": {"key": "st", "street": "Street", "saint": "Saint"},
                        "st.": {"key": "st", "street": "Street", "saint": "Saint"},
                        "cc": {"key": "cc", "credit": "credit card", "chair": "chair car"},
                        # proposed_abbreviations.csv (30 Nov): read only when the tagger tagged them (SHORT; MEASURE / dotted LETTERS borrow it)
                        "sec": {"key": "sec", "section": "section", "second": "second", "seconds": "seconds", "secondary": "secondary",
                                "secretary": "secretary"},
                        "sec.": {"key": "sec", "section": "section", "second": "second", "seconds": "seconds", "secondary": "secondary",
                                 "secretary": "secretary"},
                        "mt": {"key": "mt", "tonne": "metric tonne", "tonnes": "metric tonnes", "mount": "Mount"},
                        "mt.": {"key": "mt", "tonne": "metric tonne", "tonnes": "metric tonnes", "mount": "Mount"},
                        "wk": {"key": "wk", "week": "week", "weeks": "weeks", "keeper": "wicket-keeper"},
                        "col": {"key": "col", "colonel": "Colonel", "column": "column"},
                        "col.": {"key": "col", "colonel": "Colonel", "column": "column"},
                        "ft": {"key": "ft", "foot": "foot", "feet": "feet", "fort": "Fort"},
                        "ft.": {"key": "ft", "foot": "foot", "feet": "feet", "fort": "Fort"},
                        "pt": {"key": "pt", "pandit": "Pandit", "point": "point"},
                        "pt.": {"key": "pt", "pandit": "Pandit", "point": "point"},
                        "rev": {"key": "rev", "reverend": "Reverend", "review": "review"},
                        "rev.": {"key": "rev", "reverend": "Reverend", "review": "review"},
                        "ch": {"key": "ch", "chapter": "chapter", "chaudhary": "Chaudhary"},
                        "ch.": {"key": "ch", "chapter": "chapter", "chaudhary": "Chaudhary"},
                        "sch": {"key": "sch", "schedule": "schedule", "school": "school"},
                        "sch.": {"key": "sch", "schedule": "schedule", "school": "school"},
                        "cr": {"key": "cr", "crore": "crore", "credit": "credit"},
                        "cr.": {"key": "cr", "crore": "crore", "credit": "credit"}})
lexicon("one_word", ["1", "a", "an", "one", "ek", "oru", "ஒரு", "एक"])
lexicon("week_before", ["next", "last", "this", "every", "per", "same", "agle", "agla", "pichle", "pichla", "har", "is", "us"])
lexicon("sector_place", ["noida", "gurgaon", "gurugram", "dwarka", "rohini", "faridabad", "chandigarh", "panchkula", "mohali",
                         "vashi", "nerul", "kharghar", "airoli", "belapur", "sanpada", "ulwe"])
lexicon("secondary_word", ["sr", "senior", "higher"])
lexicon("school_word", ["sec", "secondary", "sr", "senior", "high", "higher", "primary", "middle", "public", "model", "govt", "convent"])
lexicon("review_word", ["pet", "petn", "petition", "appl", "application"])
lexicon("credit_word", ["entry", "entries", "side", "note", "balance", "dr", "debit", "credited"])
lexicon("rail_word", ["seat", "seats", "class", "coach", "berth", "sleeper", "compartment", "train", "ticket", "chart"])
lexicon("document_word", ["letter", "cheque", "check", "order", "copy", "invoice", "bill", "receipt", "challan", "form",
                          "notice", "statement", "agreement", "padi", "படி"])
# Short forms read in full only when the tagger called them a short form (APP is spelled when it called them letters).
lexicon("short_word", {"app": {"key": "app", "app": "application"}, "app.": {"key": "app", "app": "application"}})
lexicon("min_noun", ["balance", "order", "limit", "value", "amount", "charge", "charges", "payment", "deposit", "purchase",
                     "salary", "fee", "fees", "due", "recharge", "quantity", "qty", "stock", "age", "marks", "price", "bill",
                     "investment", "transaction", "withdrawal", "cart", "spend", "topup", "top-up"])
lexicon("ledger_word", ["entry", "mark", "marked", "dikh", "wala", "wali", "wale", "side", "note", "transaction", "balance",
                        "entries", "aayega", "aayegi", "போட்ட", "போட்டு", "போட்டிருந்தா"])
lexicon("road_word", ["road", "rd", "rd.", "lane", "area"])
lexicon("clock_word", ["o'clock", "oclock", "o’clock"])
lexicon("ampm", {"am": {"ap": "am"}, "a.m.": {"ap": "am"}, "a.m": {"ap": "am"}, "pm": {"ap": "pm"}, "p.m.": {"ap": "pm"},
                 "p.m": {"ap": "pm"}})
lexicon("hrs_word", ["hrs", "hrs.", "hours", "hr", "h"])
lexicon("ordinal_suffix", ["st", "nd", "rd", "th"])
lexicon("of_word", ["of"])
lexicon("and_word", ["and"])
lexicon("year_word_before", ["year"])
lexicon("year_word_after", ["AD", "CE"])
lexicon("fy_word", ["FY", "F.Y.", "AY", "FY."])
lexicon("timezone", {"IST": {"zone": "IST"}, "GMT": {"zone": "GMT"}, "UTC": {"zone": "UTC"}, "BST": {"zone": "BST"}, "CET": {"zone": "CET"},
                     "EST": {"zone": "EST"}, "PST": {"zone": "PST"}, "SGT": {"zone": "SGT"}})   # a zone after a clock time (20:45 IST)
lexicon("number_word", ["no.", "no", "number", "num"])
lexicon("night_word", ["night"])
lexicon("date_noun", [])
lexicon("range_joiner_glued", [])

# --- marks around any value: approximately, minus, plus
reader("marks", args = ["v", "inner"], cases = [
    case(value = 'join(["approximately" if approx else "", {"lead_plus": "plus", "plus_minus": "plus minus", "lt": "less than", "gt": "more than", "at": "at the rate of"}.get(mark, ""), "minus" if neg else "", inner, "plus" if plus else ""])'),
])
lexicon("k_count", ["view", "follower", "subscriber", "like", "user", "download", "member", "steps","step","views","followers","likes","subscribers","users","people","log","members","downloads","orders","customers","calories","login","logins"])
lexicon("karat_word", ["gold", "jewellery", "jewelry", "hallmark", "hallmarked", "chain", "ring", "necklace", "bangle", "bangles", "earrings"])                     # 22K before (or after) one of these is karat, not km
lexicon("distance_word", ["away", "distance", "long", "high", "deep", "wide"])                     # 20m before one of these is metres
lexicon("score_sep", {"out of": "/"})                  # 8 out of 10: a rating, as 8/10
lexicon("hour_after", ["hrs", "hours", "hr", "hrs."])
lexicon("bp_word", ["BP", "B.P.", "B.P", "bp", "pressure", "reading", "BP:"])                # blood pressure 130/85 is read with by
lexicon("word_number", {})
