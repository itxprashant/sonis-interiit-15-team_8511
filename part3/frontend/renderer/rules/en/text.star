# English text facts the sentence and short-form code reads (was hard-coded in render.py, tokens.py, short_forms.py).
# An abbreviation whose dot belongs to the fact (Rs.500, No.14): the dot is kept, not a sentence end.
lexicon("dotted_abbr", ["cr", "rs", "no", "nos"])
# an abbreviation whose dot stays with the fact when written glued to its number: p.a. a.m. p.m. e.g. i.e. etc.
lexicon("dotted_abbr_unit", ["p.a", "a.m", "p.m", "e.g", "i.e", "etc"])
# a dot the fact keeps, also a full stop when a sentence starts after it (render.py)
lexicon("abbr_kept_dot", ["p.a", "a.m", "p.m", "cr"])
# a unit written with a dot (mins., kms., sq.ft.): the unit is read, the dot is the writer's
lexicon("unit_dot", ["sq.ft", "sq.m", "sq", "ft", "hrs", "mins", "secs", "kms", "kgs", "ltr", "gm", "mg", "ml", "yrs", "approx"])
# abbreviations that can end a sentence (Govt. Ltd.); every other one stands before the word it modifies
lexicon("abbr_final", ["approx", "co", "corp", "etc", "excl", "govt", "inc", "incl", "ltd"])
# words that make a preceding short form a cue (a/c, ph, pnr ...)
lexicon("short_cue", ["a/c", "aadhaar", "aadhar", "account", "acct", "application", "bill", "booking", "card", "case", "challan", "cheque", "chq", "claim", "complaint", "consumer", "contact", "cust", "customer", "flat", "folio", "form", "house", "id", "invoice", "item", "mob", "mobile", "model", "order", "pan", "part", "ph", "phone", "plot", "pnr", "policy", "receipt", "ref", "reference", "reg", "registration", "roll", "room", "seat", "serial", "sl", "sr", "tel", "ticket", "token", "transaction", "txn", "vehicle", "vol", "volume"])
# English words the plain-word reader says (#tag, @name, "3 x 4")
language(terms = {"hashtag": "hashtag", "at": "at", "times": "times"})
