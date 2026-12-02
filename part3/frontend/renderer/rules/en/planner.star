# English: planner cue lexicons (frontend/planner reads them through Engine.cue / Engine.phrase; names `cue_<family>`).
# Each lexicon holds general domain vocabulary, written from the domains, not from dev-R or eval rows. Rows of en, hi and ta are
# all visible in a hi-en or ta-en reply (Engine.cue_langs), so a word listed under one language still counts in the other's reply;
# a language added later is visible only in its own pair. A native-script row also matches a word with a case ending glued on
# (the planner asks with stem=True where it did before).

lexicon("cue_address", ["addr", "address", "apartment", "apt", "area", "avenue", "block", "city", "colony", "courier", "cross", "deliver",
    "delivered", "delivery", "dispatch", "flat", "floor", "gate", "house", "landmark", "lane", "layout", "locality",
    "located", "location", "mandal", "near", "opp", "opposite", "parcel", "phase", "pin", "pincode", "plot", "po", "post",
    "property", "rd", "residence", "road", "sector", "shift", "shifting", "shipment", "street", "taluk", "tehsil",
    "tower", "town", "village", "ward"])
lexicon("cue_bank", ["a/c", "account", "acct", "amount", "balance", "bank", "charge", "charges", "cheque", "cr", "credit", "credited",
    "debited", "deduct", "deducted", "deduction", "deposit", "deposited", "emi", "entries", "entry", "fee", "fees",
    "imps", "ledger", "mini", "narration", "neft", "paid", "passbook", "payment", "refund", "rtgs", "statement",
    "transaction", "transactions", "txn", "upi", "wallet", "withdrawal", "withdrawn"])
lexicon("cue_medical", ["appointment", "cardiologist", "check-up", "checkup", "clinic", "consult", "consultation", "dentist", "diagnosis",
    "doctor", "hospital", "opd", "patient", "physician", "prescription", "specialist", "surgeon", "treatment", "visit"])
lexicon("cue_train", ["1ac", "2ac", "3ac", "berth", "chair", "coach", "express", "irctc", "journey", "platform", "pnr", "rail", "railway",
    "rajdhani", "seat", "seats", "shatabdi", "sleeper", "station", "ticket", "tickets", "train", "vande"])
lexicon("cue_run", ["challenge", "cycle", "cycling", "event", "fitness", "jog", "jogging", "marathon", "race", "ride", "run", "running"])
lexicon("cue_ledger", ["a/c", "acct", "balance", "cr", "credited", "debited", "entries", "entry", "ledger", "mini", "narration", "passbook",
    "statement", "transaction", "transactions", "txn"])
lexicon("cue_money_word", ["inr", "rs", "rs.", "rupee", "rupees", "₹"])
lexicon("cue_doc_noun", ["affidavit", "agreement", "application", "bill", "bond", "certificate", "challan", "cheque", "circular", "deed",
    "dispatch", "document", "form", "invoice", "letter", "memo", "notice", "order", "po", "quotation", "receipt",
    "report", "voucher"])
lexicon("cue_institution", ["academy", "cathedral", "church", "college", "convent", "high", "hospital", "institute", "school", "university"])
lexicon("cue_steps", ["downloads", "followers", "likes", "participants", "players", "step", "steps", "subscribers", "users", "views"])
lexicon("cue_product", ["aircraft", "airline", "app", "bike", "bought", "buy", "camera", "car", "console", "device", "earbuds", "edition",
    "engine", "firmware", "flight", "handset", "headphones", "ipad", "jet", "laptop", "launch", "launched", "mobile",
    "model", "modem", "motorcycle", "notebook", "order", "ordered", "os", "phone", "plane", "printer", "router",
    "scooter", "series", "smartphone", "smartwatch", "software", "tablet", "television", "tv", "update", "upgrade",
    "variant", "vehicle", "version", "watch"])
lexicon("cue_medicine", ["cap", "cap.", "caps", "capsule", "inj", "inj.", "injection", "syp", "syrup", "tab", "tab.", "tablet", "tabs"])
lexicon("cue_count_noun", ["bottles", "capsule", "capsules", "dose", "doses", "mg", "ml", "pcs", "pieces", "pill", "pills", "strip", "strips",
    "tablet", "tablets", "tabs", "units"])
lexicon("cue_brand", ["activa", "airbus", "airpods", "altroz", "android", "aspire", "asus", "audi", "bajaj", "baleno", "bmw", "boeing",
    "bolero", "brezza", "carens", "cessna", "chetak", "creta", "dzire", "embraer", "enfield", "ertiga", "fortuner",
    "galaxy", "harrier", "huawei", "hyundai", "i10", "i20", "ideapad", "imac", "infinix", "innova", "inspiron", "ios",
    "ipad", "iphone", "ipod", "iqoo", "kia", "kindle", "macbook", "macos", "mahindra", "maruti", "mercedes", "micromax",
    "moto", "motorola", "msi", "nexon", "nintendo", "nitro", "nokia", "ntorq", "omen", "oneplus", "oppo", "pavilion",
    "pixel", "playstation", "poco", "predator", "realme", "redmi", "samsung", "scorpio", "seltos", "sonet", "splendor",
    "suzuki", "tecno", "tesla", "thinkpad", "tiago", "toyota", "tvs", "ubuntu", "verna", "victus", "vivo", "wagonr",
    "windows", "xbox", "xiaomi", "xperia", "xps", "xuv", "yamaha"])
lexicon("cue_model_suffix", ["5g", "air", "edge", "fe", "flip", "fold", "lite", "max", "mini", "neo", "note", "plus", "prime", "pro", "ultra"])
lexicon("cue_label_word", ["article", "berth", "block", "chapter", "class", "clause", "coach", "flat", "floor", "gate", "grade", "innings",
    "level", "match", "no", "number", "over", "page", "part", "phase", "platform", "plot", "room", "round", "rule",
    "schedule", "seat", "section", "sector", "semester", "standard", "std", "step", "tower", "ward", "wing", "year"])
lexicon("duration_hour", ["h", "hour", "hours", "hr", "hrs"])
lexicon("duration_minute", ["min", "mins", "minute", "minutes"])
lexicon("cue_number_word", ["eight", "fifteen", "fifty", "five", "forty", "four", "nine", "one", "seven", "six", "sixty", "ten", "thirty",
    "three", "twenty", "two"])
lexicon("cue_minimum_noun", ["age", "amount", "attendance", "balance", "charge", "charges", "deposit", "due", "eligibility", "fare", "guarantee",
    "investment", "limit", "marks", "order", "payment", "purchase", "qty", "quantity", "recharge", "requirement",
    "salary", "score", "size", "spend", "staff", "stock", "temperature", "ticket", "time", "value", "wage"])
lexicon("cue_district_noun", ["administration", "area", "board", "collector", "collectorate", "court", "headquarters", "hospital", "hq", "level",
    "magistrate", "market", "office", "police", "wise"])
lexicon("cue_id", ["a/c", "aadhaar", "aadhar", "account", "acct", "awb", "bill", "booking", "card", "case", "claim", "code", "complaint",
    "consignment", "coupon", "id", "invoice", "nbr", "no", "num", "number", "order", "otp", "pan", "pin", "pnr", "policy",
    "receipt", "ref", "reference", "reg", "registration", "roll", "ticket", "token", "tracking", "transaction", "txn",
    "voucher",
    # a place or seat that carries its own number (1 Dec: `Seat 1045 and 2 bags` is not a count)
    "apartment", "bed", "berth", "block", "bus", "cabin", "coach", "door", "flat", "gate", "house", "plot", "platform", "room",
    "seat", "train", "unit", "villa", "ward"])
lexicon("cue_head_count", ["attendees", "cases", "customer", "customers", "employee", "employees", "families", "family", "farmer", "farmers",
    "households", "item", "items", "lives", "member", "members", "participants", "passenger", "passengers", "patients",
    "people", "person", "persons", "piece", "pieces", "seats", "student", "students", "unit", "units", "user", "users",
    "vehicles", "villagers", "visitor", "visitors", "vote", "voters", "votes", "worker", "workers"])
lexicon("cue_total", ["grand", "overall", "total", "totally"])
lexicon("cue_time", ["a.m", "afternoon", "am", "evening", "morning", "night", "noon", "p.m", "pm", "sharp", "time", "timing", "timings"])
lexicon("cue_unit_after_number", ["%", "billion", "cm", "cr", "dollar", "dollars", "eur", "euro", "g", "gb", "gbp", "ghz", "gm", "gms", "hz", "inr",
    "k", "kb", "kg", "kgs", "km", "kmph", "kms", "kw", "kwh", "l", "liter", "liters", "litre", "litres", "ltr", "m", "mb",
    "mg", "mhz", "million", "ml", "mm", "mph", "percent", "rs", "rs.", "rupee", "rupees", "sq", "sqft", "tb", "thousand",
    "times", "usd", "v", "w", "x"])
lexicon("cue_month", ["apr", "april", "aug", "august", "dec", "december", "feb", "february", "jan", "january", "jul", "july", "jun", "june",
    "mar", "march", "may", "nov", "november", "oct", "october", "sep", "sept", "september"])
lexicon("cue_range_join", ["-", "till", "to", "until", "–"])
lexicon("cue_duration", ["delay", "delayed", "duration", "takes", "taking", "total", "wait", "waiting"])
lexicon("cue_function_extra", ["and", "at", "for", "in", "madam", "of", "on", "or", "please", "sir", "the", "to", "your"])
lexicon("cue_ledger_slot", ["cr", "entry", "entries", "amount", "balance", "mark", "marked", "written"])
lexicon("cue_clock_word", ["am", "pm", "a.m", "p.m"])
lexicon("hours_word_cs", ["hrs", "hrs.", "hr", "hr.", "hour", "hours"])
lexicon("after_unit_stop", ["at", "by", "until", "till", "onwards"])
lexicon("clock_unit_glued", ["hrs", "hr", "hours", "hour", "h", "mins", "min"])

# Case-sensitive: a model word written apart counts only in a name's case (Pro, Plus, SE); lower-case `se` is Hindi "from", `air` a word.
# The planner strips one trailing `+` before the lookup, and a lone `+` is a model word too.
lexicon("cue_suffix_word_cs", ["Pro", "Plus", "Max", "Ultra", "Lite", "Mini", "Neo", "Prime", "Air", "Note", "Edge", "Fold", "Flip", "FE", "SE",
                               "5G", "PRO", "PLUS", "MAX", "ULTRA"])

# D13: the written form each meaning of a short form is rewritten to (the short_sense lexicon says which forms are ambiguous)
table("short_expansion", {"debit": "debit", "drive": "Drive", "street": "Street", "district": "District", "dated": "dated",
                          "minimum": "minimum"})
# words the planner inserts (D12 `5 km`, D7 `2 hours 15 minutes`)
table("planner_words", {"km": "km", "hours": "hours", "minutes": "minutes", "seconds": "seconds"})

language(terms = {"minute_word": "minutes"})                       # D13 `min` meaning minutes, said in English
# shape repairs (D19-D25, 1 Dec): a Roman numeral after one of these heading words is a number (Phase II, Class XII)
lexicon("cue_roman_head", ["book", "category", "chapter", "class", "form", "grade", "level", "paper", "part", "phase", "plan", "round",
    "schedule", "section", "sector", "sem", "semester", "stage", "standard", "std", "term", "type", "unit", "vol", "volume", "ward"])
# a lowercase acronym said letter by letter (pnr, otp) when the tagger left it plain
lexicon("cue_lower_acronym", ["atm", "bhk", "cvv", "emi", "epf", "gst", "id", "ifsc", "ivr", "kyc", "mrp", "nps", "opd", "otp", "pnr", "ppf",
    "sms", "tds", "uan", "upi", "utr"])
# the word joining two quantities (D17: `13447 aur 497 gram`)
lexicon("cue_and", ["and"])
