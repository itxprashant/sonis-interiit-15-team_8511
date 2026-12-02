# Hindi: the matrix language of hi-en replies (Devanagari, and romanised Hindi in Latin script).
language(
    name = "Hindi",
    script = [0x0900, 0x097F],
    digit_zero = 0x0966,
    full_stop = "।",
    untagged_fact_lang = "hi",
    reads_codes = ["code"],                 # RIME_CODES=native only (the ablation; default en): codes and phone numbers with this language's digit words (rules/hi/codes.star)
    units_as_written = ["business day", "business days", "working day", "working days", "business hour", "business hours", "working hours", "working hour"],   # a work-day phrase is said as written (2-3 business days)
    units_said = {"kwh": ["किलोवाट ऑवर्स", "किलोवाट ऑवर्स"]},   # the renderer's own reading where units.tsv (shared with the regex renderer) differs
    # a symbol standing alone between words, said as a word
    symbols = {"/": "या", "\\": "या", "+": "और", "~": "लगभग", "=": "बराबर है", "#": "हैश", "@": "at", "&": "और", "x": "times", "*": "गुणा",
               "≥": "बराबर या ज़्यादा", "≤": "बराबर या कम", "≠": "बराबर नहीं", "÷": "भाग"},
    terms = {"to": "से", "and": "और", "minus": "माइनस", "plus": "प्लस", "approx": "लगभग", "point": "दशमलव", "per": "प्रति",
             "per_annum": "प्रति वर्ष", "rupees": "रुपये", "paise": "पैसे"},
)
numerals("frontend.common.reading.verbalisers.hindi")
functions("frontend.renderer.codes")
# a comparison symbol before a number (≥ 18) is said after it: अठारह या उससे ज़्यादा. Alone (between words) it is its `symbols` word.
table("comparison", {"order": "after", "words": {"≥": "या उससे ज़्यादा", "≤": "या उससे कम", "≠": "के बराबर नहीं"}})
functions("frontend.renderer.rules.hi.functions")

# --- written words of Hindi (Devanagari and romanised)
lexicon("currency", {"अमेरिकी डॉलर": {"cur": "USD"}, "अमरीकी डॉलर": {"cur": "USD"}, "रु": {"cur": "INR"}, "रु.": {"cur": "INR"}, "rupaye": {"cur": "INR"}, "rupiya": {"cur": "INR"},
                     "rupaiya": {"cur": "INR"}, "रुपये": {"cur": "INR"}, "रुपए": {"cur": "INR"}, "रुपया": {"cur": "INR"},
                     "रुपयों": {"cur": "INR"}, "रूपए": {"cur": "INR"}, "रूपये": {"cur": "INR"}, "रूपया": {"cur": "INR"},
                     "रूपयों": {"cur": "INR"}, "रुपयें": {"cur": "INR"}})
lexicon("minor_unit", {"पैसे": {"cur": "INR"}, "पैसा": {"cur": "INR"}})
lexicon("per_word", ["प्रति", "prati"])
lexicon("per_period", {"सालाना": {"unit": "annum"}, "salana": {"unit": "annum"}, "प्रति वर्ष": {"unit": "annum"}})
lexicon("approx_word", {"लगभग": {"approx": True}, "lagbhag": {"approx": True}, "takriban": {"approx": True},
                        "करीब": {"approx": True}})
lexicon("range_joiner", ["se", "से"])
lexicon("range_close", ["tak", "तक"])
lexicon("clock_word", ["baje", "bje", "bajey", "बजे", "बज"])
lexicon("ordinal_suffix", ["वां", "वाँ", "वीं", "वें", "वे", "वा"])
lexicon("date_noun", ["तारीख", "tarikh", "tareekh", "tarik", "तारीख़"])
lexicon("year_word_before", ["सन", "वर्ष", "साल"])
lexicon("year_word_after", ["ई.", "ई"])
lexicon("fy_word", ["वित्त वर्ष"])
lexicon("and_word", ["aur", "और"])
lexicon("number_word", ["नंबर", "नं."])
lexicon("night_word", ["रात", "raat"])

# --- words around an ordinal that decide its agreement (the ordinal reader)
lexicon("fem_noun", ["बार", "baar", "bar", "किस्त", "kist", "kisht", "emi", "instalment", "installment", "service", "सर्विस",
                     "visit", "विज़िट", "dose", "class", "क्लास", "कक्षा", "तारीख", "tareekh", "tarikh", "मंज़िल", "manzil", "वारी",
                     "बारी"])
lexicon("fem_possessive", ["आपकी", "हमारी", "मेरी", "तुम्हारी", "उनकी", "इसकी", "तेरी", "अपनी", "aapki", "hamari", "meri"])
lexicon("obl_possessive", ["आपके", "हमारे", "मेरे", "तुम्हारे", "उनके", "इसके", "तेरे", "अपने", "aapke", "hamare", "mere"])
lexicon("postposition", ["से", "पे", "पर", "में", "को", "तक", "के", "का", "की", "ने", "se", "pe", "par", "mein", "me", "ko",
                         "tak", "ke", "ka"])
lexicon("copula", ["है", "हैं", "था", "थी", "थे", "हो", "होगा", "होगी", "hai", "hain", "tha", "thi"])

reader("marks", args = ["v", "inner"], cases = [
    case(value = 'join(["लगभग" if approx else "", {"lead_plus": "प्लस", "plus_minus": "प्लस माइनस", "at": "एट द रेट ऑफ"}.get(mark, ""), "माइनस" if neg else "", inner, "प्लस" if plus else "", {"lt": "से कम", "gt": "से ज़्यादा"}.get(mark, "")])'),
])
lexicon("karat_word", ["सोना", "सोने", "sona", "sone", "gehne", "गहने", "जेवर"])                     # 22K before (or after) one of these is karat, not km
lexicon("distance_word", ["door", "dur", "doori", "duri", "दूर", "दूरी", "distance", "away"])                     # 20m before one of these is metres
# a number written as a word before a unit (do min, bees min, दस मिनट): MEASURE.number_word
lexicon("word_number", {"ek": {"n": 1}, "do": {"n": 2}, "teen": {"n": 3}, "tin": {"n": 3}, "char": {"n": 4}, "chaar": {"n": 4}, "panch": {"n": 5}, "paanch": {"n": 5}, "chhe": {"n": 6}, "chhah": {"n": 6}, "che": {"n": 6}, "saat": {"n": 7}, "aath": {"n": 8}, "nau": {"n": 9}, "das": {"n": 10}, "dus": {"n": 10}, "gyarah": {"n": 11}, "barah": {"n": 12}, "baarah": {"n": 12}, "pandrah": {"n": 15}, "bees": {"n": 20}, "bis": {"n": 20}, "pachchis": {"n": 25}, "pachees": {"n": 25}, "tees": {"n": 30}, "chalis": {"n": 40}, "chaalis": {"n": 40}, "paintalis": {"n": 45}, "pachas": {"n": 50}, "pachaas": {"n": 50}, "saath": {"n": 60}, "nabbe": {"n": 90}, "एक": {"n": 1}, "दो": {"n": 2}, "तीन": {"n": 3}, "चार": {"n": 4}, "पाँच": {"n": 5}, "पांच": {"n": 5}, "छह": {"n": 6}, "छः": {"n": 6}, "सात": {"n": 7}, "आठ": {"n": 8}, "नौ": {"n": 9}, "दस": {"n": 10}, "पंद्रह": {"n": 15}, "बीस": {"n": 20}, "पच्चीस": {"n": 25}, "तीस": {"n": 30}, "चालीस": {"n": 40}, "पैंतालीस": {"n": 45}, "पचास": {"n": 50}})
lexicon("hour_after", ["ghante", "ghanta", "ghanton", "घंटे", "घंटा", "घंटों"])     # 4:30 | ghante: the hours word the tagger left out
lexicon("bp_word", ["बीपी", "ब्लड प्रेशर", "रक्तचाप"])
