# Hindi: planner cue lexicons (romanised Hindi and Devanagari rows; see rules/en/planner.star for how the planner reads them).

lexicon("cue_address", ["ghar", "makaan", "marg", "nagar", "गली", "पता", "मकान", "मोहल्ला", "सड़क"])
lexicon("cue_bank", ["khata", "खाता", "राशि", "स्टेटमेंट"])
lexicon("cue_medical", ["अस्पताल", "डॉक्टर"])
lexicon("cue_train", ["tatkal", "ट्रेन"])
lexicon("cue_run", ["दौड़"])
lexicon("cue_ledger", ["khata", "खाता", "स्टेटमेंट"])
lexicon("cue_money_word", ["rupay", "rupaye", "रुपए", "रुपये"])
lexicon("cue_product", ["गाड़ी", "फ़ोन", "फोन", "मोबाइल", "लैपटॉप"])
lexicon("cue_count_noun", ["गोलियां", "गोली"])
lexicon("cue_label_word", ["प्लॉट", "फ्लैट"])
lexicon("duration_hour", ["ghanta", "ghante", "ghanton", "घंटा", "घंटे"])
lexicon("cue_number_word", ["aath", "barah", "bees", "chaar", "chalis", "char", "chhe", "chheh", "das", "do", "ek", "gyarah", "nau", "paanch",
    "pachas", "panch", "pandrah", "saat", "saath", "teen", "tees", "आठ", "एक", "चार", "चालीस", "छह", "तीन", "तीस", "दस",
    "दो", "नौ", "पंद्रह", "पचास", "पाँच", "पांच", "बीस", "सात"])
lexicon("cue_id", ["आईडी", "आधार", "इनवॉइस", "ऑर्डर", "ओटीपी", "कार्ड", "केस", "कोड", "क्लेम", "खाता", "टिकट", "टोकन", "ट्रांजैक्शन",
    "नंबर", "नम्बर", "पंजीकरण", "पिन", "पीएनआर", "पॉलिसी", "बिल", "बुकिंग", "रजिस्ट्रेशन", "रेफ", "रोल", "शिकायत",
    "संख्या",
    # a place or seat that carries its own number (1 Dec)
    "kamra", "kamre", "makan", "makaan", "कमरा", "कमरे", "कोच", "गेट", "ट्रेन", "प्लेटफॉर्म", "प्लॉट", "फ्लैट", "बर्थ", "बस", "मकान", "रूम", "सीट"])
lexicon("cue_head_count", ["कर्मचारी", "किसान", "ग्रामीण", "छात्र", "जाना", "परिवार", "मतदाता", "मरीज", "मरीज़", "यात्री", "लोग", "लोगन",
    "विद्यार्थी", "वोट", "सदस्य"])
lexicon("cue_total", ["कुल"])
lexicon("cue_time", ["bajakar", "baje", "bajkar", "bje", "dopahar", "dopehar", "dophar", "raat", "rat", "savere", "shaam", "sham", "subah",
    "subha", "टाइम", "तड़के", "दोपहर", "बजकर", "बजे", "रात", "शाम", "समय", "सुबह"])
lexicon("cue_unit_after_number", ["crore", "crores", "hazaar", "hazar", "lac", "lacs", "lakh", "lakhs", "rupaye", "करोड़", "किलो", "ग्राम", "प्रतिशत",
    "फीसदी", "रुपए", "रुपये", "लाख", "हज़ार", "हजार"])
lexicon("cue_range_join", ["se", "tak", "तक", "से", "से-"])
lexicon("cue_duration", ["intezaar", "intezar", "lagega", "lagegi", "lagenge", "lagta", "lagti", "rahega", "rahegi", "rahenge", "इंतज़ार",
    "इंतजार", "कुल", "प्रतीक्षा", "रहेगा", "रहेगी", "लगेंगे", "लगेगा", "लगेगी"])
lexicon("cue_function_extra", ["aap", "aapka", "aapke", "aapki", "hai", "hain", "ji", "ka", "ke", "ki", "ko", "me", "mein", "par", "pe", "se", "tak",
    "wala", "wale", "wali"])
lexicon("cue_ledger_slot", ["likha"])
lexicon("cue_clock_word", ["baje", "bajkar", "बजे"])
lexicon("hours_word_cs", ["ghante", "ghanta", "घंटे", "घंटा"])
lexicon("after_unit_stop", ["tak", "se", "pe", "par", "ko", "baje"])

# D7: a duration unit glued to a time by a case ending (`2:30 hrs ke andar`): the endings that make `h:mm unit` an "at" reading
lexicon_stems("ending_at_cs", {"ko": {}, "tak": {}, "को": {}, "तक": {}})

language(terms = {"minute_word": "मिनट"})                          # D13 `min` meaning minutes, said in Hindi
# shape repairs (D19-D25, 1 Dec)
lexicon("cue_roman_head", ["kaksha", "कक्षा", "खंड", "चरण", "भाग", "सेक्टर"])
lexicon("cue_and", ["aur", "और", "आ", "अउर"])
