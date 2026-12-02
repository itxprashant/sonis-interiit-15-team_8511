# Tamil: the matrix language of ta-en replies (Tamil script, and romanised Tamil in Latin script).
language(
    name = "Tamil",
    script = [0x0B80, 0x0BFF],
    digit_zero = 0x0BE6,
    untagged_fact_lang = "en",              # a number the tagger missed is read in English
    reads_codes = ["code"],                 # RIME_CODES=native only (the ablation; default en): codes and phone numbers with this language's digit words (rules/ta/codes.star)
    other_native_as_english = True,         # a fact labelled Hindi in a Tamil reply is read in English
    units_as_written = ["cc", "unit", "units", "business day", "business days", "working day", "working days", "business hour", "business hours", "working hours", "working hour"],   # English unit words said as written: 150 cc, 200 units
    units_said = {"kwh": ["கிலோ வாட் ஹவர்ஸ்", "கிலோ வாட் ஹவர்ஸ்"]},   # the renderer's own reading where units.tsv (shared with the regex renderer) differs
    # a symbol standing alone between words, said as a word
    symbols = {"/": "அல்லது", "\\": "அல்லது", "+": "மற்றும்", "~": "தோராயமாக", "=": "சமமாக", "#": "ஹேஷ்", "@": "at", "&": "மற்றும்", "x": "times", "*": "பெருக்கல்",
               "≥": "சமம் அல்லது அதிகம்", "≤": "சமம் அல்லது குறைவு", "≠": "சமம் இல்லை", "÷": "வகுத்தல்"},
    terms = {"to": "முதல்", "and": "மற்றும்", "minus": "மைனஸ்", "plus": "பிளஸ்", "approx": "சுமார்", "point": "புள்ளி",
             "rupees": "ரூபாய்", "paise": "பைசா"},
)
numerals("frontend.common.reading.verbalisers.tamil")
functions("frontend.renderer.codes")
# a comparison symbol before a number (≥ 18) is said after it: பதினெட்டு அல்லது அதற்கு மேல். Alone (between words) it is its `symbols` word.
table("comparison", {"order": "after", "words": {"≥": "அல்லது அதற்கு மேல்", "≤": "அல்லது அதற்குக் குறைவு", "≠": "அல்ல"}})
functions("frontend.renderer.rules.ta.functions")
hook("tidy", "frontend.renderer.rules.ta.functions:tidy")            # sandhi on the rendered text: நிமிடம்+க்கு -> நிமிடத்துக்கு

# --- written words of Tamil (Tamil script and romanised); stems keep their case endings (மணிக்கு, தேதியில்)
lexicon("currency", {"ரூ": {"cur": "INR"}, "ரூ.": {"cur": "INR"}, "ரூபாய்": {"cur": "INR"}, "rubai": {"cur": "INR"},
                     "roobai": {"cur": "INR"}})
lexicon_stems("currency", {"ரூபாய": {"cur": "INR"}, "ரூபா": {"cur": "INR"}, "டாலர": {"cur": "USD"}, "டொலர": {"cur": "USD"}, "யூரோ": {"cur": "EUR"}, "பவுண்ட": {"cur": "GBP"}})
lexicon_stems("scale_word", {"கோடி": {"scale": "crore"}, "லட்ச": {"scale": "lakh"}, "ஆயிர": {"scale": "thousand"},
                             "மில்லியன": {"scale": "million"}, "பில்லியன": {"scale": "billion"}})   # கோடியும், லட்சத்துக்கு: the ending stays
lexicon("minor_unit", {"பைசா": {"cur": "INR"}})
lexicon("approx_word", {"சுமார்": {"approx": True}, "தோராயமாக": {"approx": True}})
lexicon("range_joiner", ["முதல்", "தொடங்கி", "mudhal"])
lexicon("range_close", ["வரை", "varai"])
lexicon("range_joiner_glued", ["-லிருந்து", "லிருந்து", "-இலிருந்து", "இலிருந்து"])
lexicon("clock_word", ["mani", "manikku", "maniku"])
lexicon_stems("clock_word", {"மணி": {"word": "மணி"}})
lexicon("ampm", {"மு.ப": {"ap": "am"}, "மு.ப.": {"ap": "am"}, "பி.ப": {"ap": "pm"}, "பி.ப.": {"ap": "pm"}})
lexicon("ordinal_suffix", ["ஆம்", "ம்", "வது", "ஆவது"])
lexicon_stems("date_noun", {"தேதி": {"word": "தேதி"}})
lexicon("year_word_after", ["ஆம் ஆண்டு", "ஆண்டு"])
lexicon("and_word", ["மற்றும்"])
lexicon("night_word", ["இரவு"])
lexicon("decade_suffix", ["கள்"])                                     # 1940கள்: a decade (the reader says ...நாற்பதுகள்)

reader("marks", args = ["v", "inner"], cases = [
    # > / < before a value: the value in the dative, then மேல் / குறைவாக (>₹500: ஐந்நூறு ரூபாய்க்கு மேல்); a reply that says மேல /
    # குறைவ / கீழ next keeps only the dative. Not when the span's last word carries a Tamil ending (<2 hrs-குள்ள; next(0) is that word)
    case(when = 'mark in ("lt", "gt") and not matches("[஀-௿]", next(0) or "")',
         let = {"said": 'join(["சுமார்" if approx else "", "மைனஸ்" if neg else "", inner, "பிளஸ்" if plus else ""])',
                "word": '"" if matches("^(மேல|மேல்|அதிக|குறைவ|கீழ)", next() or "") else {"lt": " குறைவாக", "gt": " மேல்"}[mark]'},
         value = 'with_dative(said) + word'),
    case(value = 'join(["சுமார்" if approx else "", {"lead_plus": "பிளஸ்", "plus_minus": "பிளஸ் மைனஸ்", "at": "at the rate of", "lt": "less than", "gt": "more than"}.get(mark, ""), "மைனஸ்" if neg else "", inner, "பிளஸ்" if plus else ""])'),
])
lexicon("karat_word", ["தங்கம்", "தங்க", "தங்கத்தில்", "நகை", "நகைகள்", "thangam"])                     # 22K before (or after) one of these is karat, not km
lexicon("distance_word", ["தள்ளி","தொலைவில்","தொலைவு","தூரம்", "தூரத்துல", "தூரத்தில்", "distance", "away"])                     # 20m before one of these is metres
lexicon("bp_word", ["பிபி", "இரத்த அழுத்தம்", "ரத்த அழுத்தம்", "அழுத்தம்"])
lexicon("word_number", {})
