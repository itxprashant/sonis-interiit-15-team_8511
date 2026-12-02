"""Phenomenon catalogue for the gemma_v5 synthetic replies (sprint 2026-11-18, docs/archive/plans/tagger_two_level_sprint.md).

A target names a surface phenomenon the tagger must learn, or a CONFUSER: text that looks like a class but is not it.
Gemma reads the description and invents its own values; the descriptions are rules written by us, the replies and the
values in them are Gemma's (PS: training text from open models only). Illustrations in brackets are shapes, not values to
copy, and the prompt says so.

Each entry: key -> (family, weight, description). family = the v5 family the target exercises ("confuser" = looks like a
fact but is plain / another class). weight = relative sampling weight (scarce classes are up-weighted).
"""

TARGETS = {
    # ---------------------------------------------------------------- NUM: money
    "money_plain":      ("NUM", 2, "an amount of money with a currency sign or word (₹, Rs., rupees, रुपये, ரூபாய்), Indian digit grouping"),
    "money_scale":      ("NUM", 2, "an amount with a scale word and maybe no currency sign (2.5 lakh, 1.2 crore, 65k, saade teen lakh)"),
    "money_decimal":    ("NUM", 1, "an amount with paise / decimals (₹1,249.50) or a foreign currency (USD, AED, $, €)"),
    "money_range_word": ("NUM", 2, "a range of two amounts joined by a WORD (se, to, தொடங்கி, முதல் ... வரை, between ... and), the currency on one or both ends"),
    "money_range_sym":  ("NUM", 1, "a range of two amounts joined by a dash or slash (₹500-800, 2-3 lakh)"),
    # ---------------------------------------------------------------- NUM: dates and times
    "date_numeric":     ("NUM", 2, "a date in digits (dd/mm/yyyy, dd-mm-yy, dd.mm)"),
    "date_words":       ("NUM", 2, "a date with a month name or a Tamil / Hindi date word (5 March, 12th Jan, 3ஆம் தேதி, 15 तारीख)"),
    "time_clock":       ("NUM", 2, "a clock time (4:30 pm, 9 baje, 10.15 AM, 2130 hrs, காலை 9 மணி)"),
    "time_range":       ("NUM", 2, "a time window (10 am se 1 pm, 9-11 AM, காலை 10 முதல் 12 வரை, between 2 and 4 pm)"),
    "date_range":       ("NUM", 2, "a range of dates (5 to 8 March, 12-15 Jan, 1 முதல் 10ஆம் தேதி வரை)"),
    "year":             ("NUM", 1, "a calendar year (2019, in 2024) used as a year"),
    "fin_year":         ("NUM", 1, "a financial or academic year (FY 2023-24, 2024-25 session)"),
    "decade_age":       ("NUM", 1, "an age or a decade (65 saal ke upar, 1990s, 18+)"),
    "duration":         ("NUM", 2, "a duration (3 din, 48 hours, 2 hrs 30 min, 6 மாதம், 15-20 minutes)"),
    # ---------------------------------------------------------------- NUM: quantities
    "cardinal_count":   ("NUM", 2, "a plain count of things written in digits (3 documents, 12 EMI, 250 points)"),
    "cardinal_4digit":  ("NUM", 2, "a 4-digit or larger number that is a QUANTITY, not a year (1500 steps, 2024 units, 3000 calories)"),
    "ordinal":          ("NUM", 3, "an ordinal (1st, 2nd, 23rd, 3rd floor, 31st EMI, 2nd installment, 5வது, 3-வது)"),
    "fraction":         ("NUM", 3, "a fraction or mixed number (½, 1/2, 3/4th, 2½, saadhe teen, டேப்லெட் அரை)"),
    "decimal":          ("NUM", 2, "a decimal number that is not money (2.5 km, 98.6, 7.5 rating)"),
    "percent":          ("NUM", 2, "a percentage (18%, 7.5 percent, 12-15%)"),
    "measure":          ("NUM", 3, "a quantity with a unit (5 kg, 500 ml, 2 GB, 10 km, 650 mg, 38°C, 5 ft 8 in, 2 BHK)"),
    "measure_range":    ("NUM", 2, "a range of quantities with a shared unit (2-3 kg, 5 se 7 km, 10 முதல் 15 லிட்டர்)"),
    "score_ratio":      ("NUM", 2, "a score, ratio or 'x by y' (match 3-1 se jeeta, 178/6, 4:1 ratio, 20/20 vision, 24x7, 2x3 metre)"),
    "dose_pattern":     ("NUM", 2, "a medicine dose pattern or strength (Dolo 650, 1-0-1, twice daily 500 mg, 5 ml syrup)"),
    "approx":           ("NUM", 1, "an approximate number (around 50, ~200, lagbhag 3 ghante, 40-50 log)"),
    "list_numbers":     ("NUM", 1, "a list of several numbers (seats 12, 13 aur 14; options 1, 2 or 3)"),
    "number_words":     ("NUM", 1, "a number written as a WORD inside the text (do-teen din, ek hazaar, ரெண்டு நாள், five minutes)"),
    # ---------------------------------------------------------------- CODE
    "phone":            ("CODE", 2, "a phone number (10 digits, +91 with spaces, 0-prefixed landline, 1800 toll-free)"),
    "helpline":         ("CODE", 2, "a short helpline or dial code that is CALLED or DIALLED (112, 1930, 14567, 139, *123#)"),
    "otp_pin":          ("CODE", 2, "an OTP, PIN or CVV given to the customer (4 to 6 digits, sometimes spaced)"),
    "account_masked":   ("CODE", 2, "a masked account or card number (XXXX1234, ****5678, a/c ending 4421)"),
    "booking_id":       ("CODE", 2, "a booking, order, ticket, complaint, PNR or reference number (digits or letters+digits)"),
    "govt_id":          ("CODE", 2, "a government ID or bank code (PAN, IFSC, GSTIN, Aadhaar last digits, voter ID)"),
    "vehicle":          ("CODE", 2, "a vehicle registration (state code + digits + letters + digits), sometimes with spaces"),
    "email_upi":        ("CODE", 2, "an email address or a UPI ID containing a person's or shop's name"),
    "url_handle":       ("CODE", 2, "a web address or app path (www..., site.in/track, @handle, #hashtag)"),
    "tech_string":      ("CODE", 2, "a technical string read out to a user (wifi name, localhost:8080, error code E-404, version v2.3.1, file name)"),
    "model_number":     ("CODE", 2, "a product or model name with digits (iPhone 15, Galaxy S23, Redmi Note 12 Pro, Model X200)"),
    "station_code":     ("CODE", 1, "a station, airport or branch code in capitals (NDLS, MAS, BLR, SBC)"),
    "acronym_spelled":  ("CODE", 2, "an acronym read letter by letter (SBI, KYC, ATM, UHID, OTP, EMI, PNR)"),
    "acronym_word":     ("CODE", 1, "an acronym read as a word (ISRO, SEBI, NEET, AIIMS)"),
    # ---------------------------------------------------------------- ABBR
    "title":            ("ABBR", 2, "a title before a name (Dr., Mr., Mrs., Smt., Shri, Prof., Lt. Col., Adv., திரு., Er.)"),
    "short_form":       ("ABBR", 3, "a written short form that is SPOKEN in full (Opp., A/c, Govt., approx., Dept., Qty., No., pls, hrs, w.e.f., S/o, Tab., Inj.)"),
    "unit_short":       ("ABBR", 1, "a unit or calendar short form next to a number (kms, hrs, mins, Mon, Tue, Jan, Sept)"),
    # ---------------------------------------------------------------- NAME
    "name_person":      ("NAME", 2, "a person's name, sometimes in capitals or all small letters, sometimes right before a comma"),
    "name_place":       ("NAME", 2, "a place (city, area, landmark, hospital, branch location)"),
    "name_org":         ("NAME", 2, "an organisation, brand or shop name"),
    # ---------------------------------------------------------------- confusers: looks like a class, is not
    "cf_number_in_name": ("confuser", 3, "a number that is part of a NAME or label, not a quantity (Sector 15, Phase 2, Gate No. 3, Platform 4, Block C-12, Ward 7)"),
    "cf_to_se_plain":    ("confuser", 3, "the words 'to', 'se', 'tak', 'வரை', 'முதல்' used as ordinary words that do NOT join two numbers (account se paise, 5 baje tak, ok to proceed)"),
    "cf_two_facts":      ("confuser", 3, "two separate facts next to each other that are NOT a range (date then time, amount then date, '5 March 10 baje')"),
    "cf_caps_plain":     ("confuser", 2, "ordinary words written in CAPITALS for emphasis (URGENT, TURANT, FREE, PLEASE NOTE, ATHAVA)"),
    "cf_dot_word":       ("confuser", 2, "ordinary words followed by a full stop or with dots that are NOT abbreviations (ending a sentence, '...', 'etc.')"),
    "cf_year_like":      ("confuser", 2, "a 4-digit number that looks like a year but is a code, PIN code, count or amount (pincode 110092, 1947 steps)"),
    "cf_digit_word":     ("confuser", 2, "digits used inside words or slang (2day, gr8, 4u, B2B, 3D, 5G, Wi-Fi 6)"),
    "cf_no_negation":    ("confuser", 2, "'No' / 'no.' used as a word (no problem, No, abhi nahi) next to text that also has 'No.' as number"),
    "cf_am_word":        ("confuser", 1, "'am', 'pm', 'PM', 'at' used as ordinary words (I am, PM Kisan scheme) near a real time"),
    "cf_unit_no_number": ("confuser", 1, "a unit or currency word with no number (kitne rupees, per kg rate, km mein)"),
    "cf_name_like_word": ("confuser", 2, "ordinary words that are also names (Kamal, Asha, Deepak, Sagar, Pooja) used in their normal meaning"),
    "cf_letters_word":   ("confuser", 2, "a short English word in capitals that is read as a word, not spelled (OK, NOTE, SALE, NEW, NOW)"),
    "cf_number_as_id":   ("confuser", 2, "a number that must be read as a code digit by digit although it looks like a quantity (pin 0804, room 1203, flat 402, extension 2215)"),
}

DOMAINS = ["banking", "credit card and EMI", "UPI payments", "loans", "insurance", "hospital", "pharmacy", "diagnostics lab",
           "railway", "bus travel", "airline", "telecom", "government services", "electricity and water", "food delivery",
           "e-commerce", "courier", "real estate", "car service", "two-wheeler showroom", "education and exams", "HR and payroll",
           "hotel booking", "cab booking", "gas cylinder booking", "mutual funds", "gold loan", "sports and fitness",
           "IT helpdesk", "cinema tickets", "municipal complaints", "agriculture advisory", "police helpline", "temple trust"]

REGISTERS = ["polite call script", "casual chat", "sms shorthand", "whatsapp message", "ivr prompt", "llm assistant answer",
             "all caps notice", "lowercase no punctuation", "formal notice", "quick reminder"]

ACTS = ["confirm that something is done", "give a status update", "remind about something that is due",
        "warn about a problem or a risk", "apologise and explain a delay", "ask the customer to verify details",
        "give step-by-step instructions", "explain a charge or a deduction", "offer two options and ask which one",
        "answer the customer's question", "close the call with a summary", "escalate and set an expectation",
        "compare two plans", "explain eligibility rules"]
