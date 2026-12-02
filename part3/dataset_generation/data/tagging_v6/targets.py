"""Target catalogue for the v6 synthetic replies (goal 2, 2026-11-19): D2 = rare attribute cells, D3 = look-alikes.

Same format as tagging_v5/targets.py: key -> (family, weight, description). Our rules; Gemma writes every sentence and invents every
value (PS: training text from open models only). Shapes in brackets are illustrations, not values to copy. Tamil-1000 topics and
frames (dataset_generation/data/pronunciation_editor/tamil_role_1000.py) are NOT used here: that set stays held out.
family "confuser" = looks like a class but is not (or is another class). Writer: tagging_v6/write.py (every brief gets one confuser).
"""

TARGETS = {
    # ------------------------------------------------- D2: attribute cells the renderer cannot get from the surface
    "ord_fem_hi":       ("NUM", 3, "a Hindi-English reply with an ordinal in digits before a FEMININE Hindi noun (3rd kisht, 2nd baar, 5th class, 1st tareekh, 4th manzil, 2nd EMI ki kisht)"),
    "ord_masc_hi":      ("NUM", 2, "a Hindi-English reply with an ordinal in digits before a MASCULINE Hindi noun or an English noun used as masculine (2nd floor, 3rd number, 1st din, 5th mahina)"),
    "ord_rank":         ("NUM", 2, "an ordinal that is a rank or a position in a list (came 1st, rank 23rd, 2nd place, 3rd option)"),
    "card_code_like":   ("NUM", 3, "a number that is a label or code and is read digit by digit although it is short (room 1203, flat 402, bus 335E, extension 2215, counter 07, locker 0912)"),
    "card_quantity_big":("NUM", 2, "a large number that is a quantity read as a number (1500 steps, 2024 units, 3000 calories, 12500 log)"),
    "card_year_like":   ("NUM", 2, "a 4-digit number that is a calendar year said like a year (in 2019, 2024 se, 1998 batch, saal 2023)"),
    "money_implied":    ("NUM", 3, "an amount with NO currency mark where the sentence makes clear it is rupees (fee 500, amount was 2340, 750 bharne honge, 1200 kat gaye)"),
    "money_per_unit":   ("NUM", 2, "a price per unit or per period (₹499/month, ₹120 per kg, 50 rupaye prati litre, ₹2,275/quintal)"),
    "id_grouped":       ("CODE", 2, "a long digit code that people read in groups (Aadhaar 4580 8786 7025, card 4111 1111 1111 1111, account number 50100234567812)"),
    "id_alnum":         ("CODE", 3, "a code mixing letters and digits read character by character (ABCPS1234F, SBIN0001234, TKT88412, MH12AB1234, 6E2134)"),
    "id_word_code":     ("CODE", 2, "a code that contains a readable word (FIRST150, SAVE20, WELCOME50, a Wi-Fi name like Home_5G, a coupon)"),
    "phone_tollfree":   ("CODE", 2, "a toll-free or landline number with its groups (1800-180-1234, 1800 425 3800, 044-2345 6789, 022 6175 2000)"),
    "phone_mobile":     ("CODE", 2, "a 10-digit mobile number, written plain or in two groups, or with +91 (98765 43210, +91 9876543210)"),
    "fraction_unit":    ("NUM", 3, "a fraction or mixed number with or without a unit after it (½ kg, 1½ tablet, 3/4 cup, 2 1/2 ghante, aadha)"),
    "score_dose":       ("NUM", 2, "a dose pattern or a score (1-0-1, 0-0-1 after food, match 3-1, rated 4.5/5, 120/80 BP)"),
    "range_word":       ("NUM", 2, "a range of two values joined by a word (₹500 se ₹800, 10 am to 1 pm, 5 se 7 din, 2 முதல் 4 மணி வரை)"),
    "short_number_mark":("ABBR", 2, "'No.' or 'no.' as the short form of number before digits (Seat No. 23, H.No. 12, Order no. 4412)"),
    "title_rank":       ("ABBR", 1, "a rank or office title before a name (Lt. Col., Capt., Insp., SI, Adv., Er.)"),
    # ------------------------------------------------- D3: look-alikes (every class gets decoys)
    "lk_num_word":      ("confuser", 3, "a number WORD used as an ordinary word, not a quantity (ek baar bataiye, one of the best, do din pehle, ek minute ruko, onnu sollunga)"),
    "lk_no_word":       ("confuser", 3, "'No', 'no' or 'NO' meaning no (No, abhi nahi; no charges; NO ENTRY) near a real 'No.' before a number"),
    "lk_caps_word":     ("confuser", 3, "capital words said as words, not letters (IT department, US mein, OK, NOTE, SALE, FREE, URGENT, PAN card, SIM)"),
    "lk_code_word":     ("confuser", 2, "a code-like short token that is said as a word (Hb level, CPU, Wi-Fi, e-KYC process, COVID, Paytm)"),
    "lk_month_word":    ("confuser", 2, "a month or weekday word used as a word or name, not a date (May I help, March karna, Sunday special, Augustine)"),
    "lk_name_word":     ("confuser", 3, "a word that is also a person's name used in its normal meaning (Asha hai, Kamal ka phool, Deepak jalao, Sagar kinare, Vijay milegi)"),
    "lk_score_range":   ("confuser", 3, "the same digit-dash-digit shape meaning different things in one reply: a score (3-1), a range (3-4 din), a date (3-1-2025)"),
    "lk_year_code":     ("confuser", 2, "a 4-digit number that looks like a year but is a code or a count (PIN 2019, 1947 helpline, model 2024X, 2026 steps)"),
    "lk_same_digits":   ("confuser", 3, "the SAME digits used once as a quantity and once as a code in one reply (500 rupaye ... code 500; 12 log ... gate 12; 2024 units ... in 2024)"),
    "lk_title_word":    ("confuser", 2, "Dr / Mr / Prof / Sir written without a name after it or as a word (doctor se milo, Mr. India film, Prof. ka lecture)"),
    "lk_dot_short":     ("confuser", 2, "words with dots that are not short forms (sentence end 'hai.', 'etc.', 'ok.', '...', 'e.g.' said as for example)"),
    "lk_unit_alone":    ("confuser", 2, "a unit, currency or percent word with no number (kitne rupaye, per kg rate, percent kitna, GB khatam)"),
    "lk_digits_in_word":("confuser", 2, "digits inside words or product names (5G, 4K TV, 2BHK flat, B2B, iPhone15, Covid-19)"),
    "lk_phone_like":    ("confuser", 2, "a 10-digit number that is NOT a phone (PNR 4521873690, order 1234567890, account 9876543210) next to a real phone"),
    "lk_time_ratio":    ("confuser", 2, "the colon shape meaning different things: a time (4:30), a ratio (16:9, 2:1), a Bible-style or chapter reference (3:16)"),
}
