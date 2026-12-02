# Readers every language declares the same way (the language passes its own reader and case builders in).

# the word before is not the first word of the reply or of a sentence (Hello Dr., Aapka St. Xavier: a capitalised first word is
# no street name)
MID = '(prev_word(2) != "" and not matches("[.!?।:]$", prev_word(2)))'

def title_reader(reader, case):
    """A title key read by its context. After a capitalised word in the same phrase and before a word that is not capitalised it is
    an address word (MG St. -> Street, Lake View Dr -> Drive), but Dr next to an amount is a debit and stays as written;
    before a word that is not capitalised it is read as a short form (Dr entry -> debit); otherwise the title
    word (St. Jude -> Saint, Dr -> Doctor)."""
    one = 'len(keys) == 1 and '
    bare = 're_sub("[.]$", "", keys[0]["written"])'
    reader("title", cases = [
        case(when = one + 'keys[0]["title"] == "dr" and (fullmatch("[₹$]?[0-9]([0-9,.]*[0-9])?(/-)?", prev_word()) or has_digit(next_raw()))',
             value = 'keys[0]["written"]'),
        case(
             when = one + 'lex_value("address_word", ' + bare + ') and fullmatch("[A-Z][A-Za-z]*", prev_word()) and ' + MID
                    + ' and not capitalised(next_raw()) and not is_native(next_raw())',
             value = 'lex_value("address_word", ' + bare + ')["word"]'),
        case(when = one + 'keys[0]["title"] in ("dr", "st") and lex_value("short_sense", keys[0]["written"]) and not capitalised(next_raw())'
                    + ' and not is_native(next_raw())',
             value = 'read({"kind": "short_sense", "w": lex_value("short_sense", keys[0]["written"])})'),
        case(value = 'join(each("say_title", keys))'),
    ])


def short_sense_reader(reader, case):
    """A short form with more than one meaning (the short_sense lexicon), read by the words around it. Dt. before a date (a month name too)
    or a document word (Dt. letter) is dated, else district. min before a noun of amount (min balance) is minimum, else
    minutes. Dr before a road word or after a capitalised word is Drive, next to a ledger word or an amount debit, else
    Doctor. St. before a capitalised word is Saint, else Street. CC next to a
    rail word (CC seat) is chair car, after a number a unit (the link fails), else credit card. A capitalised word before it (MG St.) is said first.
    The forms of proposed_abbreviations.csv (Sec, MT, wk, Col, Ft., Pt., Rev., Ch., Sch., Cr) each read their cue below; with no cue
    the link fails and the form is said as written (a capitalised one spelled)."""
    reader("short_sense", cases = [
        case(when = 'lead', value = '(say_letters([lead]) if len(lead) <= 3 else lead.lower()) + " " + read(without(v, "lead"))'),
        case(when = 'w["key"] == "dt" and (has_digit(next_raw()) or next_starts("month") or next_starts("document_word") or next_starts("document_word", 2)'
                    + ' or prev_in("document_word"))', value = 'w["dated"]'),
        case(when = 'w["key"] == "dt"', value = 'w["district"]'),
        case(when = 'w["key"] == "min" and next_starts("min_noun")', value = 'w["minimum"]'),
        case(when = 'w["key"] == "min" and w["minutes"] == "minutes" and prev_word().lower() in ("a", "one", "1")', value = '"minute"'),   # hold on a min
        case(when = 'w["key"] == "min"', value = 'w["minutes"]'),
        case(when = 'w["key"] == "dr" and (next_in("road_word") or fullmatch("[A-Z][A-Za-z]*", prev_word()) and ' + MID + ' and not capitalised(next_raw())'
                    + ' and not is_native(next_raw()))', value = 'w["drive"]'),
        case(when = 'w["key"] == "dr" and (next_starts("ledger_word") or prev_in("ledger_word") or fullmatch("[₹$]?[0-9]([0-9,.]*[0-9])?(/-)?", prev_word()) or has_digit(next_raw()))', value = 'w["debit"]'),
        case(when = 'w["key"] == "dr"', value = 'w["doctor"]'),
        case(when = 'w["key"] == "st" and w["written"] == "st" and fullmatch("[0-9]+", prev_word())',
             value = 'fail("st after a number is an ordinal suffix (21 st century)")'),
        case(when = 'w["key"] == "st" and (fullmatch("[A-Z][a-z]+.*", next_raw()) or is_native(next_raw()))'
                    + ' and not (fullmatch("[A-Z][A-Za-z]*", prev_word()) and ' + MID + ')',
             value = 'w["saint"]'),
        case(when = 'w["key"] == "st"', value = 'w["street"]'),
        case(when = 'w["key"] == "cc" and has_digit(prev_word())', value = 'fail("cc after a number is a unit")'),
        case(when = 'w["key"] == "cc" and (next_starts("rail_word") or prev_in("rail_word") or prev_in("rail_word", 2))', value = 'w["chair"]'),
        case(when = 'w["key"] == "cc"', value = 'w["credit"]'),
        # proposed_abbreviations.csv (30 Nov). A form with no cue around it fails (said as written) unless its sense is safe.
        # Sec: before a number section (Sec. 144), sector in an NCR address (Sec 62 Noida); Sr. Sec. secondary; after a number
        # seconds; capitalised Sec. secretary; a lower-case chat "sec" (ek sec, wait a sec) second
        case(when = 'w["key"] == "sec" and has_digit(next_raw()) and (next_in("sector_place", 2) or prev_in("sector_place") or prev_in("sector_place", 2))',
             value = '"sector"'),
        case(when = 'w["key"] == "sec" and has_digit(next_raw())', value = 'w["section"]'),
        case(when = 'w["key"] == "sec" and prev_in("secondary_word")', value = 'w["secondary"]'),
        case(when = 'w["key"] == "sec" and prev_in("one_word")', value = 'w["second"]'),
        case(when = 'w["key"] == "sec" and has_digit(prev_word())', value = 'w["seconds"]'),
        case(when = 'w["key"] == "sec" and fullmatch("Sec[.]?", w["written"])', value = 'w["secretary"]'),
        case(when = 'w["key"] == "sec" and fullmatch("sec[.]?", w["written"])', value = 'w["second"]'),
        case(when = 'w["key"] == "sec"', value = 'fail("SEC in capitals with no cue: the letters")'),
        # MT after an amount (5 lakh MT) metric tonnes, Mt. before a name Mount; a lower-case mt (a metre?) stays as written
        case(when = 'w["key"] == "mt" and w["written"] == "MT" and prev_in("one_word")', value = 'w["tonne"]'),
        case(when = 'w["key"] == "mt" and w["written"] == "MT" and (has_digit(prev_word()) or prev_in("scale_word"))', value = 'w["tonnes"]'),
        case(when = 'w["key"] == "mt" and fullmatch("Mt[.]?", w["written"]) and capitalised(next_raw())', value = 'w["mount"]'),
        case(when = 'w["key"] == "mt"', value = 'fail("mt with no amount before it and no name after it")'),
        # wk: after a number or next / last / every week(s); after a player's name (Pant wk) wicket-keeper
        case(when = 'w["key"] == "wk" and (prev_in("one_word") or prev_in("week_before"))', value = 'w["week"]'),
        case(when = 'w["key"] == "wk" and has_digit(prev_word())', value = 'w["weeks"]'),
        case(when = 'w["key"] == "wk" and capitalised(prev_word())', value = 'w["keeper"]'),
        case(when = 'w["key"] == "wk"', value = 'fail("wk with no number and no name before it")'),
        # Col: before a number column (Col 3, col. 4); capitalised otherwise Colonel; a lower-case col alone stays as written
        case(when = 'w["key"] == "col" and has_digit(next_raw())', value = 'w["column"]'),
        case(when = 'w["key"] == "col" and capitalised(w["written"])', value = 'w["colonel"]'),
        case(when = 'w["key"] == "col"', value = 'fail("lower-case col with no number after it")'),
        # Ft. before a name Fort (Ft. Kochi); after one foot; else feet (10 ft., sq. ft.)
        case(when = 'w["key"] == "ft" and capitalised(w["written"]) and capitalised(next_raw()) and not has_digit(prev_word())', value = 'w["fort"]'),
        case(when = 'w["key"] == "ft" and prev_in("one_word")', value = 'w["foot"]'),
        case(when = 'w["key"] == "ft"', value = 'w["feet"]'),
        # Pt. before a name Pandit (Pt. Nehru), before a number point; alone (pt. = patient in a clinic chat) as written
        case(when = 'w["key"] == "pt" and has_digit(next_raw())', value = 'w["point"]'),
        case(when = 'w["key"] == "pt" and capitalised(next_raw())', value = 'w["pandit"]'),
        case(when = 'w["key"] == "pt"', value = 'fail("pt. with no name and no number after it")'),
        # Rev. Pet. review petition; Rev. before a name Reverend
        case(when = 'w["key"] == "rev" and next_in("review_word")', value = 'w["review"]'),
        case(when = 'w["key"] == "rev" and capitalised(next_raw())', value = 'w["reverend"]'),
        case(when = 'w["key"] == "rev"', value = 'fail("rev. with no name after it")'),
        # Ch. before a number or a Roman numeral chapter; before a name Chaudhary (Ch. Charan Singh)
        case(when = 'w["key"] == "ch" and (has_digit(next_raw()) or fullmatch("[IVXLC]+", next_raw()))', value = 'w["chapter"]'),
        case(when = 'w["key"] == "ch" and capitalised(next_raw())', value = 'w["chaudhary"]'),
        case(when = 'w["key"] == "ch"', value = 'fail("ch. with no number and no name after it")'),
        # Sch. after a school word (Sr. Sec. Sch., Govt. Sch.) school; capitalised or before a number schedule (Fourth Sch., Sch. 7);
        # a lower-case chat "sch" alone stays as written
        case(when = 'w["key"] == "sch" and (prev_in("school_word") or prev_in("school_word", 2))', value = 'w["school"]'),
        case(when = 'w["key"] == "sch" and (capitalised(w["written"]) or has_digit(next_raw()))', value = 'w["schedule"]'),
        case(when = 'w["key"] == "sch"', value = 'fail("lower-case sch with no cue")'),
        # Cr next to a ledger word (Cr entry, Dr Cr) credit; after an amount crore (500 Cr); alone as written
        case(when = 'w["key"] == "cr" and (next_in("credit_word") or prev_in("credit_word"))', value = 'w["credit"]'),
        case(when = 'w["key"] == "cr" and (has_digit(prev_word()) or prev_in("scale_word"))', value = 'w["crore"]'),
        case(when = 'w["key"] == "cr"', value = 'fail("Cr with no amount and no ledger word")'),
        case(value = 'w[w["key"]]'),
    ])
