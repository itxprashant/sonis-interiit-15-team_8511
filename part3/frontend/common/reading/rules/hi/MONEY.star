# MONEY: how Hindi writes money, and how an amount is read (रुपये and पैसे; लाख / करोड़ with the idiomatic fractions).
cue("currency_head", [r"रु\.?"])
cue("currency_tail", ["rupaye", "rupiya", "रुपये", "रुपए", "रुपया",
                      # misspellings found by the questionnaire (corpus answers), each unparsed before
                      "rupya", "rupe", "rupess", "rupey", "rupayes", "rupayees", "rupayee", "roopaye",
                      "ruppes", "rupye",
                      "रूपये", "रूपए"])                    # third round: the loop against the rulebook (rulebook_gaps.py)                  # second round: backed by 24 answers each
cue("currency_cue", ["rupe", "rupay", "rupiya", "रुपय", "रुपए", r"रु\.", "पैसे", "पैसा"])
cue("currency_written", ["rup", "roob", "rubai", "रु"])
cue("currency_word", ["रु", "rupaye", "rupiya"])
cue("currency_stem", ["रुपये", "रुपए", "रुपया", "रुपयों", "रुपय"])
cue("money_cue", ["rupe", "rupay", "रुपय", "रुपए", "लाख", "करोड़"])
cue("paise_word", ["पैसे", "पैसा"])

reader("amount", cases = [
    case(when = "cur",
         let = {"minor": "sub or paise or 0", "words": "currency_words(cur)",
                "num": "quantity(v)[0] + ' ' + scale_word(scale) if scale else cardinal(int(v))"},
         value = 'join([num + " " + words[0] if v else "", cardinal(minor) + " " + words[1] if minor else ""]) or cardinal(0) + " " + words[0]'),
    case(when = "sub or paise",
         value = '(cardinal(int(v)) + " रुपये " if v else "") + cardinal(sub or paise) + " पैसे"'),
    case(let = {"num": "quantity(v)[0] if scale else cardinal(int(v))"},
         say = '{num}{" " + scale_word(scale) if scale else ""}{"" if bare else " रुपये"}'),
])

# पाँच सौ रुपये प्रति किलो
reader("amount_per", args = ["spec", "core"], cases = [case(say = '{read(core)} प्रति {amount_unit_word(spec["per"])}')])
