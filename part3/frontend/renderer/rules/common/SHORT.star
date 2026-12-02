# SHORT: a written short form said in full (A/c, Govt., Opp., No. before a number). The expansion is the short-form lexicon
# with its context conditions (frontend/common/short_forms.py, short_forms.tsv): a resolver, not a grammar. A short form
# the lexicon lacks: capitals are spelled, anything else is said as written.
klass("SHORT", chain = ["grammar", "resolver:short_form", "resolver:letters_if_caps", "baseline"])

# A short form with more than one meaning (en/language.star short_sense): the short_sense reader picks the sense from the
# words around it (SHORT_SENSE: also the first link of LETTERS for a dotted form, MG St. -> M G Street). A weekday (Sun) is
# read as a day only when the tagger called it DATETIME: tagged SHORT it stays as written.
rule("SHORT_SENSE", seq(bind("w", lex("short_sense"))), id = "short_sense", value = '{"kind": "short_sense", "w": w}',
     examples = [example("Dt.", "SHORT", says = {"en": "district"}, before = "Rohtak", after = "mandi"),
                 example("Dt.", "SHORT", says = {"en": "dated"}, after = "21-06-25"),
                 example("Dt.", "SHORT", says = {"en": "dated"}, after = "wala letter"),
                 example("min", "SHORT", says = {"en": "minimum"}, after = "balance"),
                 example("min", "SHORT", says = {"en": "minutes"}, before = "do", after = "wait"),
                 example("Dr", "SHORT", says = {"en": "debit"}, after = "entry"),
                 example("Dr.", "SHORT", says = {"en": "Drive"}, before = "grove", after = "road"),
                 example("St.", "SHORT", says = {"en": "Street"}, before = "church", after = "WALE"),
                 example("St.", "SHORT", says = {"en": "Saint"}, after = "Jude Hospital"),
                 example("St.", "SHORT", says = {"en": "Street"}, before = "MG"),
                 example("CC", "SHORT", says = {"en": "chair car"}, after = "coach"),
                 example("CC", "SHORT", says = {"en": "credit card"}, before = "uska", after = "bill"),
                 example("Dr", "SHORT", says = {"en": "Doctor"}, after = "consultation fee"),
                 example("Dr", "SHORT", says = {"en": "debit"}, before = "₹500"),
                 # proposed_abbreviations.csv (30 Nov)
                 example("Sec.", "SHORT", says = {"en": "section"}, after = "144 lagu"),
                 example("Sec", "SHORT", says = {"en": "sector"}, after = "62 Noida"),
                 example("sec", "SHORT", says = {"en": "second"}, before = "ek", after = "ruko"),
                 example("sec", "SHORT", says = {"en": "seconds"}, before = "10"),
                 example("Sec.", "SHORT", says = {"en": "secondary"}, before = "Sr.", after = "School"),
                 example("Sec.", "SHORT", says = {"en": "secretary"}, before = "Joint", after = "ne kaha"),
                 example("MT", "SHORT", says = {"en": "metric tonnes"}, before = "5 lakh"),
                 example("Mt.", "SHORT", says = {"en": "Mount"}, after = "Everest"),
                 example("wk", "SHORT", says = {"en": "wicket-keeper"}, before = "Pant"),
                 example("wk", "SHORT", says = {"en": "week"}, before = "next"),
                 example("wk", "SHORT", says = {"en": "weeks"}, before = "2"),
                 example("Col.", "SHORT", says = {"en": "Colonel"}, after = "Singh"),
                 example("Col", "SHORT", says = {"en": "column"}, after = "3"),
                 example("Ft.", "SHORT", says = {"en": "Fort"}, after = "Kochi"),
                 example("ft.", "SHORT", says = {"en": "feet"}, before = "10"),
                 example("Pt.", "SHORT", says = {"en": "Pandit"}, after = "Nehru"),
                 example("pt.", "SHORT", says = {"en": "point"}, after = "3"),
                 example("Rev.", "SHORT", says = {"en": "review"}, after = "Pet."),
                 example("Rev.", "SHORT", says = {"en": "Reverend"}, after = "Thomas"),
                 example("Ch.", "SHORT", says = {"en": "chapter"}, after = "IX"),
                 example("Ch.", "SHORT", says = {"en": "Chaudhary"}, after = "Charan Singh"),
                 example("Sch.", "SHORT", says = {"en": "school"}, before = "Sr. Sec."),
                 example("Sch.", "SHORT", says = {"en": "schedule"}, before = "Fourth"),
                 example("Cr", "SHORT", says = {"en": "crore"}, before = "500"),
                 example("Cr", "SHORT", says = {"en": "credit"}, after = "entry")])
rule("SHORT_SENSE", seq(bind("lead", typed("word")), spaced(bind("w", lex("short_sense")))), id = "short_sense_lead",
     when = 'fullmatch("[A-Z]+", lead)', value = '{"kind": "short_sense", "w": w, "lead": lead}',
     examples = [example("MG St.", "SHORT", says = {"en": "M G Street"}), example("PARK St.", "SHORT", says = {"en": "park Street"})])
rule("SHORT", ref("SHORT_SENSE"), id = "sense")
rule("SHORT", bind("w", lex("short_word")), id = "short_word", value = '{"kind": "short_sense", "w": w}',
     examples = [example("APP", "SHORT", says = {"en": "application"}, before = "your")])

# Any other title word the tagger did not put before a name (Smt., Prof.): the title reader (lib/readers.star).
rule("SHORT", bind("t", lex("title")), id = "title_alone", value = '{"kind": "title", "keys": [t]}',
     examples = [example("Prof.", "SHORT", says = {"en": "Professor"}, after = "ne kaha")])
