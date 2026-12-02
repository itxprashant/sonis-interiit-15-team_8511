# PLAIN: words. A plain word is said as written (Latin-script Hindi / Tamil words through the transliterator, a shouted
# word in small letters). Declared word rules, each behind its switch:
#   short forms      a short form the tagger left plain is expanded from the lexicon rows marked `on = plain` only
#                    (spellings that are no word: govt, a/c; RIME_PLAIN_SHORT, default on: +1.6 e2e others with the v5
#                    tagger, frontend/experiments/plain_fixes_ablation). A short form with several meanings (Dr, St, min,
#                    CC), a `tag` row (tab, ref, cod) or a weekday (Sun) is read only when the tagger tagged it: a plain
#                    word is the tagger's call that it is a word ("Sun liya" is sun, "tab tak" is tab)
#   units            a unit word after a number is never rewritten unless MEASURE holds it (the unit guard): nothing to do
#   hashtags, handles, lone symbols (/ + ~ =) are said as words
# A plain word that carries digits or a fact symbol is a fact the tagger missed: it is tried as each class below, in this
# order, with up to `words` following plain words (3 km, 5 lakh); the first whole parse wins.
untagged("EMAIL")
untagged("MONEY", root = "AMOUNT_WRITTEN", words = 2, when = 'not in_lex("k_count", next)')   # 5k log, 10k users: a count, no rupees
untagged("MEASURE", words = 2,                                  # an untagged 4:30 is a clock unless an hours word follows
         when = 'not fullmatch(r"\\d{1,2}:\\d{2}", core) or in_lex("hours_word_cs", next)')
untagged("DATETIME", root = "DATETIME_CUED", words = 2)
untagged("ORDINAL")
untagged("FRACTION")
untagged("SCORE", when = 'fullmatch(r"\\d{1,4}[xX×]\\d{1,4}|24/7", core)')
untagged("CARDINAL", when = 'not fullmatch(r"0\\d+|\\d{5,}", core)')
untagged("RANGE", words = 2,                                    # 10-15 km left plain: a range, not a code (one zero, one five)
         when = 'fullmatch(r"\\d{1,3}(\\.\\d+)?-\\d{1,3}(\\.\\d+)?", core) and in_lex("unit", next)')
untagged("ID")
