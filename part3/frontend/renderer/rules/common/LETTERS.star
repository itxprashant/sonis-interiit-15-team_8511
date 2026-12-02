# LETTERS: capitals spoken letter by letter (OTP, KYC, SBI), also a known acronym in small letters (otp). Each word is
# spelled on its own; a word in an Indic script is a plain word. A short form with several meanings is read by its sense
# first only when it is written with its dot (MG St. -> M G Street): without one the tagger's letters hold (ST category is
# S T, CC camera is C C, DR site is D R).
klass("LETTERS", lang = "en", chain = ["grammar:LETTERS_SENSE", "grammar", "baseline"])

rule("LETTERS_SENSE", ref("SHORT_SENSE"), id = "dotted", when = '"." in text')   # tests: renderer/tests/test_tagger_guard.py

rule("LETTERS", bind("w", many(typed("word"), min = 1, max = 6, between = opt(alt(lit("."), lit("&"), lit("/"), lit("-"))))), id = "letters",
     value = '{"kind": "letters", "words": w, "and": "&" in text}', examples = [example("KYC", "LETTERS", says = {"en": "K Y C"}),
                                                                                example("E-KYC", "LETTERS", says = {"en": "E K Y C"})])
# an acronym the acronym table spells stays letters even when the word list holds it (CBSE), in every language
examples(example("CBSE", "LETTERS", says = {"en": "C B S E", "hi": "C B S E", "ta": "C B S E"}),
         example("OTP", "LETTERS", says = {"hi": "O T P"}))
