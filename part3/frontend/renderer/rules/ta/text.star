# Sentence continuers and glued endings of ta (was hard-coded in short_forms.py and data/glued_suffixes.tsv).
# native-script words that continue a sentence after an abbreviation's dot: "Pvt. Ltd. ... ", "10 mins. ... " keep no full stop
lexicon("sentence_continuer", ["வரை", "முதல்", "முன்", "பின்", "கூட", "அல்லது", "மற்றும்", "உம்", "தான்", "பிறகு"])
# Romanised Tamil case endings written after a hyphen onto a word or fact (500-ko, mani-kku); the tokeniser makes them an attached token
lexicon("glued_ending", ["aa", "aam", "aavadhu", "ah", "ai", "am", "ana", "avadhu", "dhaan", "dhan", "il", "ile", "ilirundhu", "kaana", "kaga", "kitta", "kitte", "kku", "kkulla", "kkum", "kooda", "ku", "kulla", "la", "laam", "layum", "le", "lerundhu", "lirundhu", "lla", "mela", "naala", "nala", "nu", "oda", "ode", "thaan", "than", "ukkaana", "ukkaga", "ukku", "ukkulla", "ukkum", "um", "vadhu", "vum", "ya"])
# a romanised word of this language is converted to its script by the transliterator
language(translit = True)
