# Sentence continuers and glued endings of hi (was hard-coded in short_forms.py and data/glued_suffixes.tsv).
# native-script words that continue a sentence after an abbreviation's dot: "Pvt. Ltd. ... ", "10 mins. ... " keep no full stop
lexicon("sentence_continuer", ["ने", "को", "से", "में", "पर", "का", "की", "के", "तक", "भी", "ही", "है", "हैं", "था", "थी", "थे", "और", "या", "व", "एवं", "लिए", "बाद", "पहले", "बीच", "द्वारा", "वाला", "वाली", "वाले", "तो", "जो", "कि", "भर", "में।"])
# Hindi postpositions written after a hyphen onto a word or fact (500-ko, mani-kku); the tokeniser makes them an attached token
lexicon("glued_ending", ["ka", "ke", "ki", "ko", "me", "mein", "par", "pe", "se", "tak", "wala", "wale", "wali", "ya"])
# a romanised word of this language is converted to its script by the transliterator
language(translit = True)
