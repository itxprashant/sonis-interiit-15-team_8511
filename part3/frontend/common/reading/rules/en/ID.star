# ID (and PHONE, LETTERS): codes are read in English, digit by digit, letters spelled.
cue("gold_word", ["gold", "ring", "chain", "jewellery"])
cue("version_word", ["version", "ver"])

reader("identifier", cases = [case(say = "{spell_code(s, groups)}")])
