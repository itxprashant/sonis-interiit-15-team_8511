# ID (and PHONE, LETTERS): Tamil digit words, letters spelled (used when a code is read in Tamil).
cue("gold_word", ["தங்கம்"])
cue("version_word", ["வெர்ஷன்"])

reader("identifier", cases = [case(say = "{spell_code_tamil(s, groups)}")])
