# ID (and PHONE, LETTERS): codes are never read in Hindi; the router sends them to English.
cue("gold_word", ["sona", "sone", "सोना", "सोने"])
cue("version_word", ["वर्जन"])

reader("identifier", cases = [case(value = 'fail("IDs are read in English")')])
