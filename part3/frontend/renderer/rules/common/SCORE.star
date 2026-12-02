# SCORE: numbers read together that are not a range: a match score (3-1), runs for wickets (178/6), a rating out of a total
# (4.9/10), a ratio (16:9), x-by-y (24x7), a dose pattern (1-0-1). The written separator gives the relation (values.score);
# the tagger's SCORE.by context (blood pressure 130/85) is read by the readers.
klass("SCORE", chain = ["grammar", "grammar:MEASURE", "grammar:CARDINAL", "trim", "llm", "baseline"], absorb = ["hour_after"])   # 4:30 | ghante is a duration

rule("SCORE_STEP", seq(bind("s", lex("score_sep")), bind("n", typed("snum"))), id = "step", value = "[s, n]")
rule("SCORE", seq(bind("a", typed("snum")), bind("rest", many(ref("SCORE_STEP"), min = 1, max = 3))), id = "score",
     value = "score(a, rest)",
     examples = [example("3-1", "SCORE", says = {"en": "three one"}), example("178/6", "SCORE", says = {"en": "one hundred seventy eight for six"}),
                 example("4.9/10", "SCORE", says = {"en": "four point nine out of ten"}), example("16:9", "SCORE", says = {"en": "sixteen to nine"}),
                 example("24x7", "SCORE", says = {"en": "twenty four seven"}), example("130/85", "SCORE", attr = "by", says = {"en": "one thirty by eighty five"})])
# a blood pressure written with its word inside the span (BP 132/67): the word, then the reading with 'by'
rule("SCORE", seq(bind("b", lex("bp_word")), bind("s", ref("SCORE"))), id = "bp_lead", value = 'merge(s, {"bp": b["written"]})',
     examples = [example("BP 132/67", "SCORE", says = {"en": "B P one thirty two by sixty seven"})])
# a blood pressure with its unit (90/60 mmHg): read with 'by', the unit as written
rule("SCORE", seq(bind("a", typed("snum")), bind("rest", many(ref("SCORE_STEP"), min = 1, max = 1)), bind("u", lex("bp_unit"))), id = "bp_unit",
     value = 'merge(score(a, rest), {"bp_unit": u["written"]})',
     examples = [example("90/60 mmHg", "SCORE", says = {"en": "ninety by sixty mmHg"})])

# SCORE.relation of the tagger (for, out_of, by, ratio, versus) replaces the guess from the written separator; versus is the numbers
# side by side (a result). Without a value the separator decides (3:2 is a ratio, 16/9 is 'for').
examples(
    example("187/4", "SCORE", attr = "for", says = {"en": "one hundred eighty seven for four", "hi": "एक सौ सत्तासी पर चार", "ta": "நூற்று எண்பத்தேழுக்கு நான்கு"}),
    example("8/10", "SCORE", attr = "out_of", says = {"en": "eight out of ten", "hi": "आठ बटा दस", "ta": "பத்துக்கு எட்டு"}),
    example("130/85", "SCORE", attr = "by", says = {"en": "one thirty by eighty five", "hi": "एक सौ तीस बाय पचासी", "ta": "நூற்று முப்பது by எண்பத்தைந்து"}),
    example("16/9", "SCORE", says = {"en": "sixteen for nine", "hi": "सोलह पर नौ"}),
    example("16/9", "SCORE", attr = "by", says = {"en": "sixteen by nine", "hi": "सोलह बाय नौ", "ta": "பதினாறு by ஒன்பது"}),
    example("265/8", "SCORE", attr = "by", says = {"en": "two sixty five by eight", "hi": "दो सौ पैंसठ बाय आठ"}),
    example("16:9", "SCORE", says = {"en": "sixteen to nine", "hi": "सोलह अनुपात नौ", "ta": "பதினாறுக்கு ஒன்பது"}),
    example("16:9", "SCORE", attr = "ratio", says = {"en": "sixteen to nine", "hi": "सोलह अनुपात नौ", "ta": "பதினாறுக்கு ஒன்பது"}),
    example("3:2", "SCORE", attr = "versus", says = {"en": "three two", "hi": "तीन दो", "ta": "மூன்று இரண்டு"}),
    example("3:2", "SCORE", says = {"en": "three to two", "hi": "तीन अनुपात दो"}),
    example("24x7", "SCORE", attr = "by", says = {"en": "twenty four by seven", "hi": "चौबीस बाई सात", "ta": "இருபத்துநான்கு பை ஏழு"}),
)
