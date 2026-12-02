# Readers the questionnaire has not covered: the value is read in English (a declared gap). GENERATED
reader("amount_per", args = ["spec", "core"], cases = [case(value = "reader_of('en', 'amount_per')(spec, core)")])
reader("by", args = ["spec"], cases = [case(value = "reader_of('en', 'by')(spec)")])
reader("name", args = ["spec"], cases = [case(value = "reader_of('en', 'name')(spec)")])
reader("per_unit", args = ["unit"], cases = [case(value = "reader_of('en', 'per_unit')(unit)")])
reader("score_join", args = ["relation", "out", "word"], cases = [case(value = "reader_of('en', 'score_join')(relation, out, word)")])
reader("upi", args = ["spec"], cases = [case(value = "reader_of('en', 'upi')(spec)")])
