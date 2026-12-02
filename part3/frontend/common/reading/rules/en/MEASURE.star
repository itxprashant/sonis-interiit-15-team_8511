# MEASURE: percentages, per-unit phrases, and the written cues of rates.
cue("percent_cue", ["percent"])
cue("percent_range_joiner", ["to"])
cue("per_word", ["per"])
cue("per_annum", ["p\\.?\\s?a\\.?", "per annum", "annually"])

reader("percent", cases = [case(say = "{quantity(v)[0]} percent")])
reader("per_unit", args = ["unit"], cases = [case(say = "per {unit}")])
