# MEASURE: percentages, per-unit phrases, and the written cues of rates.
cue("percent_cue", ["प्रतिशत"])
cue("percent_range_joiner", ["se", "से"])
cue("per_word", ["प्रति"])
cue("per_annum", ["सालाना", "प्रति वर्ष"])

reader("percent", cases = [case(say = "{quantity(v)[0]} प्रतिशत")])
reader("per_unit", args = ["unit"], cases = [case(say = "प्रति {unit}")])
