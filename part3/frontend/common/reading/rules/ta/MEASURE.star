# MEASURE: percentages, 'per' as the dative (ஒரு நாளுக்கு).
cue("percent_cue", ["சதவீத"])

reader("percent", cases = [
    case(let = {"num": "quantity(v)[-1] if not is_int(v) else cardinal(int(v))"}, say = "{num} சதவீதம்"),
])
reader("per_unit", args = ["unit"], cases = [case(say = "ஒரு {dative(unit)}")])
