# ORDINAL: written endings and readings.
cue("ordinal_suffix", ["st", "nd", "rd", "th"])

reader("ordinal", cases = [case(say = "{ordinal(int(n))}")])
reader("ordinal_before_noun", args = ["n"], cases = [case(say = "{ordinal(n)}")])      # 2nd and 4th Saturday
