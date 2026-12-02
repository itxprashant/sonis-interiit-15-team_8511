# ORDINAL
cue("ordinal_suffix", ["ஆவது", "வது", "ஆம்", "ம்"])

reader("ordinal", cases = [case(say = "{ordinal(n)}")])
reader("ordinal_before_noun", args = ["n"], cases = [case(say = "{ordinal(n)}")])
