# ORDINAL. Gender and case agreement with the next words is the hook in context.py (fact_in_context).
cue("ordinal_suffix", ["वां", "वाँ", "वीं", "वें", "वे", "वा"])

reader("ordinal", cases = [case(say = "{ordinal(n)}")])
reader("ordinal_before_noun", args = ["n"], cases = [case(say = "{ordinal_oblique(n)}")])    # दूसरे शनिवार
