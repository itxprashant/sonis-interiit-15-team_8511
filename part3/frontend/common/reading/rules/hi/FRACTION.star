# FRACTION: आधा, पाव, पौन, डेढ़, ढाई, साढ़े N, सवा N; एक तिहाई / तीन चौथाई; else दो बटा तीन.
cue("fraction_word_alone", ["dedh", "derh", "dhai", "dhaai", "डेढ़", "डेढ", "ढाई"])

IDIOM = {0.5: "आधा", 0.25: "पाव", 0.75: "पौन", 1.5: "डेढ़", 2.5: "ढाई"}
reader("fraction", args = ["w", "a", "b"], cases = [
    case(when = "not w and (a, b) in ((1, 3), (2, 3), (1, 4), (3, 4))", say = '{cardinal(a)} {"तिहाई" if b == 3 else "चौथाई"}'),
    case(when = "w + a / b in %r" % [k for k in IDIOM], value = "%r[w + a / b]" % IDIOM),
    case(when = "(a, b) == (1, 2)", say = "साढ़े {cardinal(w)}"),
    case(when = "(a, b) == (1, 4)", say = "सवा {cardinal(w)}"),
    case(value = '(cardinal(w) + " और " if w else "") + cardinal(a) + " बटा " + cardinal(b)'),
])
