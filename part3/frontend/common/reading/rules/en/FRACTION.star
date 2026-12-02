# FRACTION: whole w, numerator a, denominator b.
reader("fraction", args = ["w", "a", "b"], cases = [
    case(when = "not w and (a, b) == (1, 2)", say = "half"),
    case(when = "not w and (a, b) == (1, 4)", say = "quarter"),
    case(when = "not w and (a, b) == (3, 4)", say = "three quarters"),
    case(when = "(a, b) == (1, 2)", say = "{cardinal(w)} and a half"),
    case(value = '(cardinal(w) + " and " if w else "") + cardinal(a) + " by " + cardinal(b)'),
])
