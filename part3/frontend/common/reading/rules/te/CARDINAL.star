# CARDINAL: GENERATED (round 5). Integers by the answer-derived number core, decimals as quantities (the x.5
# idiom first, else the agreed point word and digits).
reader("number", cases = [
    case(when = "not is_int(n)", say = "{quantity(n)[0]}"),
    case(say = "{cardinal(int(n))}"),
])
