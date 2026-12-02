# CARDINAL: plain numbers. Integers as cardinals, decimals as quantities (two point five).
reader("number", cases = [
    case(when = "not is_int(n)", say = "{quantity(n)[0]}"),
    case(say = "{cardinal(int(n))}"),
])
