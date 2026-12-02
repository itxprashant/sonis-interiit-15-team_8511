# CARDINAL: integers as cardinals, decimals as quantities (ढाई, दो दशमलव सात पाँच).
reader("number", cases = [
    case(when = "not is_int(n)", say = "{quantity(n)[0]}"),
    case(say = "{cardinal(int(n))}"),
])
