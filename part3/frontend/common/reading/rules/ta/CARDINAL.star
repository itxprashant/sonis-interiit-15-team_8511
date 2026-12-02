# CARDINAL: integers as cardinals; decimals with புள்ளி and the digits one by one.
reader("number", cases = [
    case(when = "not is_int(n)", let = {"parts": 'str(n).split(".")'}, say = "{cardinal(int(parts[0]))} புள்ளி {digits(parts[1])}"),
    case(say = "{cardinal(int(n))}"),
])
