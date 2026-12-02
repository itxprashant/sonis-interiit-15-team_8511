# SCORE: x-by-y (चौबीस बाई सात), ratios (तीन अनुपात एक), and how two numbers of a score are joined.
reader("by", cases = [
    case(when = "ratio", say = "{cardinal(n)} अनुपात {cardinal(by)}"),
    case(when = "not is_int(n)", say = '{use("number", {"type": "num", "n": n})} बाई {cardinal(by)}'),
    case(say = "{cardinal(n)} बाई {cardinal(by)}"),
])

JOIN = {"ratio": "अनुपात", "by": "बाई", "for": "पर", "out_of": "बटा", "times": "गुना", "x_by": "बाई"}
reader("score_join", args = ["relation", "out", "word"], cases = [case(value = "out + [%r[relation], word]" % JOIN)])
