# SCORE: x-by-y, ratios, ratings, and how two numbers of a score are joined.
reader("by", cases = [
    case(when = "ratio", say = "{cardinal(n)} to {cardinal(by)}"),                      # 3:1
    case(when = "not is_int(n)", say = '{use("number", {"type": "num", "n": n})} by {cardinal(by)}'),   # 4.5/5
    case(say = "{cardinal(n)} by {cardinal(by)}"),                                     # 24x7
])

JOIN = {"ratio": "to", "by": "by", "for": "for", "out_of": "out of", "times": "times", "x_by": "by"}
reader("score_join", args = ["relation", "out", "word"], cases = [
    case(value = "out + [%r[relation], word]" % JOIN),
])
