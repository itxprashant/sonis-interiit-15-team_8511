# ---- round 10: fractions from the answers (telugu_classes.py)
reader("fraction", args = ["w", "a", "b"], cases = [
    case(when = "not w and (a, b) == (1, 3)", say = "మూడింట ఒక వంతు"),
    case(when = "not w and (a, b) == (2, 3)", say = "రెండు మూడవ వంతులు"),
    case(when = "not w", say = "{cardinal(a)} బై {cardinal(b)}"),   # 9 forms
    case(value = "reader_of('en', 'fraction')(w, a, b)"),
])
