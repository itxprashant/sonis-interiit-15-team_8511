# FRACTION: அரை, கால், முக்கால்; halves as quantities (இரண்டரை); thirds மூன்றில் ஒரு பங்கு; else மூன்றில் இரண்டு.
reader("fraction", args = ["w", "a", "b"], cases = [
    case(when = "not w and (a, b) == (1, 2)", say = "அரை"),
    case(when = "not w and (a, b) == (1, 4)", say = "கால்"),
    case(when = "not w and (a, b) == (3, 4)", say = "முக்கால்"),
    case(when = "(a, b) == (1, 2)", say = "{quantity(w + a / b)[0]}"),
    case(let = {"part": '(("ஒரு " if a == 1 else cardinal(a) + " ") + "பங்கு") if b == 3 else cardinal(a)'},
         value = '(cardinal(w) + " " if w else "") + locative_of_number(cardinal(b)) + " " + part'),
])
