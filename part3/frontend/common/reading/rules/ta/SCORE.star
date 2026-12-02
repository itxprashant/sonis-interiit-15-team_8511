# SCORE: x-by-y uses பை; ratios and 'out of' use the dative of the first number (மூன்றுக்கு ஒன்று).
reader("by", cases = [
    case(when = "ratio", say = "{dative(cardinal(n))} {cardinal(by)}"),
    case(when = "not is_int(n)", say = '{use("number", {"type": "num", "n": n})} பை {cardinal(by)}'),
    case(say = "{cardinal(n)} பை {cardinal(by)}"),
])

reader("score_join", args = ["relation", "out", "word"], cases = [
    case(when = 'relation in ("ratio", "for", "out_of")', value = "out[:-1] + [dative(out[-1]), word]"),
    case(value = 'out + [{"by": "பை", "x_by": "பை", "times": "பெருக்கல்"}[relation], word]'),
])
