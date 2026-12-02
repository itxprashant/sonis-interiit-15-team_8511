# Numbers (decimals with புள்ளி and the digits one by one), ordinals, fractions (அரை, கால், முக்கால், இரண்டரை), scores.
reader("number", cases = [
    # 5 k with a space (a thousand) in a MEASURE span the tagger gave glued km or karat: the measure reader says it
    case(when = 'attr in ("km", "karat") and scale == "thousand" and matches("[0-9] ?[kK]$", written)',
         value = 'read({"kind": "measure", "n": n, "unit": "km", "unit_written": "k"})'),
    case(when = 'scale == "thousand" and is_int(n * 1000)', say = "{cardinal(int(n * 1000))}"),
    case(when = "scale", say = "{quantity(n)[0]} {scale_word(scale)}"),
    case(when = "not is_int(n)", say = "{cardinal(int(n))} புள்ளி {point_digits(n)}"),
    case(say = "{cardinal(int(n))}"),
])
# ORDINAL.date (a day of the month, 3ஆம் தேதி) is read by the date reader (மூன்றாம் தேதி).
reader("ordinal", cases = [
    case(when = 'attr == "date" and 1 <= n <= 31', value = 'read({"kind": "date", "d": n, "mo": None})'),
    case(say = "{ordinal(n)}"),
])
reader("fraction", cases = [
    case(when = "not w and (a, b) == (1, 2)", say = "அரை"),
    case(when = "not w and (a, b) == (1, 4)", say = "கால்"),
    case(when = "not w and (a, b) == (3, 4)", say = "முக்கால்"),
    case(when = "(a, b) == (1, 2)", say = "{quantity(w + a / b)[0]}"),
    case(let = {"part": '(("ஒரு " if a == 1 else cardinal(a) + " ") + "பங்கு") if b == 3 else cardinal(a)'},
         value = '(cardinal(w) + " " if w else "") + locative_of_number(cardinal(b)) + " " + part'),
])
# Ratios and 'for' put the first number in the dative (மூன்றுக்கு ஒன்று); 'out of' says the total first, in the dative
# (பத்துக்கு எட்டு); x-by-y uses பை.
reader("score_join", args = ["relation", "out", "word"], cases = [
    case(when = 'relation == "out_of"', value = "out[:-1] + [dative(word), out[-1]]"),        # 8/10: பத்துக்கு எட்டு
    case(when = 'relation in ("ratio", "for")', value = "out[:-1] + [dative(out[-1]), word]"),
    case(when = 'relation in ("none", "week")', value = "out + [word]"),
    case(value = 'out + [{"by": "by", "x_by": "பை", "times": "பெருக்கல்", "x_into": "into"}[relation], word]'),
])
BY = '"bp" if (bp or by_bp or prev_in("bp_word") or prev_in("bp_word", 2) or next_starts("bp_word") or next_starts("bp_word", 2)) else attr'
BP = 'say_letters([bp.replace(".", "").replace(":", "")]) if fullmatch("[A-Za-z.:]{2,5}", bp or "") and bp.upper() == bp else bp'
reader("score", cases = [case(when = "bp_unit", value = 'join([read(merge(without(v, "bp_unit"), {"by_bp": True})), bp_unit])'),
                          case(when = "bp", value = "join([" + BP + ", say_score(parts, {}, " + BY + ")])"),
                          case(value = "say_score(parts, {}, " + BY + ")")])
