# Numbers, ordinals, fractions, scores.
reader("number", cases = [
    # 5 k with a space (a thousand) in a MEASURE span the tagger gave glued km or karat: the measure reader says it
    case(when = 'attr in ("km", "karat") and scale == "thousand" and matches("[0-9] ?[kK]$", written)',
         value = 'read({"kind": "measure", "n": n, "unit": "km", "unit_written": "k"})'),
    case(when = 'scale == "thousand" and is_int(n * 1000)', say = "{cardinal(int(n * 1000))}"),
    case(when = "scale", say = "{quantity(n)[0]} {scale_word(scale)}"),
    case(when = "not is_int(n)", say = "{quantity(n)[0]}"),
    case(say = "{cardinal(int(n))}"),
])
reader("ordinal", cases = [
    case(when = 'attr == "date" and 1 <= n <= 31', value = 'read({"kind": "date", "d": int(n), "mo": None})'),     # ORDINAL.date: the day of a date, twentieth
    case(say = "{ordinal(int(n))}"),
])
reader("fraction", cases = [
    case(when = "not w and (a, b) == (1, 2)", say = "half"),
    case(when = "not w and (a, b) == (1, 4)", say = "quarter"),
    case(when = "not w and (a, b) == (3, 4)", say = "three quarters"),
    case(when = "(a, b) == (1, 2)", say = "{cardinal(w)} and a half"),
    case(when = "w and (a, b) == (1, 4)", say = "{cardinal(w)} and a quarter"),
    case(when = "w and (a, b) == (3, 4)", say = "{cardinal(w)} and three quarters"),
    # thirds to tenths with the denominator's own word (one third, two fifths); any other denominator is read 'by'
    case(when = 'table_get("denominator", str(b))', let = {"den": 'table_get("denominator", str(b))'},
         value = '(cardinal(w) + " and " if w else "") + cardinal(a) + " " + den + ("" if a == 1 else "s")'),
    case(value = '(cardinal(w) + " and " if w else "") + cardinal(a) + " by " + cardinal(b)'),
])
table("denominator", {"3": "third", "4": "quarter", "5": "fifth", "6": "sixth", "7": "seventh", "8": "eighth", "9": "ninth", "10": "tenth"})
# A score: each part a number; between them what the separator means (relation, values.score). SCORE.by (blood pressure)
# reads a slash as 'by'.
JOIN = {"ratio": "to", "by": "by", "for": "for", "out_of": "out of", "times": "times", "x_into": "times", "x_by": "by", "none": "", "week": ""}
BY = '"bp" if (bp or by_bp or prev_in("bp_word") or prev_in("bp_word", 2) or next_starts("bp_word") or next_starts("bp_word", 2)) else attr'
BP = 'say_letters([bp.replace(".", "").replace(":", "")]) if fullmatch("[A-Za-z.:]{2,5}", bp or "") and bp.upper() == bp else bp'
reader("score", cases = [case(when = "bp_unit", value = 'join([read(merge(without(v, "bp_unit"), {"by_bp": True})), bp_unit])'),
                          case(when = "bp", value = "join([" + BP + ", say_score(parts, %r, " % JOIN + BY + ")])"),
                          case(value = "say_score(parts, %r, " % JOIN + BY + ")")])
