# Numbers (integers as cardinals, decimals with the idiomatic halves: ढाई, साढ़े चार), ordinals that agree with their noun,
# fractions, scores.
reader("number", cases = [
    # 5 k with a space (a thousand) in a MEASURE span the tagger gave glued km or karat: the measure reader says it
    case(when = 'attr in ("km", "karat") and scale == "thousand" and matches("[0-9] ?[kK]$", written)',
         value = 'read({"kind": "measure", "n": n, "unit": "km", "unit_written": "k"})'),
    case(when = 'scale == "thousand" and is_int(n * 1000)', say = "{cardinal(int(n * 1000))}"),
    case(when = "scale", say = "{quantity(n)[0]} {scale_word(scale)}"),
    case(when = "not is_int(n)", say = "{quantity(n)[0]}"),
    case(say = "{cardinal(int(n))}"),
])
# An ordinal agrees with its noun (चौथी EMI, दसवें floor से). The writer's own ending stands (5वां masculine, 11वीं
# feminine); then the tagger's ORDINAL.fem; then the words around: a feminine possessive before or a feminine noun after,
# an oblique possessive before or a postposition after the noun.
# ORDINAL.date (a day of the month, 20th ko) is read by the date reader (बीस तारीख); ORDINAL.obl is the oblique masculine
# (चौथे, दसवें, पहले) whatever the words around it say.
reader("ordinal", cases = [
    case(when = 'form in ("वां", "वाँ", "वा")', say = "{ordinal(n)}"),
    case(when = 'attr == "date" and 1 <= n <= 31', value = 'read({"kind": "date", "d": n, "mo": None})'),
    case(when = 'attr == "obl" and form != "वीं"', say = "{ordinal_oblique(n)}"),
    case(when = 'form == "वीं" or ((attr == "fem" or prev_in("fem_possessive") or next_in("fem_noun")) and form not in ("वें", "वे"))',
         say = "{ordinal_fem(n)}"),
    case(when = 'form in ("वें", "वे") or prev_in("obl_possessive") or (next() and not next_in("copula") and next_in("postposition", 2))',
         say = "{ordinal_obl(n)}"),
    case(say = "{ordinal(n)}"),
])
IDIOM = {0.5: "आधा", 0.25: "पाव", 0.75: "पौन", 1.5: "डेढ़", 2.5: "ढाई"}
reader("fraction", cases = [
    case(when = "not w and (a, b) in ((1, 3), (2, 3), (1, 4), (3, 4))", say = '{cardinal(a)} {"तिहाई" if b == 3 else "चौथाई"}'),
    case(when = "w + a / b in %r" % [k for k in IDIOM], value = "%r[w + a / b]" % IDIOM),
    case(when = "(a, b) == (1, 2)", say = "साढ़े {cardinal(w)}"),
    case(when = "(a, b) == (1, 4)", say = "सवा {cardinal(w)}"),
    case(when = "(a, b) == (3, 4)", say = "पौने {cardinal(w + 1)}"),                       # 1¾ ghante: पौने दो
    case(when = "(a, b) in ((1, 3), (2, 3))", say = "{cardinal(w)} और {cardinal(a)} तिहाई"),   # 1⅓: एक और एक तिहाई
    case(value = '(cardinal(w) + " और " if w else "") + cardinal(a) + " बटा " + cardinal(b)'),
])
JOIN = {"ratio": "अनुपात", "by": "बाय", "for": "पर", "out_of": "बटा", "times": "गुना", "x_into": "into", "x_by": "बाई", "none": "", "week": ""}
BY = '"bp" if (bp or by_bp or prev_in("bp_word") or prev_in("bp_word", 2) or next_starts("bp_word") or next_starts("bp_word", 2)) else attr'
BP = 'say_letters([bp.replace(".", "").replace(":", "")]) if fullmatch("[A-Za-z.:]{2,5}", bp or "") and bp.upper() == bp else bp'
reader("score", cases = [case(when = "bp_unit", value = 'join([read(merge(without(v, "bp_unit"), {"by_bp": True})), bp_unit])'),
                          case(when = "bp", value = "join([" + BP + ", say_score(parts, %r, " % JOIN + BY + ")])"),
                          case(value = "say_score(parts, %r, " % JOIN + BY + ")")])
