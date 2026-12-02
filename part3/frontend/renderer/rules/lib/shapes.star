# Shapes several classes share. A lib file only defines functions; a class file calls them with its own `rule`.

# ordered = True: a plain-number range must go up (3-0, 1-0 are scores; the chain reads them with grammar:SCORE)
ORDERED = 'lo.get("scale") or hi.get("scale") or lo.get("n") is None or hi.get("n") is None or lo["n"] < hi["n"]'

def marked(rule, name, inner):
    """`name` := `inner` with the marks a written value can carry: approximately (~₹500, approx 2 kg), a minus (-5,
    -₹500, ₹-500 is the AMOUNT's own), a plus (65+, ₹500+), a sign or bound before it (+5.4%, ±2%, <2 hrs, >90%, @ 8.75%:
    the field `mark`). The marks become fields of the value."""
    for written, mark in [("+", "lead_plus"), ("±", "plus_minus"), ("+/-", "plus_minus"), ("<", "lt"), (">", "gt"), ("@", "at")]:
        rule(name, seq(lit(written), bind("x", ref(name + "_UNMARKED"))), id = "mark_" + mark + ("2" if written == "+/-" else ""),
             value = 'merge(x, {"mark": "%s"})' % mark)
    rule(name, seq(lex("approx_word"), bind("x", ref(name + "_UNMARKED"))), id = "approx",
         value = 'merge(x, {"approx": True})')
    rule(name, ref(name + "_UNMARKED"), id = "plain")
    rule(name + "_UNMARKED", seq(lit("-"), glued(bind("x", ref(inner)))), id = "minus", value = 'merge(x, {"neg": True})')
    rule(name + "_UNMARKED", seq(bind("x", ref(inner)), glued(lit("+"))), id = "plus", value = 'merge(x, {"plus": True})')
    rule(name + "_UNMARKED", ref(inner), id = "bare")

def range_of(rule, name, x, ordered = False):
    """`name` := one range of `x` (defined once, used for every kind): the two ends joined by a dash or a joiner word
    (lex range_joiner), a joiner glued to the first end (7-லிருந்து 16), or two numbers side by side (20 30 rupaye).
    Either end may be a bare number that takes the kind and the shared parts of the other (₹2-3 lakh, ₹500-1000, 4-7 PM,
    10-12 Nov, 10-15%): values.range_ shares them."""
    ends = [(x, x), ("NUMBER", x), (x, "NUMBER")]
    for k, (a, b) in enumerate(ends):
        rule(name, seq(bind("lo", ref(a)), bind("j", alt(lex("range_joiner"), lex("range_dash"))), bind("hi", ref(b))),
             id = "%s_joined%d" % (x.lower(), k + 1), value = 'range_(lo, hi, j)', when = ORDERED if ordered else None)
        rule(name, seq(bind("lo", ref(a)), glued(bind("j", lex("range_joiner_glued"))), bind("hi", ref(b))),
             id = "%s_glued%d" % (x.lower(), k + 1), value = 'range_(lo, hi, j)')
    rule(name, seq(bind("lo", ref("NUMBER")), spaced(bind("hi", ref(x)))), id = "%s_side_by_side" % x.lower(),
         when = 'lo["n"] < (hi.get("n") if hi.get("n") is not None else -1)', value = 'range_(lo, hi)')
