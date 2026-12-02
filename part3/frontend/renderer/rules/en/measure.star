# Measures, rates, ranges, chains.
reader("measure", cases = [
    # MEASURE.glued (the tagger's reading of N + one letter m / k / l): the unit is the tagger's, not the renderer's guess
    case(when = 'attr == "minute" and unit == "meter"', value = 'read(merge(v, {"unit": "minute", "unit_written": None}))'),
    case(when = 'attr == "karat" and unit == "km"', say = '{use("number", {"n": n, "scale": scale})} {term("karat")}'),
    # 22K gold: karat, not kilometres, before (or after) a gold word (karat_word, the language files)
    case(when = 'unit == "km" and unit_written in ("k", "K") and not scale and n in (14, 18, 22, 24) and (next_starts("karat_word") or prev_in("karat_word"))',
         say = '{use("number", {"n": n, "scale": scale})} {term("karat")}'),
    # 20m written glued, up to 60, not before a distance word: minutes (bas 20m mein), not metres
    case(when = 'unit == "meter" and unit_written == "m" and fullmatch("[0-9]{1,2}m", written) and n <= 60 and not scale and attr != "metre"'
                + ' and not next_starts("distance_word") and not next_starts("distance_word", 2)'
                + ' and not prev_in("distance_word")', value = 'read(merge(v, {"unit": "minute", "unit_written": None}))'),
    # 4K TV: a screen resolution, said as written
    case(when = 'unit == "km" and unit_written == "K" and is_int(n) and not scale and next_in("screen_word")', say = "{cardinal(n)} K"),
    # 5k steps: k is a thousand, not kilometres; the link declines and grammar:CARDINAL reads it
    case(when = '(unit == "km" and unit_written in ("k", "K") and attr != "km" or unit == "meter" and unit_written == "M") and next_starts("k_count")', value = 'fail("k / M before a count noun")'),
    case(when = "b", say = '{use("fraction", {"w": w, "a": a, "b": b})} {unit_word(unit, w >= 1, unit_written)}'),   # ½ kg, 2 1/2 hours
    case(let = {"num": 'use("number", {"n": n, "scale": scale})'},
         say = '{num} {british(unit_word(unit, not (n == 1 and not scale), unit_written))}'),
])
# dimensions (common/MEASURE.star "dims"): the numbers with 'by', the unit once, plural
reader("dims", cases = [case(say = '{read(dims)} {british(unit_word(unit, True, unit_written))}')])
reader("rate", cases = [
    case(when = 'per == "annum"', say = "{read(of)} per annum"),
    case(say = "{read(of)} per {british(unit_word(per, False, per_written))}"),
])
# A range says what both ends share once, at the end: 'two to three lakh rupees', 'ten to fifteen percent', 'four to seven
# P M', 'tenth to twelfth November' (range_lo drops it from the first end).
reader("range", cases = [
    case(when = 'of == "amount" and hi.get("bare") and not lo.get("cur_written")', let = {"l": 'range_lo(lo, hi)'},   # 4-6 हजार, 10k to 15k: no currency written, numbers
         say = '{use("number", {"n": l["n"], "scale": l.get("scale")})} to {use("number", {"n": hi["n"], "scale": hi.get("scale")})}'),
    case(when = 'of == "amount"', say = '{read(range_lo(without(lo, "whole"), hi))} to {read(hi)}'),   # ₹700-₹1000: rupees once
    case(when = 'of == "weekday" and not lo.get("nth") and (hi["wd"] - lo["wd"]) % 7 == 1', say = "{read(lo)} {read(hi)}"),   # Sat-Sun: the two days side by side
    case(say = "{read(range_lo(lo, hi))} to {read(hi)}")])
reader("seq", cases = [case(value = "join(read_each(items))")])
# a duration written like a clock: 4:15 hrs
reader("duration", cases = [case(value = 'join([cardinal(h), "hour" if h == 1 else "hours", cardinal(m) if m else "", ("minute" if m == 1 else "minutes") if m else ""])')])

# the unit word of MEASURE.glued karat (22k gold): said as one word whatever the number
language(terms = {"karat": "karat"})
