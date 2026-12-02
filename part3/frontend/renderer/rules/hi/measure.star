# Measures (पाँच किलोग्राम, ढाई घंटे), rates (प्रति किलो, सालाना), ranges (दो से तीन लाख रुपये), chains.
reader("measure", cases = [
    # MEASURE.glued (the tagger's reading of N + one letter m / k / l): the unit is the tagger's, not the renderer's guess
    case(when = 'attr == "minute" and unit == "meter"', value = 'read(merge(v, {"unit": "minute", "unit_written": None}))'),
    case(when = 'attr == "karat" and unit == "km"', say = '{use("number", {"n": n, "scale": scale})} {term("karat")}'),
    # 22K gold: karat, not kilometres, before (or after) a gold word (karat_word, the language files)
    case(when = 'unit == "km" and unit_written in ("k", "K") and not scale and n in (14, 18, 22, 24) and (next_starts("karat_word") or prev_in("karat_word"))',
         say = '{use("number", {"n": n, "scale": scale})} {term("karat")}'),
    # 4K TV: a screen resolution, said as written
    case(when = 'unit == "km" and unit_written == "K" and is_int(n) and not scale and next_in("screen_word")', say = "{cardinal(n)} K"),
    # 20m written glued, up to 60, not before a distance word: minutes (bas 20m mein), not metres
    case(when = 'unit == "meter" and unit_written == "m" and fullmatch("[0-9]{1,2}m", written) and n <= 60 and not scale and attr != "metre"'
                + ' and not next_starts("distance_word") and not next_starts("distance_word", 2)'
                + ' and not prev_in("distance_word")', value = 'read(merge(v, {"unit": "minute", "unit_written": None}))'),
    # 5k steps: k is a thousand, not kilometres; the link declines and grammar:CARDINAL reads it
    case(when = '(unit == "km" and unit_written in ("k", "K") and attr != "km" or unit == "meter" and unit_written == "M") and next_starts("k_count")', value = 'fail("k / M before a count noun")'),
    case(when = "b", say = '{use("fraction", {"w": w, "a": a, "b": b})} {unit_word(unit, w >= 1, unit_written)}'),   # ½ kg, 2 1/2 hours
    case(let = {"num": 'use("number", {"n": n, "scale": scale})'},
         say = '{num} {unit_word(unit, not (n == 1 and not scale), unit_written)}'),
])
# dimensions (common/MEASURE.star "dims"): the numbers with 'by', the unit once, plural
reader("dims", cases = [case(say = '{read(dims)} {unit_word(unit, True, unit_written)}')])
reader("rate", cases = [
    case(when = 'per == "annum" and kind_of(of) == "measure"', say = "{read(of)} सालाना"),
    case(when = 'per == "annum"', say = "{read(of)} प्रति वर्ष"),
    case(say = "{read(of)} प्रति {per_word(per, per_written)}"),
])
# A time range says the part of the day once, first, and closes with तक unless the reply writes it: शाम चार से सात बजे तक.
# The reply has closed it already when तक follows, or के बीच / के दौरान (दो से पाँच बजे के बीच: no तक); a तक inside the span's own last word counts too.
lexicon("range_ke", ["के", "ke"])
lexicon("range_mid", ["बीच", "beech", "bich", "दौरान", "dauran"])
CLOSED = 'next_in("range_close") or next_in("range_mid") or next_in("range_ke") and next_in("range_mid", 2) or next_in("clock_word") or fullmatch("(.* )?[^ ]*(तक|tak)", written_text())'
CLOSE = '"" if ' + CLOSED + ' else " तक"'
# the reply's own बजे after the span (बजे तक outside it): the last end is the bare hour, so बजे is said once
HI_END = '(join([part_word(hi["part"]) if hi.get("period") and hi.get("part") else "", read(merge(hi, {"bare_clock": True}))]) if next_in("clock_word") and hi.get("h") is not None and hi.get("m") == 0 else read(hi))'
reader("range", cases = [
    case(when = 'of == "amount" and hi.get("bare") and not lo.get("cur_written")', let = {"l": 'range_lo(lo, hi)'},   # 4-6 हजार, 10k to 15k: no currency written, numbers
         say = '{use("number", {"n": l["n"], "scale": l.get("scale")})} से {use("number", {"n": hi["n"], "scale": hi.get("scale")})}'),
    case(when = 'of == "weekday" and not lo.get("nth") and (hi["wd"] - lo["wd"]) % 7 == 1', say = "{read(lo)} {read(hi)}"),   # Sat-Sun: the two days side by side
    case(when = 'of == "time" and hi.get("ap") and lo.get("ap") and use("part", lo) == use("part", hi) and not prev_in("period")',
         say = '{use("part", hi)} {read(merge(without(lo, "ap", "clock", "period", "part"), {"bare_clock": True}))} से {' + ('(cardinal(hi["h"] % 12 or 12) if next_in("clock_word") and hi["m"] == 0 else use("clock", hi["h"] % 12 or 12, hi["m"]))') + '}{' + CLOSE + '}'),
    case(when = 'of == "time" and lo.get("ap") and use("part", lo) != use("part", hi)',          # raat 1 se subah 5: each end its part
         say = '{read(lo)} से {read(hi)}{' + CLOSE + '}'),
    case(when = 'of == "time"', say = '{read(range_lo(lo, hi))} से {' + HI_END + '}{' + CLOSE + '}'),
    case(when = 'of == "amount"', say = '{read(range_lo(without(lo, "whole"), hi))} से {read(hi)}'),
    case(when = 'of == "measure" and fullmatch("[A-Za-z]+", hi.get("unit_written")) and in_lex("count_word", hi["unit_written"])',   # 24-48 hours: as written
         say = '{read(range_lo(lo, hi))} से {use("number", {"n": hi["n"], "scale": hi.get("scale")})} {hi["unit_written"]}'),   # ₹500 to ₹800: रुपये once
    case(say = "{read(range_lo(lo, hi))} से {read(hi)}"),
])
reader("seq", cases = [case(value = "join(read_each(items))")])
# a duration written like a clock: 4:15 hrs
reader("duration", cases = [case(value = 'join([cardinal(h), "घंटा" if h == 1 else "घंटे", cardinal(m) if m else "", "मिनट" if m else ""])')])

# the unit word of MEASURE.glued karat (22k gold): said as one word whatever the number
language(terms = {"karat": "कैरेट"})

# a time range does not close with तक when the reply says the span itself (के बीच / के दौरान) or closes it (तक, बजे तक)
examples(
    example("4-7 PM", "RANGE", says = {"hi": "शाम चार से सात बजे तक"}),
    example("4-7 PM", "RANGE", says = {"hi": "शाम चार से सात बजे"}, after = "के बीच"),
    example("4-7 PM", "RANGE", says = {"hi": "शाम चार से सात बजे"}, after = "ke dauran"),
    example("4-7 PM", "RANGE", says = {"hi": "शाम चार से सात बजे"}, after = "तक"),
)
