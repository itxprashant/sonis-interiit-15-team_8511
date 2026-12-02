# Measures (a unit written in Tamil is said as written, case ending kept: ஐந்து நாள்ல), rates in the spoken order 'one kilo,
# twenty five rupees' (ஒரு கிலோ இருபத்தைந்து ரூபாய்) or the dative (ஒரு நாளுக்கு), ranges (முதல்), chains.
reader("measure", cases = [
    # MEASURE.glued (the tagger's reading of N + one letter m / k / l): the unit is the tagger's, not the renderer's guess
    case(when = 'attr == "minute" and unit == "meter"', value = 'read(merge(v, {"unit": "minute", "unit_written": None}))'),
    case(when = 'attr == "karat" and unit == "km"', say = '{"ஒரு" if n == 1 and not scale else use("number", {"n": n, "scale": scale})} {term("karat")}'),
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
    case(when = "b", say = '{use("fraction", {"w": w, "a": a, "b": b})} {unit_word(unit, w >= 1, unit_written)}'),   # ½ kg
    case(when = 'n == 1 and not scale and unit != "percent"', say = "ஒரு {unit_word(unit, False, unit_written)}"),
    case(let = {"num": 'use("number", {"n": n, "scale": scale})'}, say = '{num} {unit_word(unit, n != 1, unit_written)}'),
])
# dimensions (common/MEASURE.star "dims"): the numbers with 'by', the unit once, plural
reader("dims", cases = [case(say = '{read(dims)} {unit_word(unit, True, unit_written)}')])
reader("rate", cases = [
    case(when = 'kind_of(of) == "amount"', say = "ஒரு {per_word(per, per_written)} {read(of)}"),
    case(when = 'per == "annum"', say = "{read(of)} ஆண்டுக்கு"),
    case(say = "{read(of)} ஒரு {dative(per_word(per, per_written))}"),
])
# A day range in one month says the month once, first: நவம்பர் பத்து முதல் பன்னிரண்டு. A time range says each end's part of
# the day when they differ (மதியம் மூன்று மணி முதல் மாலை ஐந்து மணி) and closes with வரை unless the reply writes it.
# The reply has closed it already when வரை follows (வரைக்கும் too), or இடையே / இடையில் (நான்கு முதல் ஏழு மணிக்கு இடையே: no வரை), or the
# span's own last word carries க்குள் / வரை or a case ending on மணி (மணிக்குள், 5-லிருந்து 7 மணிக்கு).
lexicon("range_mid", ["இடை", "idai"])      # matched as a prefix: இடையே, இடையில், இடையிலான
CLOSED = 'next_starts("range_close") or next_starts("range_mid") or fullmatch("(.* )?[^ ]*(குள்|வரை|மணிக்கு)[^ ]*", written_text())'
CLOSE = '"" if ' + CLOSED + ' else " வரை"'
reader("part", args = ["t"], cases = [case(value = 'part_ta(t.get("part"), t["h"], t.get("ap")) if t.get("ap") or t.get("part") else ""')])
reader("range", cases = [
    case(when = 'of == "amount" and hi.get("bare") and not lo.get("cur_written")', let = {"l": 'range_lo(lo, hi)'},   # 4-6 हजार, 10k to 15k: no currency written, numbers
         say = '{use("number", {"n": l["n"], "scale": l.get("scale")})} முதல் {use("number", {"n": hi["n"], "scale": hi.get("scale")})}'),
    case(when = 'of == "weekday" and not lo.get("nth") and (hi["wd"] - lo["wd"]) % 7 == 1', say = "{read(lo)} {read(hi)}"),   # Sat-Sun: the two days side by side
    case(when = 'of == "date" and lo.get("d") and lo.get("mo") and lo.get("mo") == hi.get("mo") and not hi.get("noun")',
         say = '{month_name(hi["mo"])} {cardinal(lo["d"])} முதல் {cardinal(hi["d"])}{" " + cardinal(hi["y"]) if hi.get("y") else ""}'),
    case(when = 'of == "time" and lo.get("ap") and use("part", lo) != use("part", hi)', let = {"close": CLOSE},     # 3pm-5pm: மதியம் .. மாலை
         say = "{read(lo)} முதல் {read(hi)}{close}"),
    case(when = 'of == "time" and hi.get("ap") and not hi.get("h24") and not prev_in("period")', let = {"close": CLOSE},   # மாலை நான்கு முதல் ஏழு மணி
         say = '{use("part", hi)} {read(merge(without(lo, "ap", "clock", "period", "part"), {"bare_clock": True}))} முதல் {use("clock", hi["h"] % 12 or 12, hi["m"])}{close}'),
    case(when = 'of == "time"', let = {"close": CLOSE}, say = "{read(range_lo(lo, hi))} முதல் {read(hi)}{close}"),
    case(when = 'of == "measure" and fullmatch("[A-Za-z]+", hi.get("unit_written")) and in_lex("count_word", hi["unit_written"])',   # 2-3 months: as written
         say = '{read(range_lo(lo, hi))} முதல் {use("number", {"n": hi["n"], "scale": hi.get("scale")})} {hi["unit_written"]}'),
    case(say = "{read(range_lo(lo, hi))} முதல் {read(hi)}"),
])
reader("seq", cases = [case(value = "join(read_each(items))")])
# a duration written like a clock: 4:15 hrs (0:15 hrs: the minutes only)
reader("duration", cases = [case(when = "h == 0", value = 'join([cardinal(m), "நிமிடம்"])'),
                             case(when = "bare", value = 'join([hour_word(h), "மணி", cardinal(m) if m else "", "நிமிடம்" if m else ""])'),
                             case(value = 'join([hour_word(h), "மணி நேரம்", cardinal(m) if m else "", "நிமிடம்" if m else ""])')])

# the unit word of MEASURE.glued karat (22k gold): said as one word whatever the number
language(terms = {"karat": "கேரட்"})

# a time range does not close with வரை when the reply says the span itself (இடையே) or closes it (வரை, வரைக்கும்)
examples(
    example("10-2 PM", "RANGE", says = {"ta": "காலை பத்து மணி முதல் மதியம் இரண்டு மணி வரை"}),
    example("10-2 PM", "RANGE", says = {"ta": "காலை பத்து மணி முதல் மதியம் இரண்டு மணி"}, after = "இடையே"),
    example("10-2 PM", "RANGE", says = {"ta": "காலை பத்து மணி முதல் மதியம் இரண்டு மணி"}, after = "இடையில்"),
    example("10-2 PM", "RANGE", says = {"ta": "காலை பத்து மணி முதல் மதியம் இரண்டு மணி"}, after = "வரைக்கும்"),
)
