# Lexicons of written SYMBOLS (no language): every word-lexicon lives in a language folder, every large table is a
# table_lexicon here. A lexicon maps a written surface to a value; the grammar matches the longest surface first.

lexicon("currency", {"₹": {"cur": "INR"}, "₨": {"cur": "INR"}, "௹": {"cur": "INR"}})
lexicon("approx_word", {"~": {"approx": True}, "≈": {"approx": True}})
lexicon("range_dash", {"-": "-", "–": "-", "—": "-", "‐": "-", "‑": "-"})
lexicon("score_sep", {"-": "-", ":": ":", "/": "/", "x": "x", "X": "x", "×": "×"})

# tables of frontend/data (lexicons.py: one provider per source)
table_lexicon("currency", "currencies")
table_lexicon("scale_word", "scale_words")
table_lexicon("unit", "measure_units")
table_lexicon("unit_cs", "measure_units_cs")
table_lexicon("per_unit", "per_units")
table_lexicon("count_word", "count_words")
table_lexicon("month", "month_surfaces")
table_lexicon("weekday", "weekdays")
table_lexicon("period", "period_words")
table_lexicon("fraction_word", "fraction_words_with_number")
table_lexicon("fraction_word_alone", "fraction_words_alone")
table_lexicon("title", "name_titles")
lexicon("k_distance", {"k": {"unit": "km"}, "K": {"unit": "km"}})                   # 5k, 21k inside a MEASURE span: a run
lexicon("seconds_glued", {"s": {"unit": "second"}})                                   # 52.3s, 8.5s: seconds glued to a decimal
lexicon("inch_mark", {'"': {"unit": "inch"}, "″": {"unit": "inch"}})                 # 55" (a screen): inches
lexicon("screen_word", ["tv", "tvs", "television", "display", "monitor", "screen", "video", "videos", "resolution", "camera",
                        "recording", "streaming", "hdr", "uhd", "oled", "qled", "led", "panel", "projector"])   # 4K TV: 'four K'
lexicon("bp_unit", ["mmHg", "mm Hg", "mmhg", "mm/Hg"])                 # the unit of a blood pressure (90/60 mmHg)
