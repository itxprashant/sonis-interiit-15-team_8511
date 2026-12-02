# Typed terminals: the only regexes of the grammar. Each is one written shape of a number or a code piece and the value it
# carries (`text` is the match, g1 ... its groups). Class grammars combine them; they never write a regex of their own.

slot("int", r"\d{1,3}(?:,\d{2,3})+(?![\d,])|\d+", value = 'int(text.replace(",", ""))')         # 7 · 1,20,000 · 120,000
slot("decimal", r"(?:\d{1,3}(?:,\d{2,3})+|\d+)?\.\d+", value = "number_value(text)")           # 2.5 · 1,20,000.50 · .5
slot("eu_grouped", r"\d{1,3}(?:\.\d{3})+(?![\d.])", value = 'int(text.replace(".", ""))')      # 780.000.000 (a currency decides)
slot("eu_decimal", r"\d{1,3},\d{1,2}(?![\d,])", value = 'float(text.replace(",", "."))')        # 2,3 (before a scale word)
slot("digits", r"\d+")                                                                           # a digit string, zeros kept
slot("hour", r"2[0-3]|[01]?\d", value = "int(text)")
slot("min2", r"[0-5]\d", value = "int(text)")
slot("hh", r"[01]\d|2[0-3]", value = "int(text)")                                               # 2300 hrs: two digits each
slot("day", r"[0-3]?\d", value = "int(text)", when = "1 <= int(text) <= 31")
slot("month_num", r"[01]?\d", value = "int(text)", when = "1 <= int(text) <= 12")
slot("year4", r"(?:1[1-9]|20)\d{2}", value = "int(text)")
slot("yy", r"\d{2}", value = "int(text)")
slot("decade", r"(?:1[1-9]|20)\d0", value = "int(text)")
slot("glyph", r"[½¼¾⅓⅔⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒]", value = '{"½": [1, 2], "¼": [1, 4], "¾": [3, 4], "⅓": [1, 3], "⅔": [2, 3], "⅕": [1, 5], "⅖": [2, 5], "⅗": [3, 5], "⅘": [4, 5], "⅙": [1, 6], "⅚": [5, 6], "⅐": [1, 7], "⅛": [1, 8], "⅜": [3, 8], "⅝": [5, 8], "⅞": [7, 8], "⅑": [1, 9], "⅒": [1, 10]}[text]')   # every Unicode vulgar fraction
slot("snum", r"\d+(?:\.\d+)?", value = "number_value(text)")                                    # a part of a score
slot("roman", r"X{0,3}(?:IX|IV|V?I{0,3})", when = 'text and text != "I"',
     value = '10 * len(text) - 10 * len(text.lstrip("X")) + {"": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9}[text.lstrip("X")]')
slot("country_code", r"\+\d{1,3}")
slot("chunk", r"[A-Za-z0-9]*\d[A-Za-z0-9]*|[A-Z]{1,4}")                                         # a code group: has a digit, or short capitals
slot("masked", r"[Xx*•]{2,}\d*|[Xx*•]+\d+")                                                     # XXXX4521 · ****4521 · •••• 4521
slot("word", r"[A-Za-z]+")
slot("any_word", r"[^\s\d/.,:;()%\-]+")                                                         # a word in any script (a unit the table does not know)
slot("email", r"[\w.+-]+@[A-Za-z0-9][A-Za-z0-9_-]*(?:\.[A-Za-z0-9][A-Za-z0-9_-]*)*")
slot("url", r"(?i)(?:https?://)?(?:www\.)?[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.[a-z]{2,6}(?:/[\w\-./?=&%#]*)?")
slot("ipv4", r"\d{1,3}(?:\.\d{1,3}){3}")                                                       # 192.168.1.1
slot("version", r"[vV]?\d{1,3}(?:\.\d{1,3}){1,2}")                                               # v12.0.3 · 17.5
slot("code_sep", r"\s*[-/_]\s*|\s+")                                                           # between the written groups of a code
slot("phone_sep", r"\s*[-.]\s*|\s+")
