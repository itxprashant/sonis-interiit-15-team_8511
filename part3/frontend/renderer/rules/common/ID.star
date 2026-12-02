# ID: any other code read character by character (PNR, order, account numbers, OTPs, PINs, masked numbers, vehicle numbers,
# PAN, IFSC, coupon codes, web addresses, versions). Read in English. The tagger's ID.as_number context (Section 498A,
# coach B2) is read by the code reader; so is ID.address (a house number 122/79: 'one twenty two by seventy nine'), which is
# read in the span's own reading language (free_attrs), the numbers in that language's words.
klass("ID", lang = "en", free_attrs = ["address"], chain = ["grammar:WEEKDAY_RANGE", "grammar", "grammar:EMAIL", "llm", "baseline"])   # Mon-Fri tagged a code is a weekday range

rule("CODE_PIECE", typed("masked"), id = "masked")
rule("CODE_PIECE", typed("chunk"), id = "chunk")
rule("CODE_PIECE", typed("word"), id = "word")
rule("CODE", bind("g", many(ref("CODE_PIECE"), min = 1, max = 6, sep = "", between = typed("code_sep"))), id = "groups",
     value = "code(g)", examples = [example("MH 12 AB 1234", "ID", says = {"en": "M H, one two, A B, one two three four"}),
                                    example("XXXX4521", "ID", says = {"en": "X X X X four five two one"}),
                                    example("Section 405T", "ID", says = {"en": "Section four zero five T"}),
                                    example("Block D-1", "ID", says = {"en": "Block D one"})])
rule("ID", seq(lit("*"), opt(glued(lit("#"))), glued(bind("g", many(typed("digits"), min = 1, max = 4, between = lit("*"), sep = ""))), glued(lit("#"))),
     id = "ussd", value = 'code(g, keys = text)', examples = [example("*121*2#", "ID", says = {"en": "star one two one star two hash"})])
rule("ID", seq(lex("number_word"), bind("c", ref("CODE"))), id = "number_word", value = 'merge(c, {"said_no": True})')
rule("ID", seq(lit("#"), glued(bind("c", ref("CODE")))), id = "hash", value = 'merge(c, {"hash": True})',
     examples = [example("#4", "ID", says = {"en": "number four"})])
rule("ID", bind("v", typed("ipv4")), id = "ipv4", value = '{"kind": "ip", "s": v}',
     examples = [example("192.168.1.1", "ID", says = {"en": "one nine two dot one six eight dot one dot one"})])
rule("ID", bind("v", typed("version")), id = "version", value = '{"kind": "version", "s": v}',
     examples = [example("v12.0.3", "ID", says = {"en": "version twelve point zero point three"})])
rule("ID", bind("u", typed("url")), id = "url", value = '{"kind": "url", "s": u}',
     examples = [example("www.irctc.co.in", "ID", says = {"en": "W W W dot I R C T C dot co dot in"})])
rule("ID", ref("CODE"), id = "code")

# ID.address of the tagger: a house, plot or door number with a slash, each side a number, 'by' between them, in the span's reading
# language (the renderer's own reading without a value: English, the same words in pairs)
examples(
    example("122/79", "ID", attr = "address", says = {"en": "one twenty two by seventy nine", "hi": "एक सौ बाईस बाय उनासी", "ta": "நூற்று இருபத்திரண்டு by எழுபத்தொன்பது"}),
    example("4/12", "ID", attr = "address", says = {"en": "four by twelve", "hi": "चार बाय बारह", "ta": "நான்கு by பன்னிரண்டு"}),
    example("122/79", "ID", says = {"en": "one twenty two by seventy nine"}),
    # a letter + digit code: the letters keep their English names, the digits follow the reply's language like a digit-only code
    example("S4", "ID", says = {"en": "S four", "hi": "S चार", "ta": "S நான்கு"}),
    example("WL 12", "ID", says = {"en": "W L twelve", "hi": "W L बारह", "ta": "W L பன்னிரண்டு"}),
    example("B03", "ID", says = {"en": "B zero three", "hi": "B शून्य तीन", "ta": "B பூஜ்யம் மூன்று"}),
    example("2A", "ID", says = {"hi": "दो A", "ta": "இரண்டு A"}),
    example("S4", "ID", attr = "as_number", says = {"hi": "S चार", "ta": "S நான்கு"}),
    example("MH12 AB 1234", "ID", says = {"en": "M H one two, A B, one two three four"}),
    example("UP80AB1234", "ID", says = {"en": "U P eight zero A B one two three four"}),
)

# A vehicle number (state letters, district digits, series letters, number: HR 26 EB 9290, KA-01-F-5678) read as a code. Its own name
# so other classes can fall back to it alone: DATETIME's chain tries it when the date grammar fails (1 Dec: the retrained taggers
# called `HR 26 EB 9290` a date); the whole ID grammar there would also spell real dates and `do baje`.
rule("VEHICLE", bind("c", ref("CODE")), id = "vehicle", value = "c",
     when = 'fullmatch(r"[A-Z]{2}[ -]?\\d{1,2}[ -]?[A-Z]{1,3}[ -]?\\d{3,4}", text)')   # tests: planner/tests/test_label_repairs.py (chain)
examples(example("HR 26 EB 9290", "ID", says = {"en": "H R, two six, E B, nine two nine zero"}))
