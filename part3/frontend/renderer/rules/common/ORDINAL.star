# ORDINAL: a rank written with an ordinal ending (3rd, 21वीं, 23-வது). The written ending is kept in the value: a reader
# may agree with it (Hindi वीं is feminine).
klass("ORDINAL", chain = ["grammar", "grammar:CARDINAL", "trim", "llm", "baseline"])

rule("ORDINAL", seq(bind("n", typed("int")), opt(lit("-")), bind("s", lex("ordinal_suffix"))), id = "suffix",
     value = '{"kind": "ordinal", "n": n, "form": s["written"]}',
     examples = [example("3rd", "ORDINAL", says = {"en": "third"}), example("10वां", "ORDINAL", says = {"hi": "दसवां"}),
                 example("23-வது", "ORDINAL", value = {"kind": "ordinal", "n": 23, "form": "வது"})])

# ORDINAL.obl (Hindi, masculine, before a postposition or a noun with one) and ORDINAL.date (a day of the month) of the tagger
examples(
    example("10th", "ORDINAL", says = {"hi": "दसवां", "en": "tenth"}),
    example("10th", "ORDINAL", attr = "obl", says = {"hi": "दसवें"}),
    example("4th", "ORDINAL", attr = "obl", says = {"hi": "चौथे"}),
    example("1st", "ORDINAL", attr = "obl", says = {"hi": "पहले"}),
    example("2nd", "ORDINAL", attr = "obl", says = {"hi": "दूसरे"}),
    example("3rd", "ORDINAL", attr = "obl", says = {"hi": "तीसरे"}),
    example("4th", "ORDINAL", attr = "fem", says = {"hi": "चौथी"}),
    example("20th", "ORDINAL", attr = "date", says = {"hi": "बीस तारीख", "ta": "இருபதாம் தேதி", "en": "twentieth"}),
    example("20th", "ORDINAL", attr = "date", after = "tareekh", says = {"hi": "बीस"}),
    example("3ஆம்", "ORDINAL", attr = "date", after = "தேதி", says = {"ta": "மூன்றாம்"}),
    example("3ஆம்", "ORDINAL", says = {"ta": "மூன்றாவது"}),
)
