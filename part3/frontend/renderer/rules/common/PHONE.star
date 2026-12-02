# PHONE: a telephone number, every group of it (98765 43210, +91 98765 43210, 1800-103-1906, 044-2345 6789). Read in English
# digit by digit, a pause between the written groups.
klass("PHONE", lang = "en", chain = ["grammar", "grammar:EMAIL", "grammar:ID", "llm", "baseline"])

rule("PHONE", seq(opt(bind("cc", typed("country_code"))), opt(lit("-")), bind("g", many(typed("digits"), min = 1, max = 6, sep = "",
                                                                         between = typed("phone_sep")))),
     id = "groups", value = 'code(([cc] if cc else []) + g, phone = True)',
     examples = [example("+91 98765 43210", "PHONE", says = {"en": "plus nine one, nine eight seven six five, four three two one zero"})])
rule("PHONE", seq(opt(bind("cc", typed("country_code"))), lit("("), bind("a", typed("digits")), lit(")"),
                  bind("g", many(typed("digits"), min = 1, max = 4, sep = "", between = typed("phone_sep")))),
     id = "area_code", value = "code(([cc] if cc else []) + [a] + g, phone = True)",
     examples = [example("(022) 2683 4410", "PHONE", says = {"en": "zero two two, two six eight three, four four one zero"}),
                 example("+1 (415) 555-0132", "PHONE", says = {"en": "plus one, four one five, five five five, zero one three two"})])
