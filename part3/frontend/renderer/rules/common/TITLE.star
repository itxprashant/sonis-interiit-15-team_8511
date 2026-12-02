# TITLE: a title before a name (Mr, Dr., Smt, Thiru). Said as the title word in its own language (name_titles.tsv).
klass("TITLE", chain = ["grammar", "resolver:short_form", "baseline"])

rule("TITLE", bind("t", many(lex("title"), min = 1, max = 2)), id = "title", value = '{"kind": "title", "keys": t}',
     examples = [example("Dr.", "TITLE", says = {"en": "Doctor"})])
