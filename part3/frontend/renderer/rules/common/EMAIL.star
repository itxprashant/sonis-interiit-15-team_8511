# EMAIL: an e-mail address or a UPI ID (anything with @), the whole token; read in English.
# The tagger's EMAIL.person (a local part that is a person's name) goes first: its name pieces are said as names (render.py).
klass("EMAIL", lang = "en", chain = ["resolver:person", "grammar", "grammar:ID", "llm", "baseline"])

rule("EMAIL", bind("s", typed("email")), id = "handle", value = '{"kind": "handle", "s": s.strip(".")}',
     examples = [example("rahul.k@okaxis", "EMAIL", says = {"en": "rahul dot K at ok axis"}),
                 example("meena@gmail.com", "EMAIL", says = {"en": "meena at gmail dot com"})])
rule("EMAIL", bind("u", typed("url")), id = "url", value = '{"kind": "url", "s": u}')
