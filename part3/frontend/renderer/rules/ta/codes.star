load("//lib/readers.star", "short_sense_reader", "title_reader")

# Under RIME_CODES=native (the ablation; the default is en since 30 Nov) codes and phone numbers are said with this language's digit words (reads_codes):
# 742625 -> ஏழு நான்கு இரண்டு ஆறு இரண்டு ஐந்து); their letters stay Latin letter names, + is பிளஸ்.
# The rest stays English: USSD codes, the word 'number' for #, number-like codes (Section 498A, S24), IP addresses, versions, web
# addresses, handles, letters. ID.address is read in the span's reading language (klass("ID", free_attrs = ...)).
reader("code", cases = [
    # ID.address (a house number 122/79): each side a number, between them 'by'
    case(when = 'attr == "address" and address_sides(written)', let = {"p": "address_sides(written)"},
         value = 'join([p["head"], read(p["value"])])'),
    case(when = 'attr == "model"', value = 'read_in("en", v)'),                      # ID.model (iPhone 15, Dolo 650): the name in English
    case(when = "keys", value = 'read_in("en", v)'),                                 # USSD (*121#): its keys in English
    case(when = "hash", value = 'join(["number", say_code(s, groups, attr, written, lang())])'),   # #5927914642
    case(value = 'say_code(s, groups, attr, written, lang())'),
])
reader("ip", cases = [case(value = 'read_in("en", v)')])
reader("version", cases = [case(value = 'read_in("en", v)')])
reader("url", cases = [case(value = 'read_in("en", v)')])
reader("handle", cases = [case(value = 'read_in("en", v)')])
reader("letters", cases = [case(value = 'read_in("en", v)')])
title_reader(reader, case)
short_sense_reader(reader, case)
