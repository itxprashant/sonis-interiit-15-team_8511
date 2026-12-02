load("//lib/readers.star", "short_sense_reader", "title_reader")

# Codes, handles, web addresses, letters, titles (Python readers in frontend/renderer/codes.py).
reader("code", cases = [
    # ID.address (a house number 122/79): each side a number, between them 'by'
    case(when = 'attr == "address" and address_sides(written)', let = {"p": "address_sides(written)"},
         value = 'join([p["head"], read(p["value"])])'),
    case(when = "keys", value = "say_ussd(keys)"),
    case(when = "hash", say = "number {say_code(s, groups, attr, written)}"),
    case(value = "say_code(s, groups, attr, written)"),
])
# `version v2.3.1`: the reply already says version, so the reading does not repeat it
lexicon("version_word", ["version", "ver", "ver."])
reader("version", cases = [case(when = 'prev_in("version_word")', value = 'say_version(s.lstrip("vV"))'), case(value = "say_version(s)")])
reader("ip", cases = [case(value = "say_ip(s)")])                    # 192.168.1.1: digits one by one, "dot" between groups
reader("url", cases = [case(value = "say_url(s)")])
reader("handle", cases = [case(value = "say_handle(s)")])
reader("letters", cases = [case(when = "shouted_words(words)", value = "\" \".join(words).lower()"),
                          case(value = "say_letters(words, v.get(\"and\"))")])
title_reader(reader, case)
short_sense_reader(reader, case)
