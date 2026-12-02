# Telugu codes: the digit words, the word for + and the letter names come from language.star (numerals, terms, letter_names);
# one shared reader (say_named_code in frontend/renderer/codes.py). A code it cannot name (USSD, a letter without a name) is read in English.
reader("code", cases = [
    case(when = 'attr == "model"', value = 'read_in("en", v)'),   # ID.model (iPhone 15, Dolo 650): the name in English
    case(when = "keys", value = 'read_in("en", v)'),   # USSD (*121#): its keys in English (round 11, 3 : 0)
    case(when = "say_named_code(s, groups, lang())", value = "say_named_code(s, groups, lang())"),
    case(value = 'read_in("en", v)'),
])
