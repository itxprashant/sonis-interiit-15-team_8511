# ID, PHONE, LETTERS: codes (reader kind ID). A code is its letters and digits; `groups` keeps the lengths of the groups it
# was written in ("98765 43210" -> [5, 5]) so the reading pauses there.
CODE = r'merge({"type": "id", "s": "".join(segs).upper()}, {"groups": lengths(segs)} if len(segs) > 1 else {}) if fullmatch(r"\+?[A-Z0-9]+", "".join(segs).upper()) else None'

parse_rule(kind = "ID", stage = "pre", id = "id.ussd", order = 10,
           match = r"\*\s*([\d*#]*\d)\s*#",
           value = '{"type": "id", "s": re_sub(r"\\D", "", g1), "ussd": True, "keys": re_sub(r"\\s", "", text)}',
           examples = ["*123#", "*121*2#"])
parse_rule(kind = "ID", stage = "pre", id = "id.number_over_number", order = 20,
           match = r"(\d{1,4})\s*/\s*(\d{1,3})", when = 'stage("NUM", "fraction", text) is None',
           value = '{"type": "num", "n": int(g1), "by": int(g2)}', examples = ["14/7", "140/90"])
# strict: groups separated by spaces or hyphens; a leading '#' and '*' masks are allowed
parse_rule(kind = "ID", stage = "strict", id = "id.groups", order = 10, match = r"(?s).*",
           let = {"segs": r'pieces(r"[\s\-]+", text.lstrip("#").replace("*", "X"))'},
           value = CODE, examples = ["9876543210", "MH 12 AB 1234", "XXXX4521"])
# more: also 'No. 4521', '•••• 4521', groups separated by dots or slashes; the code must hold a digit
parse_rule(kind = "ID", stage = "more", id = "id.loose", order = 10, match = r"(?s).*",
           let = {"segs": r'pieces(r"[\s\-./]+", re_sub(r"(?i)^(?:no\.?|number|#)\s*", "", text).replace("*", "X").replace("•", "X"))'},
           check = r'matches(r"\d", "".join(segs))',
           value = CODE, examples = ["No. 4521", "•••• 4521"])
