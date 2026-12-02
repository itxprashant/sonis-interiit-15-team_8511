# ORDINAL: a rank with a written ending (3rd, 10वां, 3வது). The endings are each language's ordinal_suffix cue.
load("//lib/shapes.star", "num_value")

parse_rule(kind = "NUM", stage = "plain", id = "num.ordinal", order = 10, on = "native", flags = "I",
           match = r"(\d{1,6})\s*-?\s*(<<cue:ordinal_suffix>>)",
           value = num_value("int(g1)", ', "ord": True'), examples = ["3rd", "10वां", "3வது", "5 - th"])
