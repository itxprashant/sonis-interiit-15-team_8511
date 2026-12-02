# MONEY: amounts (reader kind AMT). Rupee amounts are declared; foreign currencies, compound amounts and ranges (which
# re-parse their ends) are Python resolvers in tags/money.py, declared here in their stage order.
RESOLVERS = "frontend.common.reading.tags.money:"

parse_rule(kind = "AMT", stage = "pre", id = "amount.shapes", order = 10, resolver = RESOLVERS + "parse_pre",
           examples = ["50 paise", "₹12 LPA", "~₹500", "₹500+", "780.000.000 TL", "4 lakh 50 thousand"])
# strict: a foreign currency first (its table of symbols and codes), then rupees with an optional scale word
parse_rule(kind = "AMT", stage = "strict", id = "amount.foreign", order = 10, resolver = RESOLVERS + "parse_foreign",
           examples = ["$120", "US$ 5M"])
parse_rule(kind = "AMT", stage = "strict", id = "amount.rupees", order = 20, flags = "I",
           match = r"(?:₹|<<cue:currency_head>>)?\s*([\d,]*\.?\d+)\s*(cr\.?|crores?|lakhs?|lacs?|lacks?|l|k|mn|million|millions|bn|billion|billions|m|b)?" +
                   r"\s*(?:/-)?\s*(?:<<cue:currency_tail>>|₹)?",
           let = {"num": 'float(g1.replace(",", ""))', "sc": '(g2 or "").lower().rstrip(".")', "rp": "divmod(int(round(num * 100)), 100)"},
           check = 'not (sc in ("m", "b") and s2 != e1)',                      # 5 m is not 5 million: m / b must touch the digits
           value = '{"type": "amount", "v": num, "scale": "crore"} if sc.startswith("cr") ' +
                   'else {"type": "amount", "v": num, "scale": "lakh"} if sc.startswith("la") or sc == "l" ' +
                   'else {"type": "amount", "v": int(round(num * 1000)), "scale": None} if sc == "k" ' +
                   'else {"type": "amount", "v": int(num) if is_int(num) else num, "scale": "million"} if sc in ("million", "millions", "mn", "m") ' +
                   'else {"type": "amount", "v": int(num) if is_int(num) else num, "scale": "billion"} if sc in ("billion", "billions", "bn", "b") ' +
                   'else {"type": "amount", "v": rp[0], "scale": None, "paise": rp[1]} if rp[1] ' +
                   'else {"type": "amount", "v": rp[0], "scale": None}',
           examples = ["₹4,500", "₹2.5 cr", "₹10k", "₹634.50", "rs 1,20,000/-"])
parse_rule(kind = "AMT", stage = "more", id = "amount.more", order = 10, resolver = RESOLVERS + "parse_more",
           examples = ["₹500/kg", "₹2-3 lakh"])
