# EMAIL: e-mail and UPI handles, web addresses (reader kind UPI).
STRICT = r"[\w.+-]+@[A-Za-z][A-Za-z.]*[A-Za-z]"

parse_rule(kind = "UPI", stage = "strict", id = "upi.handle", order = 10,
           match = STRICT, value = '{"type": "upi", "s": text}', examples = ["rahul.k@okaxis", "meena@gmail.com"])
parse_rule(kind = "UPI", stage = "more", id = "upi.url_or_handle", order = 10,
           resolver = "frontend.common.reading.tags.email:parse_more", examples = ["www.irctc.co.in", "meena@gmail.com."])
parse_rule(kind = "UPI", stage = "pre", id = "upi.digits_in_domain", order = 10,
           resolver = "frontend.common.reading.tags.email:parse_pre", examples = ["user@99acres.com"])
