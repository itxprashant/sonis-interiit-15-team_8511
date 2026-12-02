"""Seeded fact samplers in real Indian written formats, and held-out names. Values only; no model is called."""
import string

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December"]
PSP = ["oksbi", "okhdfcbank", "okicici", "okaxis", "ybl", "paytm", "axl", "ibl", "upi"]
BANKS = ["SBIN", "HDFC", "ICIC", "UTIB", "PUNB", "BARB", "CNRB", "IOBA", "KKBK", "IDIB"]
STATES = ["MH", "DL", "KA", "TN", "UP", "GJ", "RJ", "WB", "TS", "KL", "HR", "PB"]

# fact kind -> official class (everything not listed is ID)
CLASS_OF = {"amount": "MONEY", "amount_scale": "MONEY", "date": "DATETIME", "time": "DATETIME", "phone": "PHONE",
            "upi": "EMAIL", "range": "RANGE"}

DOMAINS = {   # domain -> fact kinds a reply in it plausibly carries
    "banking": ["amount", "masked", "ifsc", "date", "upi", "account", "phone"],
    "cards_emi": ["amount", "masked", "date", "amount_scale", "time"],
    "upi_payments": ["upi", "amount", "date", "time", "txn"],
    "loans": ["amount_scale", "date", "account", "phone", "amount"],
    "insurance": ["policy", "amount", "date", "phone", "amount_scale"],
    "healthcare": ["date", "time", "phone", "amount", "uhid"],
    "pharmacy_delivery": ["order", "amount", "date", "time", "phone"],
    "rail_bus_travel": ["pnr", "train", "date", "time", "amount"],
    "air_travel": ["flight", "pnr", "date", "time", "amount"],
    "telecom": ["phone", "amount", "date", "otp"],
    "government": ["aadhaar", "pan", "application", "date", "amount", "phone"],
    "utilities": ["consumer", "amount", "date", "time"],
    "vehicle_services": ["vehicle", "amount", "date", "time", "phone"],
}
REGISTERS = ["polite call script", "casual chat", "sms shorthand", "whatsapp", "ivr prompt", "llm assistant",
             "all caps notice", "lowercase no punctuation"]


def indian(n):
    """1234567 -> 12,34,567"""
    s = str(n)
    if len(s) <= 3: return s
    head, tail, parts = s[:-3], s[-3:], []
    while len(head) > 2: parts.insert(0, head[-2:]); head = head[:-2]
    if head: parts.insert(0, head)
    return ",".join(parts + [tail])


def verhoeff_digit(num):
    d = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
         [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
         [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
         [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
    p = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
         [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
         [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
    inv = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]
    c = 0
    for i, ch in enumerate(reversed(num)): c = d[c][p[(i + 1) % 8][int(ch)]]
    return str(inv[c])


def digits(rng, n, first=None):
    s = rng.choice(first) if first else str(rng.randint(0, 9))
    return s + "".join(str(rng.randint(0, 9)) for _ in range(n - 1))


SMALL_MONEY = {"rail_bus_travel", "air_travel", "telecom", "pharmacy_delivery", "healthcare", "utilities", "upi_payments"}


def sample(kind, rng, pair, domain=None):
    """-> surface string for a fact kind, in one of its real-world written formats (amounts scaled to the domain)"""
    if kind == "amount":
        small = [rng.randint(1, 9) * 100 + rng.choice([0, 49, 99]), rng.randint(1000, 99999)]
        v = rng.choice(small if domain in SMALL_MONEY else small + [rng.randint(100000, 9999999)])
        fmt = rng.choice(["₹{i}", "Rs. {i}/-", "Rs {i}", "INR {p}", "{i} rupees", "₹ {i}", "{w}", "₹{i}.00"])
        if pair == "ta-en": fmt = rng.choice([fmt, "ரூ.{i}", "{i} ரூபாய்"])
        if pair == "hi-en": fmt = rng.choice([fmt, "{i} rupaye"])
        return fmt.format(i=indian(v), p=v, w=f"₹{v:,}")
    if kind == "amount_scale" and domain in SMALL_MONEY:
        return sample("amount", rng, pair, domain)                    # no lakh/crore tickets or phone bills
    if kind == "amount_scale":
        v = rng.choice([1.5, 2, 2.5, 3.25, 4.75, 7, 12, 15, 18.5, 25, 45])
        sc = rng.choice(["lakh", "lakh", "crore", "L", "cr", "lac"])
        if pair == "ta-en" and sc in ("lakh", "crore"): sc = rng.choice([sc, {"lakh": "லட்சம்", "crore": "கோடி"}[sc]])
        return rng.choice(["₹{v} {s}", "Rs {v} {s}", "{v} {s}", "₹{v}{s}"]).format(v=f"{v:g}", s=sc)
    if kind == "date":
        d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.choice([2025, 2026, 2027])
        sfx = "th" if 10 <= d % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
        fmt = rng.choice(["{d:02d}/{m:02d}/{y}", "{d:02d}-{m:02d}-{yy}", "{d:02d}.{m:02d}.{y}", "{d:02d}/{m:02d}", "{d} {M}",
                          "{M} {d}", "{d}{sfx} {MF}", "{d}{sfx} {M} {y}", "{MF} {d}, {y}", "{y}-{m:02d}-{d:02d}"])
        return fmt.format(d=d, m=m, y=y, yy=y % 100, M=MONTHS[m - 1], MF=MONTHS_FULL[m - 1], sfx=sfx)
    if kind == "time":
        h, mi, ap = rng.randint(1, 12), rng.choice([0, 0, 15, 30, 30, 45, 5, 10, 50]), rng.choice(["am", "pm"])
        fmt = rng.choice(["{h}:{mi:02d}", "{h}.{mi:02d}", "{h}:{mi:02d} {ap}", "{h} {ap}", "{h}{ap}", "{H}:{mi:02d}",
                          "{H}:{mi:02d} hrs", "{h}:{mi:02d} {AP}"])
        if pair == "hi-en": fmt = rng.choice([fmt, "{h} baje", "{h}:{mi:02d} baje"])
        if pair == "ta-en": fmt = rng.choice([fmt, "{h} மணிக்கு", "{h}:{mi:02d} மணிக்கு"])
        return fmt.format(h=h, mi=mi, ap=ap, AP=ap.upper(), H=(h % 12) + (12 if ap == "pm" else 0))
    if kind == "phone":
        n = digits(rng, 10, "6789")
        return rng.choice([n, f"+91 {n[:5]} {n[5:]}", f"{n[:5]}-{n[5:]}", f"+91-{n}",
                           f"0{rng.choice(['22', '44', '80', '11'])}-{digits(rng, 4)} {digits(rng, 4)}", f"1800-{digits(rng, 3)}-{digits(rng, 4)}"])
    if kind == "upi":
        a = rng.choice(["rahul", "meena", "kavya", "arjun", "sneha", "vikram", "divya", "suresh"])
        b = rng.choice(["k", "s", "r", "iyer", "sharma", "nair"])
        return rng.choice([f"{a}.{b}@{rng.choice(PSP)}", f"{a}{rng.randint(1, 99)}@{rng.choice(PSP)}",
                           f"{digits(rng, 10, '6789')}@{rng.choice(['ybl', 'paytm', 'upi'])}", f"{a}.{b}@gmail.com"])
    if kind == "pnr": return digits(rng, 10, "2468")
    if kind == "train": return digits(rng, 5, "1")
    if kind == "flight": return f"{rng.choice(['6E', 'AI', 'UK', 'SG', 'QP'])}-{digits(rng, rng.choice([3, 4]), '123456789')}"
    if kind == "otp": return digits(rng, 6)
    if kind == "masked": return rng.choice(["XXXX", "XXXXXX", "****"]) + digits(rng, 4)
    if kind == "account": return digits(rng, rng.choice([11, 12, 14]), "123456789")
    if kind == "ifsc": return f"{rng.choice(BANKS)}0{digits(rng, 6)}"
    if kind == "pan":
        up = string.ascii_uppercase
        return "".join(rng.choice(up) for _ in range(3)) + rng.choice("PCHF") + rng.choice(up) + digits(rng, 4) + rng.choice(up)
    if kind == "aadhaar":
        n = digits(rng, 11, "23456789"); n += verhoeff_digit(n); return f"{n[:4]} {n[4:8]} {n[8:]}"
    if kind == "vehicle":
        up = string.ascii_uppercase
        if rng.random() < 0.15: return f"{rng.randint(21, 26)} BH {digits(rng, 4)} {rng.choice(up)}{rng.choice(up)}"
        return f"{rng.choice(STATES)} {rng.randint(1, 50):02d} {rng.choice(up)}{rng.choice(up)} {digits(rng, 4)}"
    if kind in ("order", "txn", "policy", "application", "consumer", "uhid"):
        pre = {"order": ["OD", "ORD-", "#"], "txn": ["TXN", "UTR "], "policy": ["POL/", "P-"], "application": ["APP", "REG-"],
               "consumer": ["", "CN-"], "uhid": ["UHID ", "MRN-"]}[kind]
        n = {"order": 10, "txn": 12, "policy": 9, "application": 8, "consumer": 9, "uhid": 8}[kind]
        return rng.choice(pre) + digits(rng, n, "123456789")
    if kind == "range":
        return rng.choice([f"₹{rng.randint(1, 4)}-{rng.randint(5, 9)} lakh", f"{rng.randint(1, 9)}-{rng.randint(10, 14)} {rng.choice(MONTHS)}",
                           f"{rng.randint(1, 5)}-{rng.randint(6, 9)} PM", f"₹{rng.randint(5, 9)}00-{rng.randint(10, 20)}00"])
    raise KeyError(kind)


def official_kind(domain, rng):
    """one official-fact kind that fits the domain (used to give every trap / abbreviation reply at least one fact)"""
    return rng.choice(DOMAINS[domain])


_NAMES = None


def names(rng, pair, k):
    """k held-out names (test pool of frontend/data/names.tsv, never in training templates). hi-en shows Latin; ta-en
    shows Tamil script (a quarter of the time Latin)."""
    global _NAMES
    if _NAMES is None:
        from frontend.common.reading import namespace
        lib = namespace(); _NAMES = (lib["NAME_POOLS"], lib["NAMES"])
    pools, table = _NAMES
    first = sorted(pools["hi_first" if pair == "hi-en" else "ta_first"]["test"])
    last = sorted(pools["hi_last" if pair == "hi-en" else "ta_last"]["test"])
    out = []
    for _ in range(k):
        f, l = rng.choice(first), rng.choice(last) if rng.random() < 0.6 else None
        parts = [table[x] for x in (f, l) if x]                           # (latin[], devanagari[], tamil[]) per part
        lat, dev, tam = (" ".join((p[i] or p[0])[0] for p in parts) for i in range(3))
        title = rng.choice([None, None, None, "Dr.", "Dr.", "Prof.", "Er."])    # names carry no gender: neutral titles only
        shown = lat if pair == "hi-en" or rng.random() < 0.25 else tam
        out.append({"latin": lat, "native": dev if pair == "hi-en" else tam, "shown": shown, "title": title})
    return out
