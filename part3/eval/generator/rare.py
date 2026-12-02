"""Surfaces for the classes the eval set is short of (BALANCE_PLAN.md). sample(cls, rng, pair, domain) returns a dict with
the surface to plant and `how`, a one-line use for the writer. Values only; no model is called.

A surface holds only what its class covers: "1/2" not "1/2 tablet" (FRACTION), "3rd" not "3rd floor" (ORDINAL). The
writer supplies the word around it, which is what makes the meaning clear. MEASURE surfaces carry their unit.
"""
from .samplers import MONTHS, indian
from .samplers import sample as sample_fact

ANY = None

# (surface, how to use it, domains or ANY)
FRACTIONS = [
    ("1/2", "half of something: a tablet, a dose, a share", ["healthcare", "pharmacy_delivery"]),
    ("1/4", "a quarter of a tablet or a share", ["healthcare", "pharmacy_delivery", "government"]),
    ("3/4", "three quarters of a dose, a share or a tank", ["healthcare", "vehicle_services", "government"]),
    ("1/3", "a third of an amount or a share", ["loans", "insurance", "government", "banking"]),
    ("2/3", "two thirds of a share or a payment", ["loans", "insurance", "government"]),
    ("1½", "one and a half of something: tablets, hours, days", ["healthcare", "pharmacy_delivery", "air_travel", "rail_bus_travel"]),
    ("2½", "two and a half of something: hours, days, years", ["vehicle_services", "air_travel", "rail_bus_travel", "utilities"]),
    ("½", "half of something", ["healthcare", "pharmacy_delivery", "utilities"]),
    ("¼", "a quarter of something", ["healthcare", "pharmacy_delivery"]),
    ("¾", "three quarters of something", ["vehicle_services", "healthcare"]),
    ("1 1/2", "one and a half of something: tablets, hours", ["healthcare", "pharmacy_delivery", "air_travel"]),
    ("2 1/2", "two and a half of something: hours, years", ["vehicle_services", "loans", "air_travel"]),
    ("1/5", "one fifth of a share or a claim", ["insurance", "government", "loans"]),
    ("3/5", "three fifths of a share", ["government", "insurance"]),
]
ORDINAL_N = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 18, 20, 21, 22, 23, 25, 30, 31]
ORDINAL_USES = [("a floor of a building", ["healthcare", "banking", "government"]), ("an instalment or an EMI number", ["loans", "cards_emi", "insurance"]),
                ("a reminder or an attempt number", ["telecom", "utilities", "banking", "upi_payments"]),
                ("a position in a queue or a list", ["healthcare", "government", "rail_bus_travel"]),
                ("a platform, gate or counter order", ["rail_bus_travel", "air_travel"]), ("a visit or a dose number", ["healthcare", "pharmacy_delivery"]),
                ("a service or a renewal number", ["vehicle_services", "insurance"])]
MEASURES = [
    ("{n} kg", [2, 5, 10, 15, 25], ["pharmacy_delivery", "rail_bus_travel", "air_travel"]), ("{n} g", [250, 500, 750], ["pharmacy_delivery"]),
    ("{n} ml", [5, 10, 100, 250, 500], ["healthcare", "pharmacy_delivery"]), ("{n} mg", [250, 500, 650], ["healthcare", "pharmacy_delivery"]),
    ("{n} km", [3, 12, 45, 120, 350], ["rail_bus_travel", "vehicle_services", "utilities"]), ("{n} m", [50, 200, 500], ["utilities", "government"]),
    ("{n} sq.ft", [650, 900, 1200, 2400], ["loans", "government", "insurance"]), ("{n} acres", [2, 5, 12], ["government", "loans"]),
    ("{n} GB", [1, 2, 3, 50, 100], ["telecom"]), ("{n} MB", [100, 500], ["telecom"]), ("{n} Mbps", [40, 100, 300], ["telecom", "utilities"]),
    ("{n}%", [2, 5, 8.5, 12, 18, 40, 75], ["banking", "loans", "cards_emi", "insurance"]), ("{n} percent", [3, 7, 10, 50], ["banking", "loans", "insurance"]),
    ("{n} units", [120, 240, 350], ["utilities"]), ("{n} kWh", [85, 210], ["utilities"]), ("{n} litres", [5, 20, 40], ["vehicle_services", "utilities"]),
    ("{n}°C", [37.5, 38.2, 39], ["healthcare"]), ("{n}°F", [99.4, 101, 102.6], ["healthcare"]), ("{n} mg/dL", [110, 142, 180], ["healthcare"]),
    ("{n} hrs", [2, 6, 24, 48, 72], ["telecom", "utilities", "air_travel", "banking"]), ("{n} mins", [10, 15, 30, 45], ["pharmacy_delivery", "rail_bus_travel", "healthcare"]),
    ("{n} days", [3, 7, 15, 30, 90], ["banking", "government", "insurance", "pharmacy_delivery"]), ("{n} months", [6, 12, 24, 36], ["loans", "cards_emi", "insurance"]),
]
COUNT_USES = [("how many tickets, seats or passengers", ["rail_bus_travel", "air_travel"], [2, 3, 4, 6]),
              ("how many items in an order", ["pharmacy_delivery"], [2, 3, 5, 8, 12]), ("how many EMIs or instalments", ["loans", "cards_emi"], [3, 6, 9, 12, 24, 36]),
              ("how many documents are needed", ["government", "banking", "insurance"], [2, 3, 4]), ("how many missed calls or attempts", ["telecom", "banking", "utilities"], [2, 3, 5]),
              ("how many beneficiaries or family members", ["insurance", "government"], [2, 4, 5]), ("how many working days", ["banking", "government", "insurance"], [3, 5, 7, 10, 21]),
              ("how many tablets", ["healthcare", "pharmacy_delivery"], [10, 15, 30, 60]), ("a large count of customers or transactions", ["banking", "telecom", "utilities"], [1250, 12500, 150000])]
LETTERS = ["SBI", "HDFC", "ICICI", "KYC", "ATM", "EMI", "OTP", "PIN", "GST", "TDS", "NEFT", "RTGS", "IMPS", "UPI", "CVV", "PAN", "RC", "PUC", "IRCTC",
           "LIC", "EPF", "PF", "SMS", "IVR", "ECG", "MRI", "OPD", "ICU", "CBC", "DOB", "NOC", "RTO", "BSNL", "SIM"]
SYMBOLS = [   # a bare symbol that is still spoken, with what stands next to it
    ("&", "joins two words ('Terms & Conditions', 'Mon & Wed', 'Tata & Sons')", ANY), ("+", "joins two plans or charges ('Netflix + Hotstar', 'bill + GST')", ["telecom", "cards_emi", "utilities"]),
    ("=", "states a total in words ('do EMI = ek mahine ka bill')", ["banking", "cards_emi", "loans"]), ("@", "means 'at a rate of' before a rate word ('@ market rate')", ["banking", "loans"]),
    ("/", "means 'or' between two words ('Mr/Ms', 'debit/credit card', 'and/or')", ANY),
    ("~", "means 'about' before a word ('~ do ghante')", ["rail_bus_travel", "pharmacy_delivery"]),
]
RANGE_FORMS = {"hi-en": [" se ", " to ", "-"], "ta-en": [" முதல் ", " to ", "-", "-லிருந்து "]}


def _fits(entry_domains, domain):
    return entry_domains is ANY or domain is None or domain in entry_domains


def _pick(rng, entries, domain, domains_at=2):
    ok = [e for e in entries if _fits(e[domains_at], domain)]
    return rng.choice(ok or entries)


def ordinal_surface(rng, pair):
    n = rng.choice(ORDINAL_N)
    sfx = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    forms = [f"{n}{sfx}", f"{n}{sfx}", f"{n}{sfx.upper()}"]
    if pair == "ta-en": forms += [f"{n}வது", f"{n}ஆம்", f"{n}-வது"]
    if pair == "hi-en": forms += [f"{n}वां"] if n > 4 else []
    return rng.choice(forms)


# ----------------------------------------------------------------------------------------------------------- the `extra` slice
# Thin classes of the test split (BALANCE_PLAN.md, "extra slice"). A score is CARDINAL in the eval gold (validate.base_kind folds
# SCORE into it), so SCORE shapes are planted with cls CARDINAL; `shape` lets the report separate them.
SCORE_DOMAINS = ["telecom", "upi_payments", "cards_emi", "government"]       # a sports pass, a fantasy app, a quiz or a rating prompt


def score_surface(rng):
    """-> (surface, how, shape). Shapes: match (3-1), rating (2/5), ratio (4:1), innings (245/3), by (a bare margin)"""
    shape = rng.choice(["match", "match", "rating", "ratio", "innings", "by"])
    if shape == "match":
        a, b = rng.choice([(3, 1), (2, 0), (1, 1), (4, 2), (0, 2), (5, 3), (2, 1), (1, 0)]); sep = rng.choice(["-", "-", ":"])
        return f"{a}{sep}{b}", "the score of a football or hockey match, as goals for each side; name the two teams around it", shape
    if shape == "rating":
        top = rng.choice([5, 5, 10]); v = rng.choice([1, 2, 3, 4, 4.5, 3.5] if top == 5 else [6, 7, 8, 9, 8.5, 7.5])
        return f"{v:g}/{top}", f"a rating out of {top} that the customer gave or the agent asks for; say it is a rating", shape
    if shape == "ratio":
        a, b = rng.choice([(4, 1), (3, 1), (2, 1), (3, 2), (5, 2), (5, 1), (3, 4)])
        return f"{a}:{b}", "a ratio between two things (a split, a mix, a match-up); say between what and what", shape
    if shape == "innings":
        return f"{rng.choice([178, 205, 245, 289, 312, 156, 98])}/{rng.randint(1, 9)}", "a cricket total as runs for wickets; say whose innings it is", shape
    return str(rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10])), \
        "the margin of a win in cricket; write the word 'wickets' or 'runs' (or 'goals') right after it, as in 'won by N wickets'", shape


# ordinals in contexts a reader must inflect: Hindi feminine and oblique forms, Tamil case-suffixed forms
ORDINAL_USES_HI = [("a feminine instalment or reminder: 'kist', 'baar', 'tareekh' or 'line' follows it, so the Hindi reads it as the feminine form", ["loans", "cards_emi", "insurance", "banking"]),
                   ("a floor or a counter with 'pe' / 'par' / 'mein' right after it (oblique use): '... floor pe'", ["healthcare", "banking", "government"]),
                   ("a position with a masculine noun after it: 'number', 'din', 'platform'", ["rail_bus_travel", "air_travel", "healthcare"]),
                   ("a date-like day of the month with the word 'tareekh' after it (feminine)", ["utilities", "banking", "loans"])]
ORDINAL_USES_TA = [("an instalment, attempt or visit with a Tamil noun right after it ('தடவை', 'முறை', 'தவணை')", ["loans", "cards_emi", "healthcare", "telecom"]),
                   ("a floor or a counter with a Tamil case suffix glued on after it (-ல, -க்கு)", ["healthcare", "banking", "government"]),
                   ("a position in a queue or a list, followed by a Tamil word", ["government", "rail_bus_travel", "healthcare"])]


def thin_ordinal(rng, pair, domain):
    """-> dict(surface, how) for the `extra` slice: the written form fits the context's language"""
    use, _ = _pick(rng, (ORDINAL_USES_HI if pair == "hi-en" else ORDINAL_USES_TA) + ORDINAL_USES, domain, 1)
    n = rng.choice([1, 2, 2, 3, 3, 4, 5, 6, 7, 10])
    if pair == "ta-en" and rng.random() < 0.6: surface = rng.choice([f"{n}வது", f"{n}-வது", f"{n}ஆம்"])
    elif pair == "hi-en" and n >= 5 and rng.random() < 0.4: surface = f"{n}{rng.choice(['वां', 'वीं', 'वें'])}"      # masculine, feminine, oblique
    else:
        sfx = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"); surface = f"{n}{sfx}"
    return {"surface": surface, "how": f"an ordinal: {use}"}


def range_surface(rng, pair):
    """a range in the forms the set is short of: money, time, date, count and measure ends, joined by every connector"""
    sep = rng.choice(RANGE_FORMS[pair]); kind = rng.choice(["money", "time", "date", "measure", "count"])
    a = rng.randint(1, 9)
    if kind == "money":
        lo = rng.choice([500, 1000, 2500, 5000, 20000]); hi = lo * rng.choice([2, 3, 4])
        return f"₹{indian(lo)}{sep}₹{indian(hi)}" if sep != "-" else f"₹{indian(lo)}-{indian(hi)}"
    if kind == "time":
        h = rng.randint(8, 11); e = rng.randint(1, 6)
        return f"{h} am{sep}{e} pm" if sep != "-" else f"{h}am-{e}pm"
    if kind == "date":
        d = rng.randint(1, 15); m = rng.choice(MONTHS)
        return f"{d}{sep}{d + rng.randint(2, 10)} {m}"
    if kind == "measure":
        u = rng.choice(["km", "kg", "days", "hrs", "%"]); gap = " " if u != "%" else ""
        return f"{a}{sep}{a + rng.randint(2, 9)}{gap}{u}"
    return f"{a}{sep}{a + rng.randint(1, 6)}"


def sample(cls, rng, pair, domain):
    """-> dict(surface, how) for one planted span of a scarce class"""
    if cls == "FRACTION":
        s, how, _ = _pick(rng, FRACTIONS, domain); return {"surface": s, "how": f"a fraction: {how}; write the thing it counts next to it"}
    if cls == "ORDINAL":
        use, _ = _pick(rng, ORDINAL_USES, domain, 1); return {"surface": ordinal_surface(rng, pair), "how": f"an ordinal: {use}"}
    if cls == "MEASURE":
        t, ns, _ = _pick(rng, MEASURES, domain); return {"surface": t.format(n=rng.choice(ns)), "how": "a measurement, with its unit already included"}
    if cls == "CARDINAL":
        use, _, ns = _pick(rng, COUNT_USES, domain, 1); n = rng.choice(ns)
        return {"surface": indian(n) if n >= 1000 and rng.random() < .5 else str(n), "how": f"a plain count: {use}; write the counted word next to it"}
    if cls == "LETTERS":
        return {"surface": rng.choice(LETTERS), "how": "an acronym read letter by letter"}
    if cls == "PLAIN":
        s, how, _ = _pick(rng, SYMBOLS, domain); return {"surface": s, "how": f"a bare symbol that is spoken: it {how}; no digit next to it"}
    if cls == "SCORE":                                         # extra slice; planted as CARDINAL
        sur, how, shape = score_surface(rng); return {"surface": sur, "how": how, "shape": shape}
    if cls == "RANGE": return {"surface": range_surface(rng, pair), "kind": "range"}
    if cls == "EMAIL": return {"surface": sample_fact("upi", rng, pair, domain), "kind": "upi"}
    if cls == "PHONE": return {"surface": sample_fact("phone", rng, pair, domain), "kind": "phone"}
    raise KeyError(cls)


# ----------------------------------------------------------------------------------------------------------- hard cases
# The trap-style share of the balance slice, written from the domain under the rules of traps.py: a real reply could say
# it, one correct reading family, never from our systems' errors. Each item is (surface, class); {a} {b} in `place` are its
# items in order. RANGE / EMAIL / PHONE / MONEY / DATETIME items become facts, the rest planted others. `note` goes to
# NORMALISE as a hint about the phenomenon, never the answer.
H = lambda id, what, place, items, domains, note, ta=None: {"id": id, "what": what, "place": place, "items": items, "items_ta": ta or items, "domains": domains, "note": note}
FR, OR, ME, CA, PL, RA, EM, PH, MO, DT, IDC = "FRACTION", "ORDINAL", "MEASURE", "CARDINAL", "PLAIN", "RANGE", "EMAIL", "PHONE", "MONEY", "DATETIME", "ID"

HARD = [
    H("B01_fraction_next_to_date", "A fraction written with a slash in the same reply as a slash date.",
      "{a} is a fraction of a dose or a share; {b} is a date.",
      [[("1/2", FR), ("12/03/2026", DT)], [("3/4", FR), ("05/11/2026", DT)], [("2/3", FR), ("14/08", DT)], [("1/4", FR), ("21/01", DT)]],
      ["healthcare", "insurance", "government"], "A slash between small numbers before a thing counted is a fraction, not a date."),
    H("B02_mixed_number_with_dose", "A mixed fraction next to a dose measure.", "{a} tablets or spoons; {b} is the strength or volume.",
      [[("1 1/2", FR), ("500 mg", ME)], [("2½", FR), ("10 ml", ME)], [("¼", FR), ("5 ml", ME)], [("½", FR), ("650 mg", ME)], [("1½", FR), ("250 mg", ME)]],
      ["healthcare", "pharmacy_delivery"], "1 1/2 is 'one and a half' (dedh, ஒன்றரை); 2½ is 'two and a half' (dhai, இரண்டரை)."),
    H("B03_fraction_vs_ratio", "A fractional share next to a ratio, in one reply.", "{a} is someone's share; {b} is a ratio between two parties.",
      [[("1/3", FR), ("2:1", CA)], [("2/3", FR), ("3:2", CA)], [("1/5", FR), ("4:1", CA)], [("3/5", FR), ("3:1", CA)]],
      ["insurance", "government", "loans"], "2:1 is a ratio ('two is to one', 'two to one'), never a time."),
    H("B04_ordinal_vs_date_day", "The same ordinal number as a floor or instalment and inside a date.", "{a} is a floor or an instalment; {b} is a date.",
      [[("2nd", OR), ("2nd March", DT)], [("3rd", OR), ("3rd June", DT)], [("5th", OR), ("5th Aug", DT)], [("21st", OR), ("21st Sep", DT)]],
      ["banking", "loans", "healthcare"], "Alone it is an ordinal of the word next to it; with a month it is a date."),
    H("B05_ordinal_written_forms", "Ordinals in less common written forms.", "{a} is the position of a visit, an attempt or a queue token; {b} of an instalment.",
      [[("2ND", OR), ("5वां", OR)], [("1ST", OR), ("7वां", OR)], [("3RD", OR), ("10वां", OR)], [("4TH", OR), ("9वां", OR)]],
      ["healthcare", "government", "banking"], "Capitals and Hindi suffixes do not change the ordinal.",
      ta=[[("3வது", OR), ("5ஆம்", OR)], [("2-வது", OR), ("4ஆம்", OR)], [("10வது", OR), ("1ஆம்", OR)], [("7வது", OR), ("2ND", OR)]]),
    H("B06_ordinal_vs_count", "An ordinal and a plain count of nearby size.", "{a} is which reminder or attempt this is; {b} is how many days or items are left.",
      [[("4th", OR), ("3", CA)], [("2nd", OR), ("5", CA)], [("3rd", OR), ("2", CA)], [("6th", OR), ("7", CA)]],
      ["telecom", "utilities", "banking"], "The ordinal stays an ordinal and the count stays a count."),
    H("B07_measure_vs_money_letters", "A unit letter that could be read as money, next to a real amount.", "{a} is a distance, weight or volume; {b} is a price.",
      [[("5 km", ME), ("₹5K", MO)], [("1.5 L", ME), ("₹1.5 lakh", MO)], [("20 L", ME), ("₹20 lakh", MO)], [("12 kg", ME), ("₹12K", MO)]],
      ["vehicle_services", "pharmacy_delivery", "rail_bus_travel"], "1.5 L of fuel or water is litres, not lakh; the words around it decide."),
    H("B08_measure_glued", "A measurement with its unit glued on.", "{a} and {b} are the plan or service limits.",
      [[("5kg", ME), ("72hrs", ME)], [("2.5km", ME), ("30mins", ME)], [("500ml", ME), ("12%", ME)], [("40Mbps", ME), ("1GB", ME)]],
      ["telecom", "pharmacy_delivery", "utilities"], "Read the number and then the unit in full."),
    H("B09_count_next_to_phone", "A small count right before a phone number.", "{a} is how many calls or attempts; {b} is the number to call.",
      [[("3", CA), ("9876543210", PH)], [("2", CA), ("98201 44556", PH)], [("5", CA), ("1800-425-1234", PH)], [("4", CA), ("+91 90030 11223", PH)]],
      ["telecom", "banking", "utilities"], "The count is a number word; the phone number is read digit by digit."),
    H("B10_big_count_not_money", "A large count with Indian commas that is not an amount.", "{a} is how many customers, units or forms; no rupee word near it.",
      [[("1,25,000", CA)], [("12,500", CA)], [("2,40,000", CA)], [("75,000", CA)]],
      ["banking", "telecom", "utilities", "government"], "A count, not money: lakh / thousand words without any currency."),
    H("B11_range_vs_dose_code", "A small range next to a dose pattern of the same shape.", "{a} is how many days; {b} is the morning-noon-night dose code.",
      [[("2-3", RA), ("1-0-1", IDC)], [("4-5", RA), ("0-0-1", IDC)], [("7-8", RA), ("1-1-1", IDC)], [("10-12", RA), ("1-0-0", IDC)]],
      ["healthcare", "pharmacy_delivery"], "2-3 is a range ('two to three', 'do teen'); 1-0-1 is read digit by digit."),
    H("B12_range_connectors", "A range written with a connector word.", "{a} is the range of a price or a timing.",
      [[("₹500 se ₹900", RA)], [("10 am se 1 pm", RA)], [("5 se 8 km", RA)], [("20 se 25 tarikh", RA)]],
      ["banking", "telecom", "utilities", "rail_bus_travel"], "One range: both ends are read with the connector between them.",
      ta=[[("₹500 முதல் ₹900", RA)], [("10 am முதல் 1 pm", RA)], [("5-லிருந்து 8 km", RA)], [("₹2,000 முதல் ₹5,000 வரை", RA)]]),
    H("B13_symbol_alone_and_inside_a_fact", "The same symbol used alone in a sentence and inside a fact.", "{a} stands alone between two words; {b} is the fact that also contains it.",
      [[("/", PL), ("12/05/2026", DT)], [("+", PL), ("+91 98765 43210", PH)], [("@", PL), ("ravi.k@okaxis", EM)], [("&", PL), ("10 am-2 pm", RA)]],
      ["banking", "telecom", "government"], "Alone the symbol is a word ('or', 'plus', 'at', 'and'); inside the fact it follows the fact's own reading."),
    H("B14_email_with_tricky_parts", "An email or UPI ID with digits, underscores, hyphens and a country domain.", "{a} is where to send the document or the money.",
      [[("rahul_k92@gmail.com", EM)], [("support-help@irctc.co.in", EM)], [("9876.sharma@ybl", EM)], [("care@sbi.co.in", EM)], [("m.iyer_07@okhdfcbank", EM)]],
      ["banking", "government", "rail_bus_travel", "upi_payments"], "Every part is read in order; dot, underscore and hyphen are said."),
]
FACT_KIND = {RA: "range", EM: "upi", PH: "phone", MO: "amount", DT: "date"}
