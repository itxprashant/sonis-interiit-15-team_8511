"""dev-R contrast catalogue (DEVR_PLAN.md §3): surfaces whose correct reading is decided by context.

A *meaning* is one way a surface is used: what it is (shown to the writer), the cue a real agent would naturally give, a note
for the gold annotator (true for that reply), the decisions of the renderer plan it exercises, and code checks on the gold:

  fact     the official-fact kind when the meaning is a PS fact (planted as {F..}, value-checked); None = an "other" ({X..})
  value    the value fields the gold must carry (date day/month, time hour/minute, year, ID chars, money amount)
  expect   regex the PREFERRED reading must match (any script)
  avoid    regex NO reading may match (the other meaning's tell-tale words)

A *pairing* = (family, meaning a, meaning b, sampler): one sampled surface written into two replies, once per meaning. A
*single* = one meaning with its own sampler, used in the dense and core slices. Every family was written from Appendix B and
domain practice, never from our system's output. Values come from rng_for("devr", ...) streams only.
"""
import re

from .samplers import MONTHS

HI_FEM = r"(वीं|वी\b|पहली|दूसरी|तीसरी|चौथी|छठी|[a-z]vi\b|[a-z]veen\b|[a-z]vin\b|pehli|pahli|dusri|doosri|teesri|tisri|chauthi|chhathi)"
HI_MASC = r"(वाँ|वां|वें|पहला|पहले|दूसरा|दूसरे|तीसरा|तीसरे|चौथा|चौथे|छठा|छठे|[a-z]va\b|[a-z]vaan\b|[a-z]van\b|[a-z]ve\b|pehla|pahla|dusra|doosra|teesra|tisra|chautha|chhatha)"
DAYW = r"(तारीख|तारीक|tareekh|tarikh|तेदी|தேதி|ஆம்)"


def M(id, what, cue, note, decisions, fact=None, expect=None, avoid=None, pairs=("hi-en", "ta-en")):
    return {"id": id, "what": what, "cue": cue, "note": note, "decisions": decisions, "fact": fact, "expect": expect, "avoid": avoid, "pairs": pairs}


MEANINGS = {m["id"]: m for m in [
    # ------------------------------------------------------------------ K01  a/b
    M("bp", "a blood pressure reading", "a nurse or doctor reports it as BP", "{s} is a blood pressure reading: 'X by Y' or 'X over Y'",
      {"D1": "SCORE", "D9": "by"}, expect=r"\b(by|over)\b|बाय|ओवर|बटा|பை|ஓவர்", avoid=r"तारीख|தேதி|month|महीन"),
    M("address", "a house, plot or shop number in an address", "it follows House No. / Plot / Shop / Door No. in a delivery or survey address",
      "{s} is an address number: 'X by Y' or 'X slash Y'", {"D1": "ID", "D9": "by"},
      expect=r"\b(by|slash|stroke)\b|बाय|बटा|स्लैश|பை|ஸ்லாஷ்|ஸ்ட்ரோக்", avoid=r"तारीख|தேதி|\bover\b|out of"),
    M("date_dm", "a date written day/month", "the agent gives it as the day something happens (due, delivery, appointment)",
      "{s} is a date, Indian day/month order", {"D1": "DATE", "D6": "DMY"}, fact="date"),
    M("fraction", "a fraction of something (a share, a tablet, a tank)", "a share of property or a part of a dose",
      "{s} is a fraction: half, a third, three quarters ...", {"D1": "FRAC", "D9": "fraction"},
      expect=r"half|third|quarter|fifth|आधा|तिहाई|चौथाई|पौन|बटा|पांचव|पाँचव|அரை|கால்|முக்கால்|பங்கு|மூன்றில்|ஐந்தில்|நான்கில்",
      avoid=r"तारीख|தேதி|January|February|March|April|May|June|July|August|September|October|November|December"),
    M("cricket", "a cricket score, runs for wickets", "a fantasy-cricket or sports-pass support reply about a live match",
      "{s} is a cricket score: 'X for Y' / 'X par Y' / 'X-க்கு Y'", {"D1": "SCORE", "D9": "for"},
      expect=r"\bfor\b|\bpar\b|\bपर\b|विकेट|wicket|க்கு|விக்கெட்", avoid=r"तारीख|தேதி|\bby\b"),
    M("marks", "marks or a score out of a maximum", "exam marks, a quiz, a credit check or a rating the customer got",
      "{s} is a score out of a maximum: 'X out of Y'", {"D1": "SCORE", "D9": "out_of"},
      expect=r"out of|आउट ऑफ|में से|मे से|me se|க்கு|இல்|ல\b|அவுட் ஆஃப்", avoid=r"तारीख|தேதி|January|February|March|April|May|June|July|August|September|October|November|December"),
    # ------------------------------------------------------------------ K02  h.mm / h:mm
    M("clock", "a clock time", "something happens at that time (slot, departure, delivery); you may add baje / மணிக்கு / am-pm words yourself",
      "{s} is a clock time", {"D1": "TIME", "D7": "clock"}, fact="time"),
    M("decimal_amount", "an amount in lakh or rupees with a decimal point", "you write the word after it yourself: lakh, crore, rupees, rupaye or ரூபாய்",
      "{s} is an amount: the digits after the point are a decimal of the scale (lakh/crore) or paise", {"D1": "AMT", "D10": "decimal"},
      fact="amount_free", avoid=r"बजे|baje|मणि|மணி|o'clock|सवा|साढ़े|पौने"),
    M("duration", "a duration in hours and minutes", "how long something takes (a journey, a procedure, a video); you write ghante / hours / மணி நேரம் yourself",
      "{s} is a duration (hours:minutes), not a clock time", {"D1": "MEAS", "D7": "duration"},
      expect=r"hour|ghant|घंट|घण्ट|मिनट|minute|மணி நேர|நிமிட", avoid=r"\b(am|pm|a m|p m)\b|सुबह|शाम|காலை|மாலை"),
    # ------------------------------------------------------------------ K03  ordinals
    M("ord_fem", "an ordinal before a FEMININE Hindi noun", "write one of: kisht, kist, baar, class, sitting, payment ki kisht, dose (as 'khuraak'), meeting",
      "{s} qualifies a feminine Hindi noun: the Hindi ordinal is feminine (-vi, वीं)", {"D1": "ORD", "D4": "fem"},
      expect=HI_FEM + r"|\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|\w+th)\b",
      avoid=HI_MASC + r"|तारीख", pairs=("hi-en",)),
    M("ord_masc", "an ordinal before a MASCULINE Hindi noun", "write one of: floor, maala, din, saal, number (rank), round, mahina",
      "{s} qualifies a masculine Hindi noun: the Hindi ordinal is masculine (-va, वाँ / -ve, वें)", {"D1": "ORD", "D4": "masc"},
      expect=HI_MASC + r"|\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|\w+th)\b",
      avoid=HI_FEM + r"|तारीख", pairs=("hi-en",)),
    M("ord_ta", "a position: floor, rank, round, instalment", "a floor, a rank in a list, an attempt or an instalment number",
      "{s} is a position (Tamil -ஆவது / -வது), not a date", {"D1": "ORD", "D4": "ta_vathu"},
      expect=r"வது|\b(first|second|third|\w+th)\b", avoid=r"தேதி", pairs=("ta-en",)),
    M("ord_date", "the day of the month (a date)", "something is due or happens on that day; no month is written",
      "{s} is a date (day of the month)", {"D1": "DATE", "D4": "date_day"}, fact="date_day"),
    # ------------------------------------------------------------------ K04  bare four digits
    M("year", "a year", "the year something was founded, built, registered, bought or made, or a past event; it must be a believable year for that thing (an old year only for something old: estd., since, a heritage building)", "{s} is a year", {"D1": "DATE", "D3": "year"}, fact="year"),
    M("helpline", "a short helpline number to call or dial", "the customer must call or dial it (a national helpline)",
      "{s} is a phone number: read digit by digit or in pairs", {"D1": "ID", "D3": "digits"}, fact="phone_short"),
    M("count4", "a count of people, units or items", "a count that is naturally in the thousands for this business (never something one customer has thousands of)", "{s} is a count: one number",
      {"D1": "NUM", "D3": "number"}, expect=r"thousand|hundred|हज़ार|हजार|सौ|ஆயிர|நூ[றற]", avoid=None),
    # ------------------------------------------------------------------ K05  a-b
    M("range_count", "an approximate number of days, people or items", "you write the noun after it yourself (din, log, days, நாள்)",
      "{s} is a range of counts: 'X to Y' / 'X-Y' / 'X se Y'", {"D1": "RANGE", "D8": "count"}, fact="range",
      avoid=r"तारीख|தேதி|बजे|baje|மணி"),
    M("range_dates", "a range of dates in the current month", "something happens from the first day to the second (an event, an outage); you may write tareekh / தேதி yourself",
      "{s} is a range of dates (days of the month)", {"D1": "RANGE", "D8": "date"}, fact="range", avoid=r"बजे|baje|மணி\b|मणि"),
    M("range_time", "a range of clock hours", "opening hours or a time window; you may write baje / மணி / am-pm words yourself",
      "{s} is a range of clock times", {"D1": "RANGE", "D8": "time"}, fact="range", avoid=r"तारीख|தேதி|\bdays?\b|\bdin\b|दिन|நாள்"),
    # ------------------------------------------------------------------ K06  digit strings
    M("otp", "a one-time password or verification code", "the customer must enter or share (or never share) it",
      "{s} is a code: every digit is read", {"D1": "ID", "D3": "digits"}, fact="id"),
    M("pincode", "a postal PIN code", "part of a delivery or office address", "{s} is a PIN code: every digit is read", {"D1": "ID", "D3": "digits"}, fact="id"),
    M("count_big", "a large count without commas (votes, units, applicants, steps)", "how many of something, as a report or a dashboard writes it",
      "{s} is a count: one number with lakh / thousand", {"D1": "NUM", "D3": "number", "D10": "lakh"},
      expect=r"lakh|लाख|लाख|லட்ச|thousand|हज़ार|हजार|ஆயிர"),
    # ------------------------------------------------------------------ K07  k / L / m suffixes
    M("k_count", "a count in thousands (steps, followers, views, units)", "steps walked, followers, app downloads", "{s} is a count in thousands (five thousand steps)",
      {"D1": "NUM", "D12": "thousand"}, expect=r"thousand|हज़ार|हजार|ஆயிர", avoid=r"kilomet|किलोमीटर|கிலோமீட்டர்|rupee|रुपय|रुपए|ரூபாய்"),
    M("k_run", "a running race distance", "a marathon, fun run or fitness event", "{s} is a race distance in kilometres ('five K' or 'five kilometre')",
      {"D1": "MEAS", "D12": "km"}, expect=r"kilomet|किलोमीटर|கிலோமீட்டர்|\bk\b|\bके\b|கே", avoid=r"thousand|हज़ार|हजार|ஆயிர"),
    M("L_lakh", "an amount in lakh rupees", "a loan, a salary, a price or a cover amount", "{s} is an amount in lakh rupees",
      {"D1": "AMT", "D10": "lakh"}, expect=r"lakh|लाख|லட்ச|\blac\b", avoid=r"lit|लीटर|லிட்டர்"),
    M("L_litre", "a volume in litres", "water, milk, fuel, an engine or a tank", "{s} is a volume in litres",
      {"D1": "MEAS", "D12": "litre"}, expect=r"lit|लीटर|லிட்டர்", avoid=r"lakh|लाख|லட்ச"),
    M("m_min", "a time in minutes", "the rider or technician will arrive, or a wait", "{s} is a number of minutes", {"D1": "MEAS", "D12": "minute"},
      expect=r"minute|मिनट|நிமிட", avoid=r"met|मीटर|மீட்டர்|million|मिलियन"),
    M("m_metre", "a distance in metres", "how far a shop, gate, pole or ATM is", "{s} is a distance in metres", {"D1": "MEAS", "D12": "metre"},
      expect=r"met|मीटर|மீட்டர்", avoid=r"minute|मिनट|நிமிட|million|मिलियन"),
    M("m_million", "a count in millions (views, users, downloads)", "an investment or market figure an agent quotes to a customer (a fund's 5m units, a scheme's beneficiaries)", "{s} is a count in millions",
      {"D1": "NUM", "D10": "million"}, expect=r"million|मिलियन|மில்லியன்", avoid=r"met|मीटर|மீட்டர்|minute|मिनट|நிமிட"),
    # ------------------------------------------------------------------ K09  abbreviations with two meanings
    M("ab_doctor", "a title before a doctor's name", "a doctor's name follows it", "{s} = Doctor", {"D13": "expand"},
      expect=r"doctor|डॉक्टर|डाक्टर|டாக்டர்|மருத்துவர்", avoid=r"drive|ड्राइव|debit|डेबिट"),
    M("ab_drive", "part of a street name", "write it right after a road name, in a full address: Marine Dr., Lake View Dr., Palm Grove Dr. (pick one)", "{s} = Drive", {"D13": "expand"},
      expect=r"drive|ड्राइव|டிரைவ்|ட்ரைவ்", avoid=r"doctor|डॉक्टर|டாக்டர்"),
    M("ab_debit", "the debit mark after an amount in a statement", "an account statement line or passbook entry", "{s} after the amount = debit",
      {"D13": "expand", "D11": "suffix"}, expect=r"debit|डेबिट|டெபிட்|பற்று", avoid=r"doctor|डॉक्टर|டாக்டர்"),
    M("ab_saint", "a saint's name in an institution", "write it right before a saint's name, as the name of a school, college or hospital: St. Xavier's, St. Joseph's, St. Mary's, St. Stephen's (pick one)", "{s} = Saint", {"D13": "expand"},
      expect=r"saint|संत|सेंट|செயின்ட்|புனித", avoid=r"street|स्ट्रीट|ஸ்ட்ரீட்|தெரு"),
    M("ab_street", "part of a street address", "write it right after a street name, in a full address: Park St., Sudder St., Napier St., Church St. (pick one)", "{s} = Street", {"D13": "expand"},
      expect=r"street|स्ट्रीट|ஸ்ட்ரீட்|தெரு", avoid=r"saint|संत|सेंट|செயின்ட்"),
    M("ab_minutes", "minutes, after a number word or a count", "how long a wait or a call takes", "{s} = minutes", {"D13": "expand"},
      expect=r"minute|मिनट|நிமிட", avoid=r"minimum|मिनिमम|न्यूनतम|குறைந்தபட்ச"),
    M("ab_minimum", "minimum, before an amount or a count", "a minimum balance, order value or limit", "{s} = minimum", {"D13": "expand"},
      expect=r"minimum|मिनिमम|न्यूनतम|कम से कम|குறைந்தபட்ச|மினிமம்", avoid=r"minute|मिनट|நிமிட"),
    M("ab_dated", "'dated', before a date on a letter, cheque or order", "a letter, cheque or order reference with its date", "{s} = dated",
      {"D13": "expand"}, expect=r"dated|दिनांक|दिनांकित|டேட்டட்|தேதியிட்ட|தேதி", avoid=r"district|ज़िला|जिला|மாவட்ட"),
    M("ab_district", "'district', after a place name in an address", "a village or town address with its district", "{s} = district",
      {"D13": "expand"}, expect=r"district|ज़िला|जिला|डिस्ट्रिक्ट|மாவட்ட|டிஸ்ட்ரிக்ட்", avoid=r"dated|दिनांक"),
    M("ab_cc_card", "credit card", "a bank or card product reply", "{s} = credit card", {"D13": "expand_or_letters"},
      expect=r"credit card|क्रेडिट कार्ड|கிரெடிட் கார்டு|\bC C\b|सी सी|சி சி", avoid=r"chair car|चेयर कार|சேர் கார்"),
    M("ab_cc_chair", "the chair-car class of a train", "a train ticket or seat reply", "{s} = chair car", {"D13": "expand_or_letters"},
      expect=r"chair car|चेयर कार|சேர் கார்|\bC C\b|सी सी|சி சி", avoid=r"credit|क्रेडिट|கிரெடிட்"),
]}

FAMILY_OF = {}
for fam, keys in {"K01_slash": ["bp", "address", "date_dm", "fraction", "cricket", "marks"],
                  "K02_clock_decimal": ["clock", "decimal_amount", "duration"],
                  "K03_ordinal": ["ord_fem", "ord_masc", "ord_ta", "ord_date"],
                  "K04_four_digits": ["year", "helpline", "count4"],
                  "K05_dash": ["range_count", "range_dates", "range_time"],
                  "K06_digit_string": ["otp", "pincode", "count_big"],
                  "K07_suffix": ["k_count", "k_run", "L_lakh", "L_litre", "m_min", "m_metre", "m_million"],
                  "K09_abbreviation": ["ab_doctor", "ab_drive", "ab_debit", "ab_saint", "ab_street", "ab_minutes", "ab_minimum",
                                       "ab_dated", "ab_district", "ab_cc_card", "ab_cc_chair"]}.items():
    for k in keys: FAMILY_OF[k] = fam


def _sfx(n):
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


# ------------------------------------------------------------------------------------------------------------ samplers
# each returns (surface, {meaning: value fields the gold must carry})
def s_bp(r):
    return f"{r.randint(104, 168)}/{r.randint(64, 102)}", {}


def s_date_frac(r):
    a, b = r.choice([(1, 2), (1, 3), (2, 3), (1, 4), (3, 4), (2, 5), (3, 5), (4, 5), (1, 5), (3, 8), (5, 8), (1, 8)])
    return f"{a}/{b}", {"date_dm": {"day": a, "month": b}}


def s_cricket_addr(r):
    return f"{r.randint(118, 312)}/{r.randint(2, 9)}", {}


def s_marks_date(r):
    b = r.choice([10, 11, 12]); a = r.randint(4, b - 1)
    return f"{a}/{b}", {"date_dm": {"day": a, "month": b}}


def s_clock_amount(r):
    h, m = r.randint(1, 11), r.choice([15, 30, 45, 5, 20, 40, 50])
    return f"{h}.{m:02d}", {"clock": {"hour": h, "minute": m}, "decimal_amount": {"amount": f"{h}.{m:02d}"}}


def s_clock_duration(r):
    h, m = r.randint(1, 4), r.choice([15, 30, 45, 20, 10])
    return f"{h}:{m:02d}", {"clock": {"hour": h, "minute": m}}


def s_ordinal(lo, hi):
    def f(r):
        n = r.randint(lo, hi)
        return f"{n}{_sfx(n)}", {"ord_date": {"day": n}}
    return f


def s_year_helpline(r):
    n = r.choice([1930, 1912, 1915, 1947, 1950, 1906, 1916, 1963, 1964, 1991, 1975, 1984])
    return str(n), {"year": {"year": n}, "helpline": {"chars": str(n)}}


def s_year_count(r):
    n = r.choice([r.randint(1985, 2026), r.randint(1985, 2026), r.randint(1900, 1999)])
    return str(n), {"year": {"year": n}}


def s_count_helpline(r):
    n = r.choice([1930, 1912, 1915, 1947, 1950, 1906, 1916, 1800, 1033, 1098, 1077, 1064])
    return str(n), {"helpline": {"chars": str(n)}}


def s_range(lo, hi, gap=(1, 3)):
    def f(r):
        a = r.randint(lo, hi); b = a + r.randint(*gap)
        return f"{a}-{b}", {"range_dates": {"frm": a, "to": b}, "range_time": {"frm": a, "to": b}, "range_count": {"frm": a, "to": b}}
    return f


def s_six_digits(r):
    s = str(r.randint(1, 9)) + "".join(str(r.randint(0, 9)) for _ in range(5))
    return s, {"otp": {"chars": s}, "pincode": {"chars": s}}


def s_pincode(r):
    s = str(r.choice([1, 2, 3, 4, 5, 6, 7, 8])) + "".join(str(r.randint(0, 9)) for _ in range(5))
    return s, {"pincode": {"chars": s}}


def s_k(r):
    return f"{r.choice([3, 5, 10, 21])}k", {}


def s_L(r):
    return r.choice(["{n}L", "{n} L"]).format(n=r.choice([1, 2, 3, 5, 10, 15, 20, 1.5, 2.5])), {}


def s_m(r):
    return f"{r.choice([2, 3, 5, 8, 10, 15, 20, 40, 50, 100, 200, 500])}m", {}


def s_m_small(r):
    return f"{r.choice([5, 8, 10, 12, 15, 20, 25, 30, 40])}m", {}


def s_fixed(*surfaces):
    return lambda r: (r.choice(surfaces), {})


PAIRINGS = [   # (meaning a, meaning b, sampler); a meaning missing from a language pair is skipped there
    ("bp", "address", s_bp), ("date_dm", "fraction", s_date_frac), ("cricket", "address", s_cricket_addr),
    ("marks", "date_dm", s_marks_date),
    ("clock", "decimal_amount", s_clock_amount), ("clock", "duration", s_clock_duration),
    ("ord_fem", "ord_masc", s_ordinal(2, 12)), ("ord_masc", "ord_date", s_ordinal(2, 28)), ("ord_fem", "ord_date", s_ordinal(2, 28)),
    ("ord_ta", "ord_date", s_ordinal(2, 28)),
    ("year", "helpline", s_year_helpline), ("year", "count4", s_year_count), ("count4", "helpline", s_count_helpline),
    ("range_count", "range_dates", s_range(3, 24)), ("range_time", "range_count", s_range(7, 9, (2, 3))),
    ("range_time", "range_dates", s_range(7, 9, (1, 3))),
    ("otp", "count_big", s_six_digits), ("pincode", "count_big", s_pincode),
    ("k_count", "k_run", s_k), ("L_lakh", "L_litre", s_L), ("m_min", "m_metre", s_m_small), ("m_metre", "m_min", s_m_small),
    ("ab_doctor", "ab_drive", s_fixed("Dr.")), ("ab_doctor", "ab_debit", s_fixed("Dr")), ("ab_saint", "ab_street", s_fixed("St.")),
    ("ab_minutes", "ab_minimum", s_fixed("min")), ("ab_dated", "ab_district", s_fixed("Dt.")), ("ab_cc_card", "ab_cc_chair", s_fixed("CC")),
]


# ------------------------------------------------------------------------------------------------------------ singles
# hard items that are not paired: long-tail formats and decisions that interact. (id, family, sampler, what, note,
# decisions, fact, expect, avoid, pairs). Used in dense / core.
def S(id, family, sampler, what, note, decisions, fact=None, expect=None, avoid=None, pairs=("hi-en", "ta-en")):
    return {"id": id, "family": family, "sampler": sampler, "what": what, "cue": "", "note": note, "decisions": decisions, "fact": fact, "expect": expect,
                "avoid": avoid, "pairs": pairs}


def _ta_end(r):
    return r.choice(["-க்கு", "-ல", "-இல்", "-ஓட", "-க்குள்ள", "-லிருந்து"])


def s_ta_glued(r):
    k = r.choice(["money", "time", "phone", "year", "date"])
    if k == "money":
        v = r.choice([499, 1250, 2999, 15000, 48500, 125000]); s = f"₹{v:,}" if v < 100000 else "₹1,25,000"
        return s + _ta_end(r), {"amount": str(v)}
    if k == "time":
        h, m = r.randint(1, 11), r.choice([15, 30, 45, 0]); return f"{h}.{m:02d}" + r.choice([" PM", " AM", ""]) + "-க்கு", {"hour": h, "minute": m}
    if k == "phone":
        n = str(r.choice([6, 7, 8, 9])) + "".join(str(r.randint(0, 9)) for _ in range(9)); return f"{n[:5]}-{n[5:]}" + r.choice(["-க்கு", "-ல", "-ஐ"]), {"chars": n}
    if k == "year":
        y = r.randint(2019, 2027); return f"{y}" + r.choice(["-ல", "-ஆம் ஆண்டு", "-இல்"]), {"year": y}
    d, mo = r.randint(1, 28), r.randint(1, 12); return f"{d:02d}/{mo:02d}" + r.choice(["-க்குள்ள", "-அன்று", "-ல"]), {"day": d, "month": mo}


def s_foreign(r):
    return r.choice([(f"${r.randint(2, 99)},{r.randint(100, 999)}", "USD"), (f"AED {r.randint(150, 4800)}", "AED"),
                     (f"€{r.randint(12, 480)}.{r.choice([50, 99, 25])}", "EUR"), (f"£{r.randint(15, 900)}", "GBP"),
                     (f"SGD {r.randint(20, 900)}", "SGD"), (f"USD {r.choice([1.2, 2.5, 4.8])} mn", "USD"),
                     (f"¥{r.randint(2, 90)},{r.randint(100, 999)}", "JPY")])[0], {}


def s_paise(r):
    return r.choice([f"Rs. 0.{r.choice([50, 75, 25])}", f"₹{r.randint(1, 9)},{r.randint(10, 99)},{r.randint(100, 999)}.{r.randint(10, 99)}",
                     f"₹{r.randint(10, 999)}.{r.randint(10, 99)}", f"₹{r.randint(1, 99)},{r.randint(100, 999)}.{r.choice([50, 99, 40])}"]), {}


def s_date_fmt(r):
    d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(2025, 2027)
    return r.choice([f"{d:02d}.{m:02d}.{y % 100:02d}", f"{y}-{m:02d}-{d:02d}", f"{d}-{MONTHS[m - 1]}-{y % 100:02d}",
                     f"{MONTHS[m - 1]} {d}{_sfx(d)}", f"{d}{_sfx(d)} {MONTHS[m - 1]} '{y % 100:02d}", f"{d:02d}{MONTHS[m - 1].upper()}{y % 100:02d}"]), \
        {"day": d, "month": m}


def s_weekday(r):
    return r.choice(["Mon-Fri", "Mon-Sat", "Tue-Sun", "2nd & 4th Sat", "every 3rd Sun", "Sat-Sun", "1st & 3rd Mon", "Mon, Wed & Fri"]), {}


def s_time_conv(r):
    h, m = r.randint(1, 12), r.choice([15, 45, 30, 45, 15])
    return r.choice([f"{(h % 12) + 12:02d}{m:02d} hrs", f"{h}:{m:02d} {r.choice(['AM', 'PM', 'am', 'pm'])}", f"{h}:{m:02d}{r.choice(['am', 'pm'])}",
                     f"00:{m:02d}", f"12:{m:02d} AM", f"{(h % 12) + 12}:{m:02d} IST"]), {}


def s_symbol(r):
    return r.choice(["18+", "~₹2,500", ">₹50,000", "<2 hrs", "±2%", "@ 8.75% p.a.", "#4 in queue", "60+", "₹999/-", "Sir/Madam", "₹45/kg",
                     "₹120/hr", "3+1", "24x7", "2 x ₹500", "10x", "3x4 ft", "w/o"]), {}


def _by_dom(r, dom, table):
    """table: [(domains or None, thunk)]; a surface that is real in this domain"""
    ok = [f for ds, f in table if ds is None or dom is None or dom in ds] or [f for _, f in table]
    return r.choice(ok)()


def s_unit(r, pair=None, dom=None):
    return _by_dom(r, dom, [
        (["vehicle_services", "logistics", "insurance"], lambda: f"{r.randint(60, 140)} kmph"),
        (["real_estate"], lambda: f"{r.randint(450, 2400)} sq.ft"), (["real_estate", "loans"], lambda: f"{r.randint(1, 4)} BHK"),
        (["ecommerce"], lambda: f"{r.choice([5000, 6000, 4500])} mAh"), (["ecommerce"], lambda: f"{r.choice([4, 8, 12])} GB RAM"),
        (["healthcare", "pharmacy_delivery"], lambda: f"{r.randint(70, 340)} mg/dL"),
        (["healthcare", "insurance"], lambda: f"HbA1c {r.choice([6.4, 7.2, 8.1, 5.9])}%"),
        (["healthcare"], lambda: f"{r.randint(37, 39)}.{r.randint(1, 9)}°C"), (["utilities"], lambda: f"{r.randint(120, 480)} kWh"),
        (["logistics", "ecommerce", "agri_mandi", "healthcare"], lambda: f"{r.randint(12, 48)} kg"),
        (["vehicle_services", "insurance"], lambda: f"{r.choice([100, 125, 150, 350])} cc"), (["agri_mandi"], lambda: f"{r.randint(2, 20)} qtl")]), {}


def s_sports(r):
    return r.choice([f"{r.randint(20, 140)}*", f"{r.randint(10, 19)}.{r.randint(1, 5)} overs", f"{r.randint(0, 4)}-{r.randint(0, 4)}",
                     f"{r.randint(3, 5)}.{r.randint(1, 9)}/5", f"{r.randint(5, 9)}.{r.randint(0, 9)}/10"]), {}


def s_finance(r, pair=None, dom=None):
    y = r.randint(2024, 2026)
    return _by_dom(r, dom, [
        (["markets_investing"], lambda: f"Q{r.randint(1, 4)} FY{r.randint(25, 27)}"), (["hr_payroll", "banking", "loans"], lambda: f"FY {y}-{(y + 1) % 100}"),
        (["markets_investing"], lambda: f"-{r.randint(1, 4)}.{r.randint(1, 9)}%"), (["markets_investing", "hr_payroll"], lambda: f"+{r.randint(1, 9)}.{r.randint(1, 9)}%"),
        (["markets_investing"], lambda: f"1:{r.randint(1, 5)} bonus"), (["markets_investing"], lambda: f"NAV ₹{r.randint(12, 480)}.{r.randint(1000, 9999)}"),
        (["banking", "loans"], lambda: f"{r.randint(6, 9)}.{r.choice([25, 5, 75, 1])}% p.a.")]), {}


def s_codes(r, pair=None, dom=None):
    up = "ABCDEFGHJKLMNPRSTUVWXYZ"
    return _by_dom(r, dom, [
        (["legal"], lambda: f"Section {r.randint(100, 499)}{r.choice(up)}"), (["rail_bus_travel"], lambda: f"coach {r.choice('BSAH')}{r.randint(1, 12)}"),
        (["rail_bus_travel", "air_travel"], lambda: f"seat {r.randint(1, 72)}{r.choice('ABCDEF')}"), (["air_travel"], lambda: f"gate {r.randint(1, 40)}{r.choice('AB')}"),
        (["rail_bus_travel"], lambda: f"bus {r.randint(5, 570)}{r.choice(up)}"),
        (["real_estate", "logistics"], lambda: f"H.No. {r.randint(1, 9)}-{r.randint(1, 9)}-{r.randint(100, 999)}"),
        (["real_estate", "logistics"], lambda: f"B-{r.randint(101, 1204)}"), (["real_estate", "legal"], lambda: f"Block {r.choice('ABCDE')}-{r.randint(1, 12)}"),
        (["telecom"], lambda: f"v{r.randint(2, 14)}.{r.randint(0, 9)}.{r.randint(0, 20)}"),
        (["vehicle_services"], lambda: f"{r.randint(21, 26)} BH {r.randint(1000, 9999)} {r.choice(up)}{r.choice(up)}")]), {}


def s_letters_word(r):
    return r.choice(["NEET", "UPI", "SIP", "AIIMS", "ISRO", "NACH", "KYC", "GSTIN", "EMI", "ECS", "NEFT", "IMPS", "TDS", "UAN", "EPFO", "CIBIL",
                     "NOC", "RTO", "NHAI", "LPG", "CNG", "UPSC", "SEBI", "NPCI", "BBPS"]), {}


def s_correction(r, pair="hi-en", dom=None):
    """a self-correction to a nearby value, as a speaking agent makes it"""
    no = "nahi nahi" if pair == "hi-en" else r.choice(["இல்ல இல்ல", "sorry"])
    a, h, d, l = r.randint(2, 9), r.randint(2, 10), r.randint(10, 26), r.randint(2, 9)
    return r.choice([f"₹{a},{r.randint(1, 8)}00, sorry, ₹{a},{r.randint(1, 8)}50",
                     f"{d}th, I mean {d + r.choice([1, 2])}th", f"{h}:30, {no}, {h}:45",
                     f"{l} lakh... {l}.5 lakh"]), {}


SINGLES = [
    S("ta_glued", "K10_tamil_endings", s_ta_glued, "an amount, time, phone, year or date with a Tamil case ending glued on",
      "{s}: the Tamil ending stays after the reading, joined in the natural form (ஐநூறு ரூபாய்க்கு, பத்தரை மணிக்கு)", {"D5": "carry"}, pairs=("ta-en",)),
    S("foreign", "K11_currency", s_foreign, "an amount in a foreign currency", "{s}: currency word in full (dollars, dirhams, euros, pounds)", {"D11": "foreign"}),
    S("paise", "K11_currency", s_paise, "an exact amount with paise", "{s}: rupees and paise, or 'point' decimals", {"D10": "paise", "D11": "inr"}),
    S("date_fmt", "K12_dates", s_date_fmt, "a date in this written format", "{s}: a date (day-month order where it is numeric)", {"D6": "format"}),
    S("weekday", "K12_dates", s_weekday, "days of the week the service runs", "{s}: weekday names in full; ranges 'to' / 'se' / 'முதல் ... வரை'", {"D8": "weekday"}),
    S("time_conv", "K13_times", s_time_conv, "a clock time in this written convention", "{s}: a clock time (24-hour may stay 24-hour)", {"D7": "convention"}),
    S("symbol", "K14_symbols", s_symbol, "a value with a symbol that must be said as words", "{s}: every symbol said as words (plus, around, more than, at the rate of, per, by, into)", {"D14": "words"}),
    S("unit", "K15_units", s_unit, "a measurement with a unit", "{s}: the unit said in full", {"D12": "unit"}),
    S("sports", "K16_sports", s_sports, "a cricket or match statistic", "{s}: 27* = 'twenty seven not out'; 18.4 overs = 'eighteen point four overs'; 4.5/5 = 'four point five out of five'", {"D9": "sports"}),
    S("finance", "K17_finance", s_finance, "a finance term with a number", "{s}: Q3 FY25 = 'Q three F Y twenty five'; -1.8% = 'minus one point eight percent'; 1:2 = 'one is to two'", {"D14": "finance"}),
    S("codes", "K18_codes", s_codes, "a code read as a number or by its parts", "{s}: Section 498A = 'four ninety eight A'; seat 23A = 'twenty three A'; v4.2.1 = 'version four point two point one'", {"D3": "as_number"}),
    S("letters_word", "K19_acronym", s_letters_word, "an acronym", "{s}: read letter by letter unless people say it as a word (NEET, ISRO, SEBI, AIIMS, CIBIL, NACH are words)", {"D13": "letters_or_word"}),
    S("correction", "K20_correction", s_correction, "the agent corrects a value it just said", "{s}: both values are read, in order", {"D1": "both"}),
]
SINGLE_BY_ID = {s["id"]: s for s in SINGLES}


def meaning(key):
    m = MEANINGS.get(key) or SINGLE_BY_ID[key]
    return m


def pairings_for(pair):
    return [(a, b, f) for a, b, f in PAIRINGS if pair in MEANINGS[a]["pairs"] and pair in MEANINGS[b]["pairs"]]


def singles_for(pair):
    return [s for s in SINGLES if pair in s["pairs"]]


def family_options(key):
    """the meanings a blind reader chooses between for a planted span of meaning `key` (its family), or [] for a single"""
    fam = FAMILY_OF.get(key)
    return [k for k, f in FAMILY_OF.items() if f == fam] if fam else []


def check_reading(m, surface, span):
    """-> problems with the gold span of a planted meaning (expect / avoid regexes on preferred and readings)"""
    out, pref, rd = [], span.get("preferred") or "", span.get("readings") or []
    if m.get("expect") and not re.search(m["expect"], pref, re.IGNORECASE):
        out.append(f'"{surface}" here is {m["what"]}; its preferred reading "{pref}" does not say it that way ({m["note"].format(s=surface)})')
    if m.get("avoid"):
        bad = [x for x in rd if re.search(m["avoid"], x, re.IGNORECASE)]
        if bad: out.append(f'"{surface}" here is {m["what"]}: remove the readings that treat it as something else: {bad[:3]}')
    return out


def check_value(m, surface, span, want):
    """-> problems when the gold value of a planted fact disagrees with the sampled value fields"""
    if not want: return []
    v = span.get("value") or {}
    if span.get("cls") == "RANGE":
        def num(x):
            if isinstance(x, dict):
                for k in ("day", "hour", "amount", "value", "count", "number"):
                    if x.get(k) is not None: return x[k]
            return x
        got = {"frm": num(v.get("from")), "to": num(v.get("to"))}
    else:
        got = v
    def same(k, g, w):
        if k == "hour" and isinstance(g, int): return g % 12 == int(w) % 12
        try: return float(str(g).replace(",", "")) == float(w)
        except (TypeError, ValueError): return str(g).strip().upper() == str(w).strip().upper()
    bad = [k for k, w in want.items() if not same(k, got.get(k), w)]
    if bad: return [f'"{surface}" here is {m["what"]}: its value must have ' + ", ".join(f'{k} = {want[k]}' for k in bad) + f' (got {got})']
    return []
