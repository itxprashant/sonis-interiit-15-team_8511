"""The seed words of questionnaire round 13 (docs/plans/rules_decoupling.md section 5.2): English words written as general
vocabulary of each domain, never taken from an eval, dev-R or training row. A seed is only the prompt's English word; the answer
is the language's own word, so the same list serves every language. Each family names the rule-book lexicon its decided
rows land in (``Fam.lexicons``: lexicon, file, row value), the way ``cues.write`` turns them into ``rules/<code>/*.star``.

    FAMILIES           the KB families (a batch of seeds per prompt, answers in script and Latin)
    FUNCTION_LISTS     the KL prompts (free-recall lists of function words)
    TITLES, SYMBOLS, LETTERS, UNITS11, CURRENCIES11, ABBREVIATIONS, CODE_FORMS    the other question families
"""
from __future__ import annotations

import string
from dataclasses import dataclass

BATCH = 12                   # seeds per KB prompt (10 to 15)


@dataclass(frozen=True)
class Fam:
    key: str                 # the family
    what: str                # the domain, as the prompt says it
    seeds: tuple
    lexicons: tuple          # ((lexicon, file, value), ...) a row lands in each; value None = a list lexicon, else a dict row value
    kind: str = "word"       # word | phrase (a row may have a space) | ending (a case ending glued to a number: no stem)
    note: str = ""           # one more line for the prompt
    value_by_seed: bool = False   # the row's value comes from ``VALUE_BY_SEED[key][seed]`` (word_number: {"n": 1})

    def batches(self):
        s = list(self.seeds)
        n = max(1, -(-len(s) // BATCH))
        size = -(-len(s) // n)               # even batches, none above BATCH
        return [s[i:i + size] for i in range(0, len(s), size)]


def W(*xs):
    return tuple(xs)


FAMILIES = [
    # ------------------------------------------------------------------------------------------ planner cue families (P01-P14)
    Fam("address", "an address or a delivery (a street, a house, a locality)",
        W("address", "street", "road", "lane", "house", "apartment", "building", "floor", "block", "sector", "colony", "locality",
          "village", "town", "city", "district", "landmark", "near", "opposite", "pin code", "post office", "delivery", "courier",
          "parcel", "shipment", "residence", "plot", "layout"), (("cue_address", "planner", None),)),
    Fam("bank", "a bank account, a payment or a statement",
        W("bank", "account", "balance", "amount", "payment", "transaction", "deposit", "withdrawal", "credit", "debit", "cheque",
          "passbook", "statement", "refund", "charge", "fee", "wallet", "transfer", "loan", "interest", "instalment", "receipt",
          "paid", "deducted"), (("cue_bank", "planner", None),)),
    Fam("medical", "a doctor, a hospital or a medical visit",
        W("doctor", "hospital", "clinic", "patient", "appointment", "consultation", "treatment", "prescription", "surgery",
          "dentist", "specialist", "check-up", "diagnosis", "nurse", "ward", "pharmacy"), (("cue_medical", "planner", None),)),
    Fam("train", "a train journey or a ticket",
        W("train", "railway", "station", "platform", "coach", "berth", "seat", "ticket", "journey", "sleeper", "express", "reservation",
          "boarding", "departure", "arrival", "waiting list", "fare", "compartment"), (("cue_train", "planner", None),)),
    Fam("run", "running, cycling or a race",
        W("run", "running", "race", "marathon", "jog", "jogging", "cycling", "cycle ride", "fitness", "challenge", "training", "event"),
        (("cue_run", "planner", None),)),
    Fam("ledger", "a ledger or an account statement's columns",
        W("ledger", "entry", "entries", "credited", "debited", "balance", "narration", "passbook", "statement", "transaction",
          "transactions", "credit", "debit", "mini statement"), (("cue_ledger", "planner", None),)),
    Fam("ledger_slot", "a word written right next to a debit or credit mark in a statement line",
        W("amount", "balance", "entry", "marked", "written", "credit", "debit"), (("cue_ledger_slot", "planner", None),)),
    Fam("product", "a product that is bought or launched (a phone, a car, a laptop)",
        W("phone", "mobile", "car", "bike", "scooter", "laptop", "tablet", "television", "camera", "watch", "headphones", "printer",
          "router", "vehicle", "aeroplane", "software", "update", "model", "version", "launch", "bought", "ordered"),
        (("cue_product", "planner", None),)),
    Fam("count_noun", "things counted in ones (tablets, bottles, pieces)",
        W("tablet", "tablets", "capsule", "capsules", "pill", "bottle", "bottles", "strip", "dose", "pieces", "units", "packets"),
        (("cue_count_noun", "planner", None),)),
    Fam("label_word", "a word that is followed by its own number (a label: Gate 12, Section 21)",
        W("number", "article", "chapter", "class", "clause", "coach", "flat", "floor", "gate", "grade", "level", "match", "page",
          "part", "phase", "platform", "plot", "room", "round", "rule", "section", "seat", "tower", "ward"),
        (("cue_label_word", "planner", None),)),
    Fam("district_noun", "an office or body named after a district",
        W("collector", "collectorate", "court", "police", "office", "headquarters", "administration", "magistrate", "board",
          "market", "hospital", "level"), (("cue_district_noun", "planner", None),)),
    Fam("doc_noun", "an official document or letter",
        W("document", "letter", "notice", "order", "certificate", "agreement", "application", "bill", "invoice", "receipt", "form",
          "report", "memo", "circular", "deed", "affidavit", "challan", "voucher"), (("cue_doc_noun", "planner", None),)),
    Fam("institution", "a school or an institution that is named after a person",
        W("school", "college", "university", "institute", "academy", "church", "convent", "cathedral", "hospital"),
        (("cue_institution", "planner", None),)),
    Fam("steps", "a number of things people do or count online (steps, followers, views)",
        W("step", "steps", "followers", "likes", "views", "downloads", "subscribers", "users", "players", "participants"),
        (("cue_steps", "planner", None),)),
    Fam("medicine", "the form of a medicine (a tablet, a syrup, an injection)",
        W("tablet", "capsule", "syrup", "injection", "ointment", "drops", "cream"), (("cue_medicine", "planner", None),)),
    Fam("minimum_noun", "a thing that can have a minimum or a limit (a minimum balance, a minimum age)",
        W("age", "amount", "balance", "charge", "deposit", "fare", "limit", "marks", "order", "payment", "purchase", "quantity",
          "recharge", "requirement", "salary", "score", "size", "stock", "temperature", "ticket", "time", "value"),
        (("cue_minimum_noun", "planner", None),)),
    Fam("money_word", "the word for rupees written before or after an amount",
        W("rupee", "rupees", "rs", "rupee amount"), (("cue_money_word", "planner", None),)),
    Fam("unit_after_number", "a word that stands right after a number and names what is counted or measured",
        W("percent", "thousand", "lakh", "crore", "million", "billion", "kilometre", "kilogram", "gram", "litre", "metre", "rupee",
          "dollar", "times", "degree", "megabyte"), (("cue_unit_after_number", "planner", None),)),
    Fam("clock_word", "the word that follows the hour of a clock time (like o'clock) or its am / pm",
        W("o'clock", "am", "pm", "sharp"), (("cue_clock_word", "planner", None),)),
    Fam("number_word", "a small number written as a word (as in 'five days')",
        W("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "fifteen", "twenty", "thirty", "forty",
          "fifty", "sixty"), (("cue_number_word", "planner", None),)),
    # ------------------------------------------------------------------------------------------ P16-P19, P23
    Fam("time", "a word that tells the time of day or says when something happens",
        W("time", "timing", "timings", "morning", "afternoon", "evening", "night", "noon", "midnight", "sharp", "early", "late",
          "today", "tomorrow", "hours", "clock", "schedule", "slot"), (("cue_time", "planner", None),)),
    Fam("head_count", "a noun for people or things that are counted in thousands (people, members, voters)",
        W("people", "person", "persons", "members", "member", "voters", "students", "passengers", "families", "customers", "patients",
          "employees", "farmers", "workers", "users", "visitors", "villagers", "participants", "households", "attendees", "votes",
          "items", "vehicles", "seats", "cases", "lives", "devotees", "pilgrims", "children", "women", "men"),
        (("cue_head_count", "planner", None),)),
    Fam("total", "a word that says a number is a total",
        W("total", "overall", "in all", "grand total", "altogether", "sum"), (("cue_total", "planner", None),)),
    Fam("id", "a word that is followed by an identifying number (an order number, an OTP)",
        W("order", "otp", "pin", "booking", "ticket", "policy", "claim", "token", "id", "number", "account", "card", "case", "code",
          "complaint", "invoice", "bill", "coupon", "voucher", "consignment", "tracking", "transaction", "reference",
          "registration", "roll", "receipt", "pnr", "aadhaar", "pan", "passport", "licence", "membership", "customer", "application"),
        (("cue_id", "planner", None),)),
    Fam("duration", "a word that says how long something takes or how long one waits (verb forms included)",
        W("wait", "waiting", "takes", "will take", "taking", "delay", "delayed", "duration", "total time", "within", "for how long",
          "it will be over in", "lasts", "remaining"), (("cue_duration", "planner", None),), kind="phrase"),
    # ------------------------------------------------------------------------------------------ hours and minutes (P12, P25)
    Fam("hour", "the word for hours after a length of time or a clock-shaped number (2:30 hours, 1:10 hour)",
        W("hours", "hour", "hrs", "hr", "hours (with a case ending glued on, as in 'for 2:30 hours' or 'within 2 hours')",
          "hour (two-word forms such as 'hour time' where the language says them)"),
        (("duration_hour", "planner", {"lang": "<code>"}), ("hours_word_cs", "planner", None), ("hour_after", "words", None)),
        kind="phrase", note="Give every written form: one word, two words, and forms with an ending."),
    Fam("minute", "the word for minutes after a length of time (1:10 hours, 12:05 mins)",
        W("minutes", "minute", "mins", "min", "minutes (with a case ending glued on)"), (("duration_minute", "planner", None),),
        kind="phrase", note="Give every written form: one word, two words, and forms with an ending."),
    Fam("range_closed_by", "a word right after a range that already closes it (between 2 and 5 pm, during 9 to 11, within 3 to 5 days)",
        W("between", "during", "within", "over", "throughout", "throughout the"), (("range_closed_by", "words", None),)),
    Fam("after_unit_stop", "a word right after a clock-shaped number that shows it is a clock time (at 2:30 hrs, by 6:15 hrs)",
        W("at", "by", "until", "till", "onwards", "to", "from"), (("after_unit_stop", "planner", None),)),
    Fam("ending_at", "a case ending glued to a number to mean 'at' or 'to' (the ending in '2:30hrs-ku', '500-ko')",
        W("at (as an ending)", "to (as an ending)", "for (as an ending)"), (("ending_at_cs", "planner", None),), kind="ending",
        note="Give the ending alone, without the word it is glued to."),
    Fam("ending_within", "a case ending glued to a number to mean 'within' (the ending in '2:30hrs-kulle')",
        W("within (as an ending)", "inside (as an ending)", "in time of (as an ending)"), (("ending_within_cs", "planner", None),), kind="ending",
        note="Give the ending alone, without the word it is glued to."),
    # ------------------------------------------------------------------------------------------ the lexicons hi / ta have and te / kn lack (finding 5)
    Fam("approx", "a word that says a value is approximate",
        W("approximately", "about", "around", "roughly", "nearly", "almost", "close to"), (("approx_word", "words", {"approx": True}),)),
    Fam("bp", "a word for blood pressure or the reading that goes with it",
        W("BP", "blood pressure", "pressure", "reading"), (("bp_word", "words", None),)),
    Fam("distance", "a word that says how far or how big something is (20 m away, 5 m long)",
        W("away", "distance", "far", "long", "high", "deep", "wide"), (("distance_word", "words", None),)),
    Fam("ordinal_suffix", "the ending that makes a number an ordinal (the 'th' of 5th)",
        W("th (as in 5th)", "st (as in 1st)", "nd (as in 2nd)", "rd (as in 3rd)"), (("ordinal_suffix", "words", None),), kind="ending",
        note="Give the ending alone, as it is written after the number."),
    Fam("number_label", "the word for 'number' written before a number (no. 5, number 5)",
        W("no.", "number", "num", "nos."), (("number_word", "words", None),)),
    Fam("small_number", "the numbers one to ten as chat writes them",
        W("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), (("word_number", "words", None),),
        value_by_seed=True),
    Fam("per", "the word 'per' (per kg, per month)", W("per", "each", "a (as in 'twice a day')"), (("per_word", "words", None),)),
    Fam("per_year", "a word for 'per year' written after an amount",
        W("per annum", "per year", "yearly", "annual", "annually", "p.a."), (("per_period", "words", {"unit": "annum"}),)),
    Fam("year_before", "a word written before a year (the year 1998)", W("year", "the year", "in the year"), (("year_word_before", "words", None),)),
    Fam("year_after", "a word written after a year (1998 AD, 1998 CE)", W("AD", "CE", "year (after a year)"), (("year_word_after", "words", None),)),
    Fam("fy", "the words for a financial year (FY 2025-26)", W("financial year", "FY", "fiscal year"), (("fy_word", "words", None),), kind="phrase"),
    Fam("range_mid", "a word that means 'between' or 'during' written next to a range",
        W("between", "during", "among", "in between"), (("range_mid", "words", None),)),
    Fam("range_glued", "the ending glued to the first end of a range for 'from' (5-from, 9am-from)",
        W("from (as an ending)", "starting from (as an ending)"), (("range_joiner_glued", "words", None),), kind="ending",
        note="Give the ending alone, as it is written glued to the first end."),
]
VALUE_BY_SEED = {"small_number": {w: {"n": i + 1} for i, w in enumerate(
    ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"))}}

# the three designed sentences that go with the duration cue words (KB, one seed each): the answer lists the wait / takes / delay words
DURATION_SENTENCES = ("The wait will be 1:30 hrs.", "It takes 2:15 hrs to reach there.", "A delay of 0:45 hrs is expected.")

# ------------------------------------------------------------------------------------------------------------ KL
FUNCTION_LISTS = [
    ("postposition", "postpositions and case words (words written after a noun: 'in', 'on', 'from', 'with', 'of', 'to')"),
    ("particle", "particles and discourse words (also, only, even, indeed, yes, no)"),
    ("pronoun", "pronouns, demonstratives and possessives (I, you, he, she, it, this, that, my, your, our)"),
    ("auxiliary", "auxiliary and linking verbs (is, are, was, will be, can, may, has)"),
    ("conjunction", "conjunctions and linking words (and, or, but, if, because, so, then, while)"),
    ("question", "question words and quantity words (what, who, where, when, why, how, how many, all, some)"),
]

# ------------------------------------------------------------------------------------------------------------ L
TITLES = [("dr", "Dr", "Doctor"), ("mr", "Mr", "Mister"), ("mrs", "Mrs", "Missus"), ("shri", "Shri", "Shri"), ("smt", "Smt", "Shrimati"),
          ("prof", "Prof", "Professor"), ("sir", "Sir", "Sir"), ("madam", "Madam", "Madam")]
SYMBOLS = [("slash", "/", "rice / dal"), ("amp", "&", "tea & coffee"), ("plus", "+", "tea + coffee"), ("tilde", "~", "~ 5 km"),
           ("eq", "=", "a = b"), ("hash", "#", "# 5"), ("at", "@", "name @ 5 pm"), ("x", "x", "3 x 4")]
LETTERS = list(string.ascii_uppercase)
# the 40 units of measure_units.tsv that most replies use (round 1 asked 12), singular and plural
UNITS11 = [("mm", "millimetre"), ("cm", "centimetre"), ("meter", "metre"), ("km", "kilometre"), ("inch", "inch"), ("feet", "foot"),
           ("mile", "mile"), ("kg", "kilogram"), ("gram", "gram"), ("mg", "milligram"), ("ton", "ton"), ("quintal", "quintal"),
           ("pound", "pound"), ("litre", "litre"), ("ml", "millilitre"), ("acre", "acre"), ("hectare", "hectare"),
           ("sqft", "square foot"), ("sqm", "square metre"), ("week", "week"), ("workday", "working day"), ("night", "night"),
           ("degree", "degree"), ("celsius", "degree Celsius"), ("kb", "kilobyte"), ("mb", "megabyte"), ("gb", "gigabyte"),
           ("tb", "terabyte"), ("mbps", "megabit per second"), ("mah", "milliampere hour"), ("watt", "watt"), ("kw", "kilowatt"),
           ("kwh", "kilowatt hour"), ("volt", "volt"), ("kmph", "kilometre per hour"), ("mph", "mile per hour"), ("cup", "cup"),
           ("spoon", "spoon"), ("packet", "packet"), ("unit", "unit (as in electricity units)")]
CURRENCIES11 = [("AED", "dirhams"), ("AUD", "Australian dollars"), ("BDT", "taka"), ("CAD", "Canadian dollars"), ("CHF", "Swiss francs"),
                ("CNY", "Chinese yuan"), ("HKD", "Hong Kong dollars"), ("JPY", "Japanese yen"), ("KRW", "won"), ("KWD", "Kuwaiti dinars"),
                ("LKR", "Sri Lankan rupees"), ("MYR", "ringgit"), ("NPR", "Nepali rupees"), ("NZD", "New Zealand dollars"),
                ("OMR", "Omani riyals"), ("PKR", "Pakistani rupees"), ("QAR", "Qatari riyals"), ("SAR", "Saudi riyals"),
                ("SGD", "Singapore dollars"), ("THB", "baht")]
# 50 meanings of everyday chat short forms (the expansion is asked in script, the short Latin spelling people type is the answer)
ABBREVIATIONS = ["please", "thanks", "thank you", "okay", "sorry", "tomorrow", "today", "yesterday", "because", "between", "message",
                 "number", "you", "your", "are", "why", "what", "where", "how", "when", "good morning", "good night", "very", "also",
                 "with", "without", "before", "after", "now", "later", "yes", "no", "welcome", "check", "call me", "reply", "regards",
                 "right", "from", "birthday", "wait", "kindly", "information", "urgent", "morning", "evening", "night", "friend",
                 "brother", "sister"]
# ------------------------------------------------------------------------------------------------------------ C (code forms; durations written like a clock are round 12's, ask.FORMS12D)
CODE_FORMS = [("code", "OTP 5512", {"s": "5512"}, "otp"), ("code", "PNR 4521093", {"s": "4521093"}, "pnr"),
              ("code", "MH12 AB 1234", {"s": "MH12AB1234"}, "plate"), ("code", "AB12", {"s": "AB12"}, "short"),
              ("code", "*121#", {"keys": "*121#"}, "ussd")]


def seeds_of(item: str):
    """the seed words of a round-13 batch item (``KB.<family>.<k>``, ``W.abbr.<k>``), or None"""
    parts = item.split(".")
    if parts[0] == "KB" and len(parts) == 3:
        if parts[1] == "duration_sent":
            return list(DURATION_SENTENCES)
        fam = next((f for f in FAMILIES if f.key == parts[1]), None)
        return fam.batches()[int(parts[2])] if fam else None
    if item.startswith("W.abbr."):
        k = int(parts[2])
        return ABBREVIATIONS[k * 10:(k + 1) * 10]
    return None
