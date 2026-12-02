"""Target cells for the v7 generated replies (docs/plans/final_tagger_run.md §5.2). Rules and values are code; the replies are Gemma's.

A cell names what one message must exercise. `gen(rng, ctx, k)` returns the message's SLOTS: values sampled here (so the values are
not the model's favourites), each written verbatim into the message with the meaning `cue` gives. A slot:

    phrase   the words the message must contain verbatim (a suffix may be glued to the last word: -ல, -ko)
    surface  the fact span inside `phrase` (its tokens); the planned span
    leaf     the v7 leaf the plan expects; value: the subhead value (None for a leaf without one)
    lang     the reading language the plan expects ("en" | "native"), or None (the label models decide)
    cue      the meaning, for the prompt

Minimal-pair cells use the message number k: the same written form with a different cue on alternate messages. ORDINAL.date gets no
cell: convention B2 makes a day of the month DATETIME, so the value stays rare by design (reported, not generated).
"""
from __future__ import annotations

from frontend.common import names as N

DOMAINS = {
    "bank": "a bank (accounts, loans, EMI, forex, ITR)", "sms_alert": "bank and wallet SMS alerts",
    "hospital": "a hospital or diagnostics lab (reports, BP, doses, appointments)", "pharmacy": "a pharmacy (medicines, doses, recalls)",
    "govt": "government services and scam alerts", "train": "railways (trains, platforms, coaches, PNR)", "flight": "an airline",
    "bus": "intercity buses", "traffic": "FASTag, traffic challans and road updates", "dev": "a coding assistant (paths, commits, ports, PRs)",
    "smart_home": "a smart-home assistant", "cricket": "cricket scores and commentary", "chess": "chess tournaments",
    "football": "football, hockey and kabaddi results", "weather": "weather and air quality", "fitness": "running, gym and fitness tracking",
    "recipe": "recipes and cooking", "invest": "SIP, NAV and mutual funds", "fuel": "petrol, CNG and EV charging",
    "school": "school PTMs, exams and marks", "support": "customer support tickets and SLAs", "society": "housing society notices",
    "election": "elections and polling", "court": "court cases and legal notices", "radio": "a radio station's song requests",
    "space": "space launches", "jobs": "job offers and HR (LPA, CTC)", "food": "food delivery orders", "jewellery": "a jewellery shop and gold loans",
    "realestate": "real estate (plots, flats, site visits)", "courier": "courier and parcel delivery", "shopping": "online shopping and product ratings",
    "electronics": "an electronics store (TVs, monitors, phones, printers)", "mixed": "a general assistant (each message about a different everyday task)",
}
ROLES = ["customer-support voice agent", "assistant app", "IVR voice", "notification bot", "relationship manager", "helpline agent"]

ADDRESS_HEADS = {"hi-en": ["H.No.", "house no.", "plot no.", "flat", "makaan no."], "ta-en": ["No.", "door no.", "plot no.", "D.No.", "flat"]}
BRANDS = ["quickcart", "suvidhapay", "mediplus", "railsathi", "homeloop", "nidhibank", "kiranamart", "swiftship", "careone", "edunest",
          "voltride", "greenleaf", "bharatcab", "trustfin", "urbankey", "dakghar", "zestfoods", "lifeline", "metronet", "skyfare"]
ROLE_LOCALS = ["support", "billing", "care", "noreply", "helpdesk", "grievance", "info", "accounts", "hr", "claims", "alerts", "orders"]
UPI_SUFFIX = ["@okaxis", "@ybl", "@oksbi", "@okicici", "@paytm", "@okhdfcbank", "@ibl", "@axl"]
MAIL_DOMAINS = ["@gmail.com", "@yahoo.co.in", "@outlook.com", "@rediffmail.com"]
FEM_NOUNS = ["kisht", "EMI", "class", "baar", "rank", "dose", "manzil", "seat", "position", "salary", "kaksha", "meeting"]
OBL = [("floor", ["par", "pe", "se", "tak"]), ("round", ["mein", "ke baad", "se"]), ("din", ["se", "tak", "ke baad"]),
       ("stage", ["mein", "par", "ke baad"]), ("level", ["par", "tak", "se"]), ("platform", ["par", "pe", "se"]), ("saal", ["mein", "se"]),
       ("semester", ["mein", "ke baad", "tak"]), ("mahine", ["mein", "se", "tak"]), ("ward", ["mein", "se"]), ("step", ["par", "ke baad"]),
       ("quarter", ["mein", "ke baad"]), ("block", ["mein", "se"]), ("hafte", ["mein", "se", "tak"])]
LIQUIDS = {"hi-en": ["doodh", "tel", "paani", "petrol", "juice", "cold drink"], "ta-en": ["paal", "ennai", "thanni", "petrol", "juice", "oil"]}


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def small(rng, hi=12):
    return rng.choice(list(range(1, hi + 1)) * 3 + list(range(hi + 1, 32)))


def S(phrase, leaf, value=None, cue="", surface=None, lang=None, **extra):
    """`extra`: exact=True (the models' agreed span must equal the surface, not merely contain it), synthetic=True (a code-made name)"""
    return dict(phrase=phrase, surface=surface or phrase, leaf=leaf, value=value, lang=lang, cue=cue, **extra)


def person(rng, pair):
    p = N.pools(); tab = N.table()
    side = "hi" if pair == "hi-en" else "ta"
    first = rng.choice(sorted(p[f"{side}_first"]["train"])); last = rng.choice(sorted(p[f"{side}_last"]["train"]))
    return tab[first][0][0], tab[last][0][0]


# ------------------------------------------------------------------------------------------------------------------- generators
def g_fem(rng, ctx, k):
    o, noun = ordinal(small(rng)), rng.choice(FEM_NOUNS)
    return [S(f"{o} {noun}", "ORDINAL", "fem", f"the {o} {noun}, with FEMININE agreement around it (aapki / hamari ... thi / gayi / hogi)", o)]


def g_obl(rng, ctx, k):
    o = ordinal(small(rng)); noun, posts = rng.choice(OBL)
    return [S(f"{o} {noun} {rng.choice(posts)}", "ORDINAL", "obl", f"the {o} {noun} followed by a postposition", o)]


def g_for(rng, ctx, k):
    r, w = rng.randint(45, 420), rng.choice([0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10])
    return [S(f"{r}/{w}", "SCORE", "for", f"a cricket team's total: {r} runs for {w} wickets")]


def g_out_of(rng, ctx, k):
    b = rng.choice([5, 10, 10, 20, 25, 50, 100, 100])
    a = rng.choice([4.5, 3.5, 4.2, 4.8]) if b == 5 and rng.random() < 0.5 else rng.randint(max(0, b // 3), b)
    return [S(f"{a}/{b}", "SCORE", "out_of", f"marks, a score or a rating of {a} OUT OF {b}")]


def g_by(rng, ctx, k):
    if ctx["domain"] in ("hospital", "pharmacy", "fitness"):
        return [S(f"{rng.randint(100, 180)}/{rng.randint(60, 110)}", "SCORE", "by", "a blood pressure reading (systolic / diastolic)")]
    a, b = rng.choice([(30, 40), (40, 60), (30, 50), (60, 40), (6, 4), (4, 6), (5, 7), (8, 10), (10, 12), (12, 18), (20, 30), (1920, 1080)])
    sep = rng.choice(["x", "x", "X", "×"])
    what = {"realestate": "a plot or room size (width by length)", "electronics": "a screen resolution, photo or print size"}.get(
        ctx["domain"], "a size: a photo, banner, room or plot (width by length)")
    return [S(f"{a}{sep}{b}", "SCORE", "by", what)]


def g_ratio(rng, ctx, k):
    r = rng.choice(["16:9", "4:3", "1:2", "1:3", "1:4", "2:1", "3:1", "30:1", "40:1", "60:40", "70:30", "50:50", "1:1", "3:2", "1:6", "2:3"])
    return [S(r, "SCORE", "ratio", f"a RATIO ({r}: a mix, a share split, an aspect ratio or a student-teacher ratio)")]


def g_versus(rng, ctx, k):
    if ctx["domain"] == "chess":
        a = rng.choice(["2.5-1.5", "3-1", "1.5-0.5", "4.5-3.5", "2-2", "3.5-2.5"])
    elif ctx["domain"] == "football" and rng.random() < 0.3:
        a = f"{rng.randint(18, 50)}-{rng.randint(15, 48)}"                      # kabaddi
    else:
        a = f"{rng.randint(0, 6)}{rng.choice(['-', '-', ':', ' - '])}{rng.randint(0, 5)}"
    return [S(a, "SCORE", "versus", f"a match result or series tally between two sides ({a})")]


def g_address(rng, ctx, k):
    a, b = rng.choice([rng.randint(1, 60), rng.randint(1, 999)]), rng.randint(1, 120)
    head = rng.choice(ADDRESS_HEADS[ctx["pair"]])
    return [S(f"{head} {a}/{b}", "ID", "address", f"a house / plot / door number {a}/{b} in an address", f"{a}/{b}")]


def g_as_number(rng, ctx, k):
    L = "ABCDEFGHJKLMNPRSTUVWX"
    forms = {"train": [("coach", lambda: f"{rng.choice('BSAH')}{rng.randint(1, 12)}"), ("seat", lambda: f"{rng.randint(1, 72)}{rng.choice('ABCDEF')}")],
             "flight": [("seat", lambda: f"{rng.randint(1, 40)}{rng.choice('ABCDEF')}"), ("gate", lambda: f"{rng.choice('ABCD')}{rng.randint(1, 30)}")],
             "bus": [("seat", lambda: f"{rng.choice('LU')}{rng.randint(1, 40)}"), ("bay", lambda: f"{rng.choice('ABC')}{rng.randint(1, 20)}")],
             "hospital": [("token", lambda: f"{rng.choice(L)}{rng.randint(1, 200)}"), ("ward", lambda: f"{rng.choice('ABCDE')}{rng.randint(1, 12)}")],
             "court": [("Section", lambda: f"{rng.randint(100, 509)}{rng.choice('ABCD')}")],
             "electronics": [("model", lambda: f"{rng.choice('XSAGM')}{rng.randint(10, 990)}")],
             "bank": [("token", lambda: f"{rng.choice(L)}{rng.randint(1, 150)}"), ("counter", lambda: f"{rng.choice('ABC')}{rng.randint(1, 12)}")]}
    head, f = rng.choice(forms.get(ctx["domain"], forms["train"]))
    code = f()
    return [S(f"{head} {code}", "ID", "as_number", f"{head} {code} (said as a letter plus one number)", code)]


def g_email_person(rng, ctx, k):
    fi, la = person(rng, ctx["pair"]); f, l = fi.lower(), la.lower()
    local = rng.choice([f"{f}.{l}", f"{f}{l}{rng.randint(1, 99)}", f"{f}_{l[0]}", f"{f}{rng.randint(80, 99)}", f"{f}.{l}{rng.randint(1, 9)}", f])
    dom = rng.choice(UPI_SUFFIX if ctx["domain"] in ("bank", "sms_alert", "food", "shopping") or rng.random() < 0.5 else MAIL_DOMAINS)
    return [S(local + dom, "EMAIL", "person", f"the customer {fi} {la}'s own {'UPI ID' if '.' not in dom else 'email address'}")]


def g_email_role(rng, ctx, k):
    b = rng.choice(BRANDS)
    h = rng.choice([f"{rng.choice(ROLE_LOCALS)}@{b}.{rng.choice(['in', 'co.in', 'com'])}", f"{b}{rng.choice(['pay', 'bill', 'store'])}{rng.choice(UPI_SUFFIX)}"])
    return [S(h, "EMAIL", "default", "a company's support / billing address or a merchant UPI ID (not a person)")]


def g_metre(rng, ctx, k):
    n = rng.choice([50, 100, 100, 200, 400, 500, 800, 300, 150, 25])
    sp = rng.choice(["", "", " "])
    return [S(f"{n}{sp}m", "MEASURE", "metre", f"a distance of {n} METRES (a race, a walk, how far away), written {n}{sp}m")]


def g_minute(rng, ctx, k):
    n = rng.choice([2, 5, 10, 15, 20, 25, 30, 40, 45])
    return [S(f"{n}m", "MEASURE", "minute", f"{n} MINUTES (a wait or travel time), written short as {n}m")]


def g_km(rng, ctx, k):
    n = rng.choice([3, 5, 5, 10, 10, 21, 42])
    return [S(f"{n}k", "MEASURE", "km", f"a {n} KILOMETRE run or marathon, written {n}k")]


def g_karat(rng, ctx, k):
    n = rng.choice([14, 18, 20, 22, 22, 24])
    return [S(f"{n}k", "MEASURE", "karat", f"{n} KARAT gold, written {n}k")]


def g_litre(rng, ctx, k):
    n = rng.choice([1, 2, 5, 10, 15, 20, 1.5, 2.5, 0.5, 500])
    u = rng.choice(["L", "L", "l", " L", " l"])
    liq = rng.choice(LIQUIDS[ctx["pair"]])
    return [S(f"{n}{u}", "MEASURE", "litre", f"{n} LITRES of {liq} (or water in a tank), written {n}{u}")]


def g_fraction(rng, ctx, k):
    f = rng.choice(["1/2", "1/3", "2/3", "1/4", "3/4", "2/5", "1/5", "½", "¼", "¾", "⅓", "1 1/2", "2 1/2", "3/4th", "1/10"])
    return [S(f, "FRACTION", None, f"a share or part ({f}) of something: a bill, a quantity, a group, land (not a date, not marks)")]


def g_title(rng, ctx, k):
    fi, la = person(rng, ctx["pair"])
    t = rng.choice(["Dr.", "Dr.", "Mr.", "Mrs.", "Ms.", "Smt.", "Shri", "Prof.", "Dr", "Capt.", "Adv."])
    nm = rng.choice([f"{fi} {la}", la, fi])
    return [S(f"{t} {nm}", "TITLE", None, f"the title {t} before the person's name {nm}", t)]


def g_phone(rng, ctx, k):
    d = lambda n: "".join(str(rng.randint(0, 9)) for _ in range(n))
    m = f"{rng.choice('6789')}{d(4)}"
    p = rng.choice([f"{m}{d(5)}", f"{m} {d(5)}", f"+91 {m} {d(5)}", f"+91-{m}{d(5)}", f"{m}-{d(5)}", f"0{rng.choice(['22', '44', '80', '11', '40'])}-{d(8)}",
                    f"1800-{d(3)}-{d(4)}", f"1800 {d(3)} {d(4)}", rng.choice(["112", "1930", "1098", "108", "14567", "155260", "139", "102"])])
    return [S(p, "PHONE", None, "a phone or helpline number to call")]


def g_weekdays(rng, ctx, k):
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]; full = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    i = rng.randint(0, 4); j = rng.randint(i + 1, 6)
    w = rng.choice([f"{days[i]}-{days[j]}", f"{days[i]} to {days[j]}", f"{full[i]} to {full[j]}", f"{days[i]}–{days[j]}"])
    return [S(w, "RANGE", None, "a weekday range (opening days, a schedule)", lang="en")]


# ---- minimal pairs (alternate messages: same form, different cue)
def p_L(rng, ctx, k):
    n = rng.choice([1.5, 2.5, 3, 5, 10, 4.5])
    if k % 2: return [S(f"{n} L", "MONEY", None, f"a loan or salary amount of {n} LAKH rupees, written {n} L")]
    return [S(f"{n} L", "MEASURE", "litre", f"{n} LITRES of {rng.choice(LIQUIDS[ctx['pair']])}, written {n} L")]


def p_k(rng, ctx, k):
    n = rng.choice([5, 10, 21])
    return [[S(f"{n}k", "MEASURE", "km", f"a {n} km run, written {n}k"), S(f"₹{n}k", "MONEY", None, f"{n} thousand rupees")][k % 3 == 1]
            if k % 3 != 2 else S(f"{n}k", "CARDINAL", None, f"{n} thousand steps / views / followers (a count)")]


def p_m(rng, ctx, k):
    n = rng.choice([10, 15, 20, 25, 30])
    if k % 2: return [S(f"{n}m", "MEASURE", "metre", f"{n} METRES (how far: a walk, a turn ahead)")]
    return [S(f"{n}m", "MEASURE", "minute", f"{n} MINUTES (how long: a wait, a delivery time)")]


def p_day_vs_ord(rng, ctx, k):
    n = rng.randint(2, 28)
    if ctx["pair"] == "hi-en":
        if k % 2: return [S(f"{ordinal(n)} ko", "DATETIME", None, f"the {ordinal(n)} DAY of this month (a date)", ordinal(n))]
        return [S(f"{ordinal(n)} floor", "ORDINAL", None, f"the {ordinal(n)} floor of a building", ordinal(n))]
    if k % 2: return [S(f"{n}ஆம் தேதி", "DATETIME", None, f"the {n}th day of the month (a date)")]
    return [S(f"{n}வது floor", "ORDINAL", None, f"the {ordinal(n)} floor of a building", f"{n}வது")]


def p_date_vs_frac(rng, ctx, k):
    a, b = rng.choice([(1, 3), (5, 8), (2, 4), (1, 5), (3, 4), (2, 3)])
    hi = ctx["pair"] == "hi-en"
    if k % 2: return [S(f"{a}/{b} {'tak' if hi else 'வரை'}", "DATETIME", None, f"the date {a}/{b} (day {a} of month {b}) as a deadline", f"{a}/{b}")]
    return [S(f"{a}/{b} {'hissa' if hi else 'பங்கு'}", "FRACTION", None, f"a {a}/{b} SHARE of something", f"{a}/{b}")]


def p_marks_vs_date(rng, ctx, k):
    a, b = rng.randint(5, 9), 10
    if k % 2: return [S(f"{a}/{b} marks", "SCORE", "out_of", f"{a} marks out of {b}", f"{a}/{b}")]
    return [S(f"{a}/{b} {'ko' if ctx['pair'] == 'hi-en' else 'அன்று'}", "DATETIME", None, f"the date {a} October", f"{a}/{b}")]


def p_dr(rng, ctx, k):
    _fi, la = person(rng, ctx["pair"])
    amt = f"{rng.randint(1, 99)},{rng.randint(0, 999):03d}"
    return [[S(f"Dr. {la}", "TITLE", None, f"the doctor's title before the name {la}", "Dr."),
             S(f"Dr {amt}", "SHORT", None, f"Dr = DEBIT in a bank statement line ({amt} debited)", "Dr"),
             S("Dr.", "SHORT", None, "'the doctor' with NO name after it (Dr. ne / Dr. சொன்னாங்க)")][k % 3]]


def p_min(rng, ctx, k):
    n = rng.choice([2, 3, 5, 10, 199, 499])
    if k % 2: return [S(f"min {n}", "SHORT", None, f"min = MINIMUM ({n} items or ₹{n} minimum order)", "min")]
    return [S(f"{n} min", "MEASURE", None, f"{n} minutes")]


def p_duration(rng, ctx, k):
    hi = ctx["pair"] == "hi-en"
    h, m = rng.randint(1, 5), rng.choice([15, 30, 45])
    side = k % 3
    if side == 0:
        w = rng.choice(["do", "teen", "char", "paanch"]) if hi else rng.choice(["ரெண்டு", "மூணு", "நாலு", "அஞ்சு"])
        u = rng.choice(["din", "ghante", "hafte"]) if hi else rng.choice(["நாள்", "மணி நேரம்", "வாரம்"])
        return [S(f"{w} {u}", "MEASURE", None, f"a duration written with a number WORD ({w} {u})", lang="native")]
    if side == 1:
        return [S(f"{h}:{m} {'ghante' if hi else 'மணி நேரம்'}", "MEASURE", None, f"a DURATION of {h} hours {m} minutes", lang="native")]
    return [S(f"{h}:{m:02d} {'baje' if hi else 'மணிக்கு'}", "DATETIME", None, f"a CLOCK TIME {h}:{m:02d}", lang="native")]


def p_lang(rng, ctx, k):
    """script vs spoken language (convention C2 / C3): the label models decide the span; the plan fixes its language"""
    hi = ctx["pair"] == "hi-en"; h = rng.randint(1, 11)
    side = k % 4
    if side == 0: return [S(f"{h} {rng.choice(['PM', 'AM', 'pm', 'am'])}", "DATETIME", None, f"a clock time with AM/PM ({h} o'clock)", lang="en")]
    if side == 1: return [S(f"{h} baje" if hi else f"{h} மணிக்கு", "DATETIME", None, f"a clock time said natively ({h} o'clock)", lang="native")]
    if side == 2:
        n = rng.choice([10, 15, 20, 30, 45])
        return [S(f"{n} minute mein" if hi else f"{n} நிமிஷத்துல", "MEASURE", None, f"within {n} minutes", f"{n} minute" if hi else None, lang="native")]
    amt = rng.choice(["₹500", "₹1,200", "₹99", "₹2,499", "₹350"])
    return [S(amt, "MONEY", None, f"the amount {amt}", lang="native")]


# key -> (briefs share weight, pairs, domains, generator); pairs "hi" = hi-en only (Hindi agreement), "both" = both pairs
CELLS = {
    "ORDINAL.fem": (350, "hi", ["bank", "school", "flight", "train", "invest", "hospital", "jobs"], g_fem),
    "ORDINAL.obl": (450, "hi", ["realestate", "society", "hospital", "school", "train", "jobs", "support", "courier"], g_obl),
    "SCORE.for": (400, "both", ["cricket", "radio"], g_for),
    "SCORE.out_of": (450, "both", ["school", "shopping", "food", "support", "jobs", "hospital"], g_out_of),
    "SCORE.by": (250, "both", ["hospital", "pharmacy", "realestate", "electronics", "fitness"], g_by),
    "SCORE.ratio": (450, "both", ["recipe", "electronics", "school", "invest", "realestate", "fitness"], g_ratio),
    "SCORE.versus": (450, "both", ["football", "chess", "cricket", "radio"], g_versus),
    "ID.address": (450, "both", ["courier", "realestate", "govt", "society", "bank", "food"], g_address),
    "ID.as_number": (350, "both", ["train", "flight", "bus", "hospital", "court", "electronics", "bank"], g_as_number),
    "EMAIL.person": (450, "both", ["bank", "sms_alert", "shopping", "jobs", "support", "food"], g_email_person),
    "EMAIL.default": (200, "both", ["support", "shopping", "bank", "jobs", "govt"], g_email_role),
    "MEASURE.metre": (350, "both", ["fitness", "realestate", "traffic", "school"], g_metre),
    "MEASURE.minute": (350, "both", ["food", "traffic", "support", "train", "smart_home"], g_minute),
    "MEASURE.km": (350, "both", ["fitness", "society"], g_km),
    "MEASURE.karat": (350, "both", ["jewellery", "bank"], g_karat),
    "MEASURE.litre": (350, "both", ["food", "recipe", "fuel", "smart_home", "shopping"], g_litre),
    "FRACTION": (450, "both", ["recipe", "realestate", "bank", "invest", "pharmacy", "food"], g_fraction),
    "TITLE": (300, "both", ["hospital", "court", "school", "bank", "jobs"], g_title),
    "PHONE": (300, "both", ["support", "govt", "bank", "courier", "hospital"], g_phone),
    "RANGE.weekdays": (200, "both", ["bank", "hospital", "support", "society", "govt"], g_weekdays),
    "pair.L": (150, "both", ["mixed"], p_L),
    "pair.k": (150, "both", ["mixed"], p_k),
    "pair.m": (100, "both", ["mixed"], p_m),
    "pair.day_vs_ordinal": (150, "both", ["mixed"], p_day_vs_ord),
    "pair.date_vs_fraction": (150, "both", ["mixed"], p_date_vs_frac),
    "pair.marks_vs_date": (100, "both", ["mixed"], p_marks_vs_date),
    "pair.dr": (150, "both", ["mixed"], p_dr),
    "pair.min": (100, "both", ["mixed"], p_min),
    "pair.duration": (150, "both", ["mixed"], p_duration),
    "lang.script_vs_spoken": (300, "both", ["mixed"], p_lang),
}


# =================================================================================================================================
# Endterm cells (docs/plans/endterm_tagger_renderer_fixes.md Stage 2). Separate table NEW_CELLS: the v7 run's CELLS and its brief
# ids are untouched; `write.py --cells new|a,b` adds them. Weight = the kept rows wanted (briefs are allocated in that proportion;
# yield is about 2 kept replies per brief of K=5). Every value is sampled by code; the labelling models never see the plan.
# Held-out vocabulary (tagger/tests/regress/heldout_vocab.json) never enters a slot value (`guard`) and `write.py rows` drops any
# generated reply that contains one. The regress cases.jsonl are never read here.
# =================================================================================================================================
import json
import os

from shared.paths import FRONTEND_DATA, ROOT

HELDOUT_PATH = ROOT / "tagger" / "tests" / "regress" / "heldout_vocab.json"
_PUNCT = ".,;:!?()[]\"'।"
_held = {}


def norm(tok):
    """a token as a lookup word (same rule as swaps.norm): lower case, edge punctuation and a hyphen-glued suffix removed"""
    t = tok.strip(_PUNCT).lower()
    return t.split("-")[0] if "-" in t and not t.startswith("-") else t


def load_heldout(path=None):
    """every string of the held-out JSON (nested), split into words, normalised -> set (empty when the file is missing)"""
    p = path or HELDOUT_PATH
    key = str(p)
    if key not in _held:
        words = set()

        def walk(x):
            if isinstance(x, str): words.update(norm(w) for w in x.split())
            elif isinstance(x, dict):
                for v in x.values(): walk(v)
            elif isinstance(x, (list, tuple)):
                for v in x: walk(v)
        try:
            with open(p, encoding="utf-8") as f: walk(json.load(f))
        except (OSError, ValueError):
            pass
        words.discard("")
        _held[key] = words
    return _held[key]


_syms = {}


def load_heldout_symbols(path=None):
    """the held-out `symbols` strings (math signs, odd fractions, exponent units); matched as substrings, never generated"""
    p = path or HELDOUT_PATH
    key = str(p)
    if key not in _syms:
        try:
            with open(p, encoding="utf-8") as f: _syms[key] = sorted({x for x in json.load(f).get("symbols", []) if isinstance(x, str) and x})
        except (OSError, ValueError):
            _syms[key] = []
    return _syms[key]


def has_symbol(text):
    return any(sym in text for sym in load_heldout_symbols())


def has_heldout(text, held=None):
    held = load_heldout() if held is None else held
    return any(norm(w) in held for w in text.split()) or has_symbol(text)


def guard(fn):
    """resample a generator until no slot phrase contains a held-out word (30 tries, then the last draw is returned)"""
    def wrapped(rng, ctx, k):
        for _ in range(30):
            slots = fn(rng, ctx, k)
            if not any(has_heldout(s["phrase"]) for s in slots): break
        return slots
    wrapped.__name__ = fn.__name__
    return wrapped


def pair_memo(ctx, k, name, make):
    """a value shared by messages (1,2), (3,4), ... of one brief (the minimal pair), drawn once by `make()`"""
    memo = ctx.setdefault("_memo", {})
    key = (name, (k - 1) // 2)
    if key not in memo: memo[key] = make()
    return memo[key]


def indian(n):
    """12500 -> '12,500' (the 4-5 digit case: same grouping in both systems)"""
    s = f"{n:,}"
    return s


def pick_script(ctx):
    """the writing system of the reply: latin | devanagari | tamil (mixed -> latin, tanglish -> latin Tamil)"""
    return {"devanagari": "devanagari", "tamil": "tamil", "tamil_all": "tamil"}.get(ctx["script"], "latin")


# ---- count vs ID: a 4-5 digit COUNT of people / things (CARDINAL) vs an order / OTP / PIN / booking / ticket number (ID)
COUNT_NOUNS = {
    ("hi-en", "latin"): ["log", "students", "customers", "members", "users", "employees", "bachche", "ghar", "tickets", "units", "votes"],
    ("hi-en", "devanagari"): ["लोग", "विद्यार्थी", "ग्राहक", "सदस्य", "कर्मचारी", "बच्चे", "घर", "वोट", "टिकट"],
    ("ta-en", "latin"): ["per", "makkal", "students", "customers", "members", "users", "employees", "veedu", "tickets", "votes"],
    ("ta-en", "tamil"): ["பேர்", "மக்கள்", "மாணவர்கள்", "வாடிக்கையாளர்கள்", "உறுப்பினர்கள்", "ஊழியர்கள்", "வீடுகள்", "வாக்குகள்"],
}
TOTAL_WORDS = {("hi-en", "latin"): ["kul", "total"], ("hi-en", "devanagari"): ["कुल"], ("ta-en", "latin"): ["total", "mottam"], ("ta-en", "tamil"): ["மொத்தம்", "total"]}
ID_WORDS = {"latin": ["order", "OTP", "PIN", "booking", "ticket", "ref", "reference", "complaint", "request", "consignment", "invoice", "claim"],
            "devanagari": ["order", "OTP", "booking", "ticket", "ref", "शिकायत", "अनुरोध"], "tamil": ["order", "OTP", "booking", "ticket", "ref", "புகார்"]}
COUNT_DOMAINS = ["election", "govt", "society", "school", "train", "support", "courier", "hospital", "food", "bank", "jobs", "football", "space"]


@guard
def g_count_vs_id(rng, ctx, k):
    pair, sc = ctx["pair"], pick_script(ctx)
    n = pair_memo(ctx, k, "n", lambda: rng.randint(1000, 99999))
    if k % 2:                                              # odd: a count of people / things
        noun = rng.choice(COUNT_NOUNS[(pair, sc)])
        txt = indian(n) if rng.random() < 0.25 else str(n)
        if rng.random() < 0.35:
            tw = rng.choice(TOTAL_WORDS[(pair, sc)])
            return [S(f"{tw} {txt}", "CARDINAL", None, f"a COUNT: the total number of {noun} is {txt}, written as the digits {txt}, with {noun} in the sentence", txt)]
        return [S(f"{txt} {noun}", "CARDINAL", None, f"a COUNT of {noun}: {txt} {noun}, written as digits", txt)]
    head = rng.choice(ID_WORDS[sc])                        # even: a reference number
    num = f"0{n % 10000:04d}"[-5:] if rng.random() < 0.12 else str(n)
    return [S(f"{head} {num}", "ID", None, f"the {head} NUMBER {num} (a reference code to quote, NOT a quantity), digits exactly as given", num)]


# ---- mixed fraction: a bare mixed number (one FRACTION) and with a unit (one MEASURE)
MIXED_FRACS = ["1/2", "1/2", "1/4", "3/4", "1/3", "2/3", "1/8", "3/8", "2/5", "1/5"]
MIXED_UNITS = {"latin": ["cups", "cup", "kg", "kilo", "hours", "ghante", "litres", "metres", "km", "liters"], "devanagari": ["कप", "किलो", "घंटे", "लीटर", "मीटर"],
               "tamil": ["கப்", "கிலோ", "மணி நேரம்", "லிட்டர்", "மீட்டர்"]}
MIXED_BARE = ["a share or portion count: how many shares / portions / parts (like 3 1/2 shares)", "a number of items or helpings (like 2 1/2 portions), with the noun AFTER a word of your own, never the number's unit"]


@guard
def g_mixed_fraction(rng, ctx, k):
    sc = pick_script(ctx)
    w = pair_memo(ctx, k, "w", lambda: f"{rng.randint(1, 9)} {rng.choice(MIXED_FRACS)}")
    if k % 2:
        return [S(w, "FRACTION", None, f"a bare mixed number {w} (whole number then fraction, 2 tokens), meaning " + rng.choice(MIXED_BARE) + "; NO unit word right after it")]
    u = rng.choice(MIXED_UNITS[sc])
    return [S(f"{w} {u}", "MEASURE", None, f"the amount {w} {u} (a mixed number WITH its unit: one measure)")]


# ---- dot clock: h.mm next to a time cue vs a decimal with a unit / currency / percent
CLOCK_CUES = {("hi-en", "latin"): [("{t} baje", "native", True), ("{t} am", "en", True), ("subah {t}", None, False), ("shaam {t}", None, False), ("{t} baje", "native", True)],
              ("hi-en", "devanagari"): [("{t} बजे", "native", True), ("सुबह {t}", None, False), ("शाम {t}", None, False), ("{t} am", "en", True)],
              ("ta-en", "latin"): [("{t} manikku", "native", True), ("{t} am", "en", True), ("kaalai {t}", None, False), ("maalai {t}", None, False)],
              ("ta-en", "tamil"): [("{t} மணிக்கு", "native", True), ("{t} மணி", "native", True), ("காலை {t}", None, False), ("மாலை {t}", None, False), ("{t} am", "en", True)]}
DECIMAL_UNITS = {"latin": ["kg", "km", "litres", "GB", "cm", "metres"], "devanagari": ["kg", "km", "GB", "cm", "किलो"], "tamil": ["kg", "km", "GB", "cm", "கிலோ"]}
CLOCK_DOMAINS = ["mixed", "mixed", "train", "hospital", "food", "courier", "support", "bank", "fitness", "recipe", "shopping", "flight"]


def _hmm(rng):
    return f"{rng.randint(1, 12)}.{rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55]):02d}"


@guard
def g_dot_clock(rng, ctx, k):
    pair, sc = ctx["pair"], pick_script(ctx)
    t = pair_memo(ctx, k, "t", lambda: _hmm(rng))
    if k % 2:
        form, lang, post = rng.choice(CLOCK_CUES[(pair, sc)])
        phrase = form.format(t=t)
        surface = phrase if post else t                    # a cue in front stays outside the span (PLAIN)
        return [S(phrase, "DATETIME", None, f"a CLOCK TIME {t} written with a dot ({phrase}): hours.minutes, the time of an event", surface, lang)]
    kind = rng.choice(["unit", "unit", "money", "percent", "lakh"])
    if kind == "unit":
        u = rng.choice(DECIMAL_UNITS[sc])
        return [S(f"{t} {u}", "MEASURE", None, f"the DECIMAL quantity {t} {u} (a weight, size or amount, NOT a time)")]
    if kind == "money": return [S(f"₹{t}", "MONEY", None, f"the price ₹{t} (a decimal amount of rupees, NOT a time)")]
    if kind == "lakh": return [S(f"₹{t} lakh", "MONEY", None, f"the amount ₹{t} lakh (a decimal amount, NOT a time)")]
    return [S(f"{t}%", "MEASURE", None, f"the rate {t}% (a decimal percent, NOT a time)")]


# ---- two quantities joined by "and" (two facts) vs a real range
AND_WORDS = {("hi-en", "latin"): ["aur", "aur", "and"], ("hi-en", "devanagari"): ["और", "और", "and"], ("ta-en", "latin"): ["matrum", "and"],
             ("ta-en", "tamil"): ["மற்றும்", "மற்றும்", "and"]}
RANGE_WORDS = {("hi-en", "latin"): ["se", "se", "to", "-"], ("hi-en", "devanagari"): ["से", "से", "to", "-"], ("ta-en", "latin"): ["muthal", "to", "-"],
               ("ta-en", "tamil"): ["முதல்", "முதல்", "to", "-"]}
AND_KINDS = {"money": ["bank", "shopping", "food", "mixed"], "measure": ["recipe", "fitness", "courier", "mixed", "shopping"],
             "clock": ["train", "flight", "hospital", "bank", "support", "mixed"], "date": ["bank", "courier", "govt", "school", "mixed"]}
AND_DOMAINS = ["bank", "shopping", "food", "recipe", "fitness", "courier", "school", "support", "train", "flight", "hospital", "govt", "mixed"]
MONTHS = ["Jan", "Feb", "March", "April", "May", "June", "July", "Aug", "Sept", "Oct", "Nov", "Dec"]
UNITS_AND = {"latin": ["kg", "litres", "km", "metres", "hours"], "devanagari": ["किलो", "लीटर", "किमी", "मीटर", "घंटे"], "tamil": ["கிலோ", "லிட்டர்", "மீட்டர்", "kg", "km"]}
CLOCK_WORD = {"devanagari": "बजे", "tamil": "மணிக்கு"}


def _pair_kind(rng, ctx):
    return rng.choice([kd for kd, ds in AND_KINDS.items() if ctx["domain"] in ds] or ["measure"])


def quantities(rng, kind, sc, pair):
    """-> dict(leaf, a, b, lo, hi, unit): two different values of one kind as complete fact phrases (a, b); `lo`, `hi` and `unit` build the
    matching real range ('lo se hi unit')"""
    if kind == "money":
        x, y = sorted(rng.sample([100, 150, 200, 250, 300, 400, 500, 800, 1000, 1200, 1500, 2000, 2500, 5000], 2))
        return {"leaf": "MONEY", "a": f"₹{x}", "b": f"₹{y}", "lo": f"₹{x}", "hi": f"₹{y}", "unit": "", "dash": f"₹{x}-{y}"}
    if kind == "measure":
        x, y = sorted(rng.sample(range(2, 60), 2)); u = rng.choice(UNITS_AND[sc])
        return {"leaf": "MEASURE", "a": f"{x} {u}", "b": f"{y} {u}", "lo": str(x), "hi": str(y), "unit": u, "dash": f"{x}-{y}"}
    if kind == "clock":
        x, y = sorted(rng.sample(range(2, 12), 2)); w = CLOCK_WORD.get(sc, "baje" if pair == "hi-en" else "manikku")
        return {"leaf": "DATETIME", "a": f"{x} {w}", "b": f"{y} {w}", "lo": str(x), "hi": str(y), "unit": w, "dash": f"{x}-{y}"}
    x, y = sorted(rng.sample(range(1, 28), 2)); m = rng.choice(BHO_MONTHS if sc == "devanagari" else MONTHS)
    return {"leaf": "DATETIME", "a": f"{x} {m}", "b": f"{y} {m}", "lo": str(x), "hi": str(y), "unit": m, "dash": f"{x}-{y}"}


def range_text(q, r):
    """'lo r hi unit' (r = a range word or '-')"""
    return " ".join(w for w in ((q["dash"] if r == "-" else f"{q['lo']} {r} {q['hi']}"), q["unit"]) if w) if q["leaf"] != "MONEY" else (
        q["dash"] if r == "-" else f"{q['lo']} {r} {q['hi']}")


@guard
def g_and_between(rng, ctx, k):
    pair, sc = ctx["pair"], pick_script(ctx)
    kind = pair_memo(ctx, k, "kind", lambda: _pair_kind(rng, ctx))
    q = pair_memo(ctx, k, "q", lambda: quantities(rng, kind, sc, pair))
    if k % 2:
        j = rng.choice(AND_WORDS[(pair, sc)])
        return [S(q["a"], q["leaf"], None, f"the FIRST of two separate quantities; the message must say them as '{q['a']} {j} {q['b']}' (two facts, NOT a range)"),
                S(q["b"], q["leaf"], None, f"the SECOND of the two quantities, right after the word '{j}': '{q['a']} {j} {q['b']}'")]
    t = range_text(q, rng.choice(RANGE_WORDS[(pair, sc)]))
    return [S(t, "RANGE", None, f"a real RANGE '{t}' (from {q['lo']} up to {q['hi']}: ONE range, lower and upper end)")]


# ---- Bhojpuri replies (the pair stays hi-en, the row records lang_actual = bho)
BHO_CORE = ["रउआ", "रउरा", "हमनी", "आजु", "काल्हु", "बा", "गइल", "आइल", "आ"]
BHO_DOMAINS = ["bank", "bank", "hospital", "hospital", "pharmacy", "train", "bus", "govt", "govt", "sms_alert", "support", "society", "flight"]
BHO_NOUNS = ["लोग", "आदमी", "बच्चा", "विद्यार्थी", "ग्राहक", "सदस्य", "घर", "टिकट", "कर्मचारी"]
BHO_MONTHS = ["जनवरी", "फरवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]
BHO_UNITS = ["किलो", "लीटर", "घंटा", "मीटर", "किमी"]
BHO_FRACS = ["1/2", "1/4", "3/4", "2/3", "1/3", "3 1/2", "2 1/4", "1 1/2"]
BHO_SCRIPT_TEXT = ("BHOJPURI (the language of Bhojpur, Bihar and eastern Uttar Pradesh) in DEVANAGARI script, NOT standard Hindi: Bhojpuri words, "
                   "verbs and endings throughout (रउआ, हमनी, बा, गइल), English words in Latin letters. Items stay exactly as given.")
_bho_cache = []


def bho_words():
    """function words from frontend/data/bhojpuri_function_words.tsv (code-read), minus held-out words"""
    if not _bho_cache:
        out = []
        p = FRONTEND_DATA / "bhojpuri_function_words.tsv"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line and not line.startswith("#") and not line.startswith("word\t"): out.append(line.split("\t")[0])
        held = load_heldout()
        _bho_cache.append(sorted({w for w in out if norm(w) not in held}))
    return _bho_cache[0]


def _bho_fact(rng, ctx, kind):
    if kind == "count":
        n = rng.choice([rng.randint(2, 99), rng.randint(100, 999), rng.randint(1000, 99999)])
        txt = indian(n) if n >= 1000 and rng.random() < 0.25 else str(n)
        return [S(f"{txt} {rng.choice(BHO_NOUNS)}", "CARDINAL", None, f"a COUNT of people or things written as the digits {txt}", txt)]
    if kind == "money":
        n = rng.choice([99, 250, 500, 1200, 2500, 4999, 15000, 45000, 120000])
        f = rng.choice([f"₹{indian(n)}", f"₹{n}", f"{n} रुपिया"])
        return [S(f, "MONEY", None, f"an amount of money, {f}")]
    if kind == "date":
        f = f"{rng.randint(1, 28)} {rng.choice(BHO_MONTHS)}"
        return [S(f, "DATETIME", None, f"a calendar date, {f}")]
    if kind == "clock":
        t = rng.choice([str(rng.randint(1, 12)), _hmm(rng)])
        pre = rng.choice(["", "", "सबेरे ", "साँझ के "])
        return [S(f"{pre}{t} बजे", "DATETIME", None, f"a clock time, {t} बजे", f"{t} बजे")]
    if kind == "fraction":
        f = rng.choice(BHO_FRACS)
        return [S(f, "FRACTION", None, f"a share or part, written exactly {f}")]
    if kind == "measure":
        n, u = rng.choice([1, 2, 3, 5, 10, 20, 50, 2.5, 1.5]), rng.choice(BHO_UNITS)
        return [S(f"{n} {u}", "MEASURE", None, f"an amount with its unit, {n} {u}")]
    return [S(pn_value(rng, "person", "devanagari") or "राजेश", "NAME", None, "a person's name (the customer, a doctor or a relative), as given")]


BHO_KINDS = ["count", "money", "money", "date", "clock", "clock", "fraction", "measure", "measure", "name"]


def _g_bhojpuri(rng, ctx, k, n_table=3):
    slots = []
    if rng.random() < 0.3:                                # "आ" (and) between two quantities: two facts, never a RANGE; sometimes a real range with से
        q = quantities(rng, rng.choice(["money", "measure"]), "devanagari", "hi-en")
        if rng.random() < 0.75:
            slots = [S(q["a"], q["leaf"], None, f"the FIRST of two quantities the message says as '{q['a']} आ {q['b']}' (आ = and: two facts, NOT a range)"),
                     S(q["b"], q["leaf"], None, f"the SECOND quantity, right after आ: '{q['a']} आ {q['b']}'")]
        else:
            t = range_text(q, "से")
            slots = [S(t, "RANGE", None, f"a real RANGE '{t}' (से = from ... to)")]
    for kind in rng.sample(BHO_KINDS, rng.choice([1, 1, 2] if slots else [1, 2, 2, 3])):
        extra = _bho_fact(rng, ctx, kind)
        if all(e["phrase"] not in s["phrase"] and s["phrase"] not in e["phrase"] for e in extra for s in slots): slots += extra
    pool = list(dict.fromkeys(BHO_CORE + bho_words()))
    rest = [w for w in pool if w not in BHO_CORE]
    words = rng.sample(BHO_CORE, 5) + rng.sample(rest, min(n_table, len(rest)))       # the core words most often, the rest from the table
    slots[0] = dict(slots[0], cue=slots[0]["cue"] + "; the message is Bhojpuri and should use the Bhojpuri words: " + ", ".join(words))
    return slots


@guard
def g_bhojpuri(rng, ctx, k):
    return _g_bhojpuri(rng, ctx, k, 3)


@guard
def g_bhojpuri_c2(rng, ctx, k):
    """C2: six function words from bhojpuri_function_words.tsv (minus held-out) beside the core five, so the table's words are seen in many replies"""
    return _g_bhojpuri(rng, ctx, k, 6)


# ---- proper nouns: people of many nationalities, places, organisations, brands, apps, products, works (values from the gazetteer)
PN_CATEGORIES = [("person", 0.30), ("place", 0.25), ("org", 0.15), ("brand", 0.20), ("work", 0.10)]
PN_CUE = {"person": "the name of a person ({v}), as a proper noun", "place": "the name of a place ({v}): a city, state, country, landmark or area",
          "org": "the name of an organisation or institution ({v})", "brand": "the name of a brand, company, app or product ({v})",
          "work": "the title of a film, book, song or series ({v})"}
PN_DOMAINS = ["mixed", "mixed", "bank", "hospital", "train", "flight", "govt", "shopping", "food", "courier", "school", "jobs", "support", "cricket", "radio", "realestate",
              "electronics", "election", "court", "football", "space"]
_pn_warned = []


def gazetteer_dir():
    return os.environ.get("GAZETTEER_DIR") or str(ROOT / "outputs" / "gazetteer")


def pn_value(rng, category, script):
    """one proper noun from the gazetteer (`gazetteer.slot_values`; Wikidata, CC0). Falls back to frontend/data/names.tsv for PERSONS
    only when the gazetteer is missing; any other category then returns None (nothing is typed here, see TODO)."""
    try:
        from .gazetteer import slot_values
        for _ in range(10):
            v = slot_values(category, script, rng, gazetteer_dir())
            if v and 1 <= len(v.split()) <= 4 and not any(ch in v for ch in "()[]\"") and not has_heldout(v): return v.strip()
    except (ImportError, FileNotFoundError, KeyError, ValueError):
        if not _pn_warned:
            _pn_warned.append(1)
            print("TODO cells.pn_value: gazetteer not available (outputs/gazetteer or GAZETTEER_DIR); persons only from frontend/data/names.tsv")
    if category != "person": return None
    p, tab = N.pools(), N.table()
    side, i = {"devanagari": ("hi", 1), "tamil": ("ta", 2)}.get(script) or (rng.choice(["hi", "ta"]), 0)
    first, last = rng.choice(sorted(p[f"{side}_first"]["train"])), rng.choice(sorted(p[f"{side}_last"]["train"]))
    return f"{tab[first][i][0]} {tab[last][i][0]}" if rng.random() < 0.6 else tab[first][i][0]


@guard
def g_proper_nouns(rng, ctx, k):
    sc = pick_script(ctx)
    slots = []
    for _ in range(rng.choice([1, 1, 2, 2, 3])):
        cat = rng.choices([c for c, _ in PN_CATEGORIES], weights=[w for _, w in PN_CATEGORIES])[0]
        script = "latin" if cat == "brand" or (cat == "work" and rng.random() < 0.6) else sc
        v = pn_value(rng, cat, script)
        if v is None: cat, v = "person", pn_value(rng, "person", script)         # category not in the gazetteer (yet): a person
        if not v: continue
        if all(v.lower() not in s["phrase"].lower() and s["phrase"].lower() not in v.lower() for s in slots):
            slots.append(S(v, "NAME", None, PN_CUE[cat].format(v=v)))
    return slots or [S("Meera Iyer", "NAME", None, "a person's name")]


NEW_CELLS = {
    "count_vs_id": (1500, "both", COUNT_DOMAINS, g_count_vs_id),
    "mixed_fraction": (1500, "both", ["recipe", "food", "mixed", "realestate", "fitness", "shopping"], g_mixed_fraction),
    "dot_clock": (1500, "both", CLOCK_DOMAINS, g_dot_clock),
    "and_between": (1500, "both", AND_DOMAINS, g_and_between),
    "bhojpuri": (3000, "hi", BHO_DOMAINS, g_bhojpuri, {"script": "devanagari", "script_text": BHO_SCRIPT_TEXT, "lang_actual": "bho"}),
    "proper_nouns": (4000, "both", PN_DOMAINS, g_proper_nouns),
}


# =================================================================================================================== C2 cells
# Products and models, Unicode math, homographs (docs/plans/endterm_tagger_renderer_fixes.md, C2). Values and phrases are code; Gemma writes
# the replies; both models label them under prompt v7c. Medicine brand names are SYNTHETIC (syllable tables below): no licensed list of
# medicine brands is available, so the names are made up by code and marked `synthetic=True` on their slot; MANIFEST.md records it.

PHONE_BRANDS = ["Samsung", "Apple", "Xiaomi", "Realme", "Oppo", "Vivo", "OnePlus", "Motorola", "Nokia", "Google", "Sony", "Asus", "Lenovo", "Redmi", "Poco",
                "Honor", "Huawei", "Infinix", "iQOO", "Nothing"]
SERIES_BRAND = {"Galaxy": "Samsung", "Pixel": "Google", "Nord": "OnePlus", "Zenfone": "Asus", "Xperia": "Sony", "Reno": "Oppo", "Mate": "Huawei", "Magic": "Honor",
                "Nova": "Huawei", "Find": "Oppo", "Edge": "Motorola", "Redmi Note": "Xiaomi", "Poco": "Xiaomi"}
PHONE_SERIES = sorted(SERIES_BRAND)
SERIES_SUFFIX = ["Pro", "Pro+", "Max", "Ultra", "Plus", "Lite"]
MODEL_LETTERS = "SAMFGXEZ"
MED_PRE = ["Zy", "Ala", "Cipr", "Lev", "Nex", "Orv", "Pyr", "Vel", "Mox", "Tri", "Gly", "Rox", "Bez", "Cor", "Ata", "Fen", "Meto", "Ome", "Pan", "Sul", "Rab", "Cef",
           "Dex", "Amlo", "Telmi", "Rosu", "Clav", "Zin", "Ker", "Vito"]
MED_MID = ["", "", "ta", "li", "ra", "no", "vi", "ce", "la", "mo", "di"]
MED_SUF = ["nol", "pam", "zole", "mide", "tin", "xin", "cil", "fen", "dex", "vir", "lin", "dol", "sin", "rol", "pril", "zid"]
STRENGTHS = [5, 10, 20, 25, 40, 50, 75, 100, 150, 200, 250, 325, 500, 625, 650, 1000]
PROD_DOMAINS = ["electronics", "shopping", "pharmacy", "pharmacy", "hospital", "mixed", "mixed", "courier", "fuel", "support", "realestate"]
MATH_DOMAINS = ["mixed", "recipe", "realestate", "weather", "fitness", "shopping", "electronics", "school", "fuel", "invest", "bank"]
UNIT_FOR = {"latin": ["kg", "litre", "cup", "hours", "metre", "km", "kilo"], "devanagari": ["किलो", "लीटर", "कप", "घंटे", "मीटर", "kg"],
            "tamil": ["கிலோ", "லிட்டர்", "கப்", "மணி நேரம்", "kg", "km"]}
UNICODE_FRACS = ["½", "⅓", "⅔", "¼", "¾", "⅕", "⅖", "⅗", "⅘", "⅙", "⅚", "⅛", "⅜", "⅝", "⅞"]
FRAC_PARTS = {"½": (1, 2), "⅓": (1, 3), "⅔": (2, 3), "¼": (1, 4), "¾": (3, 4), "⅕": (1, 5), "⅖": (2, 5), "⅗": (3, 5), "⅘": (4, 5), "⅙": (1, 6), "⅚": (5, 6),
              "⅛": (1, 8), "⅜": (3, 8), "⅝": (5, 8), "⅞": (7, 8)}
SIGNS = ["≥", "≤", "≠", "≈", "±"]


def med_brand(rng):
    """a made-up medicine-brand-looking name from syllable tables (SYNTHETIC; never held out)"""
    for _ in range(50):
        name = rng.choice(MED_PRE) + rng.choice(MED_MID) + rng.choice(MED_SUF)
        if 5 <= len(name) <= 10 and not has_heldout(name): return name.capitalize()
    return "Zytrin"


def _brand(rng):
    """a product brand: a code table of phone makers, or a gazetteer brand (Latin, 1-2 words) when the gazetteer is there"""
    if rng.random() < 0.4:
        v = pn_value(rng, "brand", "latin")
        if v and len(v.split()) <= 2 and v.isascii(): return v
    return rng.choice(PHONE_BRANDS)


def _model_digits(rng):
    return rng.choice([rng.randint(5, 20), rng.randint(5, 20), rng.randint(21, 99)])


def _code(rng):
    return f"{rng.choice(MODEL_LETTERS)}{rng.randint(10, 99)}"


@guard
def g_products_models(rng, ctx, k):
    kind = pair_memo(ctx, k, "kind", lambda: rng.choice(["phone", "phone", "series", "code", "gadget", "medicine", "medicine", "medicine"]))
    odd = bool(k % 2)
    if kind == "medicine":
        name = pair_memo(ctx, k, "med", lambda: med_brand(rng))
        n = pair_memo(ctx, k, "n", lambda: rng.choice(STRENGTHS))
        name_slot = lambda ph: S(ph, "NAME", None, f"the brand name of a medicine ({name}), a proper noun", name, "en", exact=True, synthetic=True)
        if odd:
            ph = f"{name} {n}"
            return [name_slot(ph), S(ph, "CARDINAL", None, f"the strength / variant number {n} of the medicine {name}: digits only, NO unit written after it, NOT money", str(n), exact=True)]
        form = rng.choice(["mg", "money", "count"])
        if form == "mg":
            ph = f"{name} {n} mg"
            return [name_slot(ph), S(ph, "MEASURE", None, f"the dose {n} mg of {name}: {n} and the unit mg together", f"{n} mg", exact=True)]
        if form == "money":
            ph = f"{name} ₹{n}"
            return [name_slot(ph), S(ph, "MONEY", None, f"the price ₹{n} of {name} (an amount of rupees)", f"₹{n}", exact=True)]
        ph = f"{n} {name} tablets"
        return [S(ph, "CARDINAL", None, f"a COUNT: {n} tablets of {name}", str(n), exact=True), name_slot(ph)]
    brand = pair_memo(ctx, k, "brand", lambda: _brand(rng) if kind == "gadget" else rng.choice(PHONE_BRANDS))
    series = pair_memo(ctx, k, "series", lambda: rng.choice(PHONE_SERIES))
    n = pair_memo(ctx, k, "n", lambda: _model_digits(rng))
    code = pair_memo(ctx, k, "code", lambda: _code(rng))
    suffix = pair_memo(ctx, k, "suffix", lambda: rng.choice(SERIES_SUFFIX) if rng.random() < 0.4 else "")
    nm = lambda ph, surf: S(ph, "NAME", None, f"a brand / product name ({surf}), a proper noun", surf, "en", exact=True)
    if kind == "code":
        ph = f"{series} {code}"
        out = [nm(ph, series), S(ph, "ID", None, f"the model code {code} of the {series} (letter glued to digits, read as a code)", code, exact=True)]
        if not odd:
            amt = rng.choice([8999, 12999, 24999, 34999, 59999, 79900])
            out.append(S(f"₹{amt}", "MONEY", None, f"the price ₹{amt} of that phone (rupees)", exact=True))
        return out
    if kind == "gadget":
        ph = f"{brand} {n}"
        if odd:
            return [nm(ph, brand), S(ph, "CARDINAL", None, f"the model number {n} of {brand} (digits only: a model, not a price, not a count)", str(n), exact=True)]
        ph2 = f"{n} {brand} units"
        return [S(ph2, "CARDINAL", None, f"a COUNT: {n} units of {brand}", str(n), exact=True), nm(ph2, brand)]
    head = pair_memo(ctx, k, "head", lambda: series if kind == "series" or series.startswith("Redmi") or rng.random() < 0.5 else f"{SERIES_BRAND[series]} {series}")
    if odd:
        ph = f"{head} {n}" + (f" {suffix}" if suffix else "")
        out = [nm(ph, head), S(ph, "CARDINAL", None, f"the model number {n} of the {head} (digits only: a model number, NOT a price, NOT a count)", str(n), exact=True)]
        if suffix: out.append(nm(ph, suffix))
        return out
    ph = f"{n} {head} phones"
    return [S(ph, "CARDINAL", None, f"a COUNT: {n} {head} phones (how many)", str(n), exact=True), nm(ph, head)]


def _unit(rng, sc):
    return rng.choice(UNIT_FOR[sc])


@guard
def g_unicode_math(rng, ctx, k):
    sc = pick_script(ctx)
    kind = pair_memo(ctx, k, "kind", lambda: rng.choice(["frac", "frac", "mixed_glued", "mixed_glued", "slash", "sup", "deg", "sign", "sign", "arith"]))
    odd = bool(k % 2)
    ch = pair_memo(ctx, k, "ch", lambda: rng.choice([c for c in UNICODE_FRACS if not has_symbol(c)]))
    w = pair_memo(ctx, k, "w", lambda: rng.randint(1, 9))
    u = pair_memo(ctx, k, "u", lambda: _unit(rng, sc))
    form0 = pair_memo(ctx, k, "form", lambda: rng.choice(["count", "money", "measure", "percent"]))
    n = pair_memo(ctx, k, "n", lambda: rng.choice({"count": [5, 10, 18, 21, 60, 100, 250, 1200], "money": [99, 499, 500, 999, 2500, 5000, 12000],
                                                   "measure": [2, 5, 10, 25, 40, 120, 500], "percent": [5, 10, 18, 25, 50, 75, 90, 100]}[form0]))
    if kind in ("frac", "mixed_glued", "slash"):
        a, b = FRAC_PARTS[ch]
        form = {"frac": ch, "mixed_glued": f"{w}{ch}", "slash": f"{a}⁄{b}"}[kind]
        what = {"frac": "a vulgar fraction character, written exactly like this (one token)", "mixed_glued": "a mixed number: whole number and fraction character glued, written exactly like this (one token)",
                "slash": "a fraction written with the fraction slash ⁄ (not the ordinary /), written exactly like this (one token)"}[kind]
        if odd: return [S(form, "FRACTION", None, f"{what}; a share or part, NO unit word right after it", exact=True)]
        ph = f"{form} {u}"
        return [S(ph, "MEASURE", None, f"an amount with its unit: {form} {u} (the fraction and the unit together; {what.split(',')[0]})", exact=True)]
    if kind == "sup":
        sup = rng.choice([x for x in ["ft²", "m²", "cm²", "yd²"] if not has_symbol(x)])
        if odd:
            ph = f"{n} {sup}"
            return [S(ph, "MEASURE", None, f"an area {n} {sup} with a space (number, then the unit with its superscript 2; one measure)", exact=True)]
        ph = f"{n}{sup}"
        return [S(ph, "MEASURE", None, f"an area {n}{sup} written glued with no space (one token)", exact=True)]
    if kind == "deg":
        d = pair_memo(ctx, k, "d", lambda: rng.choice(["°C", "°C", "°F", "°"]))
        v = rng.choice([22, 36, 38, 40, 98.6, 101, 180, 45, 90]) if d != "°" else rng.choice([30, 45, 90, 180])
        if odd: return [S(f"{v}{d}", "MEASURE", None, f"a temperature or angle written glued: {v}{d} (one token)", exact=True)]
        return [S(f"{v} {d}", "MEASURE", None, f"a temperature or angle with a space: {v} {d} (two tokens, one measure)", exact=True)]
    if kind == "sign":
        sign = pair_memo(ctx, k, "sign", lambda: rng.choice(SIGNS))
        form = form0
        val = {"count": str(n), "money": f"₹{n}", "measure": f"{n} {u}", "percent": f"{n}%"}[form]
        leaf = {"count": "CARDINAL", "money": "MONEY", "measure": "MEASURE", "percent": "MEASURE"}[form]
        what = {"count": f"a count or age {n}", "money": f"an amount of money {val}", "measure": f"a quantity {val}", "percent": f"a percentage {val}"}[form]
        if odd:
            return [S(f"{sign} {val}", leaf, None, f"the expression '{sign} {val}' written exactly, WITH A SPACE after {sign} ({sign} is a separate token): {what} with a limit / comparison sign before it", val, exact=True)]
        glued = f"{sign}{val}"
        return [S(glued, leaf, None, f"the expression '{glued}' written exactly, with NO space after {sign}: {what}; the sign is glued to the number (one token; a unit, if any, is the next word)",
                  exact=True)]
    # arith: 'a × b = c' with distinct numbers (A) vs 'Brand × Brand' (B, a collaboration, not arithmetic)
    if odd:
        a, b = pair_memo(ctx, k, "ab", lambda: rng.sample([2, 3, 4, 5, 6, 7, 8, 9], 2))
        op = pair_memo(ctx, k, "op", lambda: rng.choice(["×", "÷", "×"]))
        c = a * b if op == "×" else a
        if op == "÷": a, c = a * b, a
        ph = f"{a} {op} {b} = {c}"
        return [S(ph, "CARDINAL", None, f"the arithmetic '{ph}' written exactly with spaces: each number is a count, {op} and = are separate tokens", str(a), exact=True),
                S(ph, "CARDINAL", None, f"(same expression '{ph}')", str(b), exact=True), S(ph, "CARDINAL", None, f"(same expression '{ph}')", str(c), exact=True)]
    b1, b2 = rng.sample(PHONE_BRANDS, 2)
    ph = f"{b1} × {b2}"
    return [S(ph, "NAME", None, f"the collaboration '{ph}' written exactly: two brand names with × between them (× is a separate token, not arithmetic)", b1, "en", exact=True),
            S(ph, "NAME", None, f"(same collaboration '{ph}')", b2, "en", exact=True)]


# ---- homographs: the same romanised word in its Hindi / Tamil sense (A, odd) and its English sense (B, even); PLAIN slots with a planned lang
HOM_HI = {  # word: (Hindi-sense phrases, English-sense phrases)
    "tab": (["tab tak", "tab bhi", "tab se", "tab main"], ["the tab key", "new tab", "Settings tab", "browser tab"]),
    "to": (["to phir", "to aap", "kal to", "agar to"], ["to go", "to pay", "to confirm", "to book"]),
    "do": (["do din", "do log", "do baje", "do minute"], ["do it", "do not", "please do", "do check"]),
    "main": (["main aaunga", "main hoon", "main kal", "main nahi"], ["main road", "main office", "main gate", "main menu"]),
    "me": (["ghar me", "bag me", "city me", "office me"], ["call me", "text me", "me and you", "send me"]),
    "hi": (["aaj hi", "kal hi", "abhi hi", "yahin hi"], ["hi there", "say hi", "hi team", "hi sir"]),
    "par": (["ghar par", "table par", "meeting par", "kitchen par"], ["par value", "below par", "par score", "par rate"]),
    "bas": (["bas itna", "bas ek", "bas yahi", "bas abhi"], []),
    "mat": (["mat karo", "mat jao", "mat bhejo", "mat dena"], ["door mat", "yoga mat", "floor mat", "mouse mat"]),
    "log": (["bahut log", "log aaye", "kuch log", "sab log"], ["log in", "server log", "call log", "error log"]),
    "the": (["wo the", "hum the", "log the", "pehle the"], ["the bus", "the account", "the order", "the form"]),
    "us": (["us din", "us par", "us mahine", "us baar"], ["call us", "contact us", "tell us", "help us"]),
    "is": (["is baar", "is mahine", "is hafte", "is par"], ["it is", "this is", "that is", "what is"]),
    "so": ([], ["so please", "so that", "so sorry", "and so"]),
}
HOM_TA = {
    "than": (["naan than", "neenga than", "adhu than", "inniki than"], ["more than", "less than", "other than", "rather than"]),
    "ipo": (["ipo vaanga", "ipo irukku", "ipo mudiyum", "ipo sollunga"], []),
    "ur": (["ur la", "ur vara", "ungaloda ur", "en ur"], ["ur order", "ur account", "ur phone", "ur number"]),
    "per": (["ungaloda per", "per enna", "per sollunga", "en per"], ["per month", "per person", "per day", "per kg"]),
    "en": (["en phone", "en number", "en name", "en veedu"], []),
}
HOM_DOMAINS = ["mixed", "mixed", "bank", "support", "shopping", "electronics", "food", "courier", "train", "school", "hospital", "govt"]


@guard
def g_homographs(rng, ctx, k):
    table = HOM_HI if ctx["pair"] == "hi-en" else HOM_TA
    word = pair_memo(ctx, k, "w", lambda: rng.choice(sorted(table)))
    native, english = table[word]
    odd = bool(k % 2)
    if not english: sense = "native"
    elif not native: sense = "en"
    else: sense = "native" if odd else "en"
    used = ctx.setdefault("_used", set())
    pool = [x for x in (native if sense == "native" else english) if x not in used] or (native if sense == "native" else english)
    ph = rng.choice(pool)
    used.add(ph)
    nat = "Hindi" if ctx["pair"] == "hi-en" else "Tamil"
    cue = (f"the {nat} word '{word}' (romanised {nat}, NOT the English word spelled the same) in '{ph}'; write it in a {nat} sentence" if sense == "native"
           else f"the ENGLISH word '{word}' in '{ph}' (an English phrase inside the reply)")
    return [S(ph, "PLAIN", None, cue, word, sense, exact=True)]


HOMOGRAPH_SCRIPT = {"hi-en": ("latin", "Hindi in LATIN letters (romanised, as people type it), English words in Latin letters. No Devanagari at all."),
                    "ta-en": ("tanglish", "Tamil in LATIN letters (romanised Tanglish: unga, irukku, pannunga), English words in Latin letters. No Tamil script at all.")}

# C2 mix: five cells with their kept-row targets (weights); bhojpuri and proper_nouns reuse the endterm generators at the C2 sizes.
C2_CELLS = {
    "products_models": (4000, "both", PROD_DOMAINS, g_products_models),
    "unicode_math": (3000, "both", MATH_DOMAINS, g_unicode_math),
    "homographs": (4000, "both", HOM_DOMAINS, g_homographs, {"script_by_pair": HOMOGRAPH_SCRIPT}),
    "bhojpuri": (10000, "hi", BHO_DOMAINS, g_bhojpuri_c2, {"script": "devanagari", "script_text": BHO_SCRIPT_TEXT, "lang_actual": "bho"}),
    "proper_nouns": (4000, "both", PN_DOMAINS, g_proper_nouns),
}


# =================================================================================================================== C3 cells
# 24-hour clocks with hrs and d/m slash dates (1 Dec): the two readings every warm retrain lost against B_s4. The swap rows over the training
# set came mostly from social-media and scripture text (Bible verse numbers rewritten as clocks), so Gemma writes agent replies instead.
# Each cell is a minimal pair: the clock / date on odd messages, the same written shape with the other meaning on even ones.
HRS_DOMAINS = ["train", "train", "flight", "flight", "bus", "hospital", "support", "bank", "courier", "food", "govt", "sms_alert", "smart_home", "mixed"]
SLASH_DOMAINS = ["bank", "courier", "govt", "school", "support", "hospital", "train", "shopping", "society", "realestate", "recipe", "mixed"]
SLASH_CUES = {("hi-en", "latin"): ["se", "tak", "ko", "tak", "ko"], ("hi-en", "devanagari"): ["से", "तक", "को", "तक"],
              ("ta-en", "latin"): ["muthal", "varai", "anniku", "kulla"], ("ta-en", "tamil"): ["முதல்", "வரை", "அன்று", "வரை"]}
SLASH_FRACS = [(1, 2), (1, 4), (3, 4), (2, 3), (1, 3), (3, 8), (5, 8), (2, 5)]
SLASH_UNITS = {"latin": ["kg", "cup", "litre", "km", "inch", "tsp", "acre", "kilo"], "devanagari": ["kg", "किलो", "लीटर", "कप", "km"],
               "tamil": ["kg", "கிலோ", "லிட்டர்", "கப்", "km"]}


def _hhmm24(rng):
    """an hour weighted to the shapes only a 24-hour clock has (13-23, or a leading zero), and minutes"""
    hh = rng.choice(list(range(13, 24)) * 2 + list(range(0, 13)))
    mm = rng.choice(["00", "00", "15", "30", "30", "45"] + [f"{m:02d}" for m in range(5, 60, 5)])
    return hh, mm


@guard
def g_hrs_clock(rng, ctx, k):
    if k % 2:
        hh, mm = _hhmm24(rng)
        form = rng.choice(["colon", "colon", "four"])
        t = f"{hh:02d}:{mm}" if form == "colon" else f"{hh:02d}{mm}"          # 06:30, never 6:30: that shape is the duration below
        hrs = rng.choice(["hrs", "hrs", "hrs", "Hrs", "HRS"])
        phrase = f"{t} {hrs}"
        return [S(phrase, "DATETIME", None, f"a 24-hour CLOCK TIME written {phrase}: WHEN something happens (departure, slot, cut-off, callback). "
                  "Write it exactly so: no am / pm, baje, बजे, மணி or o'clock next to it", phrase, "en", exact=True)]
    h, mm = rng.randint(1, 9), rng.choice(["15", "30", "45", "10", "20", "40", "50"])
    phrase = f"{h}:{mm} {rng.choice(['hrs', 'hrs', 'hours'])}"
    return [S(phrase, "MEASURE", None, f"a DURATION {phrase} ({h} hour{'s' if h > 1 else ''} {int(mm)} minutes): HOW LONG something takes or lasts "
              "(journey, wait, procedure, delay), NOT a clock time", phrase, exact=True)]


@guard
def g_slash_date(rng, ctx, k):
    pair, sc = ctx["pair"], pick_script(ctx)
    if k % 2:
        d, m = rng.randint(1, 28), rng.randint(1, 12)
        t = f"{d}/{m}" if rng.random() < 0.6 else f"{d:02d}/{m:02d}"
        cue = rng.choice(SLASH_CUES[(pair, sc)])
        return [S(f"{t} {cue}", "DATETIME", None, f"the DATE {t} (day {d} of month {m}) followed by '{cue}' (a deadline or start date)", t, exact=True)]
    a, b = rng.choice(SLASH_FRACS)
    u = rng.choice(SLASH_UNITS[sc])
    return [S(f"{a}/{b} {u}", "MEASURE", None, f"the amount {a}/{b} {u} (a FRACTION of a unit, NOT a date)", exact=True)]


# ---- the other classes the warm retrain lost (C2d-warm vs B_s4 on the 7 sets, 1 Dec): dotted short forms, date shapes, money shapes, phones / IDs,
# run times. Conventions are prompt v7c's (SHORT / TITLE / DATETIME / MONEY / PHONE / ID sections).
SHORT_FORMS = [("Vill.", "village"), ("Supdt.", "superintendent"), ("Max.", "maximum, before a number"), ("Min.", "minimum, before a number"),
               ("Approx.", "approximately"), ("Avl. Bal.", "available balance"), ("Bal.", "balance"), ("Dt.", "dated, before a date"), ("Ref.", "reference"),
               ("Opp.", "opposite"), ("Govt.", "government"), ("Dept.", "department"), ("Qty.", "quantity"), ("Amt.", "amount"), ("Stn.", "station"),
               ("Jn.", "junction"), ("Rd.", "road"), ("Hosp.", "hospital"), ("w.e.f.", "with effect from"), ("A/c", "account"), ("F/U", "follow-up"),
               ("S/o", "son of"), ("C/o", "care of"), ("Tab.", "tablet"), ("Inj.", "injection"), ("Nr.", "near"), ("Teh.", "tehsil"), ("Dist.", "district"),
               ("Addl.", "additional"), ("Asst.", "assistant"), ("Mgr.", "manager"), ("Regd.", "registered"), ("Pvt.", "private"), ("Ltd.", "limited"),
               ("Estd.", "established"), ("Sr.", "senior"), ("Insp.", "inspector"), ("Univ.", "university"), ("Mkt.", "market")]
TITLES_LATIN = ["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Smt.", "Shri", "Er.", "Adv.", "Capt."]
SHORT_DOMAINS = ["bank", "sms_alert", "govt", "hospital", "pharmacy", "courier", "society", "realestate", "court", "jobs", "school", "support", "mixed"]
MONTH_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


@guard
def g_short_forms(rng, ctx, k):
    if k % 2:
        sf, means = rng.choice(SHORT_FORMS)
        return [S(sf, "SHORT", None, f"the written short form {sf} ({means}), used inside the sentence, NOT a name", sf, "en", exact=True)]
    first, last = person(rng, ctx["pair"])
    t = rng.choice(TITLES_LATIN)
    return [S(f"{t} {first} {last}", "TITLE", None, f"the person {first} {last} addressed with the title {t}", t, "en", exact=True),
            S(f"{first} {last}", "NAME", None, f"the person's name {first} {last}")]


DATE_DOMAINS = ["bank", "govt", "court", "school", "hospital", "jobs", "invest", "support", "courier", "realestate", "mixed"]


def _date_shape(rng):
    y, m, d = rng.randint(2024, 2028), rng.randint(1, 12), rng.randint(1, 28)
    return rng.choice([f"{y}-{m:02d}-{d:02d}", f"{d:02d}-{m:02d}-{y % 100:02d}", f"{d:02d}-{m:02d}-{y}", f"{d}/{m}/{y}", f"{d:02d}.{m:02d}.{y}",
                       f"{MONTH_FULL[m - 1]} {d}, {y}", f"{MONTH_FULL[m - 1][:3]} {d}", f"{d} {MONTH_FULL[m - 1]} {y}", f"{d}/{m}/{rng.randint(1960, 2005)}"])


@guard
def g_date_formats(rng, ctx, k):
    if k % 2:
        t = _date_shape(rng)
        return [S(t, "DATETIME", None, f"the calendar DATE {t}, written exactly like this")]
    if rng.random() < 0.5:
        t = f"{rng.randint(1, 12):02d}/{rng.randint(26, 32)}"
        return [S(f"expiry {t}", "DATETIME", None, f"a card's expiry month/year {t}", t, exact=True)]
    t = f"{rng.randint(2, 400)}/{rng.randint(1, 99)}"
    return [S(f"{rng.choice(['H.No.', 'plot no.', 'flat', 'door no.'])} {t}", "ID", None, f"the house / plot number {t} (an address, NOT a date or fraction)", t, exact=True)]


def _indian(n):
    s = str(n); head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2: parts.insert(0, head[-2:]); head = head[:-2]
    return ",".join(([head] if head else []) + parts + [tail]) if len(s) > 3 else s


MONEY_DOMAINS = ["bank", "realestate", "invest", "shopping", "jewellery", "jobs", "sms_alert", "mixed"]


@guard
def g_money_formats(rng, ctx, k):
    sc = pick_script(ctx)
    n = rng.choice([rng.randint(1000, 99999), rng.randint(100000, 9999999), rng.randint(10000000, 99999999)])
    if k % 2:
        cur = rng.choice(["₹", "Rs. ", "INR ", "ரூ." if sc == "tamil" else "रु." if sc == "devanagari" else "Rs."])
        kind = rng.choice(["grouped", "grouped", "slash", "lakh_thousand", "usd"])
        if kind == "lakh_thousand":
            t = f"{rng.randint(1, 9)} lakh {rng.choice([10, 20, 25, 50, 75])} {rng.choice(['thousand', 'Thousand', 'hazaar'])}"
        elif kind == "usd": t = f"{rng.choice(['USD', '$', 'AED', 'EUR'])} {rng.randint(10, 9999):,}.{rng.randint(0, 99):02d}".replace("$ ", "$")
        else: t = f"{cur}{_indian(n)}" + ("/-" if kind == "slash" else "")
        return [S(t, "MONEY", None, f"the amount of money {t}, written exactly like this")]
    t = _indian(n)
    noun = rng.choice(["log", "members", "visitors", "users", "votes", "steps", "views", "students"])
    return [S(f"{t} {noun}", "CARDINAL", None, f"a COUNT of {noun}: {t} (NOT money)", t, exact=True)]


PHONE_DOMAINS = ["support", "flight", "bank", "traffic", "courier", "govt", "fitness", "mixed", "jobs"]
STATES = ["HR", "DL", "MH", "KA", "TN", "UP", "RJ", "GJ", "KL", "AP", "TS", "WB", "PB", "MP"]


@guard
def g_phone_id(rng, ctx, k):
    if k % 2:
        t = rng.choice([f"+1 ({rng.randint(201, 989)}) 555-{rng.randint(0, 9999):04d}", f"+44 20 {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}",
                        f"+971 50 {rng.randint(100, 999)} {rng.randint(1000, 9999)}", f"+91-{rng.randint(70000, 99999)}-{rng.randint(10000, 99999)}",
                        f"+65 {rng.randint(6000, 9999)} {rng.randint(1000, 9999)}", f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}"])
        return [S(t, "PHONE", None, f"a phone number {t} to call or message, written exactly like this", lang="en")]
    if rng.random() < 0.5:
        t = f"{rng.choice(STATES)} {rng.randint(1, 99):02d} {rng.choice(['A', 'EB', 'PA', 'BX', 'CM', 'F'])} {rng.randint(1000, 9999)}"
        return [S(t, "ID", None, f"the vehicle registration number {t}", lang="en", exact=True)]
    noun = rng.choice(["bib number", "roll number", "token no.", "member ID", "ticket no.", "employee ID"])
    t = str(rng.randint(1000, 99999))
    return [S(f"{noun} {t}", "ID", None, f"the {noun} {t} (a number read digit by digit, NOT a count)", t, "en", exact=True)]


RUN_DOMAINS = ["fitness", "fitness", "football", "cricket", "radio", "mixed"]


@guard
def g_run_times(rng, ctx, k):
    pair, sc = ctx["pair"], pick_script(ctx)
    if k % 2:
        t = f"{rng.randint(12, 59)}:{rng.randint(0, 59):02d}"
        what = rng.choice(["the 5 km run", "the 10 km run", "the half marathon split", "the swim", "the podcast episode", "the cycling lap"])
        return [S(t, "MEASURE", None, f"a TIME TAKEN of {t} (minutes:seconds) for {what}: how long it lasted, NOT a clock time", t, exact=True)]
    if rng.random() < 0.5:
        t = f"{rng.randint(1, 12)}:{rng.choice(['00', '15', '30', '45'])}"
        w = {"devanagari": "बजे", "tamil": "மணிக்கு"}.get(sc, "baje" if pair == "hi-en" else "manikku")
        return [S(f"{t} {w}", "DATETIME", None, f"the clock time {t} {w} (when the run / match starts)")]
    t = f"{rng.randint(10, 30)}.{rng.randint(0, 9)} {rng.choice(['kmpl', 'km/h', 'kmph', 'min/km', 'bpm'])}"
    return [S(t, "MEASURE", None, f"the measured value {t}")]


ROMAN = [("I", 1), ("II", 2), ("III", 3), ("IV", 4), ("V", 5), ("VI", 6), ("VII", 7), ("VIII", 8), ("IX", 9), ("X", 10), ("XI", 11), ("XII", 12)]
ROMAN_HEADS = ["Class", "Sem", "Semester", "Part", "Phase", "Standard", "Std", "Grade", "Paper", "Volume", "Level", "Schedule"]
ACRONYMS = ["XYZ", "ABC", "RJ", "PNR", "UHID", "MRN", "UTR", "SHG", "CSC", "BPL", "RTO", "DM", "SDM", "NOC", "TC", "PG", "HOD", "QR"]
ROMAN_DOMAINS = ["school", "school", "govt", "jobs", "court", "hospital", "train", "support", "mixed"]


@guard
def g_roman_letters(rng, ctx, k):
    if k % 2:
        rom, n = rng.choice(ROMAN)
        head = rng.choice(ROMAN_HEADS)
        return [S(f"{head} {rom}", "CARDINAL", None, f"{head} {rom} (the Roman numeral {rom} = {n}, said as a number)", rom, exact=True)]
    a = rng.choice(ACRONYMS)
    a = a.lower() if a in ("PNR", "UTR", "QR") and rng.random() < 0.3 else a
    return [S(a, "LETTERS", None, f"the short form {a}, spelled letter by letter (a code word, NOT a person's or company's name)", a, "en", exact=True)]


# ---- C3b (1 Dec, after C2f0-warm): a fraction before a counted noun stays FRACTION (2½ roti), a unit written as a symbol is MEASURE
# (36.6°C, 5 m²). The suite's held-out symbols (m³, ℃, ℉, km², mm³) and held-out count nouns are never written (guard + the tables).
COUNT_FOODS = {"latin": ["roti", "chapati", "paratha", "puri", "laddoo", "samosa", "dosa", "idli", "apple", "banana", "kela", "biscuit", "slice", "cookie"],
               "devanagari": ["रोटी", "पराठा", "पूरी", "लड्डू", "समोसा", "केला", "सेब", "बिस्कुट"],
               "tamil": ["இட்லி", "தோசை", "சப்பாத்தி", "பூரி", "லட்டு", "வாழைப்பழம்", "ஆப்பிள்"]}
FRAC_UNITS = {"latin": ["kg", "litre", "cup", "km", "metre", "inch"], "devanagari": ["kg", "किलो", "लीटर", "कप", "km"], "tamil": ["kg", "கிலோ", "லிட்டர்", "கப்", "km"]}
SYMBOL_UNITS = ["°C", "°F", "°", "m²", "ft²", "cm²", "cm³", "km/h", "m/s", "kg/m²", "µg", "mm", "kWh"]
FRAC_DOMAINS = ["recipe", "recipe", "food", "food", "fitness", "mixed", "shopping"]
SYMBOL_DOMAINS = ["weather", "weather", "hospital", "realestate", "electronics", "fitness", "fuel", "mixed"]


def _frac_form(rng):
    ch, n, d = rng.choice([("½", 1, 2), ("¼", 1, 4), ("¾", 3, 4), ("⅓", 1, 3)])
    w = rng.randint(1, 4)
    return rng.choice([f"{w}{ch}", ch, f"{n}/{d}", f"{w} {n}/{d}", f"{w} {ch}"])


@guard
def g_fraction_count(rng, ctx, k):
    sc = pick_script(ctx)
    f = pair_memo(ctx, k, "f", lambda: _frac_form(rng))
    if k % 2:
        noun = rng.choice(COUNT_FOODS[sc])
        return [S(f"{f} {noun}", "FRACTION", None, f"{f} {noun}: a fractional COUNT of {noun} (a thing, not a unit of measure)", f, exact=True)]
    u = rng.choice(FRAC_UNITS[sc])
    return [S(f"{f} {u}", "MEASURE", None, f"the amount {f} {u} (a fraction WITH a unit: one measure)", exact=True)]


@guard
def g_unit_symbols(rng, ctx, k):
    if k % 2:
        u = rng.choice(SYMBOL_UNITS)
        v = {"°C": f"{rng.randint(15, 45)}.{rng.randint(0, 9)}", "°F": f"{rng.randint(95, 104)}.{rng.randint(0, 9)}", "°": str(rng.randint(10, 45))}.get(u, str(rng.randint(2, 900)))
        t = f"{v}{u}" if u.startswith("°") or rng.random() < 0.4 else f"{v} {u}"
        return [S(t, "MEASURE", None, f"the measured value {t}, written exactly so (the unit as a symbol)", exact=True)]
    ch = rng.choice(["½", "¼", "¾", "⅓", "⅔"])
    noun = rng.choice(["hissa", "part", "share", "portion"])
    return [S(f"{ch} {noun}", "FRACTION", None, f"a {ch} {noun} of something (a bare fraction, no unit)", ch, exact=True)]


C3_CELLS = {
    "hrs_clock": (3000, "both", HRS_DOMAINS, g_hrs_clock),
    "slash_date": (2000, "both", SLASH_DOMAINS, g_slash_date),
    "short_forms": (3000, "both", SHORT_DOMAINS, g_short_forms),
    "date_formats": (2000, "both", DATE_DOMAINS, g_date_formats),
    "money_formats": (1500, "both", MONEY_DOMAINS, g_money_formats),
    "phone_id": (1500, "both", PHONE_DOMAINS, g_phone_id),
    "run_times": (1000, "both", RUN_DOMAINS, g_run_times),
    "roman_letters": (1500, "both", ROMAN_DOMAINS, g_roman_letters),
    "fraction_count": (1500, "both", FRAC_DOMAINS, g_fraction_count),
    "unit_symbols": (1500, "both", SYMBOL_DOMAINS, g_unit_symbols),
}


# =================================================================================================================== C4 cells
# Unit shapes (1 Dec): every tagger since V2 split dimensions (40 x 30 x 20 cm -> SCORE + plain unit), read 220 V as money, spelled 5 CM /
# 20 MP, merged several ₹ amounts into one span. Gemma writes the replies; Gemma + Qwen label them under prompt v7d (which states these
# conventions). Minimal pairs: the measure on odd messages, a near shape with another class on even ones.
UNIT_DOMAINS = ["electronics", "electronics", "shopping", "courier", "hospital", "pharmacy", "realestate", "fitness", "smart_home", "weather", "fuel", "mixed"]
LEN_U = ["cm", "cm", "mm", "m", "ft", "inch"]
TECH = [("V", lambda r: rng_choice(r, [3.7, 5, 12, 110, 220, 230, 240])), ("W", lambda r: rng_choice(r, [5, 18, 25, 45, 65, 100, 1000, 1500])),
        ("A", lambda r: rng_choice(r, [1, 2, 3, 5, 10, 16])), ("mAh", lambda r: rng_choice(r, [3000, 4500, 5000, 6000, 10000, 20000])),
        ("Hz", lambda r: rng_choice(r, [50, 60, 90, 120, 144])), ("GHz", lambda r: rng_choice(r, [2.4, 5, 3.2])), ("MP", lambda r: rng_choice(r, [12, 48, 50, 64, 108, 200])),
        ("kW", lambda r: rng_choice(r, [1.5, 2, 3, 5, 7.4])), ("KG", lambda r: rng_choice(r, [2, 5, 10, 25])), ("CM", lambda r: rng_choice(r, [5, 15, 30, 45])),
        ("GB", lambda r: rng_choice(r, [4, 8, 64, 128, 256])), ("TB", lambda r: rng_choice(r, [1, 2, 4]))]
SCIENCE = [("psi", [28, 32, 35, 120]), ("bar", [2, 5, 10]), ("rpm", [800, 1500, 3000, 7200]), ("ppm", [5, 10, 50, 400]), ("°C", [-5, 4, 25, 36.6, 102]),
           ("km/h", [40, 60, 80, 120]), ("mA", [100, 500, 2000]), ("bhp", [74, 88, 120, 150]), ("hp", [1, 2, 5]), ("kWh", [5, 120, 350]), ("Mbps", [50, 100, 300])]


def rng_choice(rng, xs):
    v = rng.choice(xs)
    return str(v)


def _fmt(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


@guard
def g_c4_dims(rng, ctx, k):
    if k % 2:
        n = rng.choice([2, 3, 3]); nums = [str(rng.randint(5, 200)) for _ in range(n)]; u = rng.choice(LEN_U)
        sep = rng.choice(["x", "x", "x", "X", "×"])
        t = (sep.join(nums) + " " + u) if rng.random() < 0.3 else (f" {sep} ".join(nums) + " " + u)
        return [S(t, "MEASURE", None, f"the size {t} (dimensions: one measure, written exactly like this)", exact=True)]
    t = rng.choice(["24x7", "3 x 4", "2x2"])
    return [S(t, "SCORE", None, f"{t} written exactly so, with NO unit after it (support hours or a grid, not a size)", exact=True)]


@guard
def g_c4_products(rng, ctx, k):
    if k % 2:
        a = rng.randint(2, 6); n, u = rng.choice([(500, "mg"), (650, "mg"), (250, "ml"), (1, "litre"), (200, "g"), (2, "kg"), (100, "ml")])
        t = f"{a} {rng.choice(['x', 'x', '×'])} {n} {u}"
        return [S(t, "MEASURE", None, f"{t}: {a} packs / doses of {n} {u} (one measure, written exactly like this)", exact=True)]
    a = rng.randint(2, 6); noun = rng.choice(["tablets", "packets", "bottles", "boxes"])
    return [S(f"{a} {noun}", "CARDINAL", None, f"{a} {noun} (a count of things, no unit)", str(a), exact=True)]


@guard
def g_c4_tech(rng, ctx, k):
    if k % 2:
        u, val = rng.choice(TECH); v = val(rng)
        t = f"{v}{u}" if rng.random() < 0.3 else f"{v} {u}"
        return [S(t, "MEASURE", None, f"the technical value {t} (a number with its unit, written exactly like this)", exact=True)]
    v = rng.choice([220, 45, 999, 1499, 65]); t = f"₹{v}"
    return [S(t, "MONEY", None, f"the price {t} (money)", exact=True)]


@guard
def g_c4_science(rng, ctx, k):
    if k % 2:
        u, vals = rng.choice(SCIENCE); v = _fmt(rng.choice(vals))
        t = f"{v}{u}" if u.startswith("°") else f"{v} {u}"
        return [S(t, "MEASURE", None, f"the measured value {t} (a number with its unit, written exactly like this)", exact=True)]
    n = rng.randint(2, 40); noun = rng.choice(["readings", "sensors", "machines", "tests"])
    return [S(f"{n} {noun}", "CARDINAL", None, f"{n} {noun} (a count)", str(n), exact=True)]


@guard
def g_c4_money_multi(rng, ctx, k):
    tot = rng.randint(500, 9000); fee = rng.randint(50, 600); base = tot - fee
    if k % 2:
        what = rng.choice(["delivery", "GST", "service fee", "convenience fee"])
        return [S(f"₹{tot:,}", "MONEY", None, "the total amount", exact=True),
                S(f"₹{base:,}", "MONEY", None, f"the item price ₹{base:,}, written in brackets with the next part: (₹{base:,} + ₹{fee:,} {what})", exact=True),
                S(f"₹{fee:,}", "MONEY", None, f"the {what} ₹{fee:,} after a + sign", exact=True)]
    return [S(f"₹{tot:,}", "MONEY", None, "the total amount (one amount only)", exact=True)]


C4_CELLS = {
    "c4_dims": (2500, "both", UNIT_DOMAINS, g_c4_dims),
    "c4_products": (1500, "both", ["pharmacy", "pharmacy", "hospital", "shopping", "food", "mixed"], g_c4_products),
    "c4_tech": (2500, "both", UNIT_DOMAINS, g_c4_tech),
    "c4_science": (2000, "both", ["weather", "fuel", "smart_home", "electronics", "hospital", "mixed", "fitness"], g_c4_science),
    "c4_money_multi": (1500, "both", ["shopping", "food", "courier", "bank", "electronics", "mixed"], g_c4_money_multi),
}


# ------------------------------------------------------------------------------------------------------------------ C5 (2 Dec)
# Spoken-as language (tags.md): an Indian word in Latin letters is native even inside an English sentence ("2 Paneer Tikka and 1 Butter
# Naan"). Gemma writes replies around these words; the slots fix no lang (the v7d labels are the old convention and reconcile would drop
# a planned native lang), spoken_lang.py relabels, and c5_filter.py keeps a row only when every listed Indian word came out native and every
# English contrast word en. The regress held-out words (heldout_vocab.json indian_words) are never listed (write.py drops rows holding them).
C5_HI = ["paneer", "naan", "tikka", "roti", "dal", "makhani", "biryani", "samosa", "chai", "lassi", "masala", "pakora", "paratha", "kulfi",
         "halwa", "ladoo", "poha", "khichdi", "korma", "kofta", "tandoori", "raita", "chaat", "golgappa", "pav", "bhaji", "achaar", "ghee",
         "atta", "besan", "sabzi", "aloo", "gobi", "palak", "matar", "bhindi", "paise", "paisa", "lakh", "crore", "Diwali", "Holi", "Navratri",
         "Rakhi", "puja", "aarti", "prasad", "mandir", "gurudwara", "mela", "shaadi", "mehendi", "sangeet", "challan", "aadhaar", "kirana",
         "dhaba", "jugaad", "chowk", "bazaar", "mohalla", "panchayat", "tehsil", "kurta", "saree", "lehenga", "sherwani", "chappal", "ji",
         "bhaiya", "didi", "beta", "sahab", "chacha", "mithai", "namkeen", "thela", "tiffin", "dabba", "chawal", "dahi", "jeera", "haldi"]
C5_TA = ["dosa", "idli", "vadai", "sambar", "pongal", "uttapam", "appam", "idiyappam", "puttu", "kootu", "poriyal", "payasam", "kaapi",
         "biryani", "parotta", "kothu", "sundal", "bajji", "bonda", "adai", "avial", "sadam", "paneer", "naan", "chapathi", "paise", "lakh",
         "crore", "Pongal", "Deepavali", "Karthigai", "kolam", "kovil", "thiruvizha", "jallikattu", "pooja", "prasadam", "archanai", "anna",
         "akka", "amma", "appa", "thambi", "saar", "veshti", "pavadai", "kadai", "maavu", "chutney", "thayir", "vathal", "mysorepak", "halwa",
         "Thai", "Aadi", "Chithirai", "mandapam", "thali"]
C5_TA = [w for w in C5_TA if w != "thali"]                       # thali is a regress held-out word
C5_EN = ["butter", "chicken", "cheese", "combo", "plate", "order", "bill", "delivery", "extra", "spicy", "family pack", "coupon", "refund",
         "ticket", "booking", "payment", "invoice", "receipt", "dessert", "starter", "gift", "offer"]
C5_DOMAINS = ["food", "food", "food", "food", "recipe", "shopping", "courier", "mixed", "mixed", "mixed"]   # mixed: any everyday task (civic and festival words)
ENGLISH_SCRIPT = ("An ENGLISH reply: English sentences in Latin letters, as an Indian customer-service agent writes in English. The Indian "
                  "words given in the items stay in Latin letters exactly as given, inside the English sentences. No Devanagari or Tamil script.")
C5_ENGLISH_SCRIPT = {"hi-en": ("latin", ENGLISH_SCRIPT), "ta-en": ("tanglish", ENGLISH_SCRIPT)}
ENGLISH_CELLS = {"c5_english"}                                   # write.py skips the Hindi / Tamil function-word gate for these


def _c5_words(ctx):
    return C5_HI if ctx["pair"] == "hi-en" else C5_TA


@guard
def g_c5(rng, ctx, k):
    words = _c5_words(ctx); used = ctx.setdefault("_used", set())
    pool = [w for w in words if w not in used] or words
    n = rng.choice([1, 1, 2, 2, 3])
    out = []
    for w in rng.sample(pool, min(n, len(pool))):
        used.add(w); out.append(S(w, "PLAIN", None, f"the Indian word '{w}' in Latin letters, exactly as written here", w, exact=True))
    if rng.random() < 0.5:
        e = rng.choice(C5_EN)
        if all(e != s["phrase"] for s in out): out.append(S(e, "PLAIN", None, f"the English word(s) '{e}'", e, exact=True))
    return out


C5_CELLS = {
    "c5_english": (4000, "both", C5_DOMAINS, g_c5, {"script_by_pair": C5_ENGLISH_SCRIPT}),
    "c5_mixed": (2500, "both", C5_DOMAINS, g_c5, {"script_by_pair": HOMOGRAPH_SCRIPT}),
}
