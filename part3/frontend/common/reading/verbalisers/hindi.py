"""Hindi number words: cardinals (लाख, करोड़), quantities with the idiomatic fractions (डेढ़, ढाई, साढ़े, सवा, पौने), ordinals,
years (1100-1999 as 'उन्नीस सौ ...'), parts of the day for clock times."""
from __future__ import annotations

from frontend.common.reading.verbalisers.english import format_decimal, split_decimal

NUM = ["शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ", "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस", "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस", "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस", "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास", "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ", "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर", "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उनासी", "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अठासी", "नवासी", "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे"]
assert len(NUM) == 100
ORDINALS = {1: "पहला", 2: "दूसरा", 3: "तीसरा", 4: "चौथा", 6: "छठा"}


def cardinal(n: int) -> str:
    if n < 100:
        return NUM[n]
    parts = []
    cr, n = divmod(n, 10 ** 7)
    if cr:
        parts += [cardinal(cr), "करोड़"]
    lk, n = divmod(n, 10 ** 5)
    if lk:
        parts += [NUM[lk], "लाख"]
    th, n = divmod(n, 1000)
    if th:
        parts += [NUM[th], "हज़ार"]
    h, n = divmod(n, 100)
    if h:
        parts += [NUM[h], "सौ"]
    if n:
        parts.append(NUM[n])
    return " ".join(parts)


def point_digits(v) -> str:
    return " ".join(NUM[int(c)] for c in format_decimal(v).split(".")[1])


def quantity(v) -> list[str]:
    """Readings of a possibly fractional quantity, canonical first: 2.5 -> ['ढाई', 'दो दशमलव पाँच']."""
    ip, frac = split_decimal(v)
    if frac == 0:
        return [cardinal(ip)]
    dec = cardinal(ip) + " दशमलव " + point_digits(v)
    if ip == 0:
        return ["आधा", dec] if frac == 0.5 else [dec]
    if frac == 0.5:
        if ip == 1:
            return ["डेढ़", dec]
        if ip == 2:
            return ["ढाई", dec]
        return ["साढ़े " + cardinal(ip), dec]
    if frac == 0.25:
        return ["सवा", "सवा एक", dec] if ip == 1 else ["सवा " + cardinal(ip), dec]
    if frac == 0.75:
        return ["पौने " + cardinal(ip + 1), dec]
    return [dec]


def ordinal(n) -> str:
    n = int(n)
    return ORDINALS.get(n, f"{cardinal(n)}वां")


def ordinal_oblique(n) -> str:
    """The form before a noun: दूसरे शनिवार, पाँचवें शनिवार."""
    w = ordinal(n)
    return w[:-1] + "े" if w.endswith("ा") else w[:-2] + "ें"


def ordinal_oblique_word(w: str) -> str:
    """दसवां -> दसवें, चौथा -> चौथे (an ordinal word already spoken)."""
    return w[:-2] + "ें" if w.endswith("वां") else w[:-1] + "े" if w.endswith("ा") else w


def year(y) -> str:
    """1100-1999 as 'उन्नीस सौ सैंतालीस'; everything else the cardinal."""
    y = int(y)
    if 1100 <= y <= 1999:
        hi, lo = divmod(y, 100)
        return f"{NUM[hi]} सौ" + (f" {NUM[lo]}" if lo else "")
    return cardinal(y)


def daypart(h: int, ap: str) -> str:
    """Part of the day before a 12-hour clock time: सुबह / दोपहर / शाम / रात."""
    if ap == "am":
        return "सुबह" if 4 <= h <= 11 else "रात"
    return "दोपहर" if h == 12 or h <= 3 else "शाम" if h <= 7 else "रात"


def digits(s: str) -> str:
    return " ".join(NUM[int(c)] for c in s)
