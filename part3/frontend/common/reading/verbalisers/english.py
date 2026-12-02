"""English number words in the Indian system (lakh, crore): cardinals, ordinals, years, decimal quantities."""
from __future__ import annotations

from decimal import ROUND_FLOOR, Decimal

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
ORD_ONES = {"one": "first", "two": "second", "three": "third", "four": "fourth", "five": "fifth",
            "six": "sixth", "seven": "seventh", "eight": "eighth", "nine": "ninth", "ten": "tenth",
            "eleven": "eleventh", "twelve": "twelfth", "thirteen": "thirteenth", "fourteen": "fourteenth",
            "fifteen": "fifteenth", "sixteen": "sixteenth", "seventeen": "seventeenth",
            "eighteen": "eighteenth", "nineteen": "nineteenth", "twenty": "twentieth", "thirty": "thirtieth"}


def lt100(n: int) -> str:
    if n < 20:
        return ONES[n]
    t, o = divmod(n, 10)
    return TENS[t] + ("" if o == 0 else " " + ONES[o])


def cardinal(n: int) -> str:
    """'twelve lakh forty five thousand six hundred seventy eight'."""
    if n < 100:
        return lt100(n)
    parts = []
    cr, n = divmod(n, 10 ** 7)
    if cr:
        parts += [cardinal(cr), "crore"]
    lk, n = divmod(n, 10 ** 5)
    if lk:
        parts += [lt100(lk), "lakh"]
    th, n = divmod(n, 1000)
    if th:
        parts += [lt100(th), "thousand"]
    h, n = divmod(n, 100)
    if h:
        parts += [ONES[h], "hundred"]
    if n:
        parts.append(lt100(n))
    return " ".join(parts)


def cardinal_intl(n: int) -> str:
    """The international system (a foreign amount of a million or more): 780000000 -> 'seven hundred eighty million'."""
    parts = []
    for div, word in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        q, n = divmod(n, div)
        if q:
            parts += [cardinal_intl(q), word]
    if n or not parts:
        parts.append(cardinal(n))
    return " ".join(parts)


def ordinal(n) -> str:
    """Any size: 101 -> one hundred first, 57334 -> fifty seven thousand three hundred thirty fourth."""
    w = cardinal(int(n))
    *head, last = w.split()
    return " ".join(head + [ORD_ONES.get(last, (last[:-1] + "ieth") if last.endswith("y") else last + "th")])


def year(y: int) -> list[str]:
    """Readings of a year, the first one canonical: 2025 -> ['twenty twenty five', 'two thousand twenty five'];
    1906 -> nineteen oh six, 1900 -> nineteen hundred; 2000-2009 and a whole thousand (1000, 3000) as the cardinal."""
    hi, lo = divmod(y, 100)
    if 2000 <= y <= 2009 or (y >= 1000 and y % 1000 == 0) or not hi:
        return [cardinal(y)]
    head = f"{lt100(hi)} hundred" if lo == 0 else f"{lt100(hi)} oh {ONES[lo]}" if lo < 10 else f"{lt100(hi)} {lt100(lo)}"
    return [head, cardinal(y)]


def split_decimal(v):
    """Split the represented coefficient without rounding it into another value or a half."""
    value = Decimal(str(v))
    ip = int(value.to_integral_value(rounding=ROUND_FLOOR))
    fraction = value - ip
    return ip, fraction if isinstance(v, Decimal) else float(fraction)


def format_decimal(v) -> str:
    """Spell the represented value in fixed notation; trim only insignificant zeros."""
    s = format(Decimal(str(v)), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def point_digits(v) -> str:
    """Digits after the decimal point, read one by one: 2.75 -> 'seven five'."""
    return " ".join(ONES[int(c)] for c in format_decimal(v).split(".")[1])


def quantity(v) -> list[str]:
    """Readings of a possibly fractional quantity, canonical first: 2.5 -> ['two point five', 'two and a half']."""
    ip, frac = split_decimal(v)
    if frac == 0:
        return [cardinal(ip)]
    dec = cardinal(ip) + " point " + point_digits(v)
    if ip == 0:
        return ["half", dec] if frac == 0.5 else [dec]
    alts = [dec]
    if frac == 0.5:
        alts.append(f"{cardinal(ip)} and a half")
    if frac == 0.25:
        alts.append(f"{cardinal(ip)} and a quarter")
    if frac == 0.75:
        alts.append(f"{cardinal(ip)} and three quarters")
    return alts


def digits(s: str) -> str:
    """Digit string read digit by digit."""
    return " ".join(ONES[int(c)] for c in s)
