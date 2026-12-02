"""Tamil number words: cardinals with the fused and combining forms and sandhi (பன்னிரண்டாயிரத்து நானூற்று ஐம்பது),
quantities (இரண்டரை), ordinals, the dative case for per-unit readings, clock-hour tables."""
from __future__ import annotations

import re

from frontend.common.reading.verbalisers.english import format_decimal, split_decimal

ZERO_TO_19 = ["பூஜ்யம்", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது",
              "பத்து", "பதினொன்று", "பன்னிரண்டு", "பதின்மூன்று", "பதினான்கு", "பதினைந்து", "பதினாறு", "பதினேழு",
              "பதினெட்டு", "பத்தொன்பது"]
TENS = ["", "", "இருபது", "முப்பது", "நாற்பது", "ஐம்பது", "அறுபது", "எழுபது", "எண்பது", "தொண்ணூறு"]
# tens stem (without its final consonant) + that consonant, joined to a unit with the vowel sandhi:
# இருபத் + து + மூன்று -> இருபத்துமூன்று, இருபத் + தைந்து -> இருபத்தைந்து, தொண்ணூற் + றொன்று -> தொண்ணூற்றொன்று
TEN_STEM = ["", "", ("இருபத்", "த"), ("முப்பத்", "த"), ("நாற்பத்", "த"), ("ஐம்பத்", "த"), ("அறுபத்", "த"),
            ("எழுபத்", "த"), ("எண்பத்", "த"), ("தொண்ணூற்", "ற")]
UNIT_JOIN = ["", "ொன்று", "ிரண்டு", "ுமூன்று", "ுநான்கு", "ைந்து", "ாறு", "ேழு", "ெட்டு", "ொன்பது"]
HUNDREDS = ["", "நூறு", "இருநூறு", "முந்நூறு", "நானூறு", "ஐந்நூறு", "அறுநூறு", "எழுநூறு", "எண்ணூறு", "தொள்ளாயிரம்"]
HUNDREDS_C = ["", "நூற்று", "இருநூற்று", "முந்நூற்று", "நானூற்று", "ஐந்நூற்று", "அறுநூற்று", "எழுநூற்று",
              "எண்ணூற்று", "தொள்ளாயிரத்து"]
DOUBLE = {"க": "க்", "ச": "ச்", "த": "த்", "ப": "ப்"}
# clock words: hours 1-12, half hours, colloquial variants (used by the TIME readings and the value scorer)
DIGIT = ["பூஜ்யம்", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது",
         "பத்து", "பதினொன்று", "பன்னிரண்டு"]
HOUR = ["", "ஒரு", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது", "பத்து",
        "பதினொரு", "பன்னிரண்டு"]
HALF_HOUR = ["", "ஒன்றரை", "இரண்டரை", "மூன்றரை", "நான்கரை", "ஐந்தரை", "ஆறரை", "ஏழரை", "எட்டரை", "ஒன்பதரை",
             "பத்தரை", "பதினொன்றரை", "பன்னிரண்டரை"]
HOUR_ALT = {2: "ரெண்டு", 3: "மூணு", 4: "நாலு", 5: "அஞ்சு"}
HALF_HOUR_ALT = {2: "ரெண்டரை", 4: "நாலரை"}
SCALE = {"crore": "கோடி", "lakh": "லட்சம்", "million": "மில்லியன்", "billion": "பில்லியன்"}


def lt100(n: int) -> str:
    if n < 20:
        return ZERO_TO_19[n]
    t, u = divmod(n, 10)
    if not u:
        return TENS[t]
    stem, cons = TEN_STEM[t]
    return stem + cons + UNIT_JOIN[u]


def join(parts) -> str:
    """Join number parts; after a combining form ending -த்து/-ற்று a following க/ச/த/ப doubles onto it."""
    out = [p for p in parts if p]
    for i in range(len(out) - 1):
        if out[i].endswith(("த்து", "ற்று")) and out[i + 1][0] in DOUBLE:
            out[i] += DOUBLE[out[i + 1][0]]
    return " ".join(out)


def lt1000(n: int) -> str:
    if n < 100:
        return lt100(n)
    h, r = divmod(n, 100)
    return join([HUNDREDS_C[h], lt100(r)]) if r else HUNDREDS[h]


def thousands(t: int, combining: bool) -> str:
    """The thousands part: ஆயிரம் / ஆயிரத்து (combining, something follows); 3000 is மூவாயிரம், and so is the 3 of 23 to
    93 thousand (இருபத்து மூவாயிரத்து), 1 of 21 to 91 thousand is ஓர் (முப்பத்தோராயிரத்து). The gold readings of the
    Tamil validation split use only these two forms for X3 thousand (7 facts, none the other way) and X1 thousand
    (3 facts with ஓர், 2 with ஒரு ஆயிரம், none with ஒன்றாயிரம்); eval/experiments/questionnaire/hi_ta_decode.py."""
    if t == 3:
        return "மூவாயிரத்து" if combining else "மூவாயிரம்"
    base = "ஆயிரத்து" if combining else "ஆயிரம்"
    if t == 1:
        return base
    if 20 < t < 100 and t % 10 in (1, 3):
        stem, cons = TEN_STEM[t // 10]
        if t % 10 == 3:
            return stem + cons + "ு " + thousands(3, combining)
        return stem + cons + "ோரா" + base[1:]
    if t < 100:
        w = lt100(t)                       # final -ு drops before ஆ: இரண்டு + ஆயிரம் -> இரண்டாயிரம்
        return (w.removesuffix("ு")) + "ா" + base[1:]
    return f"{lt1000(t)} {base}"


def attributive(n: int) -> str:
    """A count below 100 before லட்சம் / கோடி: a final ஒன்று becomes ஒரு (ஒரு லட்சம், பதினொரு லட்சத்து; the gold
    readings never say ஒன்று there)."""
    if n == 1:
        return "ஒரு"
    w = lt100(n)
    return w[:-len("ொன்று")] + "ொரு" if w.endswith("ொன்று") else w


def cardinal(n) -> str:
    """Tamil cardinal, Indian system (ஆயிரம், லட்சம், கோடி), with the usual fused and combining forms."""
    n = int(n)
    if n < 0:
        return "மைனஸ் " + cardinal(-n)
    if n == 0:
        return ZERO_TO_19[0]
    crore, rest = divmod(n, 10 ** 7)
    lakh, rest = divmod(rest, 10 ** 5)
    thousand, low = divmod(rest, 1000)
    parts = []
    if crore:
        parts.append((attributive(crore) if crore < 100 else cardinal(crore)) + (" கோடியே" if (lakh or thousand or low) else " கோடி"))
    if lakh:
        parts.append(attributive(lakh) + (" லட்சத்து" if (thousand or low) else " லட்சம்"))
    if thousand:
        parts.append(thousands(thousand, combining=bool(low)))
    if low:
        parts.append(lt1000(low))
    return join(" ".join(parts).split())


def cardinal_intl(n: int) -> str:
    """The international system (a foreign amount of a million or more): 780000000 -> எழுநூற்று எண்பது மில்லியன்."""
    if n < 10 ** 6:
        return cardinal(n)
    q, rest = divmod(n, 10 ** 9) if n >= 10 ** 9 else divmod(n, 10 ** 6)
    word = SCALE["billion"] if n >= 10 ** 9 else SCALE["million"]
    head = f"{attributive(q) if q < 100 else cardinal_intl(q)} {word}"
    if not rest:
        return head
    t, low = divmod(rest, 1000)
    tail = [thousands(t, bool(low)) if t else "", lt1000(low) if low else ""] if rest < 10 ** 6 else [cardinal_intl(rest)]
    return join((head + " " + " ".join(x for x in tail if x)).split())


def point_digits(v) -> str:
    return " ".join(ZERO_TO_19[int(c)] for c in format_decimal(v).split(".")[1])


def quantity(v) -> list[str]:
    """Readings of a possibly fractional quantity (before லட்சம்/கோடி): இரண்டரை, இரண்டு புள்ளி ஐந்து."""
    ip, frac = split_decimal(v)
    out = []
    if frac == 0.5 and 1 <= ip <= 12:
        out.append(HALF_HOUR[ip])
    if frac == 0:
        out.append("ஒரு" if ip == 1 else cardinal(ip))
    else:
        out.append(f"{cardinal(ip)} புள்ளி " + point_digits(v))
    return list(dict.fromkeys(out))


def _glue_aa(w: str, rest: str) -> str:
    """A number word + ஆ + ``rest`` with the sandhi: எட்டு -> எட்டாம், ஆயிரம் -> ஆயிரமாவது, கோடி -> கோடியாம்."""
    if w.endswith("ு"):
        return w[:-1] + "ா" + rest
    if w.endswith("ம்"):
        return w[:-1] + "ா" + rest                     # ம் loses its virama: ஆயிரமா...
    if w.endswith("ி"):
        return w + "யா" + rest
    return w + "ஆ" + rest


def ordinal(n) -> str:
    n = int(n)
    if n == 1:
        return "முதலாவது"
    return _glue_aa(cardinal(n), "வது")


def ordinal_date(d: int) -> str:
    """Day of the month as an ordinal: 8 -> எட்டாம் (followed by தேதி by the caller)."""
    return _glue_aa(cardinal(d), "ம்")


def dative(w: str) -> str:
    """Dative (-க்கு) with the usual stem changes: மாதம் -> மாதத்துக்கு, நாள் -> நாளுக்கு, கிலோ -> கிலோக்கு."""
    last = w.split()[-1]
    head = w[: len(w) - len(last)]
    if last.endswith("ம்"):
        return head + last[:-2] + "த்துக்கு"
    if last.endswith("்"):
        return head + last[:-1] + "ுக்கு"
    return head + last + "க்கு"


def locative_of_number(bw: str) -> str:
    """'in N' for fractions: மூன்று -> மூன்றில்."""
    return bw[:-1] + "ில்" if bw.endswith("ு") else bw + "இல்"


def digits(s: str) -> str:
    return " ".join(ZERO_TO_19[int(c)] for c in s)


# a case ending glued to a reading: நிமிடம் + க்கு -> நிமிடத்துக்கு, மணி + இல் -> மணியில்
SANDHI = [(re.compile(r"([\u0b80-\u0bff]+)ம்க்கு(ள்ள?|ம்)?"), r"\1த்துக்கு\2"),
          (re.compile(r"([\u0b80-\u0bff]+)ு(?:இல்|ல்)(?![\u0b80-\u0bff])"), r"\1ில்"),
          (re.compile(r"([\u0b80-\u0bff]+)ம்(?:இல்|ல்)"), r"\1த்தில்"),
          (re.compile(r"([\u0b80-\u0bff]+)ம்ல"), r"\1த்துல"),
          (re.compile(r"([\u0b80-\u0bff]+)ம்(ஆக|ஆல்|ஓட|ஓடு)"), lambda m: m.group(1) + "த்த" + {"ஆ": "ா", "ஓ": "ோ"}[m.group(2)[0]] + m.group(2)[1:]),   # பூஜ்யம்+ஓட -> பூஜ்யத்தோட
          (re.compile(r"([\u0b80-\u0bff]+)ம்ஆ\b"), r"\1மா"),
          (re.compile(r"([\u0b80-\u0bff]+)ம்ஐ\b"), r"\1த்தை"),
          (re.compile(r"(?<![\u0b80-\u0bff])ஒருஐ(?![\u0b80-\u0bff])"), "ஒன்றை"),             # ஒரு (before a noun) + ஐ: ஒன்றை
          (re.compile(r"([\u0b80-\u0bff]+)ுஐ(?![\u0b80-\u0bff])"), r"\1ை"),              # ஒன்று+ஐ -> ஒன்றை
          (re.compile(r"([\u0b80-\u0bff]+)ுஆ(?![\u0b80-\u0bff])"), r"\1ா"),              # ஒன்று+ஆ -> ஒன்றா (P1-ஆ)
          (re.compile(r"([\u0b80-\u0bff]+)ுஉம்(?![\u0b80-\u0bff])"), r"\1ும்"),          # ஒன்று+உம் -> ஒன்றும்
          (re.compile(r"([\u0b80-\u0bff]+)ுஓடு?(?![\u0b80-\u0bff])"), lambda m: m.group(1) + "ோட" + ("ு" if m.group(0).endswith("டு") else ""))]   # ஐந்து+ஓட -> ஐந்தோட


_STEMS: tuple | None = None


def _renderer_stems() -> tuple:
    """Words the renderer itself writes before a glued case ending: number words, scale words and the Tamil unit words."""
    global _STEMS
    if _STEMS is None:
        from shared.paths import FRONTEND_DATA
        words = {w for ws in (ZERO_TO_19, TENS, HUNDREDS, HUNDREDS_C, DIGIT, HOUR, HALF_HOUR, list(SCALE.values()),
                              ["ஆயிரம்", "ஆயிரத்து", "ஒரு", "ஒன்றரை", "அரை", "கால்", "முக்கால்"]) for w in ws if w}
        words.update(cardinal(n).split()[-1] for n in range(1, 1000))     # compound tails: அறுபத்தொன்று (61), not only ஒன்று
        for name, cols in (("units.tsv", (4, 5)), ("measure_units.tsv", (6, 7)), ("symbol_words.tsv", (3,))):
            for line in (FRONTEND_DATA / name).read_text(encoding="utf-8").splitlines():
                if line and not line.startswith("#"):
                    f = line.split("\t")
                    words.update(w.strip() for c in cols if c < len(f) for w in re.split(r"[,;]", f[c]) if w.strip())
        _STEMS = tuple(sorted(w for w in words if len(w) >= 3))
    return _STEMS


def _is_renderer_stem(stem: str) -> bool:
    """A stem the renderer produced (ends in one of its own number / scale / unit words), not a word of the reply as written
    (டைம்ல, ரூம்க்கு, டீம்ஓட, புல் stay as they are)."""
    return stem.endswith(_renderer_stems())


def _guarded(rx, rep):
    """A sandhi rule that only fires when the word before the ending is a renderer stem (its last char is part of the match)."""
    def sub(m):
        rest = m.group(0)[len(m.group(1)):]
        stem = m.group(1) + (rest[:2] if rest.startswith("ம்") else rest[:1])      # the stem word incl. its joining ம் / ு
        if not _is_renderer_stem(stem):
            return m.group(0)
        return m.expand(rep) if isinstance(rep, str) else rep(m)
    return rx, sub


def apply_sandhi(s: str) -> str:
    """Glue case endings onto the readings the renderer produced. Words of the reply as written are never touched; the
    ones-rules (ஒருஐ) match only the renderer's own number word."""
    for rx, rep in _GUARDED:
        s = rx.sub(rep, s)
    return s


_GUARDED = [(rx, rep) if rx.pattern.startswith("(?<!") else _guarded(rx, rep) for rx, rep in SANDHI]


def daypart(hh: int) -> str:
    """Part of the day before a clock time, from the 24-hour hour."""
    return "காலை " if 4 <= hh < 12 else "மதியம் " if 12 <= hh < 16 else "மாலை " if 16 <= hh < 20 else "இரவு "
