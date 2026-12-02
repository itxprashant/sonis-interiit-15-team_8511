"""MONEY: amounts of money. Reader kind ``AMT``.

Spec: ``{"type": "amount", "v": 2.5, "scale": "crore"|"lakh"|"million"|"billion"|None}`` plus optional ``paise``/``sub``
(minor unit), ``cur`` (foreign currency code; rupees when absent), ``cur_word`` (the currency as written in Tamil, said back as
written), ``per`` (unit of a price: ₹500/kg), ``to`` (upper value of a range), ``each`` (written on both ends: ₹500 முதல் ₹900; Tamil
says the currency twice), ``neg``, ``plus``.

Written forms read: ₹4,500 · Rs. 1,20,000/- · INR 499.00 · ₹2.5 cr · 2.5 lakh rupaye · 3 லட்சம் ரூபாய் · ₹634.50 · 50 paise ·
$120 · US$ 5M · ₹500/kg · ₹1,200 per month · ₹2-3 lakh · ₹500-1000 · 4 lakh 50 thousand · 77 हजार करोड़ · ₹12 LPA · ~₹500 ·
₹500+ · -₹500 / ₹-500 · 3Crs · 780.000.000 TL · 6.800 TL · 2,3 மில்லியன் யூரோக்கள் · 115 பில்லியன் ரூபிள் · 10₹ · 2 lack · 20K to 25K.
"""
from __future__ import annotations

import re
from functools import lru_cache

from frontend.common.reading import languages, tables
from frontend.common.reading import parse as P
from frontend.common.reading.languages import cues
from frontend.common.reading.verbalisers import english as EN
from frontend.common.reading.verbalisers import hindi as HI
from frontend.common.reading.verbalisers import tamil as TA

# ---------------------------------------------------------------------------------------------------------- written forms
_FX_SYM = r"(?:\$|€|£|¥|฿|₺|₽|₩|s\$|c\$|a\$|nz\$|hk\$)"


_SCALE_OF = {10 ** 5: "lakh", 10 ** 6: "million", 10 ** 7: "crore", 10 ** 9: "billion"}


@lru_cache(maxsize=1)
def _fx_re():
    _, codes = tables.currencies()
    words = "|".join(sorted((re.escape(k) for k in codes if "$" not in k and any(c.isalpha() for c in k)), key=len, reverse=True))
    scales = P.scale_regex("number")
    return re.compile(rf"^(?:(?P<pre>{_FX_SYM}|(?:{words}))\s*)?(?P<num>[\d,]*\.?\d+)\s*(?P<scale>{scales}|mn|bn)?"
                      rf"\s*(?:(?P<suf>{_FX_SYM}|(?:{words})))?$", re.IGNORECASE)


def currency_code(s: str):
    """'$' / 'usd' / 'dollars' -> 'USD'; None for rupees or unknown."""
    return tables.currencies()[1].get(s.lower().rstrip("."))


_CURRENCY_WRITTEN = re.compile(rf"₹|₨|௹|{cues.alt('currency_written')}|\$|€|£|¥|฿|₺|₽|₩", re.IGNORECASE)


def mark_bare(spec, text):
    """A scale word with no currency mark or word written ("44.98 லட்சம்", "11 करोड़", "5 lakh") is a bare quantity: ``bare`` tells
    the reading not to invent rupees. A currency written anywhere in the text (symbol, word, foreign word) keeps the old reading."""
    if spec and spec.get("type") == "amount" and spec.get("scale") and not spec.get("cur") and not _CURRENCY_WRITTEN.search(text):
        words = {w for w in tables.currencies()[1] if any(c.isalpha() for c in w)}
        if not any(w.lower() in text.lower() for w in words):
            return dict(spec, bare=True)
    return spec


@lru_cache(maxsize=1)
def _currency_stems():
    """Indic-script currency words as stems (Tamil virama dropped so ரூபாய்க்கு / டாலருக்கு match): rupees and every foreign surface."""
    words = set(cues.words("currency_stem")) | {w for w in tables.currencies()[1] if re.search(languages.native_class(), w) and len(w) > 2}
    return tuple(w.rstrip("்") for w in words)


def is_currency_word(word: str) -> bool:
    """True for a currency word the reply wrote itself, in any case ending: ரூபாய்க்கு, रुपयों, யூரோக்களுக்கு, டாலருக்கு, ரூ, rupees, dollars."""
    w = word.strip("\"'“”‘’()[],.;:!?").lower()
    if not w:
        return False
    if w in cues.word_set("currency_word") or w in tables.currencies()[1]:
        return True
    return w.startswith(_currency_stems())


def _num_val(v):
    return int(v) if float(v).is_integer() else v


def _keeps_written(word: str) -> bool:
    """A currency word written in the script of a language that says it back as written (யூரோக்கள்)."""
    return any(L.keeps_written_currency and re.search(L.script_class, word) for L in languages.NATIVE)


def parse_foreign(t: str):
    """Foreign-currency amount -> spec with ``cur``, cents split into ``sub``."""
    m = _fx_re().match(t)
    if not m or not (m.group("pre") or m.group("suf")):
        return None
    codes = {currency_code(x) for x in (m.group("pre"), m.group("suf")) if x}
    if len(codes) != 1 or None in codes:
        return None
    sc = (m.group("scale") or "").lower()
    if sc in ("m", "b") and m.start("scale") != m.end("num"):
        return None
    cur = codes.pop()
    digits = m.group("num").replace(",", "")
    if re.fullmatch(r"\d{1,3}\.\d{3}", digits) and tables.currency_extra()[cur][2] == 2:   # 6.800 TL: no such minor unit, so a thousands dot
        digits = digits.replace(".", "")
    num = float(digits)
    written = next((x for x in (m.group("suf"), m.group("pre")) if x and _keeps_written(x)), None)
    keep = {"cur_word": written} if written else {}
    mult = {"mn": 10 ** 6, "bn": 10 ** 9}.get(sc) or tables.scale_words()[1].get(sc)
    if mult in _SCALE_OF:
        return {"type": "amount", "v": _num_val(num), "scale": _SCALE_OF[mult], "cur": cur, **keep}
    cents = int(round(num * 100)) * (mult or 1)  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
    whole, sub = divmod(cents, 100)
    spec = {"type": "amount", "v": whole, "scale": None, "cur": cur, **keep}
    if sub:
        spec["sub"] = sub
    return spec


def _amount(t: str):
    """Strict parse after rewriting native words (लाख, ரூபாய், rupaye) and Rs / INR to the forms the strict rule (amount.rupees) knows. A foreign amount
    is read first: the rewrite would take the ரூ of ரூபிள் for rupees."""
    fx = parse_foreign(re.sub(r"\s+", " ", t).strip())
    if fx:
        return fx
    t = P.native_to_en(t)
    t = re.sub(r"(?i)\b(?:rs|inr)\.?\s*", "₹", t)
    return P.parse_strict("AMT", re.sub(r"\s+", " ", t).strip())


def _native_word() -> str:
    return "|".join(f"{L.script_class}+" for L in languages.NATIVE)


def parse_more(t: str):
    """Extended forms: a price per unit (₹500/kg), a range (₹500-1000, ₹2-3 lakh), native words."""
    per_units, _ = tables.amount_per_units()
    m = re.fullmatch(rf"(.+?)\s*(?:/|{cues.alt('per_word')})\s*([A-Za-z]+\.?|{_native_word()})", t, re.IGNORECASE)
    if m and m.group(2).lower().rstrip(".") in per_units:
        a = _amount(m.group(1))
        if a:
            return dict(a, per=per_units[m.group(2).lower().rstrip(".")][1])
    m = re.fullmatch(rf"(.+?){P.RANGE_SEP}((?:₹|rs\.?|inr)?\s*{P.NUM_P}.*)", t, re.IGNORECASE)
    if m and re.search(r"\d", m.group(1)):
        a, b = _amount(m.group(1)), _amount(m.group(2))
        if a is None and b is not None:          # ₹2-3 lakh: scale / currency written once, after the second number
            a = _amount(re.sub(P.NUM_P, m.group(1).strip().lstrip("₹").strip(), m.group(2), count=1))
        if a and b and a.get("cur") == b.get("cur"):
            if not a.get("scale") and b.get("scale") and float(a["v"]) < float(b["v"]) and re.fullmatch(r"\D*\d+(?:\.\d+)?\D*", m.group(1)):
                a = dict(a, scale=b["scale"])
            if a.get("scale") == b.get("scale") and not a.get("paise") and not b.get("paise"):
                marks = rf"(?i){P.CURRENCY_HEAD}|{P.CURRENCY_TAIL}"
                both = re.search(marks, m.group(1)) and re.search(marks, m.group(2))
                return dict(a, to=b["v"], **({"each": True} if both else {}))
    return _amount(t)


def compound(t: str):
    """'₹2 lakh 50 hazaar' / '4 lakh 50 thousand' / '77 हजार करोड़' / '2 லட்சம் 35 ஆயிரம் ரூபாய்' -> amount spec."""
    words, _, _ = tables.scale_words()
    sc = P.scale_regex("amount")
    tt = re.sub(rf"(?i)^{P.CURRENCY_HEAD}\s*|\s*{P.CURRENCY_TAIL}$|/-$", "", t.strip()).strip()
    m = re.fullmatch(rf"(?i)(\d{{1,3}})\s*({sc})\s+({sc})", tt)         # 77 हजार करोड़
    if m:
        a, b = words[m.group(2).lower()], words[m.group(3).lower()]
        if a == 1000 and b == 10 ** 7:
            return {"type": "amount", "v": int(m.group(1)) * 1000, "scale": "crore"}
        return None
    parts = re.findall(rf"(?i)(\d[\d,]*)\s*({sc})?", tt)
    if len(parts) < 2 or not re.fullmatch(rf"(?i)(?:\d[\d,]*\s*(?:{sc})?\s*)+", tt):
        return None
    total, last = 0, None
    for num, s in parts:
        mult = words.get(s.lower(), 1) if s else 1
        if last is not None and mult >= last:        # scales must descend: lakh, thousand, units
            return None
        total += int(num.replace(",", "")) * mult
        last = mult
    return {"type": "amount", "v": total, "scale": None}


def parse_pre(t: str):
    """Shapes tried before the strict parsers: paise alone, a minus after the sign, LPA salaries, approximate marks,
    US$ / ₨ / ௹ / Re., per square foot, European grouping and decimal comma, trailing plus, 'Crs', compound amounts."""
    m = re.fullmatch(rf"(\d{{1,2}})\s*(?:{cues.alt('paise_word')})", t, re.IGNORECASE)                        # 50 paise alone
    if m:
        return {"type": "amount", "v": 0, "scale": None, "paise": int(m.group(1))}
    m = re.fullmatch(r"(?i)(₹|rs\.?|inr)\s*-\s*(.+)", t)                                            # ₹-500: minus after the sign
    if m:
        return P.parse_fact("AMT", "-" + m.group(1) + m.group(2))
    m = re.fullmatch(r"(?i)(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:L|lakh|lac)\s*(?:PA|LPA|p\.?a\.?|per annum)", t)   # ₹12 LPA
    if m:
        return {"type": "amount", "v": float(m.group(1)), "scale": "lakh", "per": "year"}
    tt = re.sub(rf"(?i)^(?:~|≈|{cues.alt('approx_word')})\s*", "", t)
    tt = re.sub(r"(?i)^us\s?\$", "$", tt).replace("₨", "₹").replace("௹", "₹")
    tt = re.sub(r"(?i)^re\.?\s*(?=\d)", "₹", tt)
    tt = re.sub(r"(?i)/\s*(?:sq\.?\s?ft\.?|sq\.?\s?feet|square\s?f(?:oo|ee)t)$", "/sqft", tt)
    if re.search(r"\d\.\d{3}(?:\.\d{3})+(?!\d)", tt):                          # 780.000.000 TL
        tt = re.sub(r"(?<=\d)\.(?=\d{3}(?:\.\d{3})*(?!\d))", "", tt)
    tt = re.sub(rf"(?i)(?<![\d.,])(\d{{1,3}}),(\d{{1,2}})(?=\s*(?:{P.scale_regex('number')})(?![a-z]))", r"\1.\2", tt)     # 2,3 million
    money = re.search(rf"(?i)₹|\$|€|£|\brs\b|\binr\b|{P.CURRENCY_TAIL}|{P.scale_regex('amount')}|\d[lL]\b|\bcrs?\b", tt) is not None
    if money and tt.startswith("-") and len(tt) > 1:
        spec = P.parse_fact("AMT", tt[1:].strip())
        return dict(spec, neg=True) if spec else None
    if money and tt.endswith("+") and len(tt) > 1:
        spec = P.parse_fact("AMT", tt[:-1].strip())
        return dict(spec, plus=True) if spec else None
    tt = re.sub(r"(?i)(\d)\s*crs\b\.?", r"\1 crore", tt)                                     # 3Crs
    spec = compound(tt)
    if spec:
        return spec
    if tt != t:
        spec = P.parse_extended("AMT", tt)
        if spec:
            return spec
    return None


# -------------------------------------------------------------------------------------------------------------- readings
def _scale_word(sc, lang):
    return tables.scale_word(sc, lang)


def scale_value(sc):
    return tables.scale_readings()[sc][3]


def int_alt_forms(n):
    """Extra natural readings of whole-rupee amounts, such as पैंतालीस सौ / साढ़े चार हज़ार."""
    hi, en = [], []
    if 1100 <= n <= 9900 and n % 100 == 0 and (n // 100) % 10 != 0:
        hi.append(HI.NUM[n // 100] + " सौ")
        en.append(EN.cardinal(n // 100) + " hundred")
    if n >= 1000 and n % 500 == 0 and n % 1000 == 500 and n < 100000:
        hi.append(HI.quantity(n / 1000)[0] + " हज़ार")
    return hi, en


def accepted_v1(f):
    """Every Hindi / English reading Appendix B accepts for a plain amount."""
    v, sc = f["v"], f.get("scale")
    cur, sub = f.get("cur"), f.get("sub") or f.get("paise") or 0
    out = []
    if cur:
        en_main, en_sub, hi_main, hi_sub = tables.currencies()[0][cur]
        nums_hi = HI.quantity(v) if sc else [HI.cardinal(int(v))]
        nums_en = EN.quantity(v) if sc else [EN.cardinal(int(v))]
        if sc:
            nums_hi += [f"{q} {_scale_word(sc, 'hi')}" for q in HI.quantity(v)]
            nums_en += [f"{q} {sc}" for q in EN.quantity(v)]
        if sc:
            total = int(round(v * scale_value(sc)))  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
            nums_hi.append(HI.cardinal(total))
            nums_en.append(EN.cardinal(total))
        subs = [(hi_sub, HI.cardinal(sub)), (en_sub, EN.cardinal(sub))] if sub else []
        for core in nums_hi + nums_en:
            words = (hi_main, en_main)
            for w in words:
                out += [f"{core} {w}", f"{w} {core}"]
                for sw, sn in subs:
                    out += [f"{core} {w} {sn} {sw}", f"{w} {core} {sn} {sw}"]
            for sw, sn in subs:
                out.append(f"{core} {sn} {sw}")
            if sub:
                digits = f"{sub:02d}"
                dec = (HI.cardinal(int(v)) + " दशमलव " + HI.digits(digits)) if core in nums_hi else \
                      (EN.cardinal(int(v)) + " point " + EN.digits(digits))
                for w in words:
                    out += [f"{dec} {w}", f"{w} {dec}"]
        if not v:
            for sw, sn in subs:
                out.append(f"{sn} {sw}")
        return list(dict.fromkeys(out))
    if sc:
        hi_cores = [f"{q} {_scale_word(sc, 'hi')}" for q in HI.quantity(v)]
        en_cores = [f"{q} {sc}" for q in EN.quantity(v)]
        total = int(round(v * scale_value(sc)))  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
        hi_cores.append(HI.cardinal(total))
        en_cores.append(EN.cardinal(total))
        if int(v) == 0 and EN.split_decimal(v)[1] == 0.5:
            en_cores += [f"{q} {sc}" for q in ("half a", "point five")]
    else:
        n = int(v)
        ah, ae = int_alt_forms(n)
        hi_cores = [HI.cardinal(n)] + ah
        en_cores = [EN.cardinal(n)] + ae
    for core in hi_cores + en_cores:
        for curw in ("रुपये", "रुपए", "rupees", "rupee"):
            out += [f"{core} {curw}", f"{curw} {core}"]
    if not cur and sc in ("lakh", "crore"):
        out += _ta_whole_scale(v, sc)
    if sub:
        sub_hi, sub_en = f"{HI.cardinal(sub)} पैसे", f"{EN.cardinal(sub)} {'paisa' if sub == 1 else 'paise'}"
        extra = []
        for form in out:
            extra.append(f"{form} {sub_hi if any(0x0900 <= ord(c) <= 0x097F for c in form) else sub_en}")
        digits = f"{sub:02d}"
        dec_hi = HI.cardinal(int(v)) + " दशमलव " + HI.digits(digits)
        dec_en = EN.cardinal(int(v)) + " point " + EN.digits(digits)
        for dec in (dec_hi, dec_en):
            for curw in ("रुपये", "रुपए", "rupees", "rupee"):
                extra += [f"{dec} {curw}", f"{curw} {dec}"]
        if not v:
            extra += [sub_hi, sub_en]
        out += extra
        return list(dict.fromkeys(out))
    return out


def _ta_whole_scale(v, sc):
    """Tamil readings for whole lakh / crore amounts 1-12 and their halves (the oldest Tamil readings)."""
    ip, frac = EN.split_decimal(v)
    if frac == 0 and 1 <= ip <= 12:
        w = TA.DIGIT[ip]
    elif frac == 0.5 and 1 <= ip <= 12:
        w = TA.HALF_HOUR[ip]
    else:
        return []
    unit = "லட்சம்" if sc == "lakh" else "கோடி"
    return [f"{w} {unit} ரூபாய்", f"ரூபாய் {w} {unit}"]


def _strip_tail(s, tails):
    for tl in tails:
        if s.endswith(tl):
            return s[: -len(tl)].rstrip()
    return None


def accepted_ta(f):
    """Extra Tamil readings of a plain amount."""
    out = [languages.get("ta").read.amount(f)]
    if f.get("cur"):
        out.append(languages.get("en").read.amount(f))
    else:
        core = _strip_tail(out[0], [" ரூபாய்"])
        if core:
            out += [f"ரூபாய் {core}", f"{core} ரூ", f"{core} ரூபா"]
        if f.get("scale") in ("lakh", "crore"):
            out += [f"{q} {_scale_word(f['scale'], 'ta')} ரூபாய்" for q in TA.quantity(f["v"])]
            out.append(f"{TA.cardinal(int(round(f['v'] * scale_value(f['scale']))))} ரூபாய்")  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
    return out


def accepted_extended(f, core, accepted_v1_of):
    """Extra accepted readings for a range or a price per unit (``accepted_v1_of`` reads a plain spec)."""
    out = []
    if "to" in f:
        for a in accepted_v1_of(core)[:8]:
            for b in accepted_v1_of(dict(core, v=f["to"]))[:8]:
                for sep in ("से", "to", "முதல்", "-"):
                    out.append(f"{a} {sep} {b}")
    if "per" in f:
        per_units, _ = tables.amount_per_units()
        unit = f["per"]
        hi_u = next((h for h, e in per_units.values() if e == unit), unit)
        for a in accepted_v1_of(core)[:12]:
            out += [f"{a} per {unit}", f"{a} प्रति {hi_u}", f"{a} per {hi_u}", f"{a} एक {hi_u}"]
    return out

