"""High-precision tag rules: each looks at one token (plus neighbours) and either returns a forced tag or None.
Tokens are whitespace-split, so punctuation stays attached; `core()` strips it before matching."""
from __future__ import annotations

import re

from dataset_generation.data.synthetic.v4 import acronyms

LEAD = "([{\"'“‘«"
TRAIL = ".,!?;:)]}\"'”’»…|"
INDIC = "ऀ-෿"


def core(tok: str, keep_dot: bool = False) -> str:
    t = tok.lstrip(LEAD)
    trail = TRAIL.replace(".", "") if keep_dot else TRAIL
    return t.rstrip(trail)


def nxt(toks, i, k=1):
    return toks[i + k] if 0 <= i + k < len(toks) else ""


# ---------------------------------------------------------------- patterns
EMAIL = re.compile(r"^[\w.+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$")
UPI_PSP = r"(ok\w+|ybl|ibl|axl|apl|upi|paytm|ptyes|ptaxis|pthdfc|ptsbi|icici|sbi|hdfcbank|axisbank|kotak|yesbank|jupiteraxis|fbl|waaxis|wahdfcbank)"
UPI = re.compile(rf"^[\w.-]+@{UPI_PSP}$", re.IGNORECASE)
HANDLE = re.compile(r"^@\w+$")
HASHTAG = re.compile(r"^#\w+$")
URL = re.compile(r"^(https?://\S+|www\.\S+|[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.(com|in|org|net|io|gov|edu|co|ai|info)(\.in)?(/\S*)?)$", re.IGNORECASE)

TITLES_LATN = {"Mr", "Mr.", "Mrs", "Mrs.", "Ms.", "Smt", "Smt.", "Shri", "Shri.", "Dr", "Dr.", "Prof", "Prof.",
               "Thiru", "Thiru.", "Thirumathi", "Selvi", "Kumari", "Sushri"}
TITLES_NATIVE = {"श्री", "श्रीमती", "सुश्री", "डॉ", "डॉ.", "डा.", "कुमारी", "திரு", "திரு.", "திருமதி", "செல்வி",
                 "டாக்டர்", "டாக்டர்."}
NAMEISH = re.compile(rf"^[A-Z{INDIC}]")

MONEY_SYM = re.compile(r"^(₹|Rs\.?|INR|\$|USD)$", re.IGNORECASE)
MONEY_GLUED = re.compile(r"^(₹|Rs\.?|INR|\$)\s?\d[\d,]*(\.\d+)?(/-)?(k|K|L|cr|Cr)?$")
NUM = re.compile(r"^\d[\d,]*(\.\d+)?(/-)?$")

TIME = re.compile(r"^([01]?\d|2[0-3])[:.][0-5]\d([:.][0-5]\d)?\s?([ap]\.?m\.?)?$", re.IGNORECASE)
TIME_COLON = re.compile(r"^([01]?\d|2[0-3]):[0-5]\d(:[0-5]\d)?\s?([ap]\.?m\.?)?$", re.IGNORECASE)
TIME_AMPM = re.compile(r"^(1[0-2]|0?[1-9])([ap]\.?m\.?)$", re.IGNORECASE)
AMPM = re.compile(r"^([ap]\.?m\.?)$", re.IGNORECASE)

ORD_EN = re.compile(r"^\d+(st|nd|rd|th)$", re.IGNORECASE)
ORD_TA = re.compile(r"^\d+[-]?(வது|ஆவது|ஆம்|-ஆம்)$")
ORD_HI = re.compile(r"^\d+(वां|वीं|वें|वाँ)$")
MONTHS = re.compile(r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?$|^(जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|दिसंबर|தேதி|ஜனவரி|பிப்ரவரி|மார்ச்|ஏப்ரல்|மே|ஜூன்|ஜூலை|ஆகஸ்ட்|செப்டம்பர்|அக்டோபர்|நவம்பர்|டிசம்பர்|तारीख|tarikh|tareekh|tarik)", re.IGNORECASE)

FRAC_UNI = re.compile(r"[½¼¾⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞]")

PHONE = re.compile(r"^(\+91[-\s]?|91[-\s]|0?91(?=\d{10}$))[6-9]\d{4}[-\s]?\d{5}$|^1800[-\s]?\d{3,4}[-\s]?\d{3,4}$|^[6-9]\d{4}-\d{5}$")
PHONE_BARE = re.compile(r"^[6-9]\d{9}$")
ID_CUES = re.compile(r"(account|a/c|acct|acc|order|pnr|policy|ticket|ref|txn|transaction|\bid\b|customer|consumer|booking|"
                     r"tracking|aadhaar|aadhar|khata|serial|invoice|imei|crn|uan|கணக்கு|खाता)", re.IGNORECASE)

ACRO = re.compile(rf"^([A-Za-z]{{2,8}})(?:[-’']?[{INDIC}].*|'s|s)?$")


def _lex():
    if not hasattr(_lex, "d"):
        _lex.d = acronyms.curated()
    return _lex.d


# ---------------------------------------------------------------- rules: name -> fn(toks, i) -> tag | None
def r_email(t, i):
    c = core(t[i]); return "EMAIL" if EMAIL.match(c) else None
def r_upi(t, i):
    c = core(t[i]); return "EMAIL" if UPI.match(c) and not EMAIL.match(c) else None
def r_handle(t, i):
    c = core(t[i]); return "EMAIL" if HANDLE.match(c) else None
def r_hashtag(t, i):
    c = core(t[i]); return "ID" if HASHTAG.match(c) else None
def r_url(t, i):
    c = core(t[i]); return "ID" if URL.match(c) and "@" not in c else None
def r_title_latn(t, i):
    c = core(t[i], keep_dot=True)
    return "ABBREVIATION" if c in TITLES_LATN and NAMEISH.match(core(nxt(t, i))) else None
def r_title_native(t, i):
    c = core(t[i], keep_dot=True)
    return "ABBREVIATION" if c in TITLES_NATIVE and NAMEISH.match(core(nxt(t, i))) else None
def r_money_sym(t, i):        # symbol token followed by a number, and that number
    if MONEY_SYM.match(core(t[i], keep_dot=True)) and NUM.match(core(nxt(t, i))):
        return "MONEY"
    if NUM.match(core(t[i])) and MONEY_SYM.match(core(nxt(t, i, -1), keep_dot=True)):
        return "MONEY"
    return None
def r_money_glued(t, i):
    return "MONEY" if MONEY_GLUED.match(core(t[i])) else None
def r_time_colon(t, i):
    c = core(t[i]); return "DATETIME" if TIME_COLON.match(c) else None
def r_time_ampm(t, i):        # 5pm, or "5 pm" (both tokens), or am/pm after a colon time
    c = core(t[i])
    if TIME_AMPM.match(c):
        return "DATETIME"
    if re.match(r"^(1[0-2]|0?[1-9])$", c) and AMPM.match(core(nxt(t, i))):
        return "DATETIME"
    if AMPM.match(c) and (re.match(r"^(1[0-2]|0?[1-9])$", core(nxt(t, i, -1))) or TIME_COLON.match(core(nxt(t, i, -1)))):
        return "DATETIME"
    return None
def r_ordinal_en(t, i):
    c = core(t[i]); return "ORDINAL" if ORD_EN.match(c) and not MONTHS.match(core(nxt(t, i))) else None
def r_ordinal_native(t, i):
    c = core(t[i]); return "ORDINAL" if (ORD_TA.match(c) or ORD_HI.match(c)) and not MONTHS.match(core(nxt(t, i))) else None
def r_frac_unicode(t, i):
    return "FRACTION" if FRAC_UNI.search(t[i]) else None
def r_phone(t, i):
    c = core(t[i])
    if not PHONE.match(c):
        return None
    ctx = " ".join(t[max(0, i - 4):i])
    return None if ID_CUES.search(ctx) else "PHONE"
def _acro(t, i):
    m = ACRO.match(core(t[i]))
    if not m or not m.group(1).isupper():
        return None
    return _lex().get(m.group(1))
def r_acro_L(t, i):
    return "LETTERS" if _acro(t, i) == "L" else None
def r_acro_W(t, i):
    return "PLAIN" if _acro(t, i) == "W" else None


RULES = {
    "email": r_email, "upi": r_upi, "handle": r_handle, "hashtag": r_hashtag, "url": r_url,
    "title_latn": r_title_latn, "title_native": r_title_native,
    "money_sym": r_money_sym, "money_glued": r_money_glued,
    "time_colon": r_time_colon, "time_ampm": r_time_ampm,
    "ordinal_en": r_ordinal_en, "ordinal_native": r_ordinal_native,
    "frac_unicode": r_frac_unicode, "phone": r_phone,
    "acro_L": r_acro_L, "acro_W": r_acro_W,
}
TARGET = {"email": "EMAIL", "upi": "EMAIL", "handle": "EMAIL", "hashtag": "ID", "url": "ID", "title_latn": "ABBREVIATION",
          "title_native": "ABBREVIATION", "money_sym": "MONEY", "money_glued": "MONEY", "time_colon": "DATETIME",
          "time_ampm": "DATETIME", "ordinal_en": "ORDINAL", "ordinal_native": "ORDINAL", "frac_unicode": "FRACTION",
          "phone": "PHONE", "acro_L": "LETTERS", "acro_W": "PLAIN"}


def apply(toks):
    """First matching rule per token: list of (rule_name, tag) or None."""
    out = []
    for i in range(len(toks)):
        hit = None
        for name, fn in RULES.items():
            tag = fn(toks, i)
            if tag:
                hit = (name, tag); break
        out.append(hit)
    return out


# ================================================================ v2: rules tightened after reading the disagreements
TITLE_ABBR = {"Mr", "Mr.", "Mrs", "Mrs.", "Ms", "Ms.", "Dr", "Dr.", "Prof", "Prof.", "Smt", "Smt."}   # expanded when read
TITLE_WORD = {"Shri", "Shri.", "श्री", "श्रीमती", "திரு", "திரு.", "திருமதி"}                    # read as written
NO_TITLE_BEFORE = {"jai", "jay", "जय", "पद्म", "padma", "lady", "गुरुद्वारा"}
RANGE_WORDS = {"-", "–", "—", "to", "se", "tak", "till", "until", "and", "or", "ya", "/", "முதல்", "வரை", "லிருந்து"}
UNIT_AFTER_TIME = re.compile(r"^(min|mins|minute|minutes|sec|secs|second|seconds|मिनट|நிமிட)", re.IGNORECASE)
DATE_NEXT = re.compile(r"^(ஆண்டு|ஆண்டில்|ஆண்டின்|ஆண்டுக|ஆண்டள|வருட|நாள்|திகதி|தேதி|மாத|सदी|शताब्दी)")
ORD_DATE_NEXT = {"of", "ko", "ki", "ke", "ka", "tak", "se", "or", "ya", "and", "-", "to", "aur"}
NUM_ANY = re.compile(r"^\d")


def _range_ctx(t, i):
    a, b = core(nxt(t, i, -1)).lower(), core(nxt(t, i, 1)).lower()
    return (a in RANGE_WORDS and NUM_ANY.match(core(nxt(t, i, -2)).lstrip("₹$"))) or \
           (b in RANGE_WORDS and NUM_ANY.match(core(nxt(t, i, 2)).lstrip("₹$")))


def r2_handle(t, i):
    c = core(t[i]); return "EMAIL" if re.match(r"^@[A-Za-z_]\w*$", c) else None
def r2_hashtag(t, i):
    c = core(t[i]); return "ID" if re.match(r"^#[^\W\d]\w*$", c) else None
def _title(t, i, words):
    c = core(t[i], keep_dot=True)
    if c not in words or core(nxt(t, i, -1)).lower() in NO_TITLE_BEFORE:
        return None
    n = core(nxt(t, i))
    return "ABBREVIATION" if n and (n[0].isupper() or re.match(f"[{INDIC}]", n)) else None
def r2_title_abbr(t, i): return _title(t, i, TITLE_ABBR)
def r2_title_word(t, i): return _title(t, i, TITLE_WORD)
MONEY_SYM2 = re.compile(r"^(₹|Rs\.?|rs\.?|INR|\$)$")
def r2_money(t, i):
    c = core(t[i])
    if _range_ctx(t, i):
        return None
    if MONEY_GLUED.match(c) and not c.startswith("RS"):
        return "MONEY"
    if MONEY_SYM2.match(core(t[i], keep_dot=True)) and NUM.match(core(nxt(t, i))) and not NUM.match(core(nxt(t, i, -1))):
        return "MONEY"
    if NUM.match(c) and MONEY_SYM2.match(core(nxt(t, i, -1), keep_dot=True)) and not NUM.match(core(nxt(t, i, -2))):
        return "MONEY"
    return None
def r2_time_colon(t, i):
    c = core(t[i])
    if not TIME_COLON.match(c) or UNIT_AFTER_TIME.match(core(nxt(t, i))) or _range_ctx(t, i):
        return None
    if re.match(f"^[{INDIC}]", core(nxt(t, i, -1))) and t[i].endswith("."):     # Bible verse "யோவான் 2:13."
        return None
    return "DATETIME"
def r2_ordinal_en(t, i):
    c = core(t[i])
    if not ORD_EN.match(c):
        return None
    a, b = core(nxt(t, i, -1)).lower(), core(nxt(t, i)).lower()
    if MONTHS.match(a) or MONTHS.match(b) or b in ORD_DATE_NEXT or a in {"on", "the", "from", "till", "until", "by"}:
        return None
    return "ORDINAL"
def r2_ordinal_native(t, i):
    c = core(t[i])
    if not (ORD_TA.match(c) or ORD_HI.match(c)) or DATE_NEXT.match(core(nxt(t, i))) or MONTHS.match(core(nxt(t, i, -1))):
        return None
    if re.match(r"^\d{4}", c):                     # a year
        return None
    return "ORDINAL"
def r2_phone(t, i):
    return "PHONE" if PHONE.match(core(t[i])) else None
LEX_FIX = {"IMPS": "L", "VI": "AMB", "JK": "AMB", "HAL": "AMB", "IST": "AMB", "TB": "AMB"}
def _acro2(t, i):
    m = ACRO.match(core(t[i]))
    if not m or not m.group(1).isupper():
        return None
    w = m.group(1)
    r = LEX_FIX.get(w, _lex().get(w))
    if NUM_ANY.match(core(nxt(t, i, -1))) or NUM_ANY.match(core(nxt(t, i))):    # 5 PM, 1 TB, TN 09 BX (vehicle)
        return None
    return r
def r2_acro_L(t, i): return "LETTERS" if _acro2(t, i) == "L" else None
def r2_acro_W(t, i): return "PLAIN" if _acro2(t, i) == "W" else None


RULES_V2 = {
    "email": r_email, "upi": r_upi, "handle": r2_handle, "hashtag": r2_hashtag, "url": r_url,
    "title_abbr": r2_title_abbr, "title_word": r2_title_word, "money": r2_money,
    "time_colon": r2_time_colon, "time_ampm": r_time_ampm,
    "ordinal_en": r2_ordinal_en, "ordinal_native": r2_ordinal_native, "frac_unicode": r_frac_unicode,
    "phone": r2_phone, "acro_L": r2_acro_L, "acro_W": r2_acro_W,
}
TARGET.update({"title_abbr": "ABBREVIATION", "title_word": "ABBREVIATION", "money": "MONEY"})
