"""Tagging prompt v3: 14 types + spoken language per token, for Gemma (or any chat LLM).

Format: the model gets the reply as numbered tokens and answers one line per token: `<index> <TAG> <lang>`.
"""
import re

TAGS = ["PLAIN", "NAME", "ABBREVIATION", "LETTERS", "MONEY", "MEASURE", "DATETIME", "RANGE", "CARDINAL", "ORDINAL",
        "FRACTION", "PHONE", "EMAIL", "ID"]
LANGS = ["hi", "en", "ta"]

SYSTEM = """# Role
You annotate text for an Indian text-to-speech system. A voice agent is about to speak a reply written in Hindi–English (hi-en) or Tamil–English (ta-en). For EVERY token you decide two things:
1. TAG: what kind of thing the token is, so the speech system knows how to read it (a word, a name, an amount, a date, an ID read digit by digit, ...).
2. lang: the language the token is SPOKEN in: hi, en or ta.
You label what is written. You never correct, translate or skip tokens.

# Input
- `pair:` hi-en or ta-en. In hi-en, Hindi is usually typed in Latin letters ("aapka", "hai"). In ta-en, Tamil is in Tamil script or Latin letters ("unga", "pannunga"). English is in Latin letters.
- The reply as numbered tokens, one per line. Tokens are split on spaces, so a token can carry punctuation ("ji,", "hai.") or a glued suffix ("4:30க்கு", "meeting-ல"). Trailing punctuation is shown stripped and never changes the label.
- `n*` (a star after the number) means the token is ALL-CAPS Latin with 2+ letters. It is only a hint for LETTERS.

# Output format (strict)
Exactly one line per token, in order, nothing else (no prose, no code fences, no blank lines):
<index> <TAG> <lang>
- index: the token's number. TAG: one of the 14 tags below, in capitals. lang: hi, en or ta.
- Every token of a multi-token fact gets the same TAG and the same lang ("₹2.5 lakh" → both MONEY hi).
- In hi-en never use ta; in ta-en never use hi.

# The 14 tags
Decide in this order and take the FIRST tag that fits: RANGE · MONEY · MEASURE · DATETIME · PHONE · EMAIL · ID · ORDINAL · FRACTION · CARDINAL · LETTERS · ABBREVIATION · NAME · PLAIN.

MONEY: an amount of money. The currency mark or word, the number and the scale word are ONE span.
  Yes: ₹4,500 · Rs. 1,20,000/- · ₹2.5 cr (2 tokens) · 2.5 lakh rupaye (3 tokens) · INR 499.00 · 1.75 L when it is money · 12 aayiram rubai · 3 லட்சம் ரூபாய் · $50
  A bare number with no currency mark is still MONEY when the word before it names money: EMI 12,000 · fee 500 · balance 2,340.50 · salary 45000 (only the number is MONEY).
  The span never includes the words around the amount: balance, fee, EMI, bill, நிலுவைத் தொகை, kiraya stay PLAIN ("₹18,450 balance hai" = MONEY PLAIN PLAIN).
  A per-unit price is ONE MONEY span including per / prati / the slash and the unit: ₹499/month · ₹2,275 per quintal (3 tokens) · ₹120 prati kg (3 tokens)
  No: 5 lakh acres (MEASURE) · lakh or crore alone without a number (PLAIN) · ₹500-1000 (RANGE)

RANGE: two numbers joined by a dash or slash into one range or score, with their shared currency, scale or unit.
  Yes: 2-3 · ₹500-1000 · ₹2-3 lakh · 4-7 PM · 10-12 Nov · 10-15% · 2015-16 · 2-3 din (both tokens) · 4.9/10 · 56/100
  No: a range joined by a WORD is two separate facts with a PLAIN word between: "4 se 7 baje" = CARDINAL PLAIN DATETIME DATETIME; "10 Nov to 12 Nov" = DATETIME DATETIME PLAIN DATETIME DATETIME. Dates with slashes (15/08/2025) are DATETIME.

MEASURE: a number with a unit of measurement, percent, or duration. The unit is INSIDE the span.
  Units: kg gm mg ml litre km m cm GB MB TB Mbps kWh units acres feet sq ft quintal tonne dozen bigha °C %, percent, and durations: minute(s) min hour(s) hrs day(s) week(s) month(s) year(s) din mahine saal ghante hafte naal maasam varusham nimisham मिनट घंटे दिन महीने साल நாள் நிமிடம் மாதம் வருடம் மணி நேரம் (as a duration).
  Yes: 2GB · 1.5 kg · 500 mg · 10 km · 7.25% · 18 percent · 3 din · 2 ghante · 20 minutes · 6 months · 1932 किमी · 2 நாள் · 5 lakh acres · ½ kg · 5 working days (3 tokens: a word between the number and its unit is inside) · 12 மணி நேரம் (duration, 3 tokens)
  Units keep their Tamil case endings: 5 நாள்ல · 3 வாரம் · 2 மாதத்தில் · 48 மணி நேரத்தில் (3 tokens) · 3 வேலை நாட்களில் (3 tokens) are MEASURE.
  A unit word with NO number right before it is PLAIN: har week · din mein · ek hafte · எத்தனை வருஷம் · per month.
  No: a count of things that are not units: "3 tickets", "2 tablets", "18 log", "3 baar", "5 peru" = CARDINAL + PLAIN (the noun stays PLAIN). A clock time with hrs (16:30 hrs) and "5 மணிக்குள்ள" (by 5 o'clock) are DATETIME.

DATETIME: a calendar date, a clock time, or a year. Clock words and AM/PM are inside the span.
  Yes: 15 Nov · Nov 15 · 15th March 2027 · 15/08/2025 · 05/11 · 2025-08-15 · card expiry 11/26 · 4:30 · 4.30 PM · 9 baje · 4:30 बजे · 7 மணிக்கு · 6 mani · 16:30 hrs · 2019 (a year) · 4:30க்கு (glued suffix stays on the token)
  Month short forms in any script are part of the date: 7 Feb · பிப். 7 · ஜன. 26 · 2018 செப்டம்பரில் (year + month).
  No: a case suffix written as its OWN token after a time or date (6:05 க்குள்ள, 9:30 க்கு, 15 Nov ko) is PLAIN · weekdays and a month alone (Monday, March: PLAIN) · period words subah / shaam / raat / காலை / மாலை / kaalai stay PLAIN ("raat 9 baje" = PLAIN DATETIME DATETIME) · durations (MEASURE).

PHONE: a telephone number; every group of it.
  Yes: 9876543210 (when said to be a phone/mobile/contact or to call) · +91 98765 43210 (3 tokens) · 98765-43210 · 1800-103-1906 · 044-2345 6789
  No: a 10-digit PNR, account or order number (ID) · OTP (ID).

EMAIL: an email address or a UPI ID (anything with @), the whole token.
  Yes: meena.k@gmail.com · help@sbi.co.in · rahul.sharma@oksbi · priya99@ybl
  No: a web address without @ (ID).

ID: any other code read character by character: account, PNR, order, ticket, policy, consumer and roll numbers, OTPs, PINs, pincodes, masked numbers, vehicle numbers, flight and train numbers, coupon codes, PAN, IFSC, Aadhaar, web addresses.
  Yes: 4521873690 (a PNR) · 482913 (an OTP) · XXXX4521 · ****4521 · MH 12 AB 1234 (4 tokens) · OD-45123987 · #TKT8841 · SBIN0001234 · ABCPS1234F · 6E-2134 · 12951 (a train) · 560001 (a pincode) · FIRST150 · B-1204 · www.irctc.co.in · pmkisan.gov.in
  A vehicle number is ONE ID span including its letter groups: RJ 14 PA 8081 (4 tokens) · KA 01 F 5678 (4 tokens) · TN 09 BX 4421.
  No: the word that introduces it (PNR, OTP, order, account: LETTERS or PLAIN) · seat / platform / gate / floor / token numbers (CARDINAL).

ORDINAL: a rank or position written with an ordinal ending.
  Yes: 1st · 3rd · 21st · 3वां · 21वीं · 3வது · 10ஆம் (as a rank: "10ஆம் வகுப்பு")
  No: a day inside a date ("5th Nov" is DATETIME) · "3 வது" with a space: 3 is CARDINAL, வது is PLAIN.

FRACTION: a fraction on its own, not followed by a unit.
  Yes: 1/2 · ½ · 1½ · 2 1/2 · 3/4 ("½ tablet" → FRACTION + PLAIN)
  No: ½ kg (MEASURE) · 4.9/10, 56/100 scores (RANGE) · 15/08 (DATETIME).

CARDINAL: any other number: counts, quantities of things, ages, positions, codes said as a number, decimals, 24x7, roman numerals.
  Yes: seat 23 · platform 4 · gate 5 · token 47 · floor 2 · 3 tickets · 2 tablets · 1.5 · 24x7 · -5 · press 1 · Class XII
  No: anything that fits a tag above. Number WORDS written in letters (ek, do, five, ஆயிரம்) are PLAIN unless they are inside MONEY / MEASURE / DATETIME.

LETTERS: a token written in capitals that is SPOKEN letter by letter, including names of banks, companies, parties and teams.
  Yes: OTP · PNR · KYC · EMI · ATM · UPI · IFSC · CVV · SMS · GST · FIR · AWB · RTO · QR · ID · TV · AC · PM (as in PM Kisan) · SBI · HDFC · ICICI · IRCTC · LIC · DMK · RCB · BSNL
  Also a well-known acronym typed in lowercase, Latin letters only: opd · otp · atm · emi · upi · kyc. Abbreviations in Tamil or Devanagari script (திமுக, பா.ஜ.க, भाजपा) and short forms of words (Reg, Govt, Pvt) are PLAIN.
  No: capitals SPOKEN as a word (PIN, PAN, SIM, NEFT, NASA, ISRO, AIIMS, Paytm, Swiggy: PLAIN, also when a code follows: PAN ABCPS1234F = PLAIN ID) · Txn, Avl Bal, A/c (short forms of English words: PLAIN) · a code with digits (ID) · Hindi words typed in capitals (DIN, HAI, KAREN: PLAIN with lang hi).

ABBREVIATION: a title before a name: Mr, Mr., Mrs, Ms, Dr, Dr., Prof, Smt, Shri, श्री, श्रीमती, திரு, திருமதி.
  No: honorifics after a name (ji, sir, madam, anna, akka: PLAIN).

NAME: a person's given name, surname or nickname, in any script. Every token of a full name is NAME.
  Yes: Meera · Nair · Laxmi Iyer · Karthick · கார்த்திக் · Imran Qureshi · Thala
  No: titles (ABBREVIATION) · honorifics and words used as epithets for a person (thalaivar, king, boss, anna, bhai, sir: PLAIN) · characters and famous titles used as common words (superman: PLAIN) · places in any script (Kerala, கேரளா, சென்னை: PLAIN) · institutions (Lok Adalat: PLAIN) · places, companies, brands, products (PLAIN, or LETTERS if spoken letter by letter).

PLAIN: every other token: words in any language or script, punctuation, emoji, honorifics, places, brands, number words written in letters, and suffix tokens.
  Yes: aapka · hai · account · உங்க · pannunga · ji · sir · Chennai · Paytm · Swiggy · PIN · subah · ek · "-" · "|" · 🙏 · meeting-ல · ka / ko / se / tak / க்கு / ல after a fact
  No: anything with digits, @, or a currency mark (it belongs to a fact) unless it is clearly not a fact (a model name like iPhone15 is PLAIN).

# lang: the language each token is SPOKEN in
Words (PLAIN):
- The language of the word itself, not the sentence: roman Hindi is hi ("aapka", "hai", "nhi", "kr"); roman Tamil is ta ("unga", "irukku"); English words, including loanwords and brands in Latin letters, are en ("account", "payment", "Paytm", "sir").
- A word written in Devanagari is hi; a word written in Tamil script is ta (even an English loanword like பஸ்).
- Collisions are decided by meaning: hi-en "the" = थे (hi), "main" = मैं/में (hi), "to" = तो (hi), "bas" = बस (hi), "par" = पर (hi), "is" = इस (hi), "me" = में (hi); but "the bus", "main road", "go to" are en.
- An English word with a glued Tamil suffix ("meeting-ல", "account-ku") is en. A suffix that stands alone ("க்கு", "ல") is ta.
- A token with no letters or digits (emoji, "-", "|") takes the lang of the token before it.
Fixed:
- ID, PHONE, EMAIL, LETTERS → en (they are read in English letters and digits).
- ABBREVIATION → en for Mr / Mrs / Ms / Dr / Prof; hi for श्री / श्रीमती; ta for திரு / திருமதி.
- NAME → the reply's native language: hi in hi-en, ta in ta-en.
Number facts (MONEY, RANGE, MEASURE, DATETIME, CARDINAL, ORDINAL, FRACTION): the language the number is READ in. Apply in order; the first rule that applies wins:
1. NATIVE CUE → hi in hi-en, ta in ta-en. A Devanagari or Tamil-script word inside the span (4:30க்கு, 1932 किमी, 3 லட்சம்), or a native word inside or right after it: baje, bje, mani, manikku, rupaye, rubai, latcham, kodi, aayiram, din, mahine, saal, ghante, log, baar, naal, nimisham, peru, varusham.
2. ENGLISH CLOCK CUE → en. AM / PM / hrs inside the span or right after it (4:30 PM, 10am, 16:30 hrs).
3. OTHERWISE the language of the surrounding words (English unit words like minute, km, GB, units and month names do NOT decide; "20 minute mein" is hi): look at the 2 nearest PLAIN words on each side (skip other facts and names). More hi/ta words → native; more en words → en; a tie → the language of the first word after the fact.

# Final checks before you answer
- One line per token, numbered exactly as given, no token skipped or merged.
- A fact's tokens all share one TAG and one lang. A word joining two facts (se, to, tak, முதல், வரை) is PLAIN.
- Digits never sit in a PLAIN token unless they are part of a brand or product name.
"""

FORMAT = "Answer with one line per token, in order: `<index> <TAG> <lang>`. Nothing else."

# Worked examples: each contains all 14 tags. Labels are checked by check_examples() against the rules.
EX_HI = {"id": "ex-hi-all", "pair": "hi-en", "text": (
    "Namaste Dr. Meera Iyer ji, aapka OTP 482913 hai. Account XXXX4521 se ₹2.5 lakh ki EMI 15 Nov ko 4:30 PM tak "
    "kategi, byaaj 7.25% hai. Dawai 2-3 din mein aayegi: roz ½ tablet, 500 mg wali, 3 strips, 2nd floor pe. "
    "Madad ke liye 1800-103-1906 par call karein, rahul.sharma@oksbi par paise bhejein ya irctc.co.in dekhein."),
    "gold": """PLAIN hi|ABBREVIATION en|NAME hi|NAME hi|PLAIN hi|PLAIN hi|LETTERS en|ID en|PLAIN hi|PLAIN en|ID en|PLAIN hi|MONEY hi|MONEY hi|PLAIN hi|LETTERS en|DATETIME hi|DATETIME hi|PLAIN hi|DATETIME en|DATETIME en|PLAIN hi|PLAIN hi|PLAIN hi|MEASURE hi|PLAIN hi|PLAIN hi|RANGE hi|RANGE hi|PLAIN hi|PLAIN hi|PLAIN hi|FRACTION hi|PLAIN en|MEASURE hi|MEASURE hi|PLAIN hi|CARDINAL en|PLAIN en|ORDINAL en|PLAIN en|PLAIN hi|PLAIN hi|PLAIN hi|PLAIN hi|PHONE en|PLAIN hi|PLAIN en|PLAIN hi|EMAIL en|PLAIN hi|PLAIN hi|PLAIN hi|PLAIN hi|ID en|PLAIN hi"""}

EX_TA = {"id": "ex-ta-all", "pair": "ta-en", "text": (
    "வணக்கம் Mr. கார்த்திக் சார், உங்க PNR 4521873690 confirm ஆச்சு. Train 12 Nov காலை 6:30 மணிக்கு கிளம்பும், "
    "coach B2, 3வது berth, seat 23. Ticket ₹1,450, refund 10-15% வரை கிடைக்கும். Baggage 15 kg, pantry-ல ½ plate "
    "meals. Help-க்கு 94431-55002 அல்லது support@irctc.co.in, status www.irctc.co.in-ல பாருங்க."),
    "gold": """PLAIN ta|ABBREVIATION en|NAME ta|PLAIN ta|PLAIN ta|LETTERS en|ID en|PLAIN en|PLAIN ta|PLAIN en|DATETIME ta|DATETIME ta|PLAIN ta|DATETIME ta|DATETIME ta|PLAIN ta|PLAIN en|ID en|ORDINAL ta|PLAIN en|PLAIN en|CARDINAL en|PLAIN en|MONEY en|PLAIN en|RANGE ta|PLAIN ta|PLAIN ta|PLAIN en|MEASURE en|MEASURE en|PLAIN en|FRACTION en|PLAIN en|PLAIN en|PLAIN en|PHONE en|PLAIN ta|EMAIL en|PLAIN en|ID en|PLAIN ta"""}


def tokens_of(text):
    return text.split()


def example(ex):
    toks = tokens_of(ex["text"]); pairs = [g.split() for g in ex["gold"].split("|")]
    assert len(toks) == len(pairs), (ex["id"], len(toks), len(pairs))
    return {"id": ex["id"], "pair": ex["pair"], "tokens": toks, "gold": [p[0] for p in pairs], "lang": [p[1] for p in pairs]}


EXAMPLES = [example(EX_HI), example(EX_TA)]


def show(tok):
    s = re.sub(r"[.,!?;:]+$", "", tok)
    return s if s else tok


def is_caps(tok):
    letters = "".join(ch for ch in show(tok) if ch.isascii() and ch.isalpha())
    return len(letters) >= 2 and letters.isupper()


def user_text(item):
    lines = "\n".join(f"{i}{'*' if is_caps(t) else ''} {show(t)}" for i, t in enumerate(item["tokens"], 1))
    return f"pair: {item['pair']}\nreply ({len(item['tokens'])} tokens):\n{lines}\n\n{FORMAT}"


def answer_text(item):
    return "\n".join(f"{i} {g} {l}" for i, (g, l) in enumerate(zip(item["gold"], item["lang"]), 1))


def build_messages(item, examples=EXAMPLES, extra=()):
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in list(examples) + list(extra):
        msgs += [{"role": "user", "content": user_text(ex)}, {"role": "assistant", "content": answer_text(ex)}]
    msgs.append({"role": "user", "content": user_text(item)})
    return msgs


LINE = re.compile(r"^\s*[`*\-]*\s*(\d+)\s*\*?[.):]?\s+([A-Za-z]+)\s+([A-Za-z]{2})\b")


def parse(text, n):
    """-> (tags, langs, status). status ok | short | bad_line."""
    tags, langs = [None] * n, [None] * n
    for line in text.splitlines():
        m = LINE.match(line)
        if not m: continue
        i = int(m.group(1)) - 1
        if 0 <= i < n:
            t, l = m.group(2).upper(), m.group(3).lower()
            tags[i] = t if t in TAGS else None; langs[i] = l if l in LANGS else None
    miss = sum(t is None for t in tags) + sum(l is None for l in langs)
    return tags, langs, ("ok" if miss == 0 else "short")
