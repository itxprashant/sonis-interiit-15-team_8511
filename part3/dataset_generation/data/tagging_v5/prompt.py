"""Tagging prompt v5a: 16 tags + spoken language per token, for Gemma 4 31B (tagger v5 sprint, 2026-11-19).

v4a (the eval-aligned v3e, removed 29 Nov with `tagging_v2/`) with the class decisions of schema v5 (`docs/components/tags_v5.md`):
ABBREVIATION is split into TITLE (before a name) and SHORT (a written short form spoken in full: Opp., A/c, Govt., asap);
SCORE is new (scores, ratios, x-by-y, dose patterns; v4a put slash scores in RANGE). Sub-kinds that the surface decides
(date / time / year, the two ends and the joiner of a range) are left to code (the renderer's readers; `docs/components/tags_v5.md`).

Same wire format and module interface as v3e (numbered tokens in, `<index> <TAG> <lang>` lines out), so
`gemma_labels/tag.py --prompt dataset_generation/data/tagging_v5/prompt.py` runs it. Stdlib only: tag.py loads this
file by path on the cluster. The headers "# The 14 tags" and "# Final checks" are read by the writer agent
(`synthetic/v4/prompting.py`): keep them.
"""
import re

VERSION = "v5a"
TAGS = ["PLAIN", "NAME", "TITLE", "SHORT", "LETTERS", "MONEY", "MEASURE", "DATETIME", "RANGE", "SCORE", "CARDINAL", "ORDINAL",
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
- index: the token's number. TAG: one of the 16 tags below, in capitals. lang: hi, en or ta.
- Every token of a multi-token fact gets the same TAG and the same lang ("₹2.5 lakh" → both MONEY hi; "4 se 7 baje" → all four RANGE hi).
- In hi-en never use ta; in ta-en never use hi.

# The 16 tags
Decide in this order and take the FIRST tag that fits: SCORE · RANGE · MONEY · MEASURE · DATETIME · PHONE · EMAIL · ID · ORDINAL · FRACTION · CARDINAL · LETTERS · TITLE · SHORT · NAME · PLAIN.

RANGE: the lower and the upper end of ONE range: two numbers of the same kind joined by a dash OR by a range word, together with everything they share (currency mark, scale word, unit, month, AM/PM, clock word). The joining word is INSIDE the span.
  Range words: se, to, tak (between the two numbers), से, முதல், லிருந்து (also glued: 6-லிருந்து).
  Yes, dash: 2-3 · ₹500-1000 · ₹2-3 lakh · 4-7 PM · 9am-2pm · 10-12 Nov · 10-15% · 2015-16 · 2-3 din (both tokens)
  Yes, word: 4 se 7 baje (4 tokens) · ₹500 se ₹1,500 (3 tokens) · 10 am to 6 pm (5 tokens) · 5 to 8 days (4 tokens) · 1 to 3 working days (5 tokens) · 15 se 20 Dec (4 tokens) · 10 Nov to 12 Nov (5 tokens) · 9 se 17% (3 tokens) · 5 से 7 दिन (4 tokens) · ₹2,000 முதல் ₹5,000 (3 tokens) · 10 am முதல் 12 pm (5 tokens) · 6-லிருந்து 8 Apr (3 tokens) · 7 முதல் 8 மணிக்குள் (4 tokens)
  Two numbers side by side that mean "about X to Y" are one RANGE too: 20 30 rupaye (3 tokens) · 10 15 din (3 tokens).
  The span stops after the second number and what belongs to it. A closing word after the range is PLAIN: "4 se 7 baje tak" (tak) · "9 am to 3 pm ke beech" (ke, beech) · "10 am முதல் 12 pm வரை" (வரை) · வரைக்கும் · குள்ள. A period word before the range is PLAIN: "kal subah 10 se 12 baje" (kal, subah).
  No: se / to / tak that does NOT stand between the two ends of one range. The word is then PLAIN and each number keeps its own tag: "account XXXX4521 se ₹500 kat gaye" · "15 Nov tak" · "9 baje se pehle" · "₹500 se zyada" · "go to gate 4".
  No: two different facts next to each other ("15 Nov ko 4:30 PM", "3 tickets ₹450") · dates with slashes (15/08/2025: DATETIME) · scores, ratios and dose patterns (3-1, 4.9/10, 1-0-1: SCORE).

SCORE: two or more numbers that are read together but are NOT a range: a match score, a rating out of a total, a ratio, "x by y", a dose pattern. The whole token (or tokens) is SCORE.
  Yes: 3-1 (a match result) · 178/6 (cricket) · 4.9/10 · 56/100 · 4:1 (a ratio) · 20/20 (vision) · 24x7 · 2x3 metre (2x3 only) · 16:9 · 1-0-1 · 1-1-1 (tablets morning-noon-night) · 720/720 (marks)
  No: a range of one kind of value (2-3 din, 10-15%: RANGE) · a date (15/08, 05/11: DATETIME) · a clock time (4:30: DATETIME).

MONEY: an amount of money. The currency mark or word, the number and the scale word are ONE span.
  Yes: ₹4,500 · Rs. 1,20,000/- · ₹2.5 cr (2 tokens) · 2.5 lakh rupaye (3 tokens) · INR 499.00 · 1.75 L when it is money · 12 aayiram rubai · 3 லட்சம் ரூபாய் · ரூ.500 · ௹300 · $50 · AED 500 (2 tokens) · USD 20
  A bare number with no currency mark is still MONEY when the word before it names money: EMI 12,000 · fee 500 · balance 2,340.50 · salary 45000 (only the number is MONEY).
  A number with a scale word (lakh, crore, k, thousand, hazaar, லட்சம், கோடி) is MONEY when the sentence is about money, also with no currency mark: 2 lakh mil gaya · 25 lakh ka cover · 65k · 52 k refund · saade 3 lakh (3 tokens: the fraction word is inside).
  The span never includes the words around the amount: balance, fee, EMI, bill, நிலுவைத் தொகை, kiraya stay PLAIN ("₹18,450 balance hai" = MONEY PLAIN PLAIN).
  A per-unit price is ONE MONEY span including per / prati / the slash and the unit: ₹499/month · ₹2,275 per quintal (3 tokens) · ₹120 prati kg (3 tokens)
  No: 5 lakh acres (MEASURE) · lakh or crore alone without a number (PLAIN) · ₹500-1000 and ₹500 se ₹1,500 (RANGE) · the strength after a medicine name (Metformin 500, Dolo 650: CARDINAL).

MEASURE: a number with a unit of measurement, percent, or duration. The unit is INSIDE the span.
  Units: kg gm mg ml litre km m cm GB MB TB Mbps kWh units acres feet sq ft quintal tonne dozen bigha °C %, percent, and durations: minute(s) min hour(s) hrs day(s) week(s) month(s) year(s) din mahine saal ghante hafte naal maasam varusham nimisham मिनट घंटे दिन महीने साल நாள் நிமிடம் மாதம் வருடம் மணி நேரம் (as a duration).
  Yes: 2GB · 1.5 kg · 500 mg · 10 km · 7.25% · 18 percent · 3 din · 2 ghante · 20 minutes · 6 months · 1932 किमी · 2 நாள் · 5 lakh acres · ½ kg · 5 working days (3 tokens: a word between the number and its unit is inside) · 12 மணி நேரம் (duration, 3 tokens)
  Units keep their Tamil case endings: 5 நாள்ல · 3 வாரம் · 2 மாதத்தில் · 48 மணி நேரத்தில் (3 tokens) · 3 வேலை நாட்களில் (3 tokens) are MEASURE.
  A unit word with NO number right before it is PLAIN: har week · din mein · ek hafte · எத்தனை வருஷம் · per month.
  No: a count of things that are not units: "3 tickets", "2 tablets", "18 log", "3 baar", "5 peru" = CARDINAL + PLAIN (the noun stays PLAIN). A clock time with hrs (16:30 hrs, 2130 hrs) and "5 மணிக்குள்ள" (by 5 o'clock) are DATETIME. Two measures that form a range (5 to 8 days, 6 se 8 kg) are RANGE.

DATETIME: a calendar date, a clock time, or a year. Clock words and AM/PM are inside the span.
  Yes: 15 Nov · Nov 15 · 15th March 2027 · 15/08/2025 · 05/11 · 2025-08-15 · card expiry 11/26 · 4:30 · 4.30 PM · 9 baje · 4:30 बजे · 7 மணிக்கு · 6 mani · 16:30 hrs · 2130 hrs · 2019 (a year) · 4:30க்கு (glued suffix stays on the token)
  Month short forms in any script are part of the date: 7 Feb · பிப். 7 · ஜன. 26 · 2018 செப்டம்பரில் (year + month).
  A day of the month with its date word is DATETIME: 5 tareekh · 1ஆம் தேதி (2 tokens) · 5th of last month ("5th" only). An AM/PM word before a time is inside: மு.ப 10.30 · பி.ப 4 மணி.
  No: a case suffix written as its OWN token after a time or date (6:05 க்குள்ள, 9:30 க்கு, 15 Nov ko) is PLAIN · weekdays and a month alone (Monday, March: PLAIN) · period words subah / shaam / raat / காலை / மாலை / kaalai stay PLAIN ("raat 9 baje" = PLAIN DATETIME DATETIME) · durations (MEASURE) · two times or dates that form a range (4 se 7 baje, 10-12 Nov: RANGE).

PHONE: a telephone number; every group of it.
  Yes: 9876543210 (when said to be a phone/mobile/contact or to call) · +91 98765 43210 (3 tokens) · 98765-43210 · 1800-103-1906 · 044-2345 6789 · ९८७६५४३२१० (digits in any script)
  Short service and emergency numbers that are dialled or called are PHONE too: 112 · 139 · 1930 · 1912 · 14567 ("112 dial karein", "1930 par call karein", "helpline 14567").
  No: a 10-digit PNR, account or order number (ID) · OTP (ID).

EMAIL: an email address or a UPI ID (anything with @), the whole token.
  Yes: meena.k@gmail.com · help@sbi.co.in · rahul.sharma@oksbi · priya99@ybl
  No: a web address without @ (ID).

ID: any other code read character by character: account, PNR, order, ticket, policy, consumer and roll numbers, OTPs, PINs, pincodes, masked numbers, vehicle numbers, flight and train numbers, coupon codes, PAN, IFSC, Aadhaar, web addresses.
  Yes: 4521873690 (a PNR) · 482913 (an OTP) · XXXX4521 · ****4521 · MH 12 AB 1234 (4 tokens) · OD-45123987 · #TKT8841 · SBIN0001234 · ABCPS1234F · 6E-2134 · 12951 (a train) · 560001 (a pincode) · FIRST150 · B-1204 · www.irctc.co.in · pmkisan.gov.in
  A vehicle number is ONE ID span including its letter groups: RJ 14 PA 8081 (4 tokens) · KA 01 F 5678 (4 tokens) · TN 09 BX 4421.
  An ID keeps ALL its groups, also a group that looks like a year, a small number or a word: KA 05 MJ 2026 (4 tokens) · DL 3C AB 4567 (4 tokens) · 4580 8786 7025 (an Aadhaar, 3 tokens) · 500 016 (a pincode, 2 tokens) · 2018 PN22 (2 tokens).
  A bare number is ID when the words around it say it is a code: train 12002 · flight 6E 2134 · OTP 2 1 7 9 (4 tokens).
  Technical strings are ID: localhost:8080 · 192.168.1.10 · Home_5G (a Wi-Fi name) · fix/login-null-check (a branch name) · v12.0.3.
  No: the word that introduces it (PNR, OTP, order, account: LETTERS or PLAIN) · seat / platform / gate / floor / token numbers (CARDINAL).

ORDINAL: a rank or position written with an ordinal ending, in small letters or capitals.
  Yes: 1st · 3rd · 21st · 2ND · 22ND · 3वां · 21वीं · 3வது · 23-வது · 10ஆம் (as a rank: "10ஆம் வகுப்பு")
  An ordinal before any word that is not a month is ORDINAL, never CARDINAL or DATETIME: 7th gate · 31st EMI · 11th baar · 5th instalment · 20th floor.
  No: a day inside a date ("5th Nov", "1ஆம் தேதி" are DATETIME) · "3 வது" with a space: 3 is CARDINAL, வது is PLAIN.

FRACTION: a fraction on its own, not followed by a unit.
  Yes: 1/2 · ½ · 1½ · 2 1/2 · 3/4 ("½ tablet" → FRACTION + PLAIN)
  No: ½ kg (MEASURE) · 4.9/10, 56/100 scores (SCORE) · 15/08 (DATETIME).

CARDINAL: any other number: counts, quantities of things, ages, positions, codes said as a number, decimals, roman numerals.
  Yes: seat 23 · platform 4 · gate 5 · token 47 · floor 2 · 3 tickets · 2 tablets · 1.5 · -5 · press 1 · Class XII · Metformin 500 · Dolo 650
  No: anything that fits a tag above. Number WORDS written in letters (ek, do, five, ஆயிரம்) are PLAIN unless they are inside MONEY / MEASURE / DATETIME.

LETTERS: a token written in capitals that is SPOKEN letter by letter, including names of banks, companies, parties and teams.
  Yes: OTP · PNR · KYC · EMI · ATM · UPI · IFSC · CVV · SMS · GST · FIR · AWB · RTO · QR · ID · TV · AC · PM (as in PM Kisan) · SBI · HDFC · ICICI · IRCTC · LIC · DMK · RCB · BSNL
  Station and airport codes are LETTERS, not ID: NDLS · SBC · MAS · HWH · BLR. So is any other capital token of 2 to 5 letters that cannot be said as a word, even if you have not seen it before: UHID · MRN · UTR · SHG.
  Also a well-known acronym typed in lowercase, Latin letters only: opd · otp · atm · emi · upi · kyc · id · sd (as in sd card). Party or organisation abbreviations in Tamil or Devanagari script (திமுக, பா.ஜ.க, भाजपा) are PLAIN. Short forms of words (Reg., Govt., Pvt.) are SHORT.
  The word ID / id itself is LETTERS ("UPI ID" = LETTERS LETTERS); the tag ID is only for the code.
  No: capitals SPOKEN as a word (PIN, PAN, SIM, NEFT, NASA, ISRO, AIIMS, Paytm, Swiggy: PLAIN, also when a code follows: PAN ABCPS1234F = PLAIN ID) · Txn, Avl Bal, A/c (short forms of words: SHORT) · a code with digits (ID) · Hindi words typed in capitals (DIN, HAI, KAREN: PLAIN with lang hi).

TITLE: a title before a name: Mr, Mr., Mrs, Ms, Dr, Dr., Prof, Prof., Smt, Shri, Er., Adv., Lt., Col., Capt., श्री, श्रीमती, डॉ., திரு, திருமதி, டாக்டர்.
  Every token of a multi-word title is TITLE: Lt. Col. (2 tokens).
  No: honorifics after a name (ji, sir, madam, anna, akka: PLAIN) · a title with no name after it ("Doctor se milein": PLAIN).

SHORT: a written short form of a word or phrase that a speaker says IN FULL (it is expanded, not spelled).
  Yes: Opp. (opposite) · A/c (account) · Govt. (government) · approx. (approximately) · Dept. · Qty. · Amt. · Bal. · Avl · Txn · Ref. · No. (number, before a number) · Nos. · pls / plz (please) · hrs / mins / secs (as words, no number before them) · w.e.f. · S/o · D/o · W/o · C/o · Tab. · Cap. · Syp. · Inj. · Dt. · Stn. · Jn. · Rd. · Hosp. · asap · FY (financial year) · COD (cash on delivery) · ரூ. alone · छ. (in a place name) · வ.எண். · மு.ப / பி.ப when they mean AM / PM and stand apart from the time.
  A short form glued to a number belongs to the fact (Rs.500 is MONEY, 10hrs is MEASURE).
  No: acronyms spelled letter by letter (KYC, ATM, SBI: LETTERS) · capitals said as a word (PAN, PIN: PLAIN) · a full stop that only ends a sentence ("hai." is PLAIN) · etc. and ok (PLAIN) · titles before a name (TITLE).

NAME: a person's given name, surname or nickname, in any script. Every token of a full name is NAME.
  Yes: Meera · Nair · Laxmi Iyer · Karthick · கார்த்திக் · Imran Qureshi · Thala
  A name is NAME with or without a title, in capitals or small letters, and right before punctuation: VANDANA, · sunaina ji · Qurban.
  No: titles (TITLE) · honorifics and words used as epithets for a person (thalaivar, king, boss, anna, bhai, sir: PLAIN) · characters and famous titles used as common words (superman: PLAIN) · places in any script (Kerala, கேரளா, சென்னை: PLAIN) · institutions (Lok Adalat: PLAIN) · places, companies, brands, products (PLAIN, or LETTERS if spoken letter by letter).

PLAIN: every other token: words in any language or script, punctuation, emoji, honorifics, places, brands, number words written in letters, and suffix tokens.
  Yes: aapka · hai · account · உங்க · pannunga · ji · sir · Chennai · Paytm · Swiggy · PIN · subah · ek · "-" · "|" · 🙏 · meeting-ல · ka / ko / se / tak / க்கு / ல after a fact
  No: anything with digits, @, or a currency mark (it belongs to a fact) unless it is clearly not a fact (a model name like iPhone15 is PLAIN).

# lang: the language each token is SPOKEN in
Words (PLAIN, SHORT):
- The language of the word itself, not the sentence: roman Hindi is hi ("aapka", "hai", "nhi", "kr"); roman Tamil is ta ("unga", "irukku"); English words, including loanwords and brands in Latin letters, are en ("account", "payment", "Paytm", "sir").
- Capitals do not change the language: TURANT, ISSE, KAREN are hi; INSURANCE, CLAIM, NUMBER are en.
- A word written in Devanagari is hi; a word written in Tamil script is ta (even an English loanword like பஸ்).
- Collisions are decided by meaning: hi-en "the" = थे (hi), "main" = मैं/में (hi), "to" = तो (hi), "bas" = बस (hi), "par" = पर (hi), "is" = इस (hi), "me" = में (hi); but "the bus", "main road", "go to" are en.
- An English word with a glued Tamil suffix ("meeting-ல", "account-ku") is en. A suffix that stands alone ("க்கு", "ல") is ta.
- A token with no letters or digits (emoji, "-", "|") takes the lang of the token before it.
Fixed:
- ID, PHONE, EMAIL, LETTERS → en (they are read in English letters and digits).
- TITLE → en for Mr / Mrs / Ms / Dr / Prof and other Latin titles; hi for श्री / श्रीमती / डॉ.; ta for திரு / திருமதி / டாக்டர்.
- SHORT → the language the full form is said in: en for Latin short forms (Opp., A/c, Govt., asap); hi / ta for short forms in Devanagari / Tamil script.
- SCORE → like a number fact (below).
- NAME → the reply's native language: hi in hi-en, ta in ta-en.
Number facts (MONEY, RANGE, SCORE, MEASURE, DATETIME, CARDINAL, ORDINAL, FRACTION): the language the number is READ in. Apply in order; the first rule that applies wins:
1. NATIVE CUE → hi in hi-en, ta in ta-en. A Devanagari or Tamil-script word inside the span (4:30க்கு, 1932 किमी, 3 லட்சம், 10 am முதல் 12 pm), or a native word inside or right after it: baje, bje, mani, manikku, rupaye, rubai, latcham, kodi, aayiram, din, mahine, saal, ghante, log, baar, naal, nimisham, peru, varusham. The range words se and tak inside a RANGE are native words too (4 se 7, ₹500 se ₹1,500).
2. ENGLISH CLOCK CUE → en. AM / PM / hrs inside the span or right after it (4:30 PM, 10am, 16:30 hrs, 9 am to 6 pm).
3. OTHERWISE the language of the surrounding words (English unit words like minute, km, GB, units and month names do NOT decide; "20 minute mein" is hi; the range word "to" does not decide either): look at the 2 nearest PLAIN words on each side (skip other facts and names). More hi/ta words → native; more en words → en; a tie → the language of the first word after the fact.
A RANGE is ONE fact: decide once for the whole span. Both ends and the joining word get that lang ("5 to 8 din" = four tokens RANGE hi: here "to" is not labelled as a word).

# Final checks before you answer
- One line per token, numbered exactly as given, no token skipped or merged.
- A fact's tokens all share one TAG and one lang.
- The word between the two ends of a range (se, to, से, முதல்) is RANGE like the ends. A closing word after the range (tak, வரை, ke beech) is PLAIN. A se / to / tak that joins nothing is PLAIN.
- Digits never sit in a PLAIN token unless they are part of a brand or product name.
- Titles before a name are TITLE; written short forms said in full are SHORT; scores, ratios and dose patterns are SCORE.
"""

FORMAT = "Answer with one line per token, in order: `<index> <TAG> <lang>`. Nothing else."

# Worked examples: each contains all 14 tags, a range joined by a dash or a word, and a `se` that joins nothing.
# The gold strings follow the token counts and the rules of the prompt (their test went with `tagging_v2/`, 29 Nov).
EX_HI = {"id": "ex-hi-all", "pair": "hi-en", "text": (
    "Namaste Dr. Meera Iyer ji, aapka OTP 482913 hai. Account XXXX4521 se ₹2.5 lakh ki EMI 15 Nov ko 4:30 PM tak ka"
    "tegi, byaaj 7.25% hai. Technician kal 10 se 12 baje ke beech aayega. Dawai 2-3 din mein aayegi: roz ½ tablet, "
    "500 mg wali, 3 strips, 1-0-1, 2nd floor pe, Opp. Metro Stn. wala building. Madad ke liye 1800-103-1906 par cal"
    "l karein, rahul.sharma@oksbi par paise bhejein ya irctc.co.in dekhein."),
    "gold": """PLAIN hi|TITLE en|NAME hi|NAME hi|PLAIN hi|PLAIN hi|LETTERS en|ID en|PLAIN hi|PLAIN en|ID en|PLAIN hi|MONEY hi|MONEY hi|PLAIN hi|LETTERS en|DATETIME hi|DATETIME hi|PLAIN hi|DATETIME en|DATETIME en|PLAIN hi|PLAIN hi|PLAIN hi|MEASURE hi|PLAIN hi|PLAIN en|PLAIN hi|RANGE hi|RANGE hi|RANGE hi|RANGE hi|PLAIN hi|PLAIN hi|PLAIN hi|PLAIN hi|RANGE hi|RANGE hi|PLAIN hi|PLAIN hi|PLAIN hi|FRACTION hi|PLAIN en|MEASURE hi|MEASURE hi|PLAIN hi|CARDINAL en|PLAIN en|SCORE hi|ORDINAL en|PLAIN en|PLAIN hi|SHORT en|PLAIN en|SHORT en|PLAIN hi|PLAIN en|PLAIN hi|PLAIN hi|PLAIN hi|PHONE en|PLAIN hi|PLAIN en|PLAIN hi|EMAIL en|PLAIN hi|PLAIN hi|PLAIN hi|PLAIN hi|ID en|PLAIN hi"""}

EX_TA = {"id": "ex-ta-all", "pair": "ta-en", "text": (
    "வணக்கம் Mr. கார்த்திக் சார், உங்க PNR 4521873690 confirm ஆச்சு. Train 12 Nov காலை 6:30 மணிக்கு கிளம்பும், coac"
    "h B2, 3வது berth, seat 23. Ticket ₹1,450, refund 10-15% வரை கிடைக்கும். Counter காலை 9 am முதல் 5 pm வரை open."
    " Baggage approx. 15 kg, pantry-ல ½ plate meals. Rating 4.5/5. Help-க்கு 94431-55002 அல்லது support@irctc.co.in"
    ", status www.irctc.co.in-ல பாருங்க."),
    "gold": """PLAIN ta|TITLE en|NAME ta|PLAIN ta|PLAIN ta|LETTERS en|ID en|PLAIN en|PLAIN ta|PLAIN en|DATETIME ta|DATETIME ta|PLAIN ta|DATETIME ta|DATETIME ta|PLAIN ta|PLAIN en|ID en|ORDINAL ta|PLAIN en|PLAIN en|CARDINAL en|PLAIN en|MONEY en|PLAIN en|RANGE ta|PLAIN ta|PLAIN ta|PLAIN en|PLAIN ta|RANGE ta|RANGE ta|RANGE ta|RANGE ta|RANGE ta|PLAIN ta|PLAIN en|PLAIN en|SHORT en|MEASURE en|MEASURE en|PLAIN en|FRACTION en|PLAIN en|PLAIN en|PLAIN en|SCORE en|PLAIN en|PHONE en|PLAIN ta|EMAIL en|PLAIN en|ID en|PLAIN ta"""}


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
    """-> (tags, langs, status). status ok | short."""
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
