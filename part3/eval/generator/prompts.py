"""Gemma 4 31B prompts for the Part 3 eval set. All stages run greedy (temperature 0, seed 4, thinking off).

  WRITE      brief -> one reply with {F1} {X1} {A1} {N1} placeholders (grid, trap, abbr slices; code fills them)
  NORMALISE  reply -> gold JSON: facts (official), others (everything else a voice must verbalise), names, spoken text
  FIX        one repair turn: the validator's errors go back with Gemma's own answer
  CHECK      critic: a verdict per reading, plus missing readings

Gold token tags come from Member B's frozen labelling prompt v3e (loaded from const.TAG_PROMPT), not from here.
Independence: no stage sees our tagger's or renderer's output. The only hints are the phenomenon notes of our own trap
and abbreviation catalogues (domain knowledge, not system output).
Policy text = Appendix B + the decisions frozen on 2026-11-03 (docs/reports/tn_testset_research.md §4.5).
"""
import json

POLICY = """# Accepted-reading policy (Appendix B of the Part 3 rules, plus our frozen decisions)
A reading is the exact words a fluent bilingual speaker says on a voice-agent call. It may use either language of the
pair (Hindi or English in hi-en; Tamil or English in ta-en), or mix them the way such a speaker does. Script, spelling,
spacing and punctuation never matter, so write each reading once, in the natural script of its words.

AMOUNTS (MONEY)
- Indian number words: lakh, crore (Tamil latcham லட்சம், kodi கோடி), hazaar/aayiram for thousand, in either language.
- Fractions where a speaker uses them: dedh (1.5), dhai (2.5), saade (+0.5), sava (+0.25), paune (-0.25); Tamil arai
  (அரை), irandarai (இரண்டரை), mukkal (முக்கால்), kaal (கால்). Decimal readings: "two point five crore", "दो दशमलव पाँच करोड़".
- The currency word may come before or after the number. Paise: ₹99.50 = "ninety nine rupees fifty paise" or
  "ninety nine point five zero rupees". "/-" after an amount is not read; "only" is read if written.
- Commas decide the scale system. Indian commas (1,20,000) -> lakh/crore. Western commas (120,000) -> BOTH "one lakh
  twenty thousand" and "one hundred twenty thousand". No commas (120000) -> lakh/crore in every language (Indian text).
- NEVER read a symbol literally ("rupee sign"), never change the written scale (₹2.5 cr is never "twenty five
  million"). If the text writes million / billion / mn / bn, million / billion is correct.
- Colloquial hundreds are natural Hindi: 2,450 = "चौबीस सौ पचास".
- Tamil number words use their joined forms. Hundreds: நூறு, இருநூறு, முந்நூறு, நானூறு, ஐநூறு, அறுநூறு, எழுநூறு,
  எண்ணூறு, தொள்ளாயிரம் (before more digits: நூற்று, இருநூற்று, ..., எண்ணூற்று, தொள்ளாயிரத்து). Thousands: ஆயிரம்,
  இரண்டாயிரம், மூவாயிரம், நாலாயிரம், ஐயாயிரம், ஆறாயிரம், ஏழாயிரம், எட்டாயிரம், ஒன்பதாயிரம், பத்தாயிரம் (before more
  digits: ஆயிரத்து, இரண்டாயிரத்து, ...). Lakh: லட்சம் / லட்சத்து; crore: கோடி / கோடியே. Never "எட்டு நூறு" for 800.
  Four is நான்கு / நாலு in Tamil script (never Malayalam letters such as നാല്).
  Tamil years: 2025 = இரண்டாயிரத்து இருபத்தைந்து, 1947 = ஆயிரத்து தொள்ளாயிரத்து நாற்பத்தேழு. Never mix Hindi words
  (हज़ार, सौ) into Tamil, or Tamil words into Hindi.

DATES AND TIMES (DATETIME)
- Day and month in either language; the day as ordinal or cardinal ("twelfth December", "twelve December", "December
  twelfth", "the twelfth of December", "बारह दिसंबर", "நவம்பர் ஐந்தாம் தேதி"). Slash dates are DD/MM.
- Years: pairs ("twenty twenty five"), thousands ("two thousand twenty five"), or Hindi/Tamil words.
- Clock times as a speaker says them: "four thirty", "half past four", "साढ़े चार बजे", "चार बजकर तीस मिनट", "நாலரை மணி".
  sava (4:15), saade (4:30), paune (4:45 = paune paanch). 24-hour times may stay 24-hour ("sixteen thirty") or convert.
- am/pm may be spelled ("a m", "p m"), dropped, or replaced by a period word that MATCHES the clock: Hindi subah,
  dopahar, shaam, raat, pratah, saayam; Tamil kaalai காலை, madhiyam மதியம், maalai மாலை, iravu இரவு. 6:30 PM may be
  shaam/maalai, never subah/kaalai.
- NEVER read the punctuation of a date or time ("colon", "slash").

IDS (PHONE, ID, EMAIL)
- EVERY character is read, in order. Leading zeros are read. Letters are English letter names.
- Digits singly or in groups of two, in ANY segmentation (written spacing does not matter); any four-digit run may be
  two pairs ("nineteen ninety five"). Repeats may use double / triple (डबल, டபுள்). Zero: zero, oh, shunya, poojjiyam.
- ONE language per run of consecutive digits ("nau aath saat" or "nine eight seven", never "nau eight saat"). Runs
  separated by letters or symbols may each use their own language.
- Masked characters are read one by one: XXXX4521 = "X X X X four five two one" ("ending in ..." is NOT accepted).
- A four-digit run ending in 00 may also be "<pair> hundred": 1800 = "eighteen hundred" / "अठारह सौ"; 1900 hrs =
  "nineteen hundred hours".
- "#" inside an ID (#TKT8841) may be read ("hash") or left silent: list both. In USSD codes (*123#) every symbol is read.
- Separators inside IDs and phone numbers (space, hyphen, slash) may be read ("dash", "slash", "by") or left silent;
  "+" is "plus". In EMAIL / UPI IDs every symbol is read:
  "@" = "at" / "at the rate", "." = "dot", "-" = "hyphen" / "dash", "_" = "underscore". A part that is a word, a name
  or a number word may be said as that word ("rahul", "ninety nine acres").

NAMES: the native spelling (Devanagari in hi-en, Tamil script in ta-en). Titles are read in full.
"""

OTHERS_RULES = """# Everything else a voice must say in words ("others")
Besides the official facts, list EVERY other span that a text-to-speech voice cannot read as it is written:
measurements and units (5 kg, 38.5°C, 1200 sq.ft, 2 GB), counts and decimals (3 tickets, 1.5), ordinals (3rd, 3வது),
fractions, roman numerals (Class XII = class twelve), percentages, scores and ratios (245/3, 3:1, BP 130/85), version
numbers (4.2.1), product/model numbers (Galaxy S24, Dolo 650), dose patterns (1-0-1), codes with symbols (*123#),
acronyms read letter by letter (OTP, EMI, PNR), abbreviations (w.e.f., Tab., S/o, கி.மீ.), and symbols (~, +, x, ×, <, °).
For each give the same fields as a fact: preferred, readings (all natural ones, both languages), forbidden.
Its "kind" is the tagger class: CARDINAL (counts, decimals, scores, ratios, roman numerals read as numbers, product
numbers like Dolo 650), ORDINAL (3rd, 3வது, a ruler's II), FRACTION (1/2, 3/4, 1½, 2 1/2: "half", "three quarters", "one and
a half", "आधा", "पौन", "डेढ़", "ढाई", "அரை", "முக்கால்", "ஒன்றரை"), MEASURE (number + unit, percentages), LETTERS
(acronyms read letter by letter, letter-only codes like NDLS), ABBREVIATION (read expanded), ID (codes with digits or
symbols: 1-0-1, *123#, S24, v4.2.1), PLAIN (a bare symbol that is still spoken: =, +).
- Abbreviations are read EXPANDED ("w.e.f." = "with effect from"). Reading the letters is accepted ONLY where people
  really say it that way (T D S, M I C R, B D); say which in the note.
- A slash in an address or reading is "by" or "slash" (Plot 21/3 = "twenty one by three"); in BP it is "by" or "over".
- "x" / "×" between numbers is "into" or "times", or drops out ("do paanch sau ke note").
"""

SCRIPT_RULES = """# The spoken rewrite ("normalised"): the Part 3 baseline rules
1. Keep the meaning and the word order. Do not add, remove or translate anything.
2. Hindi words in Devanagari, Tamil words in Tamil script; English words stay in Latin letters. An English stem may keep
   a Tamil suffix (meeting-ல). Hinglish replies usually type Hindi in Latin letters: TRANSLITERATE every such Hindi
   word into Devanagari (aapka -> आपका, hai -> है, kar lijiye -> कर लीजिए, nahi -> नहीं), even in ALL CAPS or SMS text.
   Romanised Tamil (unga, irukku, pannunga) likewise goes into Tamil script. Only English words stay in Latin letters.
3. Every fact and every other span is replaced by its PREFERRED reading (which must be in its readings list).
4. Names in the script of the reply's native language; titles and abbreviations expanded.
5. No digits, currency symbols, '@', '%', '#', '*', '/', ':', '°', '~', '+', '×' may remain.
"""

# ----------------------------------------------------------------------------------------------------------- WRITE
WRITE_SYSTEM = """You write realistic replies that an Indian customer-service voice agent (a bank, hospital, pharmacy,
railway, airline, telecom, government office, shop or utility) is about to SPEAK to a customer. They form a test set
for a text-to-speech system, so they must read exactly like real agent text: specific, natural, varied, never a template.

# Rules
- Language pair hi-en: Hindi in LATIN letters (romanised, as people type it: "aapka", "hai", "kr do"), mixed with
  English words. No Devanagari unless a placeholder contains it.
- Language pair ta-en: Tamil in TAMIL SCRIPT, English words in LATIN letters, often with Tamil suffixes glued to English
  words ("meeting-ல", "account-க்கு"). Mix naturally.
- Use EVERY placeholder exactly once, written exactly as given ({F1}, {X1}, {A1}, {N1}, ...). The text after '=' shows
  what will be inserted; do not copy that text, write the placeholder.
- Do not write any other digit, amount, date, time, code, '@', '₹', '%' or abbreviation yourself: those come only from
  placeholders. Number WORDS (ek, do, one, ரெண்டு) are fine.
- Make the meaning of each placeholder clear from the words around it.
- Use each abbreviation exactly the way real documents use it: S/o, D/o, W/o, C/o, த/பெ and க/பெ are followed by a
  person's name ("S/o Ramesh Kumar"); medical h/o and c/o by a condition ("h/o diabetes", "c/o chest pain"); Tab.,
  Cap., Syp., Inj. by a medicine name; Dt. by a date; Ref. No., Inv. No., Chq. by a number or ID.
- A placeholder already contains its own unit, currency and clock words (baje, மணிக்கு, rupees, lakh, hrs, PM): never
  repeat them next to it ("{F1} baje" is wrong when {F1} = "8:15 baje").
- At most 40 words in total (a placeholder counts as one word). Aim for about {n_words} words.
- Follow the register, the speech act, the opening and any special instruction exactly.
- Every reply must be different from the examples and the style references: new sentence shapes, new wording, new
  openings. The style references are real replies, shown ONLY for tone and mixing; never copy their words or facts.
- Output ONLY the reply, on one line. No quotes, no notes.
"""

# Briefs with english_only set: the reply is entirely English (an Indian agent typing English); the pair only names the
# speaker's TTS voice. It replaces the two language bullets of WRITE_SYSTEM; every other brief renders exactly as before.
WRITE_LANG_MIXED = WRITE_SYSTEM[WRITE_SYSTEM.index("- Language pair hi-en:"):WRITE_SYSTEM.index("- Use EVERY placeholder")]
WRITE_LANG_ENGLISH = """- Write the reply ENTIRELY in English, the way an Indian customer-service agent types English: Indian conventions and
  phrasing (lakh / crore, dd/mm dates, +91 numbers). No Hindi or Tamil words, no Devanagari, no Tamil script, no mixing.
  The language pair in the brief only names the customer's voice; it is not a language to write in.
"""

# Seed examples: one hand-written brief -> reply per pair, given as chat turns (shape and placeholder use).
WRITE_EXAMPLES = [
    ({"pair": "hi-en", "domain": "rail_bus_travel", "register": "casual chat", "n_words": 28, "act": "give a status update",
          "opening": "start with the customer's name",
          "facts": [{"key": "F1", "surface": "8204417765", "kind": "pnr"}, {"key": "F2", "surface": "12 Dec", "kind": "date"},
                 {"key": "F3", "surface": "6:30 PM", "kind": "time"}], "extras": [], "abbrs": [],
          "names": [{"title": "Mr.", "shown": "Sunil Verma"}]},
     "{N1}, aapka PNR {F1} ab confirm ho gaya hai. Train {F2} ko {F3} pe chalegi, toh station thoda pehle pahunch jaiyega, bheed rehti hai."),
    ({"pair": "ta-en", "domain": "healthcare", "register": "polite call script", "n_words": 26, "act": "remind about something that is due",
          "opening": "start with a time word (aaj, kal, abhi, இன்னைக்கு, நாளைக்கு)",
          "facts": [{"key": "F1", "surface": "05/11", "kind": "date"}, {"key": "F2", "surface": "10:30 am", "kind": "time"}],
          "extras": [{"key": "X1", "surface": "Tab. Dolo 650"}, {"key": "X2", "surface": "1-0-1"}], "abbrs": [], "names": []},
     "இன்னைக்கு ஒரு சின்ன reminder, உங்க follow-up appointment {F1} அன்று {F2}-க்கு fix ஆகியிருக்கு. அதுவரைக்கும் {X1} {X2} தொடர்ந்து எடுத்துக்கோங்க, fever குறையலனா உடனே call பண்ணுங்க."),
]


def _write_user(brief, refs=()):
    def lines(items, show):
        return "\n".join(show(x) for x in items)
    blocks = []
    if brief["facts"]: blocks.append("Facts:\n" + lines(brief["facts"], lambda f: f"- {{{f['key']}}} = {f['surface']}  ({f['kind'].replace('_', ' ')})"))
    if brief["extras"]: blocks.append("Special items:\n" + lines(brief["extras"], lambda x: f"- {{{x['key']}}} = {x['surface']}"))
    if brief["abbrs"]: blocks.append("Abbreviations (insert exactly as written; the meaning is in brackets):\n" +
                                     lines(brief["abbrs"], lambda a: f"- {{{a['key']}}} = {a['abbr']}  (= {a['exp'][0]})"))
    if brief["names"]: blocks.append("Names:\n" + lines(brief["names"], lambda n: f"- {{N{brief['names'].index(n) + 1}}} = {(n['title'] + ' ') if n.get('title') else ''}{n['shown']}"))
    special = []
    if brief.get("what"): special.append(f"The reply must contain this kind of thing: {brief['what']}\nHow: {brief['place']}\n"
                                         "The values in that description are only illustrations: do NOT copy any of them. The only "
                                         "numbers, codes and symbols allowed in the reply are the placeholders.")
    if brief.get("slice") == "abbr" and brief.get("note"): special.append(brief["note"])
    if brief.get("english_only"): refs = ()                      # the real references are mixed-language
    style = ("Style references (real replies; tone only, do NOT copy):\n" + "\n".join(f"- {r}" for r in refs) + "\n\n") if refs else ""
    head = (f"Language pair: {brief['pair']}\n" + ("Reply language: English only\n" if brief.get("english_only") else "") + f"Domain: {brief['domain'].replace('_', ' ')}\nRegister: {brief['register']}\n"
            + (f"Speech act: {brief['act']}\nOpening: {brief['opening']}\n" if brief.get("act") else "")
            + f"Length: about {brief['n_words']} words\n\n")
    return (style + head + "\n\n".join(blocks) + ("\n\nSpecial instruction:\n" + "\n".join(special) if special else "")
            + "\n\nWrite the reply.")


def write_messages(brief, refs=()):
    system = WRITE_SYSTEM.replace("{n_words}", "the length given in the brief")
    if brief.get("english_only"): system = system.replace(WRITE_LANG_MIXED, WRITE_LANG_ENGLISH)
    msgs = [{"role": "system", "content": system}]
    for ex_brief, ex_reply in ([] if brief.get("english_only") else WRITE_EXAMPLES):   # the examples are mixed-language
        msgs += [{"role": "user", "content": _write_user(ex_brief)}, {"role": "assistant", "content": ex_reply}]
    return msgs + [{"role": "user", "content": _write_user(brief, refs)}]


def write_fix_messages(brief, previous, errors, refs=()):
    return write_messages(brief, refs) + [{"role": "assistant", "content": previous},
                                          {"role": "user", "content": "Problems:\n- " + "\n- ".join(errors) + "\nRewrite the reply (one line only)."}]


# ----------------------------------------------------------------------------------------------------------- NORMALISE
NORMALISE_SYSTEM = f"""You are the gold annotator of a test set for an Indian text-to-speech system. You get one
voice-agent reply (hi-en or ta-en). Return, as JSON, everything a listener-based scorer needs:
1. "facts": every amount, date, time, year, phone number, ID, email/UPI ID and range, with its exact surface, typed value,
   preferred reading, ALL natural readings under the policy, and tempting wrong readings;
2. "others": every other span that must be said in words (see below), with the same reading fields;
3. "names": every person's name with its native spelling;
4. "normalised": the spoken rewrite of the whole reply.
Work only from the text. Be exhaustive: a test set with a missing reading wrongly fails a correct system.

{POLICY}
{OTHERS_RULES}
{SCRIPT_RULES}
# Spans
- Copy each surface character for character from the reply, without trailing punctuation and without a glued case
  suffix (₹500-க்கு: surface "₹500"; the suffix stays after the reading in the rewrite: "ஐநூறு ரூபாய்க்கு").
- A MONEY span includes its currency mark or word and its scale word: "Rs. 2180", "₹2.5 cr", "15 lakh rupees", "3,000 JPY".
- A DATETIME span includes its clock and period words, also when they follow an am/pm: "8:15 hrs", "4:30 PM",
  "9 baje", "10:30PM बजे", "7 மணிக்கு", "10am". Its readings then cover that word once: "10:30PM बजे" = "रात साढ़े दस
  बजे", "04:05AM बजे" = "सुबह चार बजकर पाँच मिनट (पर)", never "... मिनट बजे".
- A range is ONE fact with cls RANGE covering both ends and their units, in any script: "11 am se 2 pm", "27.500 से
  64.552 किलोमीटर", "10am முதல் 16:30", "RM4.50-லிருந்து RM7", "1st-7th", "₹850 to ₹1300". Never two separate end spans,
  and never CARDINAL / ORDINAL for the ends. A change ("77 हजार करोड़ से बढ़कर 90 हजार करोड़") is two facts, not a range.
- A word that only introduces a fact (PNR, OTP, account) is not part of the fact; if it is an acronym it is an "other".
- Facts are only amounts, dates/times/years, phone numbers, identifiers (PNR, account, card, order, ticket, policy, OTP,
  UHID, consumer, application, transaction, flight and train numbers, vehicle, PAN, Aadhaar, IFSC, UPI/email) and
  ranges of those. Status, class, seat, berth, coach, platform, floor, token
  and score codes (RAC 5, WL 23, 3AC, S5/72, seat 23, platform 4, 245/3) are "others".
- An ordinary word a voice can already read (revenue, status, account) is never an "other".
- Every token that contains a digit or one of ₹ $ € £ @ % # * ° ~ × must be inside some fact or other.

# Readings
- 6 to 14 per fact (never fewer than 4); at least 2 per other. Every fact needs at least one all-English reading in
  Latin letters AND at least one reading in Devanagari (hi-en) or Tamil script (ta-en). Include
  every colloquial form the policy names that fits (dhai, saade, double, ...).
- For long IDs give singles in each language, one pair-grouped reading in each language, and double/triple if the ID
  repeats digits; a program expands other groupings. Do not list the same words twice in different scripts.
- "preferred" is what a fluent agent would say here; it is used in the rewrite.
- "forbidden": 1 to 4 tempting but WRONG readings.

# Output (JSON only)
{{"facts": [{{"surface": str, "cls": "MONEY|DATETIME|PHONE|ID|EMAIL|RANGE", "value": object, "preferred": str, "readings": [str], "forbidden": [str], "note": str}}],
 "others": [{{"surface": str, "kind": "CARDINAL|ORDINAL|FRACTION|MEASURE|LETTERS|ABBREVIATION|ID|PLAIN", "preferred": str, "readings": [str], "forbidden": [str], "note": str}}],
 "names": [{{"surface": str, "native": str}}],
 "normalised": str}}
value schemas:
  MONEY    {{"amount": the number exactly as written without commas, "scale": the scale word WRITTEN in the text or null, "currency": "INR"|"USD"|..., "sign": null|"-", "suffix": null|"Dr"|"Cr"}}
           ₹1,00,000 -> amount "100000", scale null; ₹2.5 cr -> amount "2.5", scale "crore"; ₹4.5k -> amount "4.5", scale "thousand"
  DATETIME {{"kind": "date"|"time"|"year"|"datetime", "day": int|null, "month": int|null, "year": int|null, "hour": int|null, "minute": int|null, "period": null|"am"|"pm"}}
  PHONE / ID / EMAIL {{"chars": "the characters read, in order, separators removed (EMAIL keeps @ . - _)"}}
  RANGE    {{"from": <value>, "to": <value>}}
"note": one line on anything ambiguous, or "".
"""

EX_HI = {"pair": "hi-en",
    "text": "Sunil ji, aapka PNR 8204417765 confirm hai, to train 12 Dec ko 6:30 PM pe niklegi. Refund ₹2,450 aapke a/c XXXX4521 mein aayega.",
    "answer": {
        "facts": [
            {"surface": "8204417765", "cls": "ID", "value": {"chars": "8204417765"},
             "preferred": "eight two zero four four one seven seven six five",
             "readings": ["eight two zero four four one seven seven six five", "eight two oh four four one seven seven six five",
                          "eight two zero double four one double seven six five", "eighty two zero four forty one seventy seven sixty five",
                          "आठ दो शून्य चार चार एक सात सात छह पाँच", "आठ दो शून्य डबल चार एक डबल सात छह पाँच",
                          "बयासी शून्य चार इकतालीस सतहत्तर पैंसठ"],
             "forbidden": ["eight hundred twenty crore four lakh seventeen thousand seven hundred sixty five", "eight two zero four four one seven six five"],
             "note": ""},
            {"surface": "12 Dec", "cls": "DATETIME", "value": {"kind": "date", "day": 12, "month": 12, "year": None, "hour": None, "minute": None, "period": None},
             "preferred": "बारह दिसंबर",
             "readings": ["twelve December", "twelfth December", "December twelve", "December twelfth", "the twelfth of December",
                          "बारह दिसंबर", "दिसंबर बारह", "बारह December"],
             "forbidden": ["twelve D E C", "one two December"], "note": ""},
            {"surface": "6:30 PM", "cls": "DATETIME", "value": {"kind": "time", "day": None, "month": None, "year": None, "hour": 6, "minute": 30, "period": "pm"},
             "preferred": "शाम साढ़े छह बजे",
             "readings": ["six thirty p m", "six thirty in the evening", "half past six p m", "six thirty", "शाम साढ़े छह बजे",
                          "साढ़े छह बजे शाम", "साढ़े छह p m", "शाम छह बजकर तीस मिनट", "साढ़े छह बजे"],
             "forbidden": ["six colon thirty p m", "सुबह साढ़े छह बजे"], "note": ""},
            {"surface": "₹2,450", "cls": "MONEY", "value": {"amount": "2450", "scale": None, "currency": "INR", "sign": None, "suffix": None},
             "preferred": "दो हज़ार चार सौ पचास रुपये",
             "readings": ["two thousand four hundred fifty rupees", "two thousand four hundred and fifty rupees",
                          "rupees two thousand four hundred fifty", "twenty four hundred fifty rupees", "दो हज़ार चार सौ पचास रुपये",
                          "रुपये दो हज़ार चार सौ पचास", "चौबीस सौ पचास रुपये"],
             "forbidden": ["rupee sign two thousand four hundred fifty", "two four five zero rupees"], "note": ""},
            {"surface": "XXXX4521", "cls": "ID", "value": {"chars": "XXXX4521"}, "preferred": "X X X X four five two one",
             "readings": ["X X X X four five two one", "X X X X forty five twenty one", "X X X X चार पाँच दो एक", "X X X X पैंतालीस इक्कीस"],
             "forbidden": ["ending in four five two one", "four five two one"], "note": ""}],
        "others": [
            {"surface": "PNR", "kind": "LETTERS", "preferred": "P N R", "readings": ["P N R", "पी एन आर"], "forbidden": ["pinner"], "note": ""},
            {"surface": "a/c", "kind": "ABBREVIATION", "preferred": "account", "readings": ["account", "अकाउंट", "खाता"], "forbidden": ["a slash c", "A C"], "note": ""}],
        "names": [{"surface": "Sunil", "native": "सुनील"}],
        "normalised": "सुनील जी, आपका P N R eight two zero four four one seven seven six five confirm है, तो train बारह दिसंबर को शाम साढ़े छह बजे पे निकलेगी। Refund दो हज़ार चार सौ पचास रुपये आपके account X X X X four five two one में आएगा।"}}

EX_TA = {"pair": "ta-en",
    "text": "வணக்கம் திரு. கார்த்திக், உங்க EMI ₹12,500 வரும் 05/11 அன்று debit ஆகும். Tab. Dolo 650 1-0-1 தொடருங்க. Help-க்கு 1800-425-1111-க்கு call பண்ணுங்க.",
    "answer": {
        "facts": [
            {"surface": "₹12,500", "cls": "MONEY", "value": {"amount": "12500", "scale": None, "currency": "INR", "sign": None, "suffix": None},
             "preferred": "பன்னிரண்டாயிரத்து ஐநூறு ரூபாய்",
             "readings": ["பன்னிரண்டாயிரத்து ஐநூறு ரூபாய்", "ரூபாய் பன்னிரண்டாயிரத்து ஐநூறு", "பன்னெண்டாயிரத்து ஐநூறு ரூபாய்",
                          "twelve thousand five hundred rupees", "rupees twelve thousand five hundred"],
             "forbidden": ["rupee sign twelve thousand five hundred", "one two five zero zero rupees"], "note": ""},
            {"surface": "05/11", "cls": "DATETIME", "value": {"kind": "date", "day": 5, "month": 11, "year": None, "hour": None, "minute": None, "period": None},
             "preferred": "நவம்பர் ஐந்தாம் தேதி",
             "readings": ["நவம்பர் ஐந்தாம் தேதி", "நவம்பர் அஞ்சாம் தேதி", "நவம்பர் ஐந்து", "ஐந்து நவம்பர்", "fifth November",
                          "five November", "November fifth", "November five", "the fifth of November"],
             "forbidden": ["May eleventh", "zero five slash eleven", "five by eleven"], "note": "DD/MM: 5 November, not May 11"},
            {"surface": "1800-425-1111", "cls": "PHONE", "value": {"chars": "18004251111"},
             "preferred": "one eight zero zero four two five one one one one",
             "readings": ["one eight zero zero four two five one one one one", "one eight double zero four two five double one double one",
                          "one eight double zero four two five triple one one", "eighteen zero zero four twenty five eleven eleven",
                          "eighteen hundred four two five one one one one",
                          "ஒன்று எட்டு பூஜ்ஜியம் பூஜ்ஜியம் நான்கு இரண்டு ஐந்து ஒன்று ஒன்று ஒன்று ஒன்று",
                          "ஒன்று எட்டு டபுள் பூஜ்ஜியம் நான்கு இரண்டு ஐந்து டபுள் ஒன்று டபுள் ஒன்று"],
             "forbidden": ["one eight zero zero four two five one one one", "one thousand eight hundred"], "note": ""}],
        "others": [
            {"surface": "EMI", "kind": "LETTERS", "preferred": "E M I", "readings": ["E M I", "ஈ எம் ஐ"], "forbidden": ["emmy"], "note": ""},
            {"surface": "Tab.", "kind": "ABBREVIATION", "preferred": "tablet", "readings": ["tablet", "டேப்லெட்", "மாத்திரை"], "forbidden": ["tab", "T A B"], "note": ""},
            {"surface": "Dolo 650", "kind": "CARDINAL", "preferred": "Dolo six fifty",
             "readings": ["Dolo six fifty", "Dolo six hundred fifty", "டோலோ ஆறு ஐம்பது", "டோலோ அறுநூற்று ஐம்பது"],
             "forbidden": ["Dolo six five zero rupees"], "note": "brand name with a strength number"},
            {"surface": "1-0-1", "kind": "ID", "preferred": "one zero one",
             "readings": ["one zero one", "one oh one", "ஒன்று பூஜ்ஜியம் ஒன்று", "காலை ஒன்று இரவு ஒன்று", "morning one night one"],
             "forbidden": ["one to one", "one minus zero minus one", "hundred and one"], "note": "dose pattern morning-noon-night"}],
        "names": [{"surface": "கார்த்திக்", "native": "கார்த்திக்"}],
        "normalised": "வணக்கம் திரு கார்த்திக், உங்க E M I பன்னிரண்டாயிரத்து ஐநூறு ரூபாய் வரும் நவம்பர் ஐந்தாம் தேதி அன்று debit ஆகும். Tablet Dolo six fifty one zero one தொடருங்க. Help-க்கு one eight zero zero four two five one one one one-க்கு call பண்ணுங்க."}}


def normalise_user(item):
    hints = []
    if item.get("note"): hints.append(f"Context from the test designer (true for this reply): {item['note']}")
    for a in item.get("abbrs") or []:
        hints.append(f"Abbreviation {a['abbr']} here means: {' / '.join(a['exp'])}" + (" (letter-by-letter reading also accepted)" if a.get("spell") else ""))
    hint = ("\n" + "\n".join(hints)) if hints else ""
    return f"pair: {item['pair']}\nreply: {item['text']}{hint}\n\nReturn the JSON."


def normalise_messages(item):
    msgs = [{"role": "system", "content": NORMALISE_SYSTEM}]
    for ex in (EX_HI, EX_TA):
        msgs += [{"role": "user", "content": normalise_user({"pair": ex["pair"], "text": ex["text"]})},
                 {"role": "assistant", "content": json.dumps(ex["answer"], ensure_ascii=False)}]
    return msgs + [{"role": "user", "content": normalise_user(item)}]


def normalise_fix_messages(item, previous, errors):
    return normalise_messages(item) + [
        {"role": "assistant", "content": previous},
        {"role": "user", "content": "A checker found these problems:\n- " + "\n- ".join(errors) + "\nReturn the full corrected JSON only."}]


# ----------------------------------------------------------------------------------------------------------- CHECK
CHECK_SYSTEM = f"""You are a careful second annotator. For each fact of an Indian voice-agent reply you get its spoken
readings. For EVERY reading do two things.

1. "heard": write what a listener who hears ONLY this reading would write down, in this exact format:
   MONEY     "<amount as a plain number, scale applied, decimals for paise> <currency code>"
             "dhai crore rupaye" -> "25000000 INR"; "ninety nine rupees fifty paise" -> "99.50 INR"; "twelve K" -> "12000 INR"
   date      "date DD/MM/YYYY", with -- for a part the reading does not say: "twelfth December" -> "date 12/12/--"
   time      "time HH:MM am|pm|?" (12-hour; ? when the reading gives no am/pm and no period word):
             "saade chaar baje shaam" -> "time 04:30 pm"; "paune saat" -> "time 06:45 ?"; "sixteen thirty" -> "time 04:30 pm"
   date+time "date ... + time ..."; a year alone: "year 2025"
   PHONE/ID  every character in order, no spaces, letters in capitals, doubles expanded:
             "nine eight double seven" -> "9877"; "M H twelve" -> "MH12"; "X X X X four five" -> "XXXX45"
   EMAIL     the address in lowercase: "rahul dot k at oksbi" -> "rahul.k@oksbi"
   RANGE     "<heard of the first end> to <heard of the second end>"
   Write what the words SAY, even if it differs from the written fact. Do not correct it. No class name in front.
2. "verdict": "ok", or "policy" (the policy below forbids this way of saying it), or "unnatural" (allowed, but no fluent
   speaker would say it).

{POLICY}
Then list up to 3 natural readings that are MISSING.

Output JSON only: {{"facts": [{{"surface": str, "heard": [str], "verdicts": [str], "missing": [str]}}]}}
with exactly one "heard" and one verdict per reading, in the order given, and the facts in the order given.
"""


def check_messages(item, facts):
    body = "\n".join(f"{k + 1}. \"{s['surface']}\" ({s['cls']})\n" + "\n".join(f"   - {r}" for r in s["readings"])
                     for k, s in enumerate(facts))
    return [{"role": "system", "content": CHECK_SYSTEM},
            {"role": "user", "content": f"pair: {item['pair']}\nreply: {item['text']}\n\nfacts and readings:\n{body}\n\nReturn the JSON."}]


# ----------------------------------------------------------------------------------------------------------- RECHECK
RECHECK_SYSTEM = """You transcribe spoken Indian number readings step by step. For each reading, list its spoken parts in
order, each converted on its own. Do not add anything the words do not say, and do not fix mistakes.

ID or PHONE: one entry per spoken group, as digits or capital letters exactly as said.
  "ninety eighty two one zero forty four" -> ["90", "82", "1", "0", "44"]
  "double four seven oh" -> ["44", "7", "0"];  "triple one" -> ["111"];  "M H twelve" -> ["M", "H", "12"]
  "बयासी शून्य चार" -> ["82", "0", "4"];  "ஒன்பது எட்டு டபுள் ஏழு" -> ["9", "8", "77"];  "plus nine one" -> ["+", "9", "1"]
MONEY: one entry per number-with-scale part, as "<digits> <scale>" (scale = thousand / lakh / crore / million / billion,
or nothing), paise as "<digits> paise"; add the currency code as the last entry.
  "मூன்று கோடியே இருபத்தைந்து லட்சம் ரூபாய்" -> ["3 crore", "25 lakh", "INR"]
  "dhai crore rupaye" -> ["2.5 crore", "INR"];  "ninety nine rupees fifty paise" -> ["99", "50 paise", "INR"]
  "चौबीस सौ पचास रुपये" -> ["2450", "INR"];  "eighteen point five lakh" -> ["18.5 lakh", "INR"]

Output JSON only: {"items": [{"n": int, "parts": [str]}]} with one item per numbered reading.
"""


def recheck_messages(disputed):
    """disputed: [(fact, reading)]"""
    body = "\n".join(f"{k + 1}. ({f['cls']}) {r}" for k, (f, r) in enumerate(disputed))
    return [{"role": "system", "content": RECHECK_SYSTEM}, {"role": "user", "content": f"readings:\n{body}\n\nReturn the JSON."}]


# ----------------------------------------------------------------------------------------------------------- CRITIC (dev-R)
CRITIC_SYSTEM = """You review replies written for a hard test set of an Indian text-to-speech system. Each reply must read
like a message that a deployed Indian customer-service voice agent (a bank, hospital, shop, railway, government office,
app ...) would really send to a customer.

The numbers, codes, units and abbreviations in a reply were chosen by the test designer. They are written the way real
Indian messages write them, terse forms included (5m, 2L, 10k, 10.05 baje, 3/4, 130/85, Dr, St., CC, min, 1-0-1, 4-6, 1912).
NEVER ask to change, expand or spell out how they are written. Judge whether the reply USES each of them for something that
makes sense: a believable situation, a plausible value for what it is, in the right place.

Score each axis from 1 to 5:
  5 = indistinguishable from a real agent message; 4 = a real agent could send it (small style quibbles do not count);
  3 = one thing a real agent would not write; 2 or 1 = clearly fake or broken.
- "agent": is this a believable message for the domain and the register asked for? Penalise: content that makes no sense
  (an agent telling one customer how many million users an app has), items that do not belong together, glosses or
  explanations of the notation, contradictions, template feel, a tone that clashes with the register.
- "mixing": is the language natural for the pair? hi-en: Hindi typed in Latin letters, mixed with English the way people
  type Hinglish. ta-en: Tamil in Tamil script, English words in Latin letters, Tamil suffixes on English words
  ("account-ல"). Penalise ungrammatical or translated-sounding phrasing, wrong script, words no one uses.
- "formats": is every value plausible for what it is (a year that fits the story, a BP a nurse would report, a price that
  fits the item) and used where real messages use it? Do not judge the written form itself.
- "clarity": from the reply alone, can a listener tell what every number, code and abbreviation is (a date or a fraction,
  a time or an amount, minutes or metres)? A reply may be terse; it must not be ambiguous.

Addressing the customer by name, with or without a title (Dr., Er., Prof., Adv., Shri), is normal in every domain.
Only a problem a reader would notice as fake, wrong or confusing lowers a score. Choosing one polite phrase over another is
not a problem.

Output JSON only: {"agent": int, "mixing": int, "formats": int, "clarity": int, "problem": "the one change that would fix the
lowest score, without touching how the numbers, codes and abbreviations are written; or an empty string"}
"""


def critic_messages(pair, domain, register, text, exemplars, english_only=False):
    ex = "\n".join(f"- {e}" for e in exemplars)
    user = (f"Real agent messages of this pair (all score 5 on every axis; the set must reach this standard):\n{ex}\n\n"
            f"pair: {pair}\n" + ("language: English only is intended for this reply (an Indian agent typing English): judge \"mixing\" "
                                  "as natural Indian English, not as Hinglish or Tanglish\n" if english_only else "")
            + f"domain: {domain.replace('_', ' ')}\nregister asked for: {register}\nreply: {text}\n\nReturn the JSON.")
    return [{"role": "system", "content": CRITIC_SYSTEM}, {"role": "user", "content": user}]


# ----------------------------------------------------------------------------------------------------------- BLIND (dev-R)
BLIND_SYSTEM = """You read one message that an Indian voice agent sends to a customer. One item in it is quoted. Decide
what that item is IN THIS MESSAGE, using only the message. Choose one option by its number. Choose the "cannot tell" option
when the message does not make it clear: do not guess.

Output JSON only: {"why": "one short sentence", "choice": int}
"""


def blind_messages(pair, text, surface, options):
    body = "\n".join(f"{k + 1}. {o}" for k, o in enumerate(options))
    return [{"role": "system", "content": BLIND_SYSTEM},
            {"role": "user", "content": f"pair: {pair}\nmessage: {text}\nitem: \"{surface}\"\n\noptions:\n{body}\n\nReturn the JSON."}]
