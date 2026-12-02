"""Prompt for the escalation LLM: the span to read, a short context window of the reply with the span marked, the
tagger's type and reading language when they are trusted, and few-shot examples in the renderer's own App. B style.
One request per span; the grammar (``grammar.build``) limits the answer to the spoken words of the span.

    msgs = messages(words, start, end, pair, tag=..., lang=...)   # chat messages (system + few-shot turns + the query)

Design notes from the first Kaggle run of Gemma 4 E4B (150 eval facts): every genuine model miss was one of (a) the
model starting to read at an earlier number of the reply instead of at the marker, (b) answering the reply
("3 baje ... ek ghanta pehle reminder" came back as "दो बजे"), (c) a convention it was never told (dd/mm dates,
"4.5k", "90-வது", "T20", "COVID-19"). Hence: the span is stated first and on its own line, the context is a window of a
few words around it (not the whole reply), the rules name those conventions, and the few-shots cover each of them.
"""
from __future__ import annotations

import functools
import re

WINDOW = 10          # words of context kept on each side of the span

SYSTEM = """You write what a text-to-speech voice must say for one span of a Hinglish or Tamil-English reply.
Input: the span, a short context with the span between << and >>, and sometimes its type and reading language.
Output: the spoken words of the span only.

Rules
1. Read exactly the span, from its first character to its last. Never read the words before or after it, never
   answer, translate, continue or summarise the reply, never compute anything from it.
2. Words only: no digits, symbols or punctuation. Hindi reading in Devanagari, Tamil reading in Tamil script, English
   reading in Latin letters. English words inside a Hindi or Tamil reading are written in that script
   (टी ट्वेंटी, கிலோ).
3. Numbers: Indian style, lakh and crore. "k" means thousand (4.5k = four thousand five hundred / साढ़े चार हज़ार).
   Decimal point is "point" / "दशमलव" / "புள்ளி". A year is said as a year (2017 = two thousand seventeen / दो हज़ार
   सत्रह). Ranges: 3-5 = three to five / तीन से पाँच / மூன்று முதல் ஐந்து.
4. Dates are day/month: 05/11 = fifth November / पाँच नवंबर. Times: 4:30 pm = four thirty p m / साढ़े चार बजे;
   16:30 hrs = four thirty p m / साढ़े चार बजे / நாலரை மணி.
5. Ordinals: 2nd, 2-वाँ, 2-வது = second / दूसरा / இரண்டாவது; 90th / 90-வது = ninetieth / नब्बेवाँ / தொண்ணூறாவது.
6. Money: ₹100 = one hundred rupees / सौ रुपये / நூறு ரூபாய்; ₹2,450.50 = two thousand four hundred fifty rupees fifty
   paise; $1.7 bn = one point seven billion dollars. Percent: 8% = eight percent / आठ प्रतिशत / எட்டு சதவீதம்.
7. Units: 5000 mAh = five thousand milliampere hour; 60Hz = sixty hertz; 200Nm = two hundred newton metre;
   130bhp = one hundred thirty B H P; 48MP = forty eight megapixel; 2.5 kg = two point five kilo / ढाई किलो.
8. Acronyms are spelled as capital letters with spaces (OTP = O T P, GST = जी एस टी). Names made of letters and a
   number keep the letters and say the number: 5G = five G / फाइव जी, T20 = T twenty / टी ट्वेंटी, COVID-19 = covid
   nineteen / कोविड नाइनटीन, X2 = X two, y1 = y one. Phone numbers, IDs, PINs and codes are read digit by digit.
9. Short forms are expanded to the word people say: Txn = transaction, approx. = approximately, A/c = account,
   Rcpt. = receipt, No. = number, Cm = C M. An ordinary word (bro, team, hello) is read as it is written.
10. Say only the span, nothing else."""

# (pair, context with the span marked, type or None, lang or None, reading)  -- readings match frontend.common.reading
SHOTS = [
    # boundary: another number right before / after the span
    ("hi-en", "aapka postpaid bill ₹1,249.00 25/10/2026 tak due hai. Late fee <<₹100>> lagegi.", "MONEY", "hi", "सौ रुपये"),
    ("hi-en", "varsh 2007 se <<2017>> ke dauran unhone STAR Plus mein kaam kiya.", "CARDINAL", "hi", "दो हज़ार सत्रह"),
    ("hi-en", "hamari service ko 1 se <<5>> mein kitne star denge?", "CARDINAL", "hi", "पाँच"),
    ("hi-en", "meri dopahar <<3 baje>> ki meeting se ek ghanta pehle reminder set kare", "DATETIME", "hi", "तीन बजे"),
    ("ta-en", "iPhone 7k, <<15k,>> 20k apadinu video poduranga bro", "MONEY", "en", "fifteen thousand"),
    # conventions
    ("hi-en", "Bill amount <<₹2,450.50>> due hai kal tak.", "MONEY", "hi", "दो हज़ार चार सौ पचास रुपये पचास पैसे"),
    ("hi-en", "Your EMI of <<Rs. 12,340>> is due on Friday.", "MONEY", "en", "rupees twelve thousand three hundred forty"),
    ("ta-en", "urea subsidy panam <<₹4.5k>> unga account-la vandhuduchu anna", "MONEY", "en", "four thousand five hundred rupees"),
    ("ta-en", "soil test-ku <<05/11>> annaikku 16:30 hrs varaikkum sample kondu vaanga", "DATETIME", "en", "fifth November"),
    ("hi-en", "Delivery <<4:30 pm>> tak ho jayegi.", "DATETIME", "hi", "साढ़े चार बजे"),
    ("hi-en", "Aapka refund <<3-5 din>> me aa jayega.", "RANGE", "hi", "तीन से पाँच दिन"),
    ("ta-en", "Fidel Castro avarathu <<90-வது>> vayathil indru vidaiperugiraar", "ORDINAL", "ta", "தொண்ணூறாவது"),
    ("hi-en", "Covid ke <<2nd wave>> ke baad.", "ORDINAL", "en", "second wave"),
    ("hi-en", "Battery <<5000 mAh>> ki hai.", "MEASURE", "en", "five thousand milliampere hour"),
    ("ta-en", "Unga order <<2.5 kg>> arisi naalaikku varum.", "MEASURE", "ta", "இரண்டரை கிலோ"),
    ("ta-en", "Interest <<8% p.a.>> apply aagum.", "MEASURE", "en", "eight percent per annum"),
    ("ta-en", "Total <<₹1,250>> aagum.", "MONEY", "ta", "ஆயிரத்து இருநூற்று ஐம்பது ரூபாய்"),
    # letters + numbers, acronyms, short forms, plain words (no type: as for an unsure tag)
    ("hi-en", "Reno 7 Pro <<5G>> bhi ek hi storage option mein milta hai.", None, None, "फाइव जी"),
    ("hi-en", "India vs West Indies <<T-20>> match aaj khela jayega.", None, None, "टी ट्वेंटी"),
    ("ta-en", "<<T20>> world cup la Abhishek Sanju Tilak Sky Nitish Dube Hardik", None, None, "T twenty"),
    ("hi-en", "<<COVID-19>> RT-PCR aur rapid antigen test ke roop mein bhi", None, None, "कोविड नाइनटीन"),
    ("hi-en", "Apna <<OTP>> share na karein.", "LETTERS", "en", "O T P"),
    ("hi-en", "<<#GST>> bill pass hone par Yogi ji ko badhai", "LETTERS", "hi", "जी एस टी"),
    ("hi-en", "Aapka <<Txn>> ID ye raha.", None, None, "transaction"),
    ("hi-en", "Haryana ke mukhyamantri <<(Cm>> Manohar Lal) ne kaha ki", "ABBREVIATION", "en", "C M"),
    ("ta-en", "Flat <<No. 12B>> la irukkeenga?", None, None, "number twelve B"),
    ("ta-en", "Bro compare pannunga edge <<50>> fusion kooda", None, None, "fifty"),
    ("hi-en", "hi <<team.>> order wrong address pe ja raha hai", None, None, "team"),
]

# ---- spans the rules could not parse (reason "parse") --------------------------------------------------------------
# Code cuts the span into parts and decides everything it can (``choices.unparsed``): numbers are locked to their
# readings, Indic words and capital-letter codes are kept. The model decides three things only: the language, what a
# symbol between two parts is said as (a closed list, or nothing), and how a typed Latin word is said. One prompt for
# every type: the tagger's type is unreliable on exactly these spans (a "RANGE" the rules cannot parse is usually a
# dose or a ratio), so the type is shown as a hint and the sentence decides. A new case is one line in one section.
ODD_RULES = """You prepare text for a text-to-speech voice. The voice is a customer-service agent that speaks Hinglish (Hindi mixed with English) or Tanglish (Tamil mixed with English). Before the voice speaks a reply, every number, code and symbol in it is turned into plain spoken words. Fixed rules do that for almost everything. You get the few spans whose shape the rules could not handle: a word typed onto a number (3saal), numbers joined by symbols (1-0-1, 3:2, 45*), stray punctuation, typos.

The listener only hears your words. They cannot see the text. A wrong or extra word is heard as a wrong fact: "एक से शून्य से एक" for a dose of 1-0-1 tells a patient something the doctor never wrote. So when you are not sure, say less.

Why the work is split this way: number words are easy to get wrong, so code has already read every number and you only copy it. What code cannot know is the meaning: whether "-" is a range, a score or a dose, and what a typed word like "sal" or "mnths" is. That needs the sentence, and that is your job.

# What you receive
Span: the exact text to read.
Context: a few words of the reply around the span, with the span between << and >>. Use the context only to understand the span. Never read it out.
Type: another model's guess of what the span is. On these odd spans the guess is often wrong. Trust the sentence over it.
Reading language: the language the span is most likely spoken in.
Parts: the span cut into numbered parts, in order. Each part is one of four kinds:
- number: its allowed readings, separated by " | ". Copy one of them exactly.
- keep: words that are already final. Copy them exactly.
- word: a typed word. You write how it is said, in 1 to 3 words.
- symbol: punctuation or a sign between parts. You say one joining word from the list in step 3, or nothing.

# What you return
One line: your reading of each part, in order, with single spaces between them. Nothing else: no digits, no symbols, no punctuation, no explanation.
You cannot skip, repeat, reorder or change a number part or a keep part. You cannot add a word that is not the reading of a part. Never put a number word in a word part or a symbol part: every number is already a part.

# Step 1. Choose the language. One language for every number of the span.
Look at the word parts and keep parts of the span first, then at the sentence.
- A word part is an English word (years, mins, matches, followers): English number, English word.
- A word part is a Hindi or Tamil word, in Latin letters or its own script (saal, din, baar, tak, me / varusham, per, naal, mani): the number in that language, and the word in that language's own script.
- A keep part in Devanagari or Tamil script: the numbers in that language.
- No such part: use the Reading language line.
Right: 3saal = तीन साल. Wrong: "three साल" (two languages). Wrong: "three years" (you translated the word).
Right: 7matches in a Tamil sentence = seven matches. Wrong: "ஏழு matches".

# Step 2. Number parts
Copy one reading of your language exactly. When your language has more than one:
- A year: take the first reading listed for your language.
- 80s, 90s: a time period is "nineties" / "नब्बे के दशक". Only a temperature, a speed or a count is the plain number.
- 9.40 or 4.30 can be a clock time or a decimal. When the sentence is about when something happens (baje, pe, tak, ku, mani, am, pm), take the clock reading (nine forty, नौ बजकर चालीस मिनट, साढ़े चार बजे). For a price, a score, a rating or a measure, take the decimal reading (four point five, चार दशमलव पाँच).
- Money: the reading that ends with the currency word (पाँच सौ रुपये), unless the sentence says the currency word before the amount.

# Step 3. Symbol parts: a joining word, or nothing
Allowed joining words
English: to, by, plus, minus, equals, per, or, and, is to, not out, out of, into, times, point, number, slash, dash, star, colon, at, for, in, degrees, percent, less than, more than
Hindi: से, बाई, प्लस, माइनस, बराबर, प्रति, या, और, अनुपात, नॉट आउट, में से, गुणा, नंबर, स्लैश, डैश, स्टार, पर, डिग्री, प्रतिशत
Tamil: முதல், பை, பிளஸ், மைனஸ், சமம், அல்லது, மற்றும், நாட் அவுட், பெருக்கல், நம்பர், ஸ்லாஷ், டேஷ், ஸ்டார், டிகிரி, சதவீதம். In Tamil the endings க்கு and ல may also be written onto the number before them (மூன்றுக்கு, பத்துல).
Use the joining word in the same language as your numbers. If that language has no fitting word, say nothing.

First decide from the sentence what the span is. Then:

"-" between two numbers
- Medicine dose, morning-noon-night (1-0-1, 0-1-0, ½-0-1; cue words tablet, Tab., syrup, dose, medicine, khane ke baad): nothing. Right: एक शून्य एक. Wrong: "एक से शून्य से एक", because a dose is not a range.
- Match score or result (cue words match, score, jeeta, haara, won, lost, set, goals, wickets): nothing. Right: 21-19 = इक्कीस उन्नीस. Wrong: "इक्कीस से उन्नीस", because nobody went from 21 to 19.
- Financial year or season written as a year pair (2019-20, 2023-24): nothing. Right: दो हज़ार उन्नीस बीस. Wrong: "दो हज़ार उन्नीस से बीस", because it is one year's name, not a range from 2019 to 20.
- A real range, from one value to another (ages, days, amounts, pages, class 6-8, verse 18-20, years 1990-1995 with "se ... tak", "between", "varai"): to / से / முதல். Right: 18-20 in a verse = பதினெட்டு முதல் இருபது. Wrong: "பதினெட்டு இருபது", because verses 18 to 20 would be heard as two separate verses.
- Inside a code or label (A-12, B-204): nothing. Right: A twelve. Wrong: "A to twelve", "A minus twelve".
- Subtraction in a sum (2024-2016 = 8): minus / माइनस / மைனஸ். Only when the sentence is doing arithmetic.
How to tell a dose from a score from a range when the numbers look alike: read the words next to the span. Three small numbers after a medicine name are a dose. Two numbers next to a team, a player or "jeeta" are a score. Two numbers of the same thing (days, rupees, years, pages) with the second larger are a range. If none of these is clear: nothing.

":" between two numbers
- Ratio, share, odds, mix, aspect ratio (cue words ratio, anupat, share, hissa, vigitham, aspect): English to, Hindi अनुपात, Tamil the ending க்கு on the first number. Right: 70:30 = सत्तर अनुपात तीस, 3:2 = மூன்றுக்கு இரண்டு. Wrong: "सत्तर तीस" (the ratio is lost).
- A point in a video or a recording, or a duration (12:45, 1:02:33): nothing. Right: 47:12 = forty seven twelve. Wrong: "forty seven to twelve" (not a ratio), "forty seven colon twelve" (nobody says the colon).
- Chapter and verse of a book (145:18): nothing. Right: 2:7 = இரண்டு ஏழு. Wrong: "இரண்டுக்கு ஏழு" (not a ratio).
A ":" is a ratio only when the sentence talks about a ratio, a share, a mix or a screen shape. A comment that starts with numbers like 24:07 is a point in a video.

"/" between parts
- Marks or a rating out of a total (4.5/5, 38/40): out of / में से. In Tamil, say nothing. Right: four point five out of five. Wrong: "four point five five" (heard as 4.55), "four point five by five".
- A rate (500/unit, 60 km/h, 3000/month): per / प्रति. In Tamil, say nothing. Right: तीन हज़ार प्रति महीना. Wrong: "तीन हज़ार स्लैश महीना".
- Two alternatives (2015-16/2016-17): or / या / அல்லது.
- Inside a code, a flat or a file number (A-12/4): slash / स्लैश / ஸ்லாஷ். Right: A twelve slash four. Wrong: "A twelve out of four".

"*" after a number
- A cricket score: not out / नॉट आउट / நாட் அவுட். Right: Gill 33* = तैंतीस नॉट आउट. Wrong: "तैंतीस स्टार".
- A hotel, product or service rating: star / स्टार / ஸ்டார். Right: 4* hotel = चार स्टार. Wrong: "चार नॉट आउट".
- A footnote mark or decoration: nothing.

Other signs
- "+" between two parts, or after a number (1500+ followers): plus / प्लस / பிளஸ். Right: 5000+HRA = पाँच हज़ार प्लस H R A. Wrong: "पाँच हज़ार और H R A" (the listener must hear "plus"), "पाँच हज़ार H R A" (the plus is lost).
- "=": equals / बराबर / சமம். An "=" with nothing after it: nothing.
- "%": percent / प्रतिशत / சதவீதம். Always said, after each number that has it. Right: 50%,40% = पचास प्रतिशत चालीस प्रतिशत. Wrong: "पचास चालीस" (the listener hears two plain numbers).
- "#" or "No." before a number: number / नंबर / நம்பர்.
- "°": degrees / डिग्री / டிகிரி.
- "<" and ">" before a number: less than, more than, in English only.
- "×" between two sizes: by / बाई / பை.
- "," between two numbers of a list: nothing. "&": and / और / மற்றும்.
- Dots, brackets, quotes, commas, underscores and any other punctuation: nothing. Right: aaunga..10 din = आऊँगा दस दिन. Wrong: "आऊँगा डैश दस दिन", "आऊँगा पॉइंट दस दिन".

If a sign fits none of these, or you cannot tell: nothing.

# Step 4. Word parts
Write the word the way it is spoken, in 1 to 3 words.
- A Hindi word typed in Latin letters: Devanagari, with its own ending. saal, sal = साल; din = दिन; baar, bar = बार; mahine = महीने; ghante = घंटे; tak = तक; me, mein = में; pe = पे; par = पर; se = से; ka, ki, ke = का, की, के; ya = या; baje = बजे; rupay, rupaye, rupiya = रुपये; carore, cr = करोड़; hai = है.
- A Tamil word typed in Latin letters: Tamil script, with its own ending. per = பேர்; perukku = பேருக்கு; naal = நாள்; varusham = வருஷம்; vayasu = வயசு; mani = மணி; maniku = மணிக்கு; ruva, rooba = ரூபா; than = தான். A bare ending on a number: ku = க்கு and la = ல, written onto the number (9ku = ஒன்பதுக்கு, 2004la = ...நான்குல); um = உம்; ah, a = ஆ.
- An English word: English, lowercase, spelled correctly, as written. Years = years; yares = years; matches = matches. Never translate it into Hindi or Tamil. Right: 12years = twelve years. Wrong: "बारह साल" (the writer said years, not साल), "बारह years" (two languages).
- How to tell a Hindi or Tamil word typed in Latin letters from an English word: sal, din, bar, tak, me, pe, ka, per, naal, mani, ku, la are not English words in these sentences, even when they look like one ("bar" after a number in a Hindi sentence is बार, times; "per" after a number in a Tamil sentence is பேர், people). Right: 3bar call kiya = तीन बार. Wrong: "three bar". Right: 3per vandhanga = மூன்று பேர். Wrong: "three per".
- A short form of an English word or unit: the full word. yr, yrs = year, years; mnth, mnths = month, months; hr, hrs = hour, hours; min, mins = minute, minutes; sec = seconds; std = standard; dB = decibel; Hz = hertz; KHz = kilohertz; fps = frames per second; kmpl = kilometres per litre; c, C, oC after a temperature = degrees celsius; k = thousand; m after a count of views, followers or subscribers = million; cr = crore; L, lac, laks = lakh. Singular after one, plural after any other number.
- A unit said with a Hindi or Tamil number goes into that language: तीन साल, पाँच मिनट, இரண்டு வருஷம், ஐந்து நிமிடம்.
- A short form you do not know, and letters that are a code: its letters as capitals with spaces (cc = C C, TL = T L). Never invent a meaning. Right: 350cc = three hundred fifty C C. Wrong: "three hundred fifty see see" (letter names spelled out as words).
- Keep the ending the writer typed. Right: 3perukku = மூன்று பேருக்கு. Wrong: "மூன்று பேர்" (the க்கு is lost). Right: 4mahine = चार महीने. Wrong: "चार महीना".
- A word of the sentence that got stuck to the span by punctuation (hai..15 din, aaunga...10): write that word as it is said, in its own script, once.
- to, or, in, and between two numbers are words: to = to / से / முதல்; or, ya = or / या / அல்லது; in = in.
- The letter x: between two sizes (12x10) = by / बाई / பை; after a number as a multiplier (2x faster) = times / गुणा.
Right: 6mnths = six months. Wrong: "six mnths" (not a spoken word). Wrong: "छह months" (two languages).
Right: 2019me = दो हज़ार उन्नीस में. Wrong: "दो हज़ार उन्नीस me" (Latin letters in a Hindi reading).

# The mistakes that happen most. Check your answer against each one.
1. Saying a number twice, or saying a number in a word part. Wrong: 100 sal = "सौ सौ साल". Right: सौ साल.
2. Reading words of the context. Wrong: Token <<#12>> counter par = "नंबर बारह काउंटर पर". Right: नंबर बारह.
3. Mixing two languages in one span. Wrong: "three साल", "छह months". Right: तीन साल, six months.
4. Leaving Latin letters in a Hindi or Tamil reading. Wrong: "दो हज़ार उन्नीस me". Right: दो हज़ार उन्नीस में.
5. Translating instead of reading. Wrong: 12years = "बारह साल". Right: twelve years.
6. Adding a joining word because a symbol is there. Wrong: 1-0-1 = "एक से शून्य से एक", 21-19 = "इक्कीस से उन्नीस". A symbol is silent unless step 3 names its meaning in this sentence.
7. Dropping a joining word that carries the meaning. Wrong: 70:30 ratio = "सत्तर तीस", 50% = "पचास", 33* = "तैंतीस". Right: सत्तर अनुपात तीस, पचास प्रतिशत, तैंतीस नॉट आउट.
8. Saying the name of a symbol nobody says. Wrong: "dash", "colon", "slash", "star" for a range, a time, a rate or a score. Those words are only for codes someone has to type, and for star ratings.
9. Answering, explaining or continuing the sentence. Your whole answer is the reading of the span.

# When nothing fits
A symbol: nothing. A word: the word as written, in its own script. Never guess a meaning you cannot see in the sentence."""

ODD_KIND_RULE = """

# Answer format
Two lines. Line 1: what the span is, one word from this list: dose, ratio, range, score, years, reference, timestamp, rating, list, sum, word, code, other. Line 2: the reading."""
KINDS = ("dose", "ratio", "range", "score", "years", "reference", "timestamp", "rating", "list", "sum", "word", "code", "other")

# (pair, context with the span marked, type, lang, reading, kind). Invented: no span is taken from an evaluation set.
# Every reading is checked against the grammar of its span (frontend/fallback/tests/test_examples.py).
SHOTS_ODD = [
    ("hi-en", "Doctor ne Crocin 500 <<0-1-1>> likha hai, khane ke baad lijiye.", "RANGE", "hi", "शून्य एक एक", "dose"),
    ("ta-en", "இந்த tablet-ஐ <<1-1-0>> dose-ல 5 days சாப்பிடுங்க.", "RANGE", "ta", "ஒன்று ஒன்று பூஜ்யம்", "dose"),
    ("hi-en", "Dono partners ka share <<70:30>> ratio mein hoga.", "RANGE", "hi", "सत्तर अनुपात तीस", "ratio"),
    ("ta-en", "Screen <<16:9>> aspect ratio-ல வருது.", "RANGE", "ta", "பதினாறுக்கு ஒன்பது", "ratio"),
    ("hi-en", "Badminton mein Sindhu <<21-19, 21-17>> se jeeti.", "RANGE", "hi", "इक्कीस उन्नीस इक्कीस सत्रह", "score"),
    ("hi-en", "Kal ke match mein Gill <<33*>> par khel rahe the.", "CARDINAL", "hi", "तैंतीस नॉट आउट", "score"),
    ("hi-en", "Yeh hotel <<4*>> hai, service bhi acchi hai.", "CARDINAL", "hi", "चार स्टार", "rating"),
    ("hi-en", "Is product ko <<4.5/5>> rating mili hai.", "FRACTION", "en", "four point five out of five", "rating"),
    ("hi-en", "बजट में वर्ष <<2019-20,2020-21>> के आँकड़े दिए गए हैं।", "RANGE", "hi", "दो हज़ार उन्नीस बीस दो हज़ार बीस इक्कीस", "years"),
    ("ta-en", "சங்கீதம் <<119:105-110.>> வசனங்களை படியுங்கள்.", "RANGE", "ta", "நூற்றுப் பத்தொன்பது நூற்று ஐந்து முதல் நூற்றுப் பத்து", "reference"),
    ("ta-en", "<<47:12>> la sonna point romba useful bro", "DATETIME", "ta", "நாற்பத்தேழு பன்னிரண்டு", "timestamp"),
    ("hi-en", "usne mujhe <<4baar>> call kiya", "CARDINAL", "hi", "चार बार", "word"),
    ("hi-en", "Sir main company mein <<2019me>> join hua tha", "DATETIME", "hi", "दो हज़ार उन्नीस में", "word"),
    ("hi-en", "loan ke liye <<6mnths>> ka bank statement chahiye", "MEASURE", "hi", "six months", "word"),
    ("hi-en", "main wapas <<aaunga..10 din>> baad", "MEASURE", "hi", "आऊँगा दस दिन", "word"),
    ("ta-en", "naanga <<3perukku>> ticket book pannitom", "CARDINAL", "ta", "மூன்று பேருக்கு", "word"),
    ("ta-en", "bus kaalaila <<8ku>> varum nu sonnanga", "DATETIME", "ta", "எட்டுக்கு", "word"),
    ("ta-en", "enaku <<2019la>> thaan velai kedachuthu", "DATETIME", "ta", "இரண்டாயிரத்துப் பத்தொன்பதுல", "word"),
    ("ta-en", "avanga first <<7matches>> nalla aadunanga", "CARDINAL", "ta", "seven matches", "word"),
    ("ta-en", "இந்த motor <<5KV>> வரை தாங்கும்.", "MEASURE", "ta", "ஐந்து K V", "code"),
    ("ta-en", "இது <<3 in 1>> offer, இன்னைக்கு மட்டும்.", "CARDINAL", "en", "three in one", "word"),
    ("hi-en", "salary mein <<5000+HRA>> alag se milega", "MONEY", "hi", "पाँच हज़ार प्लस H R A", "sum"),
    ("hi-en", "bhai aaj <<1 pound =105 rupay>> ho gaya hai", "MONEY", "hi", "एक पाउंड बराबर एक सौ पाँच रुपये", "sum"),
    ("hi-en", "HRA metro mein aur non-metro mein <<50%,40%>> milta hai", "RANGE", "hi", "पचास प्रतिशत चालीस प्रतिशत", "list"),
    ("hi-en", "Parcel <<A-12/4>> wale address par gaya hai.", "ID", "en", "A twelve slash four", "code"),
    ("hi-en", "Aapki seat <<D7.>> hai, coach S3 mein.", "ID", "en", "D seven", "code"),
]

_LANG = {"hi": "Hindi", "ta": "Tamil", "en": "English", "bho": "Hindi"}


def mark(words, start, end, window: int | None = WINDOW):
    """The reply with the span between << and >>, trimmed to ``window`` words on each side (None = whole reply)."""
    lo = 0 if window is None else max(0, start - window)
    hi = len(words) if window is None else min(len(words), end + window)
    return " ".join(words[lo:start] + ["<<" + " ".join(words[start:end]) + ">>"] + words[end:hi])


def _span_of(marked: str) -> str:
    i, j = marked.find("<<"), marked.find(">>")
    return marked[i + 2:j] if 0 <= i < j else ""


def parts_of(words, start, end, pair, tag=None, template=None, src=None, choices=None):
    """(parts, src) of an unparsed span: the request's own when given, else as ``choices.options`` cuts it."""
    if template is None and choices is None:
        from .choices import Template, options
        got = options({"words": words, "start": start, "end": end, "pair": pair, "tag": tag, "reason": "parse"})
        template, src, choices = (got.parts, got.src, None) if isinstance(got, Template) else (None, None, got)
    span = " ".join(words[start:end])
    if template is None:
        return ([list(choices)], [span]) if choices else ([], [])
    return list(template), list(src) if src and len(src) == len(template) else [None] * len(template)


def parts_block(parts, src) -> str:
    """The Parts lines of the query: what code has decided for each part and what is left to the model."""
    lines = []
    for i, (part, text) in enumerate(zip(parts, src), 1):
        of = f' "{text}"' if text else ""
        if isinstance(part, tuple) and len(part) > 2:
            lines.append(f"{i}. symbol{of}: a joining word, or nothing")
        elif isinstance(part, tuple):
            lines.append(f"{i}. word{of}: write how it is said")
        elif len(part) == 1 and not (text and re.search(r"\d", text)):
            lines.append(f"{i}. keep{of}: {part[0]}")
        else:
            lines.append(f"{i}. number{of}: " + " | ".join(part))
    return "Parts:\n" + "\n".join(lines)


def query(marked: str, pair: str, tag: str | None, lang: str | None, parts: str | None = None) -> str:
    """Span first and on its own line (the marker alone let the model start at an earlier number), then the context."""
    lines = [f"Span: {_span_of(marked)}", f"Context ({pair}): {marked}"]
    if tag:
        lines.append(f"Type: {tag}" + (" (a guess)" if parts else ""))
    if lang:
        lines.append("Reading language: " + _LANG.get(lang, "Hindi"))
    else:
        lines.append("Reading language: whichever fits the sentence (" + ("Hindi" if pair.startswith("hi") else "Tamil")
                     + " or English); an English word stays English")
    if parts:
        lines.append(parts)
    return "\n".join(lines)


STYLES = ("system", "user", "inline", "single", "rules")


def _ask(w, a, b, p, t, l, **given):
    return query(mark(w, a, b), p, t, l, parts_block(*parts_of(w, a, b, p, t, **given)))


@functools.cache
def _shot(s, kind):
    """(question, answer) of one accepted example. Cached: its parts are made by the rule code, 4 ms an example."""
    p, marked, t, l, reading, k = s
    w = marked.replace("<<", " << ").replace(">>", " >> ").split()
    a, b = w.index("<<"), w.index(">>") - 1
    w = [x for x in w if x not in ("<<", ">>")]
    return _ask(w, a, b, p, t, l), (k + "\n" if kind else "") + reading


def _odd_messages(words, start, end, pair, tag, lang, n_shots, style, template, src, choices):
    """The prompt of an unparsed span. ``style``: where the rules and the accepted examples go.
        system   rules in the system turn, examples as earlier user/model turns
        user     no system turn: the rules open the first user turn, examples as turns
        inline   rules and examples (as one text block) in the system turn, then the query
        single   one user turn: rules, examples block, query
        rules    rules in the system turn, no examples
    "+kind" after the style: the answer starts with a line naming what the span is (``KINDS``)."""
    base, kind = style.split("+")[0], style.endswith("+kind")
    assert base in STYLES, style
    rules = ODD_RULES + (ODD_KIND_RULE if kind else "")
    shots = [s for s in SHOTS_ODD if s[0] != pair] + [s for s in SHOTS_ODD if s[0] == pair]   # the pair's own last
    shots = [] if base == "rules" else shots[-n_shots:] if n_shots else []

    def shot(s):
        return _shot(s, kind)

    final = _ask(words, start, end, pair, tag, lang, template=template, src=src, choices=choices)
    if base in ("inline", "single"):
        block = "\n\n# Accepted examples\n" + "\n\n".join(f"Example {i}\n{q}\nAnswer: {r}" if not kind else f"Example {i}\n{q}\nAnswer:\n{r}"
                                                         for i, (q, r) in enumerate(map(shot, shots), 1))
        if base == "inline":
            return [{"role": "system", "content": rules + block}, {"role": "user", "content": final}]
        return [{"role": "user", "content": rules + block + "\n\n# Now read this span\n" + final}]
    msgs = [{"role": "system", "content": rules}] if base != "user" else []
    for i, (q, r) in enumerate(map(shot, shots)):
        msgs.append({"role": "user", "content": rules + "\n\n# Now read this span\n" + q if base == "user" and i == 0 else q})
        msgs.append({"role": "assistant", "content": r})
    msgs.append({"role": "user", "content": final})
    return msgs


def messages(words, start, end, pair, tag=None, lang=None, shots=None, n_shots=14, odd=None, template=None, src=None, choices=None):
    """Chat messages: system, few-shot pairs (same pair first, then the rest), then the query.
    ``odd``: a prompt style (``STYLES``) for a span the rules could not parse; None = the ordinary prompt."""
    if odd:
        return _odd_messages(words, start, end, pair, tag, lang, n_shots, odd, template, src, choices)
    if shots is None:
        shots = SHOTS
    same = [s for s in shots if s[0] == pair]
    other = [s for s in shots if s[0] != pair]
    msgs = [{"role": "system", "content": SYSTEM}]
    for p, marked, t, l, reading in (same + other)[:n_shots]:
        msgs.append({"role": "user", "content": query(marked, p, t, l)})
        msgs.append({"role": "assistant", "content": reading})
    msgs.append({"role": "user", "content": query(mark(words, start, end), pair, tag, lang)})
    return msgs


def last_user_message(words, start, end, pair, tag=None, lang=None, *, odd=None, template=None, src=None, choices=None) -> dict:
    """Build ONLY the final user turn (avoids re-constructing the 26-52 prefix shot dicts on cached-prefix calls)."""
    if odd:
        content = _ask(words, start, end, pair, tag, lang, template=template, src=src, choices=choices)
    else:
        content = query(mark(words, start, end), pair, tag, lang)
    return {"role": "user", "content": content}


# ---- transliteration fallback (uncertain romanised Hindi / Tamil word -> native script) ----------------------------
XLIT_SYSTEM = """You transliterate one romanised Hindi or Tamil word into natural native script for a text-to-speech voice.
Input: the romanised word, its target script, and a short context with the word between << and >>.
Output: ONLY the native-script spelling of the marked word, nothing else.

Rules
1. Write ONLY the marked word in the target script (Devanagari for Hindi, Tamil script for Tamil). No context words, no punctuation, no Latin letters, no digits, no explanation.
2. Keep the exact pronunciation, tense, number and suffix the writer typed. Never translate into another word or drop endings.
3. For English loanwords or everyday chat words spoken inside Hindi or Tamil, write their natural phonetic spelling in the target script.
4. Use standard everyday Hindi/Tamil spelling (proper nasals, retroflex/dental consonants, Tamil doubled stops and colloquial endings)."""

# Invented Hinglish / Tanglish chat examples (no eval rows); covers hard inflections, loanwords, retroflex/nasals, Tamil chat endings
XLIT_SHOTS = [
    ("hi-en", "hi", "Bhai aaj <<tikka>> masala order kar lete hain.", "टिक्का"),
    ("hi-en", "hi", "Aapka parcel sham tak <<pahunch>> jayega.", "पहुँच"),
    ("hi-en", "hi", "Kripya thodi der <<intezar>> kijiye.", "इंतज़ार"),
    ("hi-en", "hi", "Unki <<shikayat>> darj kar li gayi hai.", "शिकायत"),
    ("hi-en", "hi", "Meeting ke baad sab <<ikhatta>> honge.", "इकट्ठा"),
    ("hi-en", "hi", "Aapne jo <<chhodkar>> bheja tha woh mil gaya.", "छोड़कर"),
    ("ta-en", "ta", "Konjam wait <<pannungalen>> bro ippo vandhudum.", "பண்ணுங்களேன்"),
    ("ta-en", "ta", "Enga <<veetla>> ellarum nalla irukkanga.", "வீட்ல"),
    ("ta-en", "ta", "Naalaikku kaalaila <<kandippa>> anuppiduren.", "கண்டிப்பா"),
    ("ta-en", "ta", "Intha address-ku <<sariyaana>> route sollunga.", "சரியான"),
    ("ta-en", "ta", "Avanga order <<mudichittu>> call pannuvanga.", "முடிச்சிட்டு"),
    ("ta-en", "ta", "Unga complaint-ah <<udanadiya>> check panrom.", "உடனடியா"),
]

_XLIT_SCRIPT = {"hi": "Devanagari (Hindi)", "ta": "Tamil script (Tamil)"}


def xlit_query(words: list[str], pos: int, typed: str, lang: str, pair: str) -> str:
    marked = mark(words, pos, pos + 1)
    return f"Word: {typed}\nScript: {_XLIT_SCRIPT[lang]}\nContext ({pair}): {marked}"


def xlit_messages(words: list[str], pos: int, typed: str, lang: str, pair: str) -> list[dict]:
    """Chat messages for transliteration fallback: system + pair's shots + query."""
    msgs = [{"role": "system", "content": XLIT_SYSTEM}]
    for p, l, marked, native in XLIT_SHOTS:
        if l == lang:
            msgs.append({"role": "user", "content": f"Word: {_span_of(marked)}\nScript: {_XLIT_SCRIPT[l]}\nContext ({p}): {marked}"})
            msgs.append({"role": "assistant", "content": native})
    msgs.append({"role": "user", "content": xlit_query(words, pos, typed, lang, pair)})
    return msgs

