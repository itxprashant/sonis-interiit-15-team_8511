"""Pass 5 (2026-11-29): written while attacking the span renderer on `main` (frontend/renderer, v14) at decode level, i.e.
with the gold tags below and identity transliteration (harness: eval/handwritten/attack.py). Every device was first
probed in isolation and kept only if the renderer got it wrong AND the eval set (clean + handwritten) had no such case:

    F1  night hours with a period word in the span: Latin `raat` with hours 12-5 (also `2 baje raat`, `raat 1:30`)
        and Tamil `இரவு` with 12-4 whenever the span has மணி are replaced by the daytime default (`raat 2 baje` ->
        दोपहर दो बजे, `இரவு 2:30 மணிக்கு` -> மதியம் இரண்டரை). The eval set has `raat 10 baje` but no night hour after
        midnight. ராத்திரி / நள்ளிரவு / அதிகாலை, `2 AM` and `இரவு 3:30-க்கு` (no மணி) are read right.
    F2  `12 noon` / `12 midnight` -> "twelfth noon", बारह तारीख, பன்னிரண்டாம் தேதி (read as a date)
    F3  bare-hour ranges with `se`: `10 se 2`, `9 se 1` -> "दस S E दो" (the connective is spelled)
    F4  weekday + hour ranges `Mon-Fri 9-6` -> "Mon Fri नौ छह"
    F6  a bracketed STD / area code in a phone number: `(022) 2683 4410`, `+1 (415) 555-0132` -> read as amounts
        (`022-2683 4410` without brackets is read right)
    F7  ordinal date ranges `3rd-5th March` -> तीसरा से पाँचवां / மூன்றாவது முதல் ஐந்தாவது
    F8  an ISO timestamp `2025-12-05T02:30` -> digits one by one
    O*  "other" spans (heard, not in the facts score): `2h 45m` (m -> metres), a decimal glued to a unit or a
        prefix (`18.5 kmpl`, `8.5s`, `52.3s`, `PM2.5` lose the point), `4K` / `60K IU` (K -> kilometres), feet and
        inches (`5'8"`, `55"`), `1½`, `6:27/km`

Tags and langs are derived from the spans (`R` below): a fact / other span gets its class and the language of its
preferred reading, a name gets NAME and the reply's native language, a plain word is English if listed in `en`
(hi-en) or written in Latin letters (ta-en). Written by Claude; every reading needs a native speaker's check
(`human` is None until then).
"""
import re

from .spec import date, ident, money, name, other, phone, row, time


def _lang(reading, native):
    if re.search(r"[ऀ-ॿ]", reading): return "hi"
    if re.search(r"[஀-௿]", reading): return "ta"
    return "en"


def R(id, pair, trap, text, normalised, facts=(), others=(), names=(), en="", note=""):
    """row() with tags / langs derived from the spans (see the module docstring)"""
    native = "hi" if pair == "hi-en" else "ta"
    words, pos, at = text.split(), 0, []
    for w in words:
        pos = text.index(w, pos); at.append((pos, pos + len(w))); pos += len(w)
    en_set = {w.lower() for w in en.split()}
    tags, langs = ["PLAIN"] * len(words), []
    for w in words:
        core = re.sub(r"^\W+|\W+$", "", w).lower()
        langs.append(("en" if re.search(r"[A-Za-z]", w) else "ta") if pair == "ta-en" else ("en" if core in en_set else "hi"))
    spans = [(f["surface"], f["cls"], _lang(f["readings"][0], native)) for f in facts]
    spans += [(o["surface"], o["kind"], _lang(o["readings"][0], native)) for o in others]
    spans += [(n["surface"], "NAME", native) for n in names]
    for surface, tag, lang in spans:                  # the first occurrence that starts a word and is not yet in a span
        cover = lambda s, surface=surface: [i for i, (a, b) in enumerate(at) if a < s + len(surface) and b > s]
        starts = [m.start() for m in re.finditer(re.escape(surface), text)]
        s = next(s for s in starts if any(a == s for a, _ in at) and all(tags[i] == "PLAIN" for i in cover(s)))
        for i in cover(s): tags[i], langs[i] = tag, lang
    return row(id, pair, trap, text, " ".join(tags), " ".join(langs), normalised, facts, others, names, note)


def rng(surface, frm, to, readings, forbidden=(), note=""):
    """a RANGE fact; frm / to are value dicts"""
    return {"surface": surface, "cls": "RANGE", "readings": list(readings), "forbidden": list(forbidden), "note": note,
            "value": {"from": frm, "to": to}}


def T(hour, minute=0, period=None):
    return {"kind": "time", "day": None, "month": None, "year": None, "hour": hour, "minute": minute, "period": period}


def D(day, month, year=None):
    return {"kind": "date", "day": day, "month": month, "year": year, "hour": None, "minute": None, "period": None}


def Y(year):
    return {"kind": "year", "year": year}


def W(day):
    return {"kind": "weekday", "weekday": day}


def stamp(surface, readings, forbidden=(), day=None, month=None, year=None, hour=None, minute=0, period=None, note=""):
    return {"surface": surface, "cls": "DATETIME", "readings": list(readings), "forbidden": list(forbidden), "note": note,
            "value": {"kind": "datetime", "day": day, "month": month, "year": year, "hour": hour, "minute": minute, "period": period}}


P = "hard_v1"
ROWS = [
# ------------------------------------------------------------------------------------------------------ hi-en
R(f"{P}:hi-en:01", "hi-en", "H01_raat_after_midnight_fraud_alert_tollfree",
  "Sir, aapke card se raat 2 baje ₹4,999 aur raat 2:40 baje ₹9,999 ke do transaction hue. Agar yeh aapne nahi kiye, to turant 1800-266-4471 pe call karein.",
  "Sir, आपके card से रात दो बजे चार हज़ार नौ सौ निन्यानवे रुपये और रात दो बजकर चालीस मिनट नौ हज़ार नौ सौ निन्यानवे रुपये के दो transaction हुए। अगर यह आपने नहीं किए, तो तुरंत one eight zero zero, two six six, four four seven one पे call करें।",
  facts=[time("raat 2 baje", ["रात दो बजे", "रात के दो बजे", "two a m", "two o clock at night", "two in the night"],
              ["दोपहर दो बजे", "two p m", "शाम दो बजे"], hour=2, period="am", note="raat + 2 = 2 a.m., the card was used at night"),
         money("₹4,999", 4999, ["चार हज़ार नौ सौ निन्यानवे रुपये", "चार हज़ार नौ सौ निन्यानवे", "four thousand nine hundred ninety nine rupees",
                                "rupees four thousand nine hundred ninety nine"], ["four nine nine nine rupees"]),
         time("raat 2:40 baje", ["रात दो बजकर चालीस मिनट", "रात के दो बजकर चालीस मिनट", "रात दो चालीस", "two forty a m", "two forty at night"],
              ["दोपहर दो बजकर चालीस मिनट", "two forty p m"], hour=2, minute=40, period="am"),
         money("₹9,999", 9999, ["नौ हज़ार नौ सौ निन्यानवे रुपये", "नौ हज़ार नौ सौ निन्यानवे", "nine thousand nine hundred ninety nine rupees",
                                "rupees nine thousand nine hundred ninety nine"], ["nine nine nine nine rupees"]),
         phone("1800-266-4471", ["one eight zero zero, two six six, four four seven one", "one eight zero zero, two double six, double four seven one",
                                 "one eight hundred, two six six, four four seven one", "एक आठ शून्य शून्य दो छह छह चार चार सात एक"],
               ["one thousand eight hundred", "two hundred sixty six"])],
  en="Sir card transaction call", note="'do transaction' = दो (two) transactions"),

R(f"{P}:hi-en:02", "hi-en", "H02_raat_range_after_midnight_and_raat_12",
  "Dear customer, 14 Dec ki raat 1 baje se subah 5 baje tak UPI aur net banking band rahegi. Kripya zaroori payment raat 12 baje se pehle kar lein.",
  "Dear customer, चौदह दिसंबर की रात एक बजे से सुबह पाँच बजे तक U P I और net banking बंद रहेगी। कृपया ज़रूरी payment रात बारह बजे से पहले कर लें।",
  facts=[date("14 Dec", ["चौदह दिसंबर", "fourteenth December", "December fourteenth", "fourteen December"], ["one four December"], day=14, month=12),
         rng("raat 1 baje se subah 5 baje", T(1, 0, "am"), T(5, 0, "am"),
             ["रात एक बजे से सुबह पाँच बजे", "रात के एक बजे से सुबह के पाँच बजे", "one a m to five a m", "one at night to five in the morning",
              "from one a m to five a m"], ["दोपहर एक बजे", "one p m"], note="the night of the 14th, 1 a.m. to 5 a.m."),
         time("raat 12 baje", ["रात बारह बजे", "रात के बारह बजे", "आधी रात", "twelve midnight", "midnight", "twelve a m"],
              ["दोपहर बारह बजे", "twelve noon", "twelve p m"], hour=0, period="am", note="raat 12 = midnight, not noon")],
  others=[other("UPI", "LETTERS", ["U P I", "यू पी आई"])],
  en="Dear customer UPI net banking payment"),

R(f"{P}:hi-en:03", "hi-en", "H03_weekday_hour_range_bare_se_range_bracketed_std",
  "Hamari Andheri branch Mon-Fri 9-6 khuli rehti hai, aur Saturday ko 10 se 2 tak. Branch ka landline (022) 2683 4410 hai.",
  "हमारी अंधेरी branch सोमवार से शुक्रवार नौ से छह खुली रहती है, और Saturday को दस से दो तक। Branch का landline zero two two, two six eight three, four four one zero है।",
  facts=[rng("Mon-Fri", W(1), W(5), ["सोमवार से शुक्रवार", "Monday to Friday", "Monday se Friday", "मंडे से फ्राइडे"], ["Mon Fri", "mon fry"]),
         rng("9-6", T(9, 0, "am"), T(18, 0, "pm"), ["नौ से छह", "सुबह नौ से शाम छह", "नौ बजे से छह बजे", "nine to six", "nine a m to six p m"],
             ["नौ छह", "nine six", "nine minus six", "ninth June"], note="opening hours, 9 a.m. to 6 p.m."),
         rng("10 se 2", T(10, 0, "am"), T(14, 0, "pm"), ["दस से दो", "सुबह दस से दोपहर दो", "दस बजे से दो बजे", "ten to two", "ten a m to two p m"],
             ["ten S E two", "दस एस ई दो"], note="'se' = from-to, not the letters S E"),
         phone("(022) 2683 4410", ["zero two two, two six eight three, four four one zero", "zero two two, two six eight three, double four one zero",
                                   "शून्य दो दो दो छह आठ तीन चार चार एक शून्य"],
               ["two thousand six hundred eighty three", "four thousand four hundred ten"], chars="02226834410")],
  names=[name("Andheri", "अंधेरी")],
  en="branch Saturday landline"),

R(f"{P}:hi-en:04", "hi-en", "H04_ordinal_date_range_12_noon_order_id",
  "Aapka sofa 3rd-5th March ke beech deliver hoga. Us din technician 12 noon tak aa jayega, order ID FS-88213 ready rakhiye.",
  "आपका sofa तीन से पाँच मार्च के बीच deliver होगा। उस दिन technician दोपहर बारह बजे तक आ जाएगा, order I D F S eight eight two one three ready रखिए।",
  facts=[rng("3rd-5th March", D(3, 3), D(5, 3), ["तीन से पाँच मार्च", "तीन मार्च से पाँच मार्च", "third to fifth March", "March third to fifth",
                                                    "three to five March"], ["तीसरा से पाँचवां", "third fifth March"]),
         time("12 noon", ["दोपहर बारह बजे", "बारह बजे दोपहर", "twelve noon", "noon", "twelve p m"],
              ["twelfth noon", "बारह तारीख", "twelve midnight", "रात बारह बजे"], hour=12, period="pm"),
         ident("FS-88213", ["F S eight eight two one three", "F S double eight two one three", "एफ एस आठ आठ दो एक तीन"],
               ["F S eighty eight thousand two hundred thirteen", "F S minus eight eight two one three"], chars="FS88213")],
  others=[other("ID", "LETTERS", ["I D", "आई डी"])],
  en="sofa deliver technician order ready"),

R(f"{P}:hi-en:05", "hi-en", "H05_pension_bracketed_std_code_year_range",
  "Records ke hisaab se aapne 1998-2003 tak Nagpur office me kaam kiya. Pension ₹18,450 mahina banegi, koi sawaal ho to (0712) 256 3390 pe call karein.",
  "Records के हिसाब से आपने उन्नीस सौ अट्ठानवे से दो हज़ार तीन तक नागपुर office में काम किया। Pension अठारह हज़ार चार सौ पचास रुपये महीना बनेगी, कोई सवाल हो तो zero seven one two, two five six, three three nine zero पे call करें।",
  facts=[rng("1998-2003", Y(1998), Y(2003), ["उन्नीस सौ अट्ठानवे से दो हज़ार तीन", "एक हज़ार नौ सौ अट्ठानवे से दो हज़ार तीन",
                                             "nineteen ninety eight to two thousand three", "nineteen ninety eight to two thousand and three"],
             note="the eval set accepts एक हज़ार नौ सौ for a year (1968 row); the renderer says उन्नीस सौ for a lone year"),
         money("₹18,450", 18450, ["अठारह हज़ार चार सौ पचास रुपये", "अठारह हज़ार चार सौ पचास", "eighteen thousand four hundred fifty rupees",
                                  "rupees eighteen thousand four hundred fifty"], ["one eight four five zero rupees"]),
         phone("(0712) 256 3390", ["zero seven one two, two five six, three three nine zero", "zero seven one two, two five six, double three nine zero",
                                   "शून्य सात एक दो दो पाँच छह तीन तीन नौ शून्य"],
               ["two hundred fifty six", "three thousand three hundred ninety"], chars="07122563390", note="Nagpur STD code in brackets")],
  names=[name("Nagpur", "नागपुर")],
  en="records office pension call"),

R(f"{P}:hi-en:06", "hi-en", "H06_us_number_with_bracketed_area_code_raat_1230",
  "Aapke US wale bhai Rohit ka number +1 (415) 555-0132 save ho gaya hai. Unke international pack ka bill raat 12:30 baje generate hoga.",
  "आपके U S वाले भाई रोहित का number plus one, four one five, five five five, zero one three two save हो गया है। उनके international pack का bill रात साढ़े बारह बजे generate होगा।",
  facts=[phone("+1 (415) 555-0132", ["plus one, four one five, five five five, zero one three two", "plus one, four one five, triple five, zero one three two",
                                     "प्लस एक चार एक पाँच पाँच पाँच पाँच शून्य एक तीन दो"],
               ["four hundred fifteen", "five hundred fifty five"], chars="14155550132"),
         time("raat 12:30 baje", ["रात साढ़े बारह बजे", "रात के साढ़े बारह बजे", "twelve thirty a m", "half past twelve at night", "twelve thirty at night"],
              ["दोपहर साढ़े बारह बजे", "twelve thirty p m"], hour=0, minute=30, period="am")],
  others=[other("US", "LETTERS", ["U S", "यू एस"])],
  names=[name("Rohit", "रोहित")],
  en="US number save international pack bill generate"),

R(f"{P}:hi-en:07", "hi-en", "H07_iso_timestamp_raat_230_ticket",
  "Ticket INC0048217 update: server 2025-12-05T02:30 pe crash hua, yaani raat 2:30 baje. Team ne subah 4 baje tak fix kar diya.",
  "Ticket I N C zero zero four eight two one seven update, server पाँच दिसंबर दो हज़ार पच्चीस रात ढाई बजे पे crash हुआ, यानी रात ढाई बजे। Team ने सुबह चार बजे तक fix कर दिया।",
  facts=[ident("INC0048217", ["I N C zero zero four eight two one seven", "I N C double zero four eight two one seven", "आई एन सी शून्य शून्य चार आठ दो एक सात"],
               ["I N C forty eight thousand two hundred seventeen"]),
         stamp("2025-12-05T02:30", ["पाँच दिसंबर दो हज़ार पच्चीस रात ढाई बजे", "पाँच दिसंबर रात ढाई बजे", "fifth December twenty twenty five two thirty a m",
                                    "December fifth two thousand twenty five two thirty a m", "December fifth two thirty a m"],
               ["zero eight", "T zero two"], day=5, month=12, year=2025, hour=2, minute=30, period="am", note="an ISO timestamp read out of a log"),
         time("raat 2:30 baje", ["रात ढाई बजे", "रात के ढाई बजे", "रात दो बजकर तीस मिनट", "two thirty a m", "half past two at night"],
              ["दोपहर ढाई बजे", "two thirty p m"], hour=2, minute=30, period="am"),
         time("subah 4 baje", ["सुबह चार बजे", "सुबह के चार बजे", "four a m", "four in the morning"], ["शाम चार बजे", "four p m"], hour=4, period="am")],
  en="ticket update server crash team fix"),

R(f"{P}:hi-en:08", "hi-en", "H08_running_pace_glued_decimal_seconds",
  "Great run Kavya! Aapne 5km 32:15 me poora kiya, average pace 6:27/km raha aur last 200m sirf 52.3s me. Agla run Sunday subah 5:30 baje hai.",
  "Great run काव्या! आपने five kilometres thirty two minutes fifteen seconds में पूरा किया, average pace six minutes twenty seven seconds per kilometre रहा और last two hundred metres सिर्फ़ fifty two point three seconds में। अगला run Sunday सुबह साढ़े पाँच बजे है।",
  facts=[time("subah 5:30 baje", ["सुबह साढ़े पाँच बजे", "सुबह पाँच बजकर तीस मिनट", "five thirty a m", "half past five in the morning"],
              ["शाम साढ़े पाँच बजे", "five thirty p m"], hour=5, minute=30, period="am")],
  others=[other("5km", "MEASURE", ["five kilometres", "five k", "पाँच किलोमीटर"]),
          other("32:15", "MEASURE", ["thirty two minutes fifteen seconds", "thirty two fifteen", "बत्तीस मिनट पंद्रह सेकंड"], ["thirty two hours fifteen minutes"]),
          other("6:27/km", "MEASURE", ["six minutes twenty seven seconds per kilometre", "six twenty seven per kilometre", "six twenty seven per k m",
                                      "छह मिनट सत्ताईस सेकंड प्रति किलोमीटर"], ["six twenty seven K M"]),
          other("200m", "MEASURE", ["two hundred metres", "two hundred meters", "दो सौ मीटर"]),
          other("52.3s", "MEASURE", ["fifty two point three seconds", "बावन दशमलव तीन सेकंड"], ["fifty two three"])],
  names=[name("Kavya", "काव्या")],
  en="great run average pace last sunday"),

R(f"{P}:hi-en:09", "hi-en", "H09_car_mileage_glued_seconds_12_noon",
  "Sir, naya model 18.5 kmpl deta hai aur 0-100 sirf 8.5s me. Ex-showroom price ₹11.79 lakh hai, test drive kal 12 noon pe book kar doon?",
  "Sir, नया model eighteen point five kilometres per litre देता है और zero to one hundred सिर्फ़ eight point five seconds में। Ex-showroom price ग्यारह लाख उनासी हज़ार रुपये है, test drive कल दोपहर बारह बजे पे book कर दूँ?",
  facts=[money("₹11.79 lakh", "11.79", ["ग्यारह लाख उनासी हज़ार रुपये", "ग्यारह लाख उन्यासी हज़ार रुपये", "eleven lakh seventy nine thousand rupees",
                                        "eleven point seven nine lakh rupees"], ["one one point seven nine lakh rupees"], scale="lakh"),
         time("12 noon", ["दोपहर बारह बजे", "बारह बजे दोपहर", "twelve noon", "noon", "twelve p m"],
              ["twelfth noon", "बारह तारीख", "twelve midnight", "रात बारह बजे"], hour=12, period="pm")],
  others=[other("18.5 kmpl", "MEASURE", ["eighteen point five kilometres per litre", "eighteen point five k m p l", "eighteen point five kmpl",
                                         "अठारह दशमलव पाँच किलोमीटर प्रति लीटर"], ["eighteen five"]),
          other("0-100", "MEASURE", ["zero to one hundred", "zero to hundred", "शून्य से सौ"]),
          other("8.5s", "MEASURE", ["eight point five seconds", "साढ़े आठ सेकंड", "आठ दशमलव पाँच सेकंड"], ["eight five S", "eight five seconds"])],
  en="sir model ex-showroom price test drive book"),

R(f"{P}:hi-en:10", "hi-en", "H10_raat_3_fever_vitamin_60k_iu_one_and_half",
  "Kal raat 3 baje bachche ka bukhar 103°F tha. Dr. Mehta ne Vitamin D3 60K IU aur khane ke baad 1½ goli Crocin dene ko kaha hai.",
  "कल रात तीन बजे बच्चे का बुखार one hundred three degrees Fahrenheit था। डॉक्टर मेहता ने Vitamin D three sixty thousand I U और खाने के बाद डेढ़ गोली Crocin देने को कहा है।",
  facts=[time("raat 3 baje", ["रात तीन बजे", "रात के तीन बजे", "three a m", "three o clock at night", "three in the night"],
              ["दोपहर तीन बजे", "three p m"], hour=3, period="am")],
  others=[other("103°F", "MEASURE", ["one hundred three degrees Fahrenheit", "एक सौ तीन डिग्री फ़ारेनहाइट", "one oh three degrees"]),
          other("Dr.", "ABBREVIATION", ["डॉक्टर", "doctor"]),
          other("D3", "ID", ["D three", "डी थ्री"]),
          other("60K IU", "MEASURE", ["sixty thousand I U", "sixty thousand international units", "sixty K I U", "साठ हज़ार आई यू"], ["sixty kilometres"]),
          other("1½", "FRACTION", ["डेढ़", "one and a half", "एक और आधा"], ["एक ½"])],
  names=[name("Mehta", "मेहता")],
  en="vitamin crocin"),

R(f"{P}:hi-en:11", "hi-en", "H11_tv_inches_4k_12_midnight",
  "Yeh 55\" 4K TV ab sirf ₹42,990 me mil raha hai. Offer 12 midnight tak hai, aur 6 mahine ki no-cost EMI bhi milegi.",
  "यह fifty five inch four K TV अब सिर्फ़ बयालीस हज़ार नौ सौ नब्बे रुपये में मिल रहा है। Offer रात बारह बजे तक है, और छह महीने की no-cost E M I भी मिलेगी।",
  facts=[money("₹42,990", 42990, ["बयालीस हज़ार नौ सौ नब्बे रुपये", "बयालीस हज़ार नौ सौ नब्बे", "forty two thousand nine hundred ninety rupees",
                                  "rupees forty two thousand nine hundred ninety"], ["four two nine nine zero rupees"]),
         time("12 midnight", ["रात बारह बजे", "रात के बारह बजे", "आधी रात", "twelve midnight", "midnight"],
              ["twelfth midnight", "बारह तारीख", "दोपहर बारह बजे", "twelve noon"], hour=0, period="am")],
  others=[other("55\"", "MEASURE", ["fifty five inch", "fifty five inches", "पचपन इंच"], ["fifty five quote"]),
          other("4K", "MEASURE", ["four K", "फोर के"], ["four kilometres", "four thousand"]),
          other("6 mahine", "MEASURE", ["छह महीने", "six months"]),
          other("EMI", "LETTERS", ["E M I", "ई एम आई"])],
  en="TV offer midnight no-cost"),

R(f"{P}:hi-en:12", "hi-en", "H12_pm25_glued_decimal_bare_se_school_hours",
  "Aaj PM2.5 level 312 hai, isliye kal school 9 se 1 tak hi chalega. Pickup 1:15 baje Gate 2 se hoga.",
  "आज P M two point five level three hundred twelve है, इसलिए कल school नौ से एक तक ही चलेगा। Pickup सवा एक बजे Gate two से होगा।",
  facts=[rng("9 se 1", T(9, 0, "am"), T(13, 0, "pm"), ["नौ से एक", "सुबह नौ से दोपहर एक", "नौ बजे से एक बजे", "nine to one", "nine a m to one p m"],
             ["nine S E one", "नौ एस ई एक"], note="school hours, 9 a.m. to 1 p.m."),
         time("1:15 baje", ["सवा एक बजे", "दोपहर सवा एक बजे", "one fifteen p m", "quarter past one", "one fifteen"],
              ["रात सवा एक बजे", "one fifteen a m"], hour=13, minute=15, period="pm")],
  others=[other("PM2.5", "ID", ["P M two point five", "पी एम टू पॉइंट फाइव", "P M two point five level"], ["P M two five", "P M twenty five"]),
          other("312", "CARDINAL", ["three hundred twelve", "three hundred and twelve", "तीन सौ बारह"]),
          other("2", "CARDINAL", ["two", "दो"])],
  en="level school pickup gate"),

R(f"{P}:hi-en:13", "hi-en", "H13_raat_345_cab_driver_phone_otp",
  "Aapki cab kal subah ki flight ke liye raat 3:45 baje aayegi. Driver Suresh ka number 98201 44736 hai, OTP 5512 batana.",
  "आपकी cab कल सुबह की flight के लिए रात पौने चार बजे आएगी। Driver सुरेश का number nine eight two zero one, four four seven three six है, O T P five five one two बताना।",
  facts=[time("raat 3:45 baje", ["रात पौने चार बजे", "रात के पौने चार बजे", "रात तीन बजकर पैंतालीस मिनट", "three forty five a m", "quarter to four in the morning"],
              ["दोपहर पौने चार बजे", "शाम पौने चार बजे", "three forty five p m"], hour=3, minute=45, period="am"),
         phone("98201 44736", ["nine eight two zero one, four four seven three six", "nine eight two zero one, double four seven three six",
                               "नौ आठ दो शून्य एक चार चार सात तीन छह"], ["ninety eight thousand two hundred one"]),
         ident("5512", ["five five one two", "double five one two", "पाँच पाँच एक दो"], ["five thousand five hundred twelve"])],
  others=[other("OTP", "LETTERS", ["O T P", "ओ टी पी"])],
  names=[name("Suresh", "सुरेश")],
  en="cab flight driver number"),

# ------------------------------------------------------------------------------------------------------ ta-en
R(f"{P}:ta-en:01", "ta-en", "T01_iravu_after_midnight_fraud_alert_tollfree",
  "Sir, உங்க card-ல இரவு 2 மணிக்கு ₹4,999 transaction நடந்திருக்கு. நீங்க பண்ணலைன்னா உடனே 1800-266-4471-க்கு call பண்ணுங்க.",
  "Sir, உங்க card-ல இரவு இரண்டு மணிக்கு நாலாயிரத்து தொள்ளாயிரத்து தொண்ணூற்றொன்பது ரூபாய் transaction நடந்திருக்கு. நீங்க பண்ணலைன்னா உடனே one eight zero zero, two six six, four four seven one-க்கு call பண்ணுங்க.",
  facts=[time("இரவு 2 மணிக்கு", ["இரவு இரண்டு மணிக்கு", "இரவு ரெண்டு மணிக்கு", "ராத்திரி இரண்டு மணிக்கு", "two a m", "two o clock at night"],
              ["மதியம் இரண்டு மணிக்கு", "two p m"], hour=2, period="am", note="இரவு = night: 2 a.m."),
         money("₹4,999", 4999, ["நாலாயிரத்து தொள்ளாயிரத்து தொண்ணூற்றொன்பது ரூபாய்", "நான்காயிரத்து தொள்ளாயிரத்து தொண்ணூற்றொன்பது ரூபாய்",
                                "four thousand nine hundred ninety nine rupees", "rupees four thousand nine hundred ninety nine"], ["four nine nine nine rupees"]),
         phone("1800-266-4471", ["one eight zero zero, two six six, four four seven one", "one eight zero zero, two double six, double four seven one",
                                 "ஒன்று எட்டு பூஜ்ஜியம் பூஜ்ஜியம் இரண்டு ஆறு ஆறு நான்கு நான்கு ஏழு ஒன்று"], ["one thousand eight hundred"])]),

R(f"{P}:ta-en:02", "ta-en", "T02_iravu_range_after_midnight_and_iravu_12",
  "டிசம்பர் 14 இரவு 1 மணி முதல் காலை 5 மணி வரை UPI, net banking வேலை செய்யாது. முக்கியமான payment-ஐ இரவு 12 மணிக்குள்ள முடிச்சிடுங்க.",
  "டிசம்பர் பதினான்காம் தேதி இரவு ஒரு மணி முதல் காலை ஐந்து மணி வரை U P I, net banking வேலை செய்யாது. முக்கியமான payment-ஐ இரவு பன்னிரண்டு மணிக்குள்ள முடிச்சிடுங்க.",
  facts=[date("டிசம்பர் 14", ["டிசம்பர் பதினான்காம் தேதி", "டிசம்பர் பதினான்கு", "December fourteenth", "fourteenth December"], ["December one four"], day=14, month=12),
         rng("இரவு 1 மணி முதல் காலை 5 மணி", T(1, 0, "am"), T(5, 0, "am"),
             ["இரவு ஒரு மணி முதல் காலை ஐந்து மணி", "இரவு ஒரு மணியிலிருந்து காலை ஐந்து மணி", "ராத்திரி ஒரு மணி முதல் காலை அஞ்சு மணி",
              "one a m to five a m", "one at night to five in the morning"], ["மதியம் ஒரு மணி", "one p m"]),
         time("இரவு 12 மணிக்குள்ள", ["இரவு பன்னிரண்டு மணிக்குள்ள", "நள்ளிரவு பன்னிரண்டு மணிக்குள்ள", "இரவு பன்னிரண்டு மணி", "twelve midnight", "midnight"],
              ["மதியம் பன்னிரண்டு மணி", "twelve noon"], hour=0, period="am")],
  others=[other("UPI", "LETTERS", ["U P I", "யூ பி ஐ"])]),

R(f"{P}:ta-en:03", "ta-en", "T03_weekday_hour_range_bracketed_std",
  "எங்க Velachery branch Mon-Fri 9-6 திறந்திருக்கும், Saturday அன்னைக்கு 10 முதல் 2 வரை. Branch landline (044) 2434 5521.",
  "எங்க வேளச்சேரி branch திங்கள் முதல் வெள்ளி ஒன்பது முதல் ஆறு திறந்திருக்கும், Saturday அன்னைக்கு பத்து முதல் இரண்டு வரை. Branch landline zero four four, two four three four, five five two one.",
  facts=[rng("Mon-Fri", W(1), W(5), ["திங்கள் முதல் வெள்ளி", "திங்கட்கிழமை முதல் வெள்ளிக்கிழமை", "திங்கள் முதல் வெள்ளி வரை", "Monday to Friday",
                                     "மண்டே முதல் ஃப்ரைடே"], ["Mon Fri"]),
         rng("9-6", T(9, 0, "am"), T(18, 0, "pm"), ["ஒன்பது முதல் ஆறு", "காலை ஒன்பது முதல் மாலை ஆறு", "ஒன்பது மணி முதல் ஆறு மணி", "nine to six",
                                                    "nine a m to six p m"], ["ஒன்பது ஆறு", "nine six"]),
         rng("10 முதல் 2", T(10, 0, "am"), T(14, 0, "pm"), ["பத்து முதல் இரண்டு", "காலை பத்து முதல் மதியம் இரண்டு", "பத்து மணி முதல் இரண்டு மணி",
                                                          "ten to two", "ten a m to two p m"]),
         phone("(044) 2434 5521", ["zero four four, two four three four, five five two one", "zero four four, two four three four, double five two one",
                                   "பூஜ்ஜியம் நான்கு நான்கு இரண்டு நான்கு மூன்று நான்கு ஐந்து ஐந்து இரண்டு ஒன்று"],
               ["two thousand four hundred thirty four", "five thousand five hundred twenty one"], chars="04424345521")],
  names=[name("Velachery", "வேளச்சேரி")]),

R(f"{P}:ta-en:04", "ta-en", "T04_ordinal_date_range_12_noon_order_id",
  "உங்க sofa 3rd-5th March-க்குள்ள deliver ஆகும். அன்னைக்கு technician 12 noon-க்குள்ள வருவார், order ID FS-88213 ready-ஆ வைங்க.",
  "உங்க sofa மார்ச் மூன்று முதல் ஐந்து-க்குள்ள deliver ஆகும். அன்னைக்கு technician மதியம் பன்னிரண்டு மணி-க்குள்ள வருவார், order I D F S eight eight two one three ready-ஆ வைங்க.",
  facts=[rng("3rd-5th March", D(3, 3), D(5, 3), ["மார்ச் மூன்று முதல் ஐந்து", "மார்ச் மூன்றாம் தேதி முதல் ஐந்தாம் தேதி", "மார்ச் மூணு முதல் அஞ்சு",
                                                    "third to fifth March", "March third to fifth"], ["மூன்றாவது முதல் ஐந்தாவது", "third fifth March"]),
         time("12 noon", ["மதியம் பன்னிரண்டு மணி", "நண்பகல் பன்னிரண்டு மணி", "மதியம் பன்னிரண்டு", "twelve noon", "noon"],
              ["பன்னிரண்டாம் தேதி", "twelfth noon", "இரவு பன்னிரண்டு மணி"], hour=12, period="pm"),
         ident("FS-88213", ["F S eight eight two one three", "F S double eight two one three", "எஃப் எஸ் எட்டு எட்டு இரண்டு ஒன்று மூன்று"],
               ["F S eighty eight thousand two hundred thirteen"], chars="FS88213")],
  others=[other("ID", "LETTERS", ["I D", "ஐ டி"])]),

R(f"{P}:ta-en:05", "ta-en", "T05_pension_bracketed_std_code_year_range",
  "Records படி நீங்க 1998-2003 வரை Coimbatore office-ல வேலை பார்த்திருக்கீங்க. Pension மாசம் ₹18,450 வரும், சந்தேகம் இருந்தா (0422) 254 7781-க்கு call பண்ணுங்க.",
  "Records படி நீங்க ஆயிரத்துத் தொள்ளாயிரத்துத் தொண்ணூற்றெட்டு முதல் இரண்டாயிரத்து மூன்று வரை கோயம்புத்தூர் office-ல வேலை பார்த்திருக்கீங்க. Pension மாசம் பதினெட்டாயிரத்து நானூற்று ஐம்பது ரூபாய் வரும், சந்தேகம் இருந்தா zero four two two, two five four, seven seven eight one-க்கு call பண்ணுங்க.",
  facts=[rng("1998-2003", Y(1998), Y(2003), ["ஆயிரத்துத் தொள்ளாயிரத்துத் தொண்ணூற்றெட்டு முதல் இரண்டாயிரத்து மூன்று",
                                             "ஆயிரத்து தொள்ளாயிரத்து தொண்ணூற்றெட்டு முதல் இரண்டாயிரத்து மூன்று",
                                             "nineteen ninety eight to two thousand three", "nineteen ninety eight to two thousand and three"]),
         money("₹18,450", 18450, ["பதினெட்டாயிரத்து நானூற்று ஐம்பது ரூபாய்", "பதினெட்டாயிரத்து நானூற்றைம்பது ரூபாய்",
                                  "eighteen thousand four hundred fifty rupees", "rupees eighteen thousand four hundred fifty"], ["one eight four five zero rupees"]),
         phone("(0422) 254 7781", ["zero four two two, two five four, seven seven eight one", "zero four two two, two five four, double seven eight one",
                                   "பூஜ்ஜியம் நான்கு இரண்டு இரண்டு இரண்டு ஐந்து நான்கு ஏழு ஏழு எட்டு ஒன்று"],
               ["two hundred fifty four", "seven thousand seven hundred eighty one"], chars="04222547781", note="Coimbatore STD code in brackets")],
  names=[name("Coimbatore", "கோயம்புத்தூர்")]),

R(f"{P}:ta-en:06", "ta-en", "T06_us_number_bracketed_area_code_iravu_1230",
  "உங்க US brother Rohit-ஓட number +1 (415) 555-0132 save ஆயிடுச்சு. அவரோட international pack bill இரவு 12:30-க்கு generate ஆகும்.",
  "உங்க U S brother ரோஹித்-ஓட number plus one, four one five, five five five, zero one three two save ஆயிடுச்சு. அவரோட international pack bill இரவு பன்னிரண்டரை மணிக்கு generate ஆகும்.",
  facts=[phone("+1 (415) 555-0132", ["plus one, four one five, five five five, zero one three two", "plus one, four one five, triple five, zero one three two",
                                     "ப்ளஸ் ஒன்று நான்கு ஒன்று ஐந்து ஐந்து ஐந்து ஐந்து பூஜ்ஜியம் ஒன்று மூன்று இரண்டு"],
               ["four hundred fifteen", "five hundred fifty five"], chars="14155550132"),
         time("இரவு 12:30-க்கு", ["இரவு பன்னிரண்டரை மணிக்கு", "இரவு பன்னிரண்டு முப்பதுக்கு", "நள்ளிரவு பன்னிரண்டரை மணிக்கு", "twelve thirty a m",
                                  "half past twelve at night"], ["மதியம் பன்னிரண்டரை", "twelve thirty p m"], hour=0, minute=30, period="am")],
  others=[other("US", "LETTERS", ["U S", "யூ எஸ்"])],
  names=[name("Rohit-ஓட", "ரோஹித்")]),

R(f"{P}:ta-en:07", "ta-en", "T07_iso_timestamp_iravu_230_ticket",
  "Ticket INC0048217 update: server 2025-12-05T02:30-க்கு crash ஆச்சு, அதாவது இரவு 2:30 மணிக்கு. Team காலை 4 மணிக்குள்ள fix பண்ணிட்டாங்க.",
  "Ticket I N C zero zero four eight two one seven update, server டிசம்பர் ஐந்தாம் தேதி இரண்டாயிரத்து இருபத்தைந்து இரவு இரண்டரை மணி-க்கு crash ஆச்சு, அதாவது இரவு இரண்டரை மணிக்கு. Team காலை நான்கு மணிக்குள்ள fix பண்ணிட்டாங்க.",
  facts=[ident("INC0048217", ["I N C zero zero four eight two one seven", "I N C double zero four eight two one seven",
                              "ஐ என் சி பூஜ்ஜியம் பூஜ்ஜியம் நான்கு எட்டு இரண்டு ஒன்று ஏழு"], ["I N C forty eight thousand two hundred seventeen"]),
         stamp("2025-12-05T02:30", ["டிசம்பர் ஐந்தாம் தேதி இரண்டாயிரத்து இருபத்தைந்து இரவு இரண்டரை மணி", "டிசம்பர் ஐந்தாம் தேதி இரவு இரண்டரை மணி",
                                    "fifth December twenty twenty five two thirty a m", "December fifth two thousand twenty five two thirty a m",
                                    "December fifth two thirty a m"], ["zero eight", "T zero two"],
               day=5, month=12, year=2025, hour=2, minute=30, period="am"),
         time("இரவு 2:30 மணிக்கு", ["இரவு இரண்டரை மணிக்கு", "இரவு இரண்டு முப்பது மணிக்கு", "ராத்திரி ரெண்டரை மணிக்கு", "two thirty a m",
                                    "half past two at night"], ["மதியம் இரண்டரை மணிக்கு", "two thirty p m"], hour=2, minute=30, period="am"),
         time("காலை 4 மணிக்குள்ள", ["காலை நான்கு மணிக்குள்ள", "காலை நாலு மணிக்குள்ள", "four a m", "four in the morning"], ["மாலை நான்கு மணி", "four p m"],
              hour=4, period="am")]),

R(f"{P}:ta-en:08", "ta-en", "T08_running_pace_glued_decimal_seconds",
  "Super run Kavya! 5km-ஐ 32:15-ல முடிச்சீங்க, pace 6:27/km, last 200m வெறும் 52.3s. அடுத்த run ஞாயிறு காலை 5:30-க்கு.",
  "Super run காவ்யா! five kilometres-ஐ thirty two minutes fifteen seconds-ல முடிச்சீங்க, pace six minutes twenty seven seconds per kilometre, last two hundred metres வெறும் fifty two point three seconds. அடுத்த run ஞாயிறு காலை ஐந்தரை மணிக்கு.",
  facts=[time("காலை 5:30-க்கு", ["காலை ஐந்தரை மணிக்கு", "காலை அஞ்சரை மணிக்கு", "five thirty a m", "half past five in the morning"],
              ["மாலை ஐந்தரை மணிக்கு", "five thirty p m"], hour=5, minute=30, period="am")],
  others=[other("5km", "MEASURE", ["five kilometres", "five k", "ஐந்து கிலோமீட்டர்"]),
          other("32:15", "MEASURE", ["thirty two minutes fifteen seconds", "thirty two fifteen", "முப்பத்திரண்டு நிமிடம் பதினைந்து வினாடி"],
                ["thirty two hours fifteen minutes"]),
          other("6:27/km", "MEASURE", ["six minutes twenty seven seconds per kilometre", "six twenty seven per kilometre", "six twenty seven per k m",
                                      "ஒரு கிலோமீட்டருக்கு ஆறு நிமிடம் இருபத்தேழு வினாடி"], ["six twenty seven K M"]),
          other("200m", "MEASURE", ["two hundred metres", "two hundred meters", "இருநூறு மீட்டர்"]),
          other("52.3s", "MEASURE", ["fifty two point three seconds", "ஐம்பத்திரண்டு புள்ளி மூன்று வினாடி"], ["fifty two three"])],
  names=[name("Kavya!", "காவ்யா")]),

R(f"{P}:ta-en:09", "ta-en", "T09_car_mileage_glued_seconds_12_noon",
  "Sir, புது model 18.5 kmpl mileage தரும், 0-100 வெறும் 8.5s-ல. Ex-showroom price ₹11.79 லட்சம், நாளைக்கு 12 noon-க்கு test drive book பண்ணட்டுமா?",
  "Sir, புது model eighteen point five kilometres per litre mileage தரும், zero to one hundred வெறும் eight point five seconds-ல. Ex-showroom price பதினொரு லட்சத்து எழுபத்தொன்பதாயிரம் ரூபாய், நாளைக்கு மதியம் பன்னிரண்டு மணி-க்கு test drive book பண்ணட்டுமா?",
  facts=[money("₹11.79 லட்சம்", "11.79", ["பதினொரு லட்சத்து எழுபத்தொன்பதாயிரம் ரூபாய்", "பதினொன்று லட்சத்து எழுபத்தொன்பதாயிரம் ரூபாய்",
                                           "eleven lakh seventy nine thousand rupees", "eleven point seven nine lakh rupees"], scale="lakh"),
         time("12 noon", ["மதியம் பன்னிரண்டு மணி", "நண்பகல் பன்னிரண்டு மணி", "மதியம் பன்னிரண்டு", "twelve noon", "noon"],
              ["பன்னிரண்டாம் தேதி", "twelfth noon", "இரவு பன்னிரண்டு மணி"], hour=12, period="pm")],
  others=[other("18.5 kmpl", "MEASURE", ["eighteen point five kilometres per litre", "eighteen point five k m p l", "eighteen point five kmpl",
                                         "பதினெட்டு புள்ளி ஐந்து கிலோமீட்டர்"], ["eighteen five"]),
          other("0-100", "MEASURE", ["zero to one hundred", "zero to hundred", "பூஜ்ஜியத்திலிருந்து நூறு"]),
          other("8.5s", "MEASURE", ["eight point five seconds", "எட்டு புள்ளி ஐந்து வினாடி", "எட்டரை வினாடி"], ["eight five S", "eight five seconds"])]),

R(f"{P}:ta-en:10", "ta-en", "T10_iravu_3_fever_vitamin_60k_iu_one_and_half",
  "நேத்து இரவு 3 மணிக்கு குழந்தைக்கு 103°F காய்ச்சல் இருந்தது. Dr. Mehta Vitamin D3 60K IU-வும், சாப்பாட்டுக்கு அப்புறம் 1½ Crocin மாத்திரையும் கொடுக்கச் சொன்னார்.",
  "நேத்து இரவு மூன்று மணிக்கு குழந்தைக்கு one hundred three degrees Fahrenheit காய்ச்சல் இருந்தது. டாக்டர் மேத்தா Vitamin D three sixty thousand I U-வும், சாப்பாட்டுக்கு அப்புறம் ஒன்றரை Crocin மாத்திரையும் கொடுக்கச் சொன்னார்.",
  facts=[time("இரவு 3 மணிக்கு", ["இரவு மூன்று மணிக்கு", "இரவு மூணு மணிக்கு", "ராத்திரி மூன்று மணிக்கு", "three a m", "three o clock at night"],
              ["மதியம் மூன்று மணிக்கு", "three p m"], hour=3, period="am")],
  others=[other("103°F", "MEASURE", ["one hundred three degrees Fahrenheit", "நூற்று மூன்று டிகிரி ஃபாரன்ஹீட்", "one oh three degrees"]),
          other("Dr.", "ABBREVIATION", ["டாக்டர்", "doctor"]),
          other("D3", "ID", ["D three", "டி த்ரீ"]),
          other("60K IU", "MEASURE", ["sixty thousand I U", "sixty thousand international units", "sixty K I U", "அறுபதாயிரம் ஐ யூ"], ["sixty kilometres"]),
          other("1½", "FRACTION", ["ஒன்றரை", "one and a half"], ["ஒன்று ½"])],
  names=[name("Mehta", "மேத்தா")]),

R(f"{P}:ta-en:11", "ta-en", "T11_tv_inches_4k_12_midnight",
  "இந்த 55\" 4K TV இப்போ வெறும் ₹42,990 தான். Offer 12 midnight வரை மட்டும், 6 மாசம் no-cost EMI-யும் கிடைக்கும்.",
  "இந்த fifty five inch four K TV இப்போ வெறும் நாற்பத்திரண்டாயிரத்து தொள்ளாயிரத்து தொண்ணூறு ரூபாய் தான். Offer இரவு பன்னிரண்டு மணி வரை மட்டும், ஆறு மாசம் no-cost E M I-யும் கிடைக்கும்.",
  facts=[money("₹42,990", 42990, ["நாற்பத்திரண்டாயிரத்து தொள்ளாயிரத்து தொண்ணூறு ரூபாய்", "நாற்பத்தி இரண்டாயிரத்து தொள்ளாயிரத்து தொண்ணூறு ரூபாய்",
                                  "forty two thousand nine hundred ninety rupees", "rupees forty two thousand nine hundred ninety"], ["four two nine nine zero rupees"]),
         time("12 midnight", ["இரவு பன்னிரண்டு மணி", "நள்ளிரவு பன்னிரண்டு மணி", "நள்ளிரவு", "twelve midnight", "midnight"],
              ["பன்னிரண்டாம் தேதி", "twelfth midnight", "மதியம் பன்னிரண்டு மணி", "twelve noon"], hour=0, period="am")],
  others=[other("55\"", "MEASURE", ["fifty five inch", "fifty five inches", "ஐம்பத்தைந்து இன்ச்"], ["fifty five quote"]),
          other("4K", "MEASURE", ["four K", "ஃபோர் கே"], ["four kilometres", "four thousand"]),
          other("6 மாசம்", "MEASURE", ["ஆறு மாசம்", "ஆறு மாதம்", "six months"]),
          other("EMI", "LETTERS", ["E M I", "இ எம் ஐ"])]),

R(f"{P}:ta-en:12", "ta-en", "T12_pm25_glued_decimal_school_hours",
  "இன்னைக்கு PM2.5 level 312, அதனால நாளைக்கு school 9 முதல் 1 வரை தான். Pickup 1:15-க்கு Gate 2-ல.",
  "இன்னைக்கு P M two point five level three hundred twelve, அதனால நாளைக்கு school ஒன்பது முதல் ஒன்று வரை தான். Pickup மதியம் ஒன்றேகால் மணிக்கு Gate two-ல.",
  facts=[rng("9 முதல் 1", T(9, 0, "am"), T(13, 0, "pm"), ["ஒன்பது முதல் ஒன்று", "ஒன்பது முதல் ஒரு மணி", "காலை ஒன்பது முதல் மதியம் ஒரு மணி",
                                                       "nine to one", "nine a m to one p m"]),
         time("1:15-க்கு", ["மதியம் ஒன்றேகால் மணிக்கு", "ஒன்றேகால் மணிக்கு", "ஒரு மணி பதினைந்து நிமிடத்துக்கு", "one fifteen p m", "quarter past one"],
              ["இரவு ஒன்றேகால்", "one fifteen a m"], hour=13, minute=15, period="pm")],
  others=[other("PM2.5", "ID", ["P M two point five", "பி எம் டூ பாயிண்ட் ஃபைவ்"], ["P M two five", "P M twenty five"]),
          other("312", "CARDINAL", ["three hundred twelve", "three hundred and twelve", "முந்நூற்றுப் பன்னிரண்டு"]),
          other("2-ல", "CARDINAL", ["two", "இரண்டு"])]),

R(f"{P}:ta-en:13", "ta-en", "T13_iravu_330_cab_driver_phone_otp",
  "நாளைக்கு காலை flight-க்கு உங்க cab இரவு 3:30 மணிக்கு வரும். Driver Suresh number 98201 44736, OTP 5512 சொல்லுங்க.",
  "நாளைக்கு காலை flight-க்கு உங்க cab இரவு மூன்றரை மணிக்கு வரும். Driver சுரேஷ் number nine eight two zero one, four four seven three six, O T P five five one two சொல்லுங்க.",
  facts=[time("இரவு 3:30 மணிக்கு", ["இரவு மூன்றரை மணிக்கு", "இரவு மூணரை மணிக்கு", "இரவு மூன்று மணி முப்பது நிமிடத்துக்கு", "three thirty a m",
                                 "half past three at night"], ["மதியம் மூன்றரை", "three thirty p m"], hour=3, minute=30, period="am",
              note="இரவு is lost whenever the span has மணி; `இரவு 3:30-க்கு` without மணி keeps it"),
         phone("98201 44736", ["nine eight two zero one, four four seven three six", "nine eight two zero one, double four seven three six",
                               "ஒன்பது எட்டு இரண்டு பூஜ்ஜியம் ஒன்று நான்கு நான்கு ஏழு மூன்று ஆறு"], ["ninety eight thousand two hundred one"]),
         ident("5512", ["five five one two", "double five one two", "ஐந்து ஐந்து ஒன்று இரண்டு"], ["five thousand five hundred twelve"])],
  others=[other("OTP", "LETTERS", ["O T P", "ஓ டி பி"])],
  names=[name("Suresh", "சுரேஷ்")]),
]
