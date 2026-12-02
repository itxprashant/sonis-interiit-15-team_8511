"""Writes cases.jsonl from the hand-written rows below (python -m tagger.tests.regress.build).

Row syntax: `[[LEAF tok tok]]` marks the key span (whitespace tokens, joined by single spaces); `[[A|B tok]]` accepts either leaf;
`[[!LEAF tok]]` marks tokens that must NOT carry LEAF (a "forbid" check, for ambiguous contrasts); `[[LEAF@hi tok]]` also expects language hi on the span's first token; `{{hi tok}}` is the language the
tagger must give that token (`expect_lang`; in a target row the token must also be PLAIN); unmarked words are free. Token indices are computed here, so they cannot
drift. These are TEST rows: they never enter training (README.md).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).parent
ROWS: list[dict] = []
_n: dict[str, int] = {}
SPAN = re.compile(r"\[\[(!?)([A-Z|]+)(?:@(hi|en|ta))? ([^\]]+?)\]\]|\{\{(hi|en|ta) (\S+)\}\}")


def compile_row(family, kind, pair, text, says=(), not_says=(), **extra):
    toks, expect, forbid, langs = [], [], [], []
    pos = 0
    for m in SPAN.finditer(text):
        toks += text[pos:m.start()].split()
        if m.group(5):                                   # {{hi word}}: the word's language label; a target also must stay PLAIN
            langs.append({"i": len(toks), "lang": m.group(5)})
            if kind == "target": expect.append({"i": len(toks), "j": len(toks) + 1, "leaf": "PLAIN"})
            toks.append(m.group(6))
        else:
            words = m.group(4).split()
            if m.group(3): langs.append({"i": len(toks), "lang": m.group(3)})      # [[LEAF@hi tok]]: span + language of its first token
            (forbid if m.group(1) else expect).append({"i": len(toks), "j": len(toks) + len(words), "leaf": m.group(2)})
            toks += words
        pos = m.end()
    toks += text[pos:].split()
    k = _n[family + kind] = _n.get(family + kind, 0) + 1
    row = {"id": f"{family}-{kind[0]}{k:02d}", "family": family, "kind": kind, "pair": pair, "text": " ".join(toks), "expect": expect}
    if forbid: row["forbid"] = forbid
    if langs: row["expect_lang"] = langs
    if says: row["says"] = list(says)
    if not_says: row["not_says"] = list(not_says)
    row.update(extra)
    return row


def add(family, kind, pair, rows, **common):
    """rows: text | (text, says) | (text, says, not_says)"""
    for r in rows:
        text, says, nots = (r, (), ()) if isinstance(r, str) else (tuple(r) + ((), ()))[:3]
        ROWS.append(compile_row(family, kind, pair, text, says, nots, **common))


HI, TA = "hi-en", "ta-en"
BHO = {"lang_actual": "bho"}

# ----------------------------------------------------------------------------------------------------------- mixed_fraction
F = "mixed_fraction"
add(F, "target", HI, [
    "ghar mein [[FRACTION 3 1/2]] roti bachi hai",
    "आटा [[MEASURE 1 1/2 कप]] डालिए",
    "[[MEASURE 2 3/4 ghante]] mein pahunch jayenge",
    "कुल [[FRACTION 4 1/2]] रोटी खाईं उसने",
    "add [[MEASURE 2 1/2 cup]] of water and stir",
    "ये काम [[MEASURE 5 1/2 घंटे]] में होगा",
    "tank mein [[MEASURE 6 1/4 litre]] petrol hai",
    "मुझे यह सीखने में [[MEASURE 1 1/2 साल]] लगे",
    "meri height [[MEASURE 5 1/2 feet]] hai",
    "usne [[FRACTION 7 1/2]] roti khayi aur chhod di",
    "bhaiya [[MEASURE 1 1/2 kg]] cheeni dena",
    "dawai [[FRACTION 2 1/2]] goli rozana lena hai",
    "result [[FRACTION 9 3/4]] aaya hai",
])
add(F, "target", TA, [
    "[[MEASURE 2 1/2 கப்]] அரிசி போடுங்கள்",
    "[[MEASURE 3 1/2 மணி நேரம்]] ஆகும்",
    "[[MEASURE 1 1/2 kg]] sakkarai venum",
    "[[FRACTION 3 1/2]] இட்லி சாப்பிட்டேன்",
    "[[FRACTION 2 1/2]] dosai saapten",
    "[[MEASURE 4 1/2 லிட்டர்]] பால் வாங்கினேன்",
])
add(F, "contrast", HI, [
    "[[CARDINAL 3,]] [[FRACTION 1/2]] roti",
    "[[FRACTION 1/2]] bacha hai",
    "dukaan ka [[FRACTION 3/4]] hissa band hai",
    "[[SCORE 8/10]] marks mile",
    "meeting [[DATETIME 3/4]] ko hai",
    "[[DATETIME 12/5]] ko result aayega",
    "[[CARDINAL 3]] किताबें और [[CARDINAL 12]] पेन चाहिए",
    "[[FRACTION 2/3]] log sehmat the",
])
add(F, "contrast", TA, [
    "[[FRACTION 1/2]] பங்கு எனக்கு",
    "[[SCORE 7/10]] mark vanthuchu",
    "[[DATETIME 3/4 அன்று]] leave",
])
add(F, "heldout", HI, [
    "[[MEASURE 2 1/2 दर्जन]] केले मँगवाए",
    "[[MEASURE 3 1/4 बोरी]] गेहूँ बेचा",
    "[[MEASURE 1 1/2 कुंतल]] gehun beche",
    "[[MEASURE 4 1/2 बीघा]] ज़मीन है",
    "[[MEASURE 1 1/2 tbsp]] oil daaliye",
    "[[MEASURE 2 1/2 चम्मच]] चीनी चाहिए",
])
add(F, "heldout", TA, [
    "[[MEASURE 2 1/2 சென்ட்]] நிலம் இருக்கு",
    "[[MEASURE 1 1/2 டம்ளர்]] தண்ணீர் குடிங்க",
])

# ------------------------------------------------------------------------------------------------------------- count_vs_id
F = "count_vs_id"
add(F, "target", HI, [
    "[[CARDINAL 76729]] लोग आए थे",
    "kal [[CARDINAL 12450]] log stadium mein the",
    "कुल [[CARDINAL 48210]] वोट पड़े",
    "total [[CARDINAL 35600]] members hain",
    "[[CARDINAL 9800]] students ne exam diya",
    "about [[CARDINAL 8450]] people joined",
    "कुल [[CARDINAL 5600]] votes मिले उसको",
    "pichhle saal [[CARDINAL 6400]] log yahan se gaye",
    "kul [[CARDINAL 21300]] students ne form bhara",
    "रैली में [[CARDINAL 52000]] लोग शामिल हुए",
])
add(F, "target", HI, [
    "[[CARDINAL 15230]] लोगन के बीच बाँटल गइल",
    "[[CARDINAL 76729]] जाना आइल रहलन",
    "कुल [[CARDINAL 8420]] लोगन के नाम सूची में बा",
], **BHO)
add(F, "target", TA, [
    "[[CARDINAL 12000]] பேர் கலந்து கொண்டனர்",
    "மொத்தம் [[CARDINAL 45800]] மக்கள் வந்தனர்",
    "[[CARDINAL 27500]] votes potanga",
    "[[CARDINAL 9600]] மக்கள் இங்கே வசிக்கிறார்கள்",
    "total [[CARDINAL 31200]] members irukkanga",
])
add(F, "contrast", HI, [
    "aapka order number [[ID 48213]] hai",
    "your OTP is [[ID 4821]] do not share",
    "PIN code [[ID 110001]] hai",
    "booking ID [[ID 90812]] se check karein",
    "ticket number [[ID 57031]] hai",
    "reference no. [[ID 30482]] note kar lijiye",
    "[[DATETIME 1998]] mein yeh shuru hua",
    "साल [[DATETIME 2024]] में चुनाव हुए",
    "mera PIN [[ID 7731]] hai kisi ko mat batana",
    "OTP [[ID 5920]] daalein",
    "तारीख [[DATETIME 2019]] की बात है",
])
add(F, "contrast", TA, [
    "உங்கள் OTP [[ID 6291]]",
    "order number [[ID 72045]] ஆகும்",
    "PIN code [[ID 600001]] la irukku",
    "[[DATETIME 2022]] ஆம் ஆண்டு நடந்தது",
])
add(F, "heldout", HI, [
    "[[CARDINAL 18400]] श्रद्धालु मंदिर पहुँचे",
    "रोज़ [[CARDINAL 25600]] तीर्थयात्री इस घाट से गुज़रते हैं",
    "match mein [[CARDINAL 41200]] दर्शक the",
    "over [[CARDINAL 62000]] fishermen registered hain",
    "[[CARDINAL 7800]] refugees ko ration mila",
    "jail mein [[CARDINAL 3900]] prisoners the",
    "[[CARDINAL 19300]] voters ne vote diya",
    "[[CARDINAL 5400]] मज़दूर साइट पर काम करते हैं",
])
add(F, "heldout", TA, [
    "[[CARDINAL 14500]] மீனவர்கள் போராட்டத்தில் கலந்து கொண்டனர்",
    "[[CARDINAL 22000]] யாத்ரீகர்கள் இன்று பயணம் செய்தனர்",
])

# ------------------------------------------------------------------------------------------------------- slash_fraction_unit
F = "slash_fraction_unit"
add(F, "target", HI, [
    "[[MEASURE 1/4 कप]] दूध डालिए",
    "add [[MEASURE 2/3 cup]] sugar",
    "[[MEASURE 1/2 litre]] doodh chahiye",
    "[[MEASURE 1/2 kg]] aaloo le aana",
    "[[MEASURE 1/4 kilo]] chai patti",
    "[[MEASURE 1/2 लीटर]] तेल लाइए",
    "[[MEASURE 3/4 cup]] maida lijiye",
    "[[MEASURE 1/3 कप]] चीनी काफ़ी है",
    "[[MEASURE 2/3 कप]] दही मिलाएँ",
    "[[MEASURE 3/4 किलो]] पनीर",
])
add(F, "target", TA, [
    "[[MEASURE 3/4 கப்]] தண்ணீர் ஊற்றவும்",
    "[[MEASURE 1/2 லிட்டர்]] பால் வாங்கி வா",
    "[[MEASURE 1/4 kg]] sakkarai podunga",
    "[[MEASURE 1/2 cup]] rice podunga",
])
add(F, "contrast", HI, [
    "[[SCORE 8/10]] rating mili",
    "[[SCORE 56/100]] marks aaye",
    "[[DATETIME 12/05]] ko pahunchna hai",
    "result [[SCORE 9/10]] raha",
    "[[SCORE 4/5]] stars diye usne",
    "[[DATETIME 3/11 tak]] jama karein",
    "[[FRACTION 1/4]] hissa tumhara hai",
])
add(F, "contrast", TA, [
    "[[SCORE 7/10]] மதிப்பெண்",
    "[[DATETIME 15/08]] அன்று விடுமுறை",
])
add(F, "heldout", HI, [
    "[[MEASURE 1/2 चम्मच]] नमक डालें",
    "[[MEASURE 1/4 छटाँक]] haldi chahiye",
    "[[MEASURE 1/2 dozen]] kele chahiye",
    "[[MEASURE 3/4 कटोरी]] दाल लीजिए",
    "[[MEASURE 1/4 बाल्टी]] paani chahiye",
    "[[MEASURE 1/2 गिलास]] दूध पी लो",
])
add(F, "heldout", TA, [
    "[[MEASURE 1/2 கரண்டி]] உப்பு போடவும்",
    "[[MEASURE 1/2 டம்ளர்]] பால் குடிங்க",
])

# ------------------------------------------------------------------------------------------------------------------ bare_clock
F = "bare_clock"
add(F, "target", HI, [
    "[[DATETIME 2.45 बजे]] meeting hai",
    "flight [[DATETIME 9.30 am]] ki hai",
    "शाम [[DATETIME 6.15]] बजे आना",
    "[[DATETIME 4.30 baje]] call karna",
    "train [[DATETIME 11.20 am]] par chalegi",
    "कल सुबह [[DATETIME 5.50]] बजे उठना है",
    "[[DATETIME 8.15 am]] tak pahunch jao",
    "doctor ka appointment [[DATETIME 3.40 baje]] hai",
    "[[DATETIME 12.15 बजे]] lunch hai",
    "exam [[DATETIME 10.00 am]] se shuru",
    "शाम को [[DATETIME 7.20]] बजे मिलते हैं",
    "[[DATETIME 2.45]] बजे तक ऑफिस पहुँचना है",
])
add(F, "target", TA, [
    "காலை [[DATETIME 7.45]] மணிக்கு வாங்க",
    "மாலை [[DATETIME 5.30]] மணிக்கு கூட்டம்",
    "kaalai [[DATETIME 6.45]] mani ku vaanga",
    "[[DATETIME 10.30 am]] ku bus irukku",
])
add(F, "contrast", HI, [
    "[[MEASURE 2.45 kg]] aata chahiye",
    "[[MONEY ₹2.45]] ka sikka",
    "rating [[!DATETIME 4.5]] hai",
    "[[MEASURE 5.30 km]] door hai",
    "[[MEASURE 3.15 litre]] paani",
    "वज़न [[MEASURE 6.15 kg]] है",
    "interest rate [[!DATETIME 7.85]] percent hai",
    "[[!DATETIME 2.45]] lakh ka loan",
    "[[!DATETIME 4.20]] percent tax lagega",
])
add(F, "contrast", TA, [
    "[[MEASURE 2.45 கிலோ]] அரிசி",
    "[[MONEY ₹7.45]] ஆனது",
    "interest [[!DATETIME 8.65]] percent",
])
add(F, "heldout", HI, [
    "भोर [[DATETIME 4.30]] बजे उठना है",
    "midday [[DATETIME 12.40]] baje lunch hai",
    "तड़के [[DATETIME 4.20]] बजे निकलना है",
    "अलसुबह [[DATETIME 5.25]] बजे train hai",
    "ghadi mein [[DATETIME 9.15 o'clock]] ho gaya",
])
add(F, "heldout", TA, [
    "நண்பகல் [[DATETIME 12.15]] மணிக்கு சாப்பாடு",
    "நடுராத்திரி [[DATETIME 11.40]] மணிக்கு போன் பண்ணுங்க",
    "விடியற்காலை [[DATETIME 5.10]] மணிக்கு கிளம்பணும்",
    "மாலைவேளை [[DATETIME 6.20]] மணிக்கு வாங்க",
])

# ------------------------------------------------------------------------------------------------------------------- bho_and
F = "bho_and"
add(F, "target", HI, [
    "[[MEASURE 20 लीटर]] [[PLAIN आ]] [[MEASURE 6.7 लीटर]] तेल बा",
    "[[!RANGE 5]] [[PLAIN आ]] [[!RANGE 7]] गो आदमी आइल",
    "[[MONEY ₹500]] [[PLAIN आ]] [[MONEY ₹300]] दे दीं",
    "[[MEASURE 2 किलो]] [[PLAIN आ]] [[MEASURE 500 ग्राम]] चाउर चाही",
    "[[MEASURE 10 मिनट]] [[PLAIN आ]] [[MEASURE 15 मिनट]] लागी",
    "[[MEASURE 3 घंटा]] [[PLAIN आ]] [[MEASURE 20 मिनट]] लागल",
    "[[MONEY 250 रुपया]] [[PLAIN आ]] [[MONEY 400 रुपया]] के सामान",
    "[[!RANGE 20]] [[PLAIN आ]] [[!RANGE 6.7]] लीटर पानी",
    "[[!RANGE 12]] [[PLAIN आ]] [[!RANGE 15]] किलोमीटर रास्ता",
    "[[MEASURE 5 किलो]] [[PLAIN आ]] [[MEASURE 3 किलो]] आलू",
    "[[MEASURE 100 ग्राम]] [[PLAIN आ]] [[MEASURE 50 ग्राम]] हरदी",
    "[[MONEY ₹1200]] [[PLAIN आ]] [[MONEY ₹800]] लागी",
], **BHO)
add(F, "contrast", HI, [
    "वजन [[RANGE 7 से 26]] किलो होला",
    "[[RANGE 10-12]] साल के लइका बाड़न",
    "[[RANGE 5 to 7]] दिन लागी",
    "[[RANGE 15-20]] मिनट में आई",
    "[[RANGE 2 से 3]] घंटा लागी",
    "[[RANGE 30 से 40]] गो लइका आइल रहलन",
    "[[RANGE 3-5]] दिन में काम हो जाई",
    "[[RANGE 7 से 26]] kilo wajan hota hai",
], **BHO)
add(F, "heldout", HI, [
    "[[MEASURE 2 क्विंटल]] [[PLAIN आ]] [[MEASURE 50 किलो]] गेहूँ",
    "[[MEASURE 3 बीघा]] [[PLAIN आ]] [[MEASURE 2 कट्ठा]] जमीन",
    "[[MEASURE 1 दर्जन]] [[PLAIN आ]] [[MEASURE 4 दर्जन]] केला",
    "[[MEASURE 4 गिलास]] [[PLAIN आ]] [[MEASURE 2 कटोरी]] दूध",
    "[[MEASURE 5 बोरी]] [[PLAIN आ]] [[MEASURE 3 बीघा]] गेहूँ",
    "[[MEASURE 2 चम्मच]] [[PLAIN आ]] [[MEASURE 1 चम्मच]] चीनी",
], **BHO)

# ------------------------------------------------------------------------------------------------------- bho_words_not_name
F = "bho_words_not_name"
add(F, "target", HI, [
    "[[PLAIN रउआ]] कहाँ जात बानी",
    "[[PLAIN रउरा]] के बात सही बा",
    "[[PLAIN आजु]] मौसम बहुत नीमन बा",
    "[[PLAIN काल्हु]] हम घरे आइब",
    "[[PLAIN हमनी]] के गाँव बहुत सुंदर बा",
    "[[PLAIN ओकर]] नाम का हवे",
    "[[PLAIN तोहार]] किताब कहाँ बा",
    "[[PLAIN हमार]] भाई शहर गइल बा",
    "[[PLAIN रउआ]] [[PLAIN आजु]] कहाँ जाएब",
    "ई काम [[PLAIN काल्हु]] ले हो जाई",
    "[[PLAIN एहिजा]] बइठीं",
    "[[PLAIN ओहिजा]] केहू नइखे",
    "कइसन बानी [[PLAIN रउआ]]",
    "[[PLAIN तनी]] रुकीं",
], **BHO)
add(F, "contrast", HI, [
    "[[NAME रामलखन]] जी [[PLAIN आजु]] आइल बाड़न",
    "[[NAME सुनीता]] के बेटा दिल्ली में बा",
    "गाना सुनीं [[NAME मनोज तिवारी]] के",
    "[[NAME राजेश]] [[PLAIN हमार]] दोस्त हवे",
    "[[NAME पूजा]] आ [[NAME रिंकी]] बाज़ार गइली",
], **BHO)
add(F, "contrast", HI, [
    "[[NAME अनिल]] कल दिल्ली जा रहा है",
    "[[NAME सीमा]] ने खाना बनाया",
    "[[NAME Ravi]] ke saath gaya tha",
    "[[NAME गीता]] ने कहा कि आज बारिश होगी",
    "kal [[NAME Mohit]] aur [[NAME Priya]] aaye",
])
add(F, "heldout", HI, [
    "[[PLAIN तोहनी]] सभे आईं",
    "[[PLAIN राउर]] बात सही बा",
    "[[PLAIN कहवाँ]] गइल रहलू",
    "[[PLAIN ओइसन]] बात मत करीं",
    "[[PLAIN एइसन]] काम ना करीं",
    "[[NAME भोलानाथ]] [[PLAIN राउर]] दोस्त हवे",
    "[[NAME फुलमतिया]] के बियाह बा",
    "[[NAME बैजनाथ]] जी [[PLAIN कहवाँ]] बाड़न",
], **BHO)
# ---------------------------------------------------------------------------------------------------------------- proper_nouns
F = "proper_nouns"
add(F, "target", HI, [
    "[[NAME Rahul Sharma]] ne call kiya tha",
    "[[NAME Arjun]] kal [[NAME Delhi]] jayega",
    "[[NAME Debashish Banerjee]] ka message aaya",
    "[[NAME Gurpreet Singh]] ne tickets book kiye",
    "[[NAME Mohammed Rafi]] ke gaane sunao",
    "[[NAME Fatima]] aur [[NAME Zainab]] aa rahi hain",
    "[[NAME Joseph D'Souza]] from [[NAME Goa]] ne email kiya",
    "[[NAME Li Wei]] ka flight [[NAME Beijing]] se hai",
    "[[NAME Yuki Tanaka]] [[NAME Tokyo]] mein rehti hai",
    "[[NAME Kim Min-jun]] [[NAME Seoul]] se aaya",
    "[[NAME Hans Müller]] [[NAME Berlin]] se aaye",
    "[[NAME Kwame Mensah]] [[NAME Accra]] se hain",
    "[[NAME John Smith]] from [[NAME New York]] called",
    "[[NAME SBI]] ka loan approve ho gaya",
    "[[NAME Infosys]] mein interview hai",
    "[[NAME AIIMS]] ke doctor ne bola",
    "[[NAME UNESCO]] ne list jaari ki",
    "[[NAME Swiggy]] se order kiya",
    "[[NAME Zomato]] pe offer hai",
    "[[NAME Amazon]] se aaya parcel",
    "[[NAME Nike]] ke shoes lene hain",
    "[[NAME Mumbai]] se [[NAME Pune]] tak gaadi chalegi",
    "[[NAME Ganga]] ke kinare mela lagta hai",
    "[[NAME Kerala]] mein barish hai",
    "[[NAME जयपुर]] में सम्मेलन है",
    "[[NAME Sholay]] dekhi kya",
    "[[NAME Ramayan]] serial aata tha",
])
add(F, "target", TA, [
    "[[NAME செந்தில்]] நாளை [[NAME சென்னை]] போகிறார்",
    "[[NAME மதுரை]] நகரம் பெரியது",
    "[[NAME Karthik]] [[NAME Coimbatore]] la irukkaru",
    "[[NAME Swiggy]] la order panninen",
])
add(F, "contrast", HI, [
    "[[PLAIN abhi]] ruko main aata hoon",
    "bahut [[PLAIN khushi]] hui",
    "[[PLAIN aaj]] mausam achha hai",
    "unhe [[PLAIN asha]] hai ki kaam ho jayega",
    "I ate an [[PLAIN apple]] today",
    "[[PLAIN shell]] ke andar moti hota hai",
    "[[PLAIN आशा]] है कि आप ठीक होंगे",
    "[[PLAIN खुशी]] की बात है",
    "[[PLAIN kal]] milte hain",
])
add(F, "contrast", TA, [
    "இன்று [[PLAIN மழை]] பெய்யும்",
    "[[PLAIN அன்பு]] தான் முக்கியம்",
])
add(F, "heldout", HI, [
    "[[NAME Ingrid Kowalski]] ka email aaya",
    "[[NAME Oluwaseun]] [[NAME Lagos]] se hain",
    "[[NAME Takeshi]] [[NAME Kyoto]] mein rehte hain",
    "[[NAME Debjani]] [[NAME Dibrugarh]] se hain",
    "[[NAME Tanishq]] se ring li",
    "[[NAME Amul]] ka doodh aaya",
    "[[NAME Lenskart]] pe order kiya",
    "[[NAME BARC]] ke scientist ne bataya",
    "[[NAME NHAI]] ne toll badhaya",
    "[[NAME Nairobi]] se [[NAME Reykjavik]] ki flight",
    "[[NAME Nguyen Van An]] ne email bheja",
])
add(F, "heldout", TA, [
    "[[NAME தேன்மொழி]] [[NAME புதுக்கோட்டை]] போகிறார்",
    "[[NAME Thenmozhi]] [[NAME Karaikudi]] la irukkanga",
    "[[NAME UNICEF]] ne report diya",
    "[[NAME Fevicol]] ka ad dekha",
])

# ------------------------------------------------------------------------------------------------------------- product_model
F = "product_model"
add(F, "target", HI, [
    "main [[NAME iPhone]] [[CARDINAL|ID 15]] lene wala hoon",
    "[[NAME Galaxy]] [[CARDINAL|ID S24]] ka price kya hai",
    "[[NAME Dolo]] [[CARDINAL|ID 650]] ki goli li",
    "[[NAME Redmi Note]] [[CARDINAL|ID 13]] [[NAME Pro+]] ka review",
    "[[NAME Airbus]] [[CARDINAL|ID A320neo]] se jayenge",
    "[[NAME OnePlus]] [[CARDINAL|ID 12]] chahiye",
    "[[NAME Pixel]] [[CARDINAL|ID 8]] Pro ka camera achha hai",
    "[[NAME Boeing]] [[CARDINAL|ID 737]] mein seat mili",
    "[[NAME Crocin]] [[CARDINAL|ID 500]] le lijiye",
    "[[NAME Samsung Galaxy]] [[CARDINAL|ID S23]] Ultra",
    "[[NAME Realme]] [[CARDINAL|ID 11]] [[NAME Pro+]] launch hua",
])
add(F, "target", TA, [
    "[[NAME iPhone]] [[CARDINAL|ID 14]] வாங்கினேன்",
    "[[NAME Vivo]] [[CARDINAL|ID Y56]] எவ்வளவு",
    "[[NAME Dolo]] [[CARDINAL|ID 650]] மாத்திரை",
])
add(F, "contrast", HI, [
    "mujhe [[CARDINAL 15]] iPhones chahiye",
    "[[MEASURE 650 mg]] ki goli",
    "[[NAME Dolo]] [[CARDINAL|ID 650]] ki [[CARDINAL 10]] tablets",
    "[[MONEY ₹650]] ka recharge",
    "[[CARDINAL 12]] phones kharab nikle",
    "[[MEASURE 500 mg]] ki dose",
    "[[DATETIME 2015]] mein [[NAME iPhone]] aaya",
])
add(F, "contrast", TA, ["[[CARDINAL 20]] phones vanthuchu"])
add(F, "heldout", HI, [
    "[[NAME Tecno Spark]] [[CARDINAL|ID 10]] ka offer hai",
    "[[NAME Itel]] [[CARDINAL|ID A60]] purana phone hai",
    "[[NAME Micromax]] [[CARDINAL|ID X412]] lena hai",
    "[[NAME Azithral]] [[CARDINAL|ID 500]] li thi",
    "[[NAME Ecosprin]] [[CARDINAL|ID 75]] roz leta hoon",
    "[[NAME Pantop]] [[CARDINAL|ID 40]] subah leta hoon",
])
add(F, "heldout", TA, ["[[NAME Itel]] [[CARDINAL|ID P40]] வாங்கணும்"])

# Convention (prompt v7c): brand / series words are NAME; the model number is CARDINAL when it is digits only (iPhone 15, Dolo 650) and ID when
# letters are glued to digits (S24, A60, A320neo); the suite accepts either leaf (`CARDINAL|ID`) and fails MONEY / MEASURE / PLAIN on it.
# A unit or currency word turns it into a measure or money: `Dolo 650 mg` = NAME + MEASURE 650 mg, `500 rupees` = MONEY. `13 Pro+` = number + NAME word.
# Medicine strengths (new rows, fresh names; the numbers 40 / 500 / 625 are not read as money or a mass):
add(F, "target", HI, [
    "[[NAME Pan]] [[CARDINAL|ID 40]] subah khali pet leni hai",
    "doctor ne [[NAME Calpol]] [[CARDINAL|ID 500]] likhi hai",
    "[[NAME Augmentin]] [[CARDINAL|ID 625]] din mein do baar",
    "raat ko [[NAME Allegra]] [[CARDINAL|ID 120]] le lena",
    "mujhe [[NAME Zerodol]] [[CARDINAL|ID 100]] chahiye",
    "[[NAME Crocin]] [[CARDINAL|ID 650]] ki ek goli kaafi hai",
    "pharmacy se [[NAME Pan]] [[CARDINAL|ID 40]] aur [[NAME Crocin]] [[CARDINAL|ID 500]] mangwao",
])
add(F, "target", TA, [
    "[[NAME Calpol]] [[CARDINAL|ID 500]] மாத்திரை சாப்பிடுங்க",
    "[[NAME Pan]] [[CARDINAL|ID 40]] kaalaila edukkanum",
])
add(F, "contrast", HI, [
    "[[NAME Crocin]] [[MEASURE 500 mg]] ki goli lena",
    "[[NAME Dolo]] [[MEASURE 650 mg]] din mein teen baar",
    "[[NAME Pan]] [[MEASURE 40 mg]] likhi hai",
    "[[NAME Crocin]] ka strip [[MONEY ₹500]] ka nahi hai",
    "[[NAME Calpol]] [[MONEY 500 rupees]] mein mili",
    "[[MONEY ₹500]] ki dawai aur [[CARDINAL 3]] tablets",
])
add(F, "heldout", HI, [
    "[[NAME Shelcal]] [[CARDINAL|ID 500]] roz leni hai",
    "[[NAME Limcee]] [[CARDINAL|ID 500]] chusne wali goli",
    "[[NAME Zifi]] [[CARDINAL|ID 200]] ka course hai",
    "[[NAME Taxim]] [[CARDINAL|ID 200]] injection laga",
    "[[NAME Cetzine]] [[CARDINAL|ID 10]] raat ko lena",
    "[[NAME Dolopar]] [[CARDINAL|ID 650]] bukhar ke liye",
    "[[NAME Zifi]] [[MEASURE 200 mg]] ki goli",
    "[[NAME Limcee]] [[MEASURE 500 mg]] chewable",
])

# ----------------------------------------------------------------------------------------------------------------- homograph_lang
# Words spelled the same in romanised Hindi / Tamil and in English: the key token's language label must be the sentence's reading
# (`{{hi tab}}` = expect_lang hi; a target row also needs the word PLAIN, so `tab` is not expanded to "tablet"). Rows from
# eval/experiments/homograph_audit/proposed_regress_rows.jsonl (58 rows, 29 forms), reviewed: every word_index points at the form.
# Held-out: forms that are rare in train_v7 and not among the targets (mud, lad, nag), a Hindi and an English sentence each; Tamil has none
# (no Tamil / English homograph occurs under 5 times in train_v7: pen, pal, then, tan all do).
F = "homograph_lang"
add(F, "target", HI, [
    "jab tak aap nahi aate {{hi tab}} tak main ruka rahunga",
    "pehle OTP daalo {{hi tab}} aapko refund milega",
    "agar aap kal aao {{hi to}} main bata dunga",
    "paisa kat gaya {{hi to}} mujhe refund chahiye",
    "hum kal wahan {{hi the}} jab payment hua",
    "aap kahan {{hi the}} jab call aaya",
    "mujhe {{hi do}} roti aur ek sabzi chahiye",
    "{{hi main}} kal subah aapko call karunga",
    "paisa mere account {{hi me}} aa gaya",
    "aap {{hi hi}} bata sakte hain ki kya hua",
    "{{hi is}} baar payment fail ho gaya",
    "{{hi are}} bhai ruko zara",
    "ye sahi {{hi he}} ya nahi batao",
    "mera ghar aapke {{hi pass}} hi hai",
    "station yahan se bahut {{hi door}} hai",
    "yeh OTP kisi ko {{hi mat}} batana",
    "bahut saare {{hi log}} line mein khade hain",
    "ek {{hi bar}} aur try kijiye",
    "{{hi us}} din aapko call aaya tha",
    "bachcha abhi {{hi so}} gaya hai",
    "aap ghar {{hi per}} hi rukiye",
    "{{hi bas}} ek minute ruko",
    "mujhe lagta hai kuch {{hi lag}} gaya hai",
])
add(F, "target", TA, [
    "naan {{ta than}} anga poonen",
    "avan en annan {{ta than}} da",
    "{{ta ipo}} neenga enga irukeenga",
    "{{ta ipo}} dhan paartha, bill pay panniten",
    "en {{ta ur}} Madurai pakkathula irukku",
    "intha {{ta man}} romba nalla irukku",
    "{{ta thu}} ennada ithu, romba mosam",
    "unga {{ta per}} enna sir",
    "{{ta en}} veetuku vaanga",
])
add(F, "contrast", HI, [
    "mera samsung {{en tab}} kal se charge nahi ho raha",
    "please send the receipt {{en to}} my email",
    "please share {{en the}} ticket number",
    "{{en do}} not share your password with anyone",
    "{{en main}} gate pe guard se milna",
    "please call {{en me}} after lunch",
    "{{en hi}} sir, your order is on the way",
    "this {{en is}} the final reminder",
    "how {{en are}} you sir, kaise hain",
    "{{en he}} said the parcel will come tomorrow",
    "show your boarding {{en pass}} at the gate",
    "delivery boy ne {{en door}} pe knock kiya",
    "bathroom ka rubber {{en mat}} kharab ho gaya",
    "app ka error {{en log}} bhej dijiye",
    "wo kal raat {{en bar}} mein tha",
    "please give {{en us}} some time",
    "{{en so}} please update your KYC today",
    "charge is ₹50 {{en per}} day",
    "network mein bahut {{en lag}} aa raha hai",
])
add(F, "contrast", TA, [
    "this plan is cheaper {{en than}} the old one",
    "Tata Capital {{en IPO}} next week open aagum",
    "please send {{en ur}} details to the bank",
    "he is a good {{en man}} sir",
    "charge is ₹50 {{en per}} day sir",
    "bus is {{en en}} route to Chennai now",
    "{{en sir}} naan ippo vandhuten",
])
add(F, "heldout", HI, [
    "{{hi mud}} gaya woh aadmi peeche ki taraf",
    "{{hi lad}} pade dono bhai zameen ke liye",
    "khet mein bada saa {{hi nag}} nikla hai",
    "boots pe bahut {{en mud}} lag gaya hai",
    "the {{en lad}} next door plays cricket",
    "my boss is such a {{en nag}} honestly",
])

# ----------------------------------------------------------------------------------------------------------------- unicode_math
# Symbols that must reach the voice as words, and the class of the number they touch. Convention: a vulgar fraction alone is FRACTION, with a
# unit MEASURE (`½ kg`); a glued mixed number (`2½`, `1⅓`) is one token, FRACTION alone, MEASURE with its unit; the fraction slash `3⁄4` is a
# fraction like `3/4`; a superscript unit (`ft²`, `m²`, `cm³`), glued or after a number, and a degree (`101°F`, `37°C`) make a MEASURE. A
# comparison / math sign (`≥ ≤ ≠ ≈ ± ÷ ×`) written SPACED is its own PLAIN token and the numbers around it keep their class; written GLUED to
# the number (`≥18`, `≤₹5,000`, `≠0`, `±2`) sign and number are one whitespace token, and that token carries the number's class (`±2 kg` is
# one MEASURE span of two tokens). A percent (`7%`) is accepted as CARDINAL or MEASURE. Contrasts: the same symbols in non-numeric use
# (arrows, `Nike × Dior`, a tick), and plain scores / dates / money. `says` only where the reading is settled (½ ¼ ¾ ⅔, °C, glued ±2); every target / held-out row
# also has `not_says` = its raw symbols (added by apply_says: a symbol must not reach the voice; ≈ ± × spaced and ⩾ ⩽ ∓ ³ still do in this branch). Held-out: fractions ⅐ ⅑ ⅖ ⅗ ⅘ ⅚, units km² mm³ m³, ℃ ℉, signs ⩾ ⩽ ∓.
F = "unicode_math"
add(F, "target", HI, [
    ("ghar mein [[FRACTION ½]] roti bachi hai", ["आधा"]),
    ("[[FRACTION ¼]] hissa tumhara hai", ["चौथाई"]),
    ("result ka [[FRACTION ¾]] hissa aaya", ["तीन चौथाई"]),
    "[[FRACTION ⅓]] खेत बिक गया",
    ("[[FRACTION ⅔]] log sehmat the", ["तिहाई"]),
    "[[FRACTION ⅛]] हिस्सा बचा है",
    "[[FRACTION ⅜]] हिस्सा नाप लिया",
    "[[FRACTION ⅝]] kaam complete ho gaya",
    "[[FRACTION ⅞]] ground bhar gaya tha",
    "[[FRACTION ⅕]] marks kat gaye",
    "[[FRACTION ⅙]] share milega sabko",
    ("bhaiya [[MEASURE ½ kg]] cheeni dena", ["आधा"]),
    ("[[MEASURE ¼ कप]] दूध डालिए", ["चौथाई"]),
    ("[[MEASURE ¾ litre]] paani chahiye", ["तीन चौथाई"]),
    "ghar mein [[FRACTION 2½]] roti bachi hai",
    "usne [[FRACTION 1⅓]] samosa khaya",
    "aate mein [[MEASURE 2½ kg]] cheeni daalni hai",
    "[[MEASURE 1⅓ cup]] maida lijiye",
    "[[FRACTION 3⁄4]] hissa mil gaya",
    "[[MEASURE 3⁄4 cup]] doodh daalein",
    "[[MEASURE 1200 ft²]] ka flat hai",
    "[[MEASURE 50 m²]] ka plot chahiye",
    "[[MEASURE 10 cm³]] ka injection lagega",
    "[[MEASURE 50m²]] ka kamra hai",
    "bukhar [[MEASURE 101°F]] tak chala gaya",
    ("kamre ka temperature [[MEASURE 37°C]] hai", ["डिग्री"]),
    "bukhar [[MEASURE 101 °F]] hai",
    "उम्र [[PLAIN ≥]] [[CARDINAL 18]] होनी चाहिए",
    "budget [[PLAIN ≤]] [[MONEY ₹5,000]] ka hai",
    "value [[PLAIN ≠]] [[CARDINAL 0]] honi chahiye",
    "growth [[PLAIN ≈]] [[CARDINAL|MEASURE 7%]] raha",
    "farak [[PLAIN ±]] [[MEASURE 2 kg]] ka hai",
    "[[CARDINAL 100]] [[PLAIN ÷]] [[CARDINAL 4]] kitna hota hai",
    "[[CARDINAL 3]] [[PLAIN ×]] [[CARDINAL 4]] kitna hota hai",
    "umar [[CARDINAL ≥18]] saal honi chahiye",
    "kharcha [[MONEY ≤₹5,000]] tak rakho",
    "answer [[CARDINAL ≠0]] hona chahiye",
    ("farak [[MEASURE ±2 kg]] ka rahega", ["प्लस माइनस"]),
])
add(F, "target", TA, [
    "[[MEASURE ½ கப்]] பால் ஊற்றவும்",
    "[[FRACTION 2½]] இட்லி சாப்பிட்டேன்",
    "[[MEASURE 2½ கிலோ]] அரிசி வாங்கினேன்",
    "[[MEASURE 1200 ft²]] வீடு இருக்கு",
    "[[MEASURE 37°C]] வெப்பநிலை இருக்கு",
    "வயது [[PLAIN ≥]] [[CARDINAL 18]] இருக்கணும்",
    "[[CARDINAL 3]] [[PLAIN ×]] [[CARDINAL 4]] எவ்வளவு",
])
add(F, "contrast", HI, [
    "[[NAME Mumbai]] [[PLAIN →]] [[NAME Pune]] ki bus hai",
    "settings [[PLAIN →]] privacy [[PLAIN →]] location par jaiye",
    "[[NAME Nike]] [[PLAIN ×]] [[NAME Dior]] ka naya collab aaya",
    "[[NAME Adidas]] [[PLAIN ×]] [[NAME Gucci]] ki sneakers",
    "[[NAME Delhi]] [[PLAIN →]] [[NAME Jaipur]] [[PLAIN →]] [[NAME Agra]] ka route hai",
    "[[DATETIME 12/05]] ko result aayega",
    "india ne [[SCORE 187/4]] banaye",
    "[[MONEY ₹5,000]] ka recharge kiya",
    "umar [[CARDINAL 18]] saal hai",
    "[[CARDINAL 100]] log aaye aur [[CARDINAL 4]] chale gaye",
])
add(F, "contrast", TA, [
    "[[NAME Chennai]] [[PLAIN →]] [[NAME Madurai]] bus irukku",
    "[[DATETIME 15/08]] அன்று விடுமுறை",
    "[[MONEY ₹250]] கொடுங்க",
])
add(F, "heldout", HI, [
    "[[FRACTION ⅖]] hissa tumhara hai",
    "[[FRACTION ⅗]] खेत बिक गया",
    "[[FRACTION ⅘]] log sehmat the",
    "[[FRACTION ⅚]] kaam ho gaya",
    "[[FRACTION ⅐]] part bacha hai",
    "[[FRACTION ⅑]] hissa mila",
    "[[MEASURE 80 km²]] ka jungle hai",
    "[[MEASURE 300 mm³]] ka sample liya",
    "tank mein [[MEASURE 12 m³]] paani hai",
    "bukhar [[MEASURE 36.6 ℃]] hai",
    "bukhar [[MEASURE 98.6 ℉]] hai",
    "umar [[PLAIN ⩾]] [[CARDINAL 21]] honi chahiye",
    "budget [[PLAIN ⩽]] [[MONEY ₹3,000]] ka hai",
    "farak [[PLAIN ∓]] [[MEASURE 3 kg]] ka hai",
])
add(F, "heldout", TA, [
    "[[MEASURE 36.6 ℃]] வெப்பநிலை",
    "[[FRACTION ⅗]] பங்கு எனக்கு",
])

# --------------------------------------------------------------------------------------------- "previously good" guards (B_s4 reads these right)
# Contrast-only families written after the C2b retrain lost these spans; heldout rows use abbreviations rare in train_v7 (vocab key `abbrevs`).
# Conventions: a dotted abbreviation is a SHORT span (the renderer expands it); `Dr.` before a person is TITLE, but `Dr.` / `St.` / `Mt.` / `Ft.`
# / `Ave.` inside a place or institution name is SHORT (Drive, Saint, Mount, Fort, Avenue) before the NAME words; a 24-hour clock with `hrs` is one
# DATETIME span, read en (lang rule 2); a duration (`2:30 ghante`, `2 hrs`) is MEASURE, and `1:30 hrs lagega` only must not be DATETIME.
# number_lang: lang_rule.py, applied by hand: native script or a native cue word in the span -> native; AM / PM / hrs -> en; else the 2 nearest
# plain words on each side decide (these rows have a clear majority). `[[LEAF@xx ...]]` = leaf + language of the span's first token.
F = "dotted_short"
add(F, "contrast", HI, [
    "Nagpur [[SHORT Jn.]] se train chhutegi",
    "parcel ka [[SHORT Wt.]] 5 kg hai",
    "[[SHORT Vill.]] Rampur ke log aaye the",
    "school [[SHORT Nr.]] bus stand hai",
    "[[SHORT Max.]] speed 80 hai yahan",
    "[[SHORT Min.]] balance rakhna padega",
    "letter [[SHORT Dt.]] 12/05/2024 ka hai",
    "[[SHORT Govt.]] school band hai aaj",
    "[[SHORT Dept.]] ka form bharo",
    "[[SHORT Approx.]] 2 ghante lagenge",
    "order [[SHORT Qty.]] 3 hai",
    "[[SHORT Bal.]] rashi dekh lijiye",
    "[[SHORT Tel.]] number likh dijiye",
    "[[SHORT Ht.]] 5 feet 8 inch hai",
    "[[SHORT Dist.]] Nashik ke kisan aaye",
    "[[SHORT Teh.]] Sadar ka daftar kahan hai",
    "सरकारी [[SHORT Govt.]] स्कूल में छुट्टी है",
    "[[SHORT Vill.]] रामपुर, [[SHORT Teh.]] सदर, [[SHORT Dist.]] मेरठ",
    "[[SHORT Dept.]] के बाबू आज नहीं आए",
])
add(F, "contrast", TA, [
    "[[SHORT Govt.]] பள்ளி மூடியிருக்கு",
    "[[SHORT Dept.]] அலுவலகம் எங்க இருக்கு",
    "[[SHORT Approx.]] 2 மணி நேரம் ஆகும்",
    "[[SHORT Tel.]] எண் குடுங்க",
    "[[SHORT Max.]] வேகம் 80 தான்",
    "[[SHORT Qty.]] 3 இருக்கு",
    "[[SHORT Vill.]] ராமபுரம் [[SHORT Dist.]] சேலம்",
])
add(F, "heldout", HI, [
    "shop ka [[SHORT Addr.]] likh dijiye",
    "[[SHORT Mfg.]] date dekh lijiye",
    "[[SHORT Prop.]] Sharma ji se baat karo",
    "[[SHORT Qtr.]] number 12 mein rehta hoon",
    "[[SHORT Hqrs.]] Delhi mein hai",
    "[[SHORT Cmpd.]] ke andar parking hai",
])
add(F, "heldout", TA, [
    "[[SHORT Addr.]] சொல்லுங்க",
    "[[SHORT Mfg.]] date பாருங்க",
])

F = "title_in_name"
add(F, "contrast", HI, [
    "[[SHORT St.]] [[NAME Xavier's College]] mein admission hai",
    "[[SHORT St.]] [[NAME Stephen's]] ke paas utariye",
    "[[NAME Palm Grove]] [[SHORT Dr.]] pe flat hai",
    "[[NAME Lake View]] [[SHORT Dr.]] ka pata likhiye",
    "[[NAME M G]] [[SHORT St.]] par dukaan hai",
    "[[SHORT Mt.]] [[NAME Abu]] ghoomne gaye the",
    "[[SHORT Mt.]] [[NAME Everest]] ki chadhai mushkil hai",
    "[[SHORT Ft.]] [[NAME William]] mein ghoomna hai",
    "[[SHORT St.]] [[NAME Mary's Church]] ke samne milna",
    "[[TITLE Dr.]] [[NAME Mehta]] se milna hai kal",
    "[[TITLE Dr.]] [[NAME Sharma]] ne dawai likhi",
    "मैं [[SHORT St.]] [[NAME Paul School]] में पढ़ा हूँ",
    "[[TITLE Dr.]] [[NAME Rao]] [[SHORT St.]] [[NAME Joseph College]] mein padhate hain",
])
add(F, "contrast", TA, [
    "[[SHORT St.]] [[NAME Joseph's]] பள்ளி எங்க இருக்கு",
    "[[NAME Green Park]] [[SHORT Dr.]] la veedu irukku",
    "[[TITLE Dr.]] [[NAME Kumar]] வந்தார்",
    "[[SHORT Mt.]] [[NAME Road]] la traffic romba",
    "[[SHORT St.]] [[NAME Thomas Mount]] pakkathula irukku",
])
add(F, "heldout", HI, [
    "[[NAME Park]] [[SHORT Ave.]] pe office hai",
    "[[NAME Sunrise]] [[SHORT Apt.]] ke samne rukna",
    "[[SHORT Blk.]] 4 mein flat hai",
])
add(F, "heldout", TA, [
    "[[NAME Lake]] [[SHORT Ave.]] la veedu irukku",
    "[[SHORT Blk.]] 5 la irukkom",
])

F = "hrs_clock"
add(F, "contrast", HI, [
    "train [[DATETIME@en 16:30 hrs]] par jayegi",
    "[[DATETIME@en 06:50 hrs]] tak report karein",
    "flight [[DATETIME@en 1400 hrs]] ko hai",
    "meeting [[DATETIME@en 09:15 hrs]] se hai",
    "gate [[DATETIME@en 2230 hrs]] tak khula hai",
    "departure [[DATETIME@en 18:45 hrs]] hai",
    "reporting time [[DATETIME@en 0530 hrs]] hai",
    "बस [[DATETIME@en 17:20 hrs]] पर निकलेगी",
    "[[DATETIME@en 11:05 hrs]] pe call karna",
    "[[MEASURE 2:30 ghante]] lagenge pahunchne mein",
    "[[MEASURE 3 ghante]] ka safar hai",
    "[[MEASURE 2 hrs]] ka delay hai",
    "[[MEASURE 24 hrs]] mein refund aayega",
    "repair mein [[!DATETIME 1:30 hrs]] lagega",
])
add(F, "contrast", TA, [
    "[[DATETIME@en 21:10 hrs]] ku bus irukku",
    "ரயில் [[DATETIME@en 16:30 hrs]] க்கு புறப்படும்",
    "[[DATETIME@en 0645 hrs]] ku vanga",
    "[[MEASURE 2 hrs]] aagum",
    "[[MEASURE 2:30 மணி நேரம்]] ஆகும்",
])

F = "number_lang"
add(F, "contrast", HI, [
    "aap [[ORDINAL@hi 20वां]] floor pe aaiye",
    "meri [[ORDINAL@hi 5वीं]] class ka result aaya",
    "please take the [[ORDINAL@en 3rd]] floor lift, aapko wait nahi karna padega",
    "[[ORDINAL@en 2nd]] floor par billing counter hai, please use the lift",
    "The company was founded in [[DATETIME@en 1939]] and still runs today",
    "yeh school [[DATETIME@hi 1939]] mein bana tha",
    "mere dada ka janm [[DATETIME@hi 1939]] mein hua",
    "hamari chuttiyan [[DATETIME|RANGE@hi 9 to 16 Dec]] tak hain",
    "hotel [[DATETIME|RANGE@hi 9 to 16 Dec]] ke liye book kar diya hai",
    "deadline [[DATETIME@hi 05.08.2026]] tak hai",
    "report [[DATETIME@en 05.08.2026]] is the final date, please submit before that",
    "form [[DATETIME 3/8]] tak jama karein",
    "[[DATETIME 3/8]] ko meeting hai",
    "[[DATETIME 3/8]] se chhutti shuru hogi",
    "exam [[DATETIME 3/8]] se pehle result aayega",
])
add(F, "contrast", TA, [
    "[[DATETIME 3/8]] அன்று விடுமுறை",
    "[[ORDINAL@ta 3வது]] மாடியில் இருக்கு",
    "[[DATETIME@ta 1939]] ஆம் ஆண்டு கட்டினாங்க",
    "[[DATETIME@ta 05.08.2026]] அன்று நடக்கும்",
    "The [[ORDINAL@en 2nd]] floor lift is not working, konjam wait pannunga",
    "[[DATETIME@en 05.08.2026]] meeting at the head office, please come",
])

# ---------------------------------------------------------------------------------------------------------------------- control
F = "control"
add(F, "contrast", HI, [
    "[[MONEY ₹500]] ka recharge kiya",
    "[[MONEY Rs. 1,200]] jama hue",
    "[[MONEY ₹45,000]] ki EMI hai",
    "[[MONEY 300 रुपये]] दीजिए",
    "call karein [[PHONE 9876543210]] par",
    "emergency mein [[PHONE 112]] dial karein",
    "mail karein [[EMAIL support@example.com]] par",
    "[[EMAIL care@bank.in]] pe likhiye",
    "[[DATETIME 15 March]] ko aana",
    "[[DATETIME 20 जनवरी]] को छुट्टी है",
    "[[DATETIME 12/08/2024]] tak jama karein",
    "[[DATETIME 5 baje]] milte hain",
    "[[DATETIME 7:30 am]] ki train hai",
    "mere paas [[CARDINAL 3]] bhai hain",
    "[[CARDINAL 25]] students the class mein",
    "[[CARDINAL 120]] log aaye",
    "[[ORDINAL 3rd]] floor par aaiye",
    "[[ORDINAL 1st]] prize mila usko",
    "[[MEASURE 5 kg]] chawal chahiye",
    "[[MEASURE 10 km]] door hai",
    "[[MEASURE 2 लीटर]] पानी पीजिए",
    "[[SCORE 187/4]] ka score hai",
    "OTP [[ID 482915]] hai",
    "gaadi [[ID MH12AB1234]] hai",
    "[[LETTERS CBSE]] ka result aaya",
    "[[LETTERS UPI]] se pay karein",
    "[[RANGE 5 से 7]] दिन लगेंगे",
    "[[PLAIN namaste]] aap kaise hain",
    "[[PLAIN धन्यवाद]] आपका",
    "[[NAME Rahul]] ne bataya",
    "[[NAME सुरेश]] ने कहा",
    "[[TITLE Dr.]] [[NAME Mehta]] se milna hai",
])
add(F, "contrast", TA, [
    "[[MONEY ₹250]] கொடுங்க",
    "[[MONEY 500 ரூபாய்]] ஆச்சு",
    "[[PHONE 9840012345]] ku call pannunga",
    "[[DATETIME 5 மே]] அன்று",
    "[[MEASURE 3 கிலோ]] அரிசி",
    "[[PLAIN வணக்கம்]] எப்படி இருக்கீங்க",
    "[[NAME ரமேஷ்]] வந்தார்",
    "[[CARDINAL 4]] பேர் இருக்கோம்",
])

# ------------------------------------------------------------------------------------------- harder rows (Bhojpuri, dense, colloquial)
# Written after B_s4's first run: the first rows were too easy (Hindi, explicit cue). Same families, same kinds.
F = "count_vs_id"
add(F, "target", HI, [
    "काल्हु मेला में [[CARDINAL 38450]] जाना जुटल रहलन",
    "हमरा गाँव के [[CARDINAL 5200]] आदमी बम्बई कमाए गइल बाड़न",
    "ओह दिन [[CARDINAL 14300]] मेहरारू गंगा नहाए अइली",
    "सुनीं, [[CARDINAL 66990]] लोगन के राशन कार्ड बनल बा",
    "एह बेर [[CARDINAL 9750]] लोग वोट देबे गइलन",
    "कुल [[CARDINAL 27800]] आदमी आइल, [[CARDINAL 3]] गो बस भरल",
    "ठीक बा, [[CARDINAL 8860]] लोगन आ [[MEASURE 3.5 लीटर]] दूध हिसाब में लिख लीं",
    "जी, [[CARDINAL 52310]] जाना आइल रहलन आ [[MEASURE 7 किलो]] मिठाई बँटाइल",
    "गाँव में [[CARDINAL 4700]] मेहरारू बाड़ी, [[CARDINAL 120]] गो स्कूल ना बा",
    "[[CARDINAL 23400]] लोगन के बीच [[MONEY ₹500]] बँटाइल",
    "रउआ जानीं, [[CARDINAL 71200]] जाना ओहिजा रहलन",
    "हम गिनलीं, [[CARDINAL 6350]] आदमी रहे",
], **BHO)
add(F, "target", HI, [
    "भाई आज मेले में [[CARDINAL 45600]] लोग थे और [[MONEY ₹20]] की टिकट थी",
    "bhai sunna, [[CARDINAL 33800]] log aaye the aur [[MEASURE 2 kg]] prasad bata",
    "yaar [[CARDINAL 8200]] log line mein the, [[CARDINAL 5]] counter band the",
    "देखो, [[CARDINAL 19700]] लोगों ने [[MEASURE 2 घंटे]] इंतज़ार किया",
])
add(F, "contrast", HI, [
    "OTP [[ID 5827]] आइल बा, केहू के मत बताईं",
    "आपन टिकट नंबर [[ID 48120]] लिख लीं आ [[MEASURE 2 किलो]] सामान ले लीं",
    "खाता नंबर [[ID 70215]] में [[MONEY ₹500]] डाल दीं",
    "[[DATETIME 1998]] में जनम भइल रहे",
    "बुकिंग [[ID 81234]] आ पिन [[ID 4421]] दूनो नोट कर लीं",
    "pin code [[ID 841226]] ह, [[CARDINAL 4]] गो चिट्ठी भेजीं",
], **BHO)
add(F, "heldout", HI, [
    "बियाह में [[CARDINAL 3400]] बराती आइल रहलन",
    "थाना में [[CARDINAL 5600]] सिपाही के नाम बा",
    "गाँव में [[CARDINAL 2800]] बुजुर्ग पेंशन पावेलन",
    "हमार [[CARDINAL 4100]] गोतिया ओहिजा बसल बाड़न",
    "सुनीं, [[CARDINAL 9300]] पट्टीदार आ [[MEASURE 4 किलो]] मिठाई",
    "[[CARDINAL 7500]] बटोही रोज़ एहि रस्ता से जालन",
], **BHO)

F = "bare_clock"
add(F, "target", HI, [
    "ट्रेन [[DATETIME 2.45 बजे]] आई, तनी जल्दी आईं",
    "भिनसहरे [[DATETIME 4.20]] बजे उठीं",
    "साँझ के [[DATETIME 6.15]] बजे भेंट होई",
    "ठीक [[DATETIME 9.45 बजल]] बा, चलीं",
    "रात के [[DATETIME 10.30]] बजे फोन करीं",
    "बस [[DATETIME 7.40]] बजे छूटी आ [[MONEY ₹120]] लागी",
    "[[DATETIME 11.15]] बजे तक [[CARDINAL 3]] गो काम निपटावे के बा",
    "हम [[DATETIME 5.50]] बजे पहुँचब, [[MEASURE 2 लीटर]] दूध ले आएब",
    "साँझ [[DATETIME 5.35]] बजल, अब चलीं",
    "रात के [[DATETIME 11.10]] बजे [[CARDINAL 4]] गो आदमी आइल",
], **BHO)
add(F, "target", HI, [
    "मीटिंग [[DATETIME 3.25]] बजे है, [[MONEY ₹500]] की फीस लगेगी",
    "सुबह [[DATETIME 6.40]] बजे निकलना, [[MEASURE 5 km]] चलना है",
    "बारात [[DATETIME 8.50 बजे]] आएगी, [[CARDINAL 200]] मेहमान होंगे",
])
add(F, "contrast", HI, [
    "[[MEASURE 2.45 किलो]] चाउर आ [[MEASURE 7 किलो]] आलू चाही",
    "[[MEASURE 6.5 लीटर]] तेल बा",
    "ब्याज दर [[!DATETIME 8.45]] परसेंट बा",
    "[[MONEY ₹9.45]] के सिक्का बा",
    "जी, [[MEASURE 4.15 किलोमीटर]] दूर बा",
    "लम्बाई [[MEASURE 5.30 फुट]] बा",
], **BHO)
add(F, "heldout", HI, [
    "भोरहरे [[DATETIME 4.10]] बजे निकलब",
    "दुपहरिया [[DATETIME 1.25]] बजे खाना बनी",
    "सुबेरे [[DATETIME 6.30]] बजे गाड़ी बा",
    "रतिया [[DATETIME 9.50]] बजे ले आ जाईं",
    "बिहान [[DATETIME 10.40]] बजे पंचायत बा",
    "भिनसार [[DATETIME 5.05]] बजे उठीं आ [[CARDINAL 2]] गो काम करीं",
], **BHO)

F = "mixed_fraction"
add(F, "target", HI, [
    "[[FRACTION 4 1/2]] रोटी खा गइल",
    "ऊ [[FRACTION 2 1/2]] गो लड्डू उठा लिहलस",
    "सुनीं, [[FRACTION 5 1/2]] पराठा बनल बा",
    "हम [[FRACTION 1 1/2]] आम चूस लिहलीं",
    "[[FRACTION 6 1/2]] कुल्हड़ चाय पी गइल",
    "ऊ [[FRACTION 7 1/4]] पूड़ी खइलस",
    "[[FRACTION 8 1/2]] समोसा बाँटल गइल",
    "[[FRACTION 2 1/2]] रोटी आ [[MONEY ₹30]] के सब्जी लिहलीं",
    "[[MEASURE 3 1/2 घंटा]] लागल आ [[MONEY ₹200]] खरचा भइल",
], **BHO)
add(F, "target", HI, [
    "यार [[FRACTION 4 1/2]] रोटी खा गया वो",
    "उसने [[FRACTION 2 1/2]] समोसे खाए और [[MONEY ₹50]] दिए",
    "बस [[FRACTION 6 1/2]] पराठे बने, [[CARDINAL 3]] बचे",
])
add(F, "target", TA, ["[[FRACTION 3 1/2]] வடை சாப்பிட்டான், [[MONEY ₹40]] கொடுத்தான்"])
add(F, "contrast", HI, [
    "[[CARDINAL 3]] रोटी आ [[FRACTION 1/2]] हिस्सा बा",
    "[[CARDINAL 3,]] [[FRACTION 1/2]] बँटाइल",
    "[[SCORE 8/10]] नंबर मिलल",
    "[[DATETIME 3/4 तक]] जमा करीं",
    "[[FRACTION 1/2]] खेत हमार बा",
    "[[FRACTION 1/4]] हिस्सा बँटल",
], **BHO)
add(F, "heldout", HI, [
    "ऊ [[MEASURE 2 1/2 बीघा]] खेत जोतलस",
    "[[MEASURE 3 1/2 कट्ठा]] जमीन बेचाइल",
    "[[MEASURE 4 1/2 बोरी]] गेहूँ कटाइल",
    "हम [[MEASURE 1 1/2 कुंतल]] धान बेचलीं",
    "[[MEASURE 2 1/2 छटाँक]] हरदी चाही",
    "[[MEASURE 5 1/2 दर्जन]] केला आइल",
], **BHO)

# ------------------------------------------------------------------------------------------ spoken-form checks (end to end)
# id -> (says, not_says), matched case-insensitively against the sanitized, planned and rendered output (no transliterator: Roman
# words stay Roman). Only the key span's reading is checked. "Right" = what the plan's right label gives (Hindi style).
_HI_NOT_DIGITS = ["दशमलव", " point ", "/"]
SAYS: dict[str, tuple[list[str], list[str]]] = {
    # mixed_fraction: one mixed fraction, never "three half"
    "mixed_fraction-t01": (["साढ़े तीन"], ["आधा"]), "mixed_fraction-t02": (["डेढ़"], []), "mixed_fraction-t04": (["साढ़े चार"], ["आधा"]),
    "mixed_fraction-t05": (["ढाई कप"], ["/"]), "mixed_fraction-t06": (["साढ़े पाँच"], ["आधा"]), "mixed_fraction-t07": (["सवा छह लीटर"], ["/"]),
    "mixed_fraction-t09": (["साढ़े पाँच"], ["आधा"]), "mixed_fraction-t10": (["साढ़े सात"], ["आधा"]), "mixed_fraction-t11": (["डेढ़ किलो"], []),
    "mixed_fraction-t12": (["ढाई"], ["आधा"]), "mixed_fraction-t14": (["இரண்டரை"], ["அரை அரை"]), "mixed_fraction-t15": (["மூன்றரை"], []),
    "mixed_fraction-t17": (["மூன்றரை"], []), "mixed_fraction-t19": (["நான்கரை"], []),
    "mixed_fraction-h01": (["ढाई दर्जन"], ["/"]), "mixed_fraction-h02": (["सवा तीन"], ["/"]), "mixed_fraction-h04": (["साढ़े चार"], ["/"]),
    "mixed_fraction-h06": (["ढाई चम्मच"], ["/"]), "mixed_fraction-h07": (["இரண்டரை"], ["/"]), "mixed_fraction-h08": (["ஒன்றரை"], ["/"]),
    # count_vs_id: a count is said as a number, a code digit by digit
    "count_vs_id-t01": (["छिहत्तर हज़ार सात सौ उनतीस"], []), "count_vs_id-t02": (["बारह हज़ार चार सौ पचास"], []),
    "count_vs_id-t03": (["अड़तालीस हज़ार"], []), "count_vs_id-t04": (["पैंतीस हज़ार छह सौ"], []), "count_vs_id-t05": (["नौ हज़ार आठ सौ"], []),
    "count_vs_id-t10": (["बावन हज़ार"], []), "count_vs_id-t11": (["पंद्रह हज़ार"], []), "count_vs_id-t12": (["छिहत्तर हज़ार"], []),
    "count_vs_id-t14": (["பன்னிரண்டாயிரம்"], []), "count_vs_id-t15": (["யிர"], []),
    "count_vs_id-c01": ([], ["हज़ार", "सौ"]), "count_vs_id-c03": ([], ["हज़ार", "सौ"]), "count_vs_id-c05": ([], ["हज़ार", "सौ"]),
    "count_vs_id-c07": (["उन्नीस सौ अट्ठानवे"], []), "count_vs_id-c08": (["दो हज़ार चौबीस"], []), "count_vs_id-c13": ([], ["ஆயிரம்", "நூறு"]),
    "count_vs_id-h01": (["हज़ार"], []), "count_vs_id-h02": (["हज़ार"], []), "count_vs_id-h03": (["हज़ार"], []), "count_vs_id-h08": (["हज़ार"], []),
    "count_vs_id-h09": (["யிர"], []), "count_vs_id-h10": (["இருபத்திரண்டாயிரம்"], []),
    # slash_fraction_unit: "chauthai", never "ek chaar"
    "slash_fraction_unit-t01": (["चौथाई"], ["एक चार", "/"]), "slash_fraction_unit-t02": (["तिहाई"], ["दो तीन", "/"]),
    "slash_fraction_unit-t03": (["आधा"], ["/"]), "slash_fraction_unit-t04": (["आधा"], ["/"]), "slash_fraction_unit-t05": (["चौथाई"], ["/"]),
    "slash_fraction_unit-t06": (["आधा"], ["/"]), "slash_fraction_unit-t07": (["तीन चौथाई"], ["/"]), "slash_fraction_unit-t08": (["तिहाई"], ["/"]),
    "slash_fraction_unit-t09": (["दो तिहाई"], ["/"]), "slash_fraction_unit-t10": (["तीन चौथाई"], ["/"]),
    "slash_fraction_unit-t11": (["முக்கால்"], ["/"]), "slash_fraction_unit-t12": (["அரை"], ["/"]), "slash_fraction_unit-t13": (["கால்"], ["/"]),
    "slash_fraction_unit-t14": (["அரை"], ["/"]),
    "slash_fraction_unit-h01": (["आधा"], ["/"]), "slash_fraction_unit-h02": (["चौथाई"], ["/"]), "slash_fraction_unit-h03": (["आधा"], ["/"]),
    "slash_fraction_unit-h04": (["तीन चौथाई"], ["/"]), "slash_fraction_unit-h05": (["चौथाई"], ["/"]), "slash_fraction_unit-h06": (["आधा"], ["/"]),
    "slash_fraction_unit-h07": (["அரை"], ["/"]), "slash_fraction_unit-h08": (["அரை"], ["/"]),
    "slash_fraction_unit-c03": (["मई"], []),
    # bare_clock: a clock, not a decimal
    "bare_clock-t01": (["पौने तीन"], _HI_NOT_DIGITS), "bare_clock-t03": (["सवा छह"], _HI_NOT_DIGITS), "bare_clock-t04": (["साढ़े चार"], _HI_NOT_DIGITS),
    "bare_clock-t06": (["पचास"], _HI_NOT_DIGITS), "bare_clock-t08": (["चालीस"], _HI_NOT_DIGITS), "bare_clock-t09": (["सवा बारह"], _HI_NOT_DIGITS),
    "bare_clock-t11": (["बीस"], _HI_NOT_DIGITS), "bare_clock-t12": (["पौने तीन"], _HI_NOT_DIGITS),
    "bare_clock-t02": ([], _HI_NOT_DIGITS), "bare_clock-t05": ([], _HI_NOT_DIGITS), "bare_clock-t07": ([], _HI_NOT_DIGITS),
    "bare_clock-t10": ([], _HI_NOT_DIGITS), "bare_clock-t13": (["நாற்பத்தைந்து"], ["புள்ளி", " point "]),
    "bare_clock-t14": (["ஐந்தரை"], ["புள்ளி"]), "bare_clock-t15": (["நாற்பத்தைந்து"], ["புள்ளி", " point "]), "bare_clock-t16": ([], [" point "]),
    "bare_clock-c01": (["दशमलव"], []), "bare_clock-c04": (["दशमलव"], []), "bare_clock-c05": (["दशमलव"], []), "bare_clock-c06": (["दशमलव"], []),
    "bare_clock-c07": (["दशमलव"], []), "bare_clock-c09": (["दशमलव"], []), "bare_clock-c10": (["புள்ளி"], []), "bare_clock-c02": (["पैंतालीस पैसे"], []),
    "bare_clock-c08": (["पैंतालीस हज़ार"], []), "bare_clock-c12": ([" point "], []),
    "bare_clock-h01": (["साढ़े चार"], _HI_NOT_DIGITS), "bare_clock-h03": (["बीस"], _HI_NOT_DIGITS), "bare_clock-h04": ([], _HI_NOT_DIGITS), "bare_clock-h02": ([], _HI_NOT_DIGITS),
    "bare_clock-h06": (["பதினைந்து"], ["புள்ளி"]), "bare_clock-h07": (["நாற்பது"], ["புள்ளி"]), "bare_clock-h08": (["பத்து"], ["புள்ளி"]),
    # bho_and: aa is "and": no "to" / "se" range joiner appears
    **{f"bho_and-t{k:02d}": ([], [" to ", " से "]) for k in range(1, 13)},
    **{f"bho_and-h{k:02d}": ([], [" to ", " से "]) for k in range(1, 7)},
    "bho_and-c01": (["से"], []), "bho_and-c05": (["से"], []), "bho_and-c06": (["से"], []), "bho_and-c08": (["से"], []), "bho_and-c03": (["से"], []),
    # product_model: the number is said as the name is said, in English
    "product_model-t01": (["iPhone fifteen"], []), "product_model-t02": (["S twenty four"], []), "product_model-t03": (["Dolo six fifty"], []),
    "product_model-t04": (["Note thirteen"], []), "product_model-t05": (["A three twenty"], []), "product_model-t06": (["OnePlus twelve"], []),
    "product_model-t08": (["seven thirty seven"], []), "product_model-t12": (["iPhone fourteen"], []), "product_model-t14": (["Dolo six fifty"], []),
    "product_model-h01": (["Spark ten"], []), "product_model-h02": (["A sixty"], []),
    "product_model-h06": (["Pantop forty"], []), "product_model-h07": (["P forty"], []),
    "product_model-c01": (["पंद्रह"], []), "product_model-c02": (["छह सौ पचास"], []), "product_model-c03": (["दस tablets"], []),
    "product_model-c04": (["छह सौ पचास"], []), "product_model-c07": (["दो हज़ार पंद्रह"], []),
}

# harder rows
SAYS.update({f"count_vs_id-{k}{n:02d}": (["हज़ार"], []) for k, rng in (("t", range(19, 35)), ("h", range(11, 17))) for n in rng})
SAYS.update({f"count_vs_id-c{n}": ([], ["हज़ार", "सौ"]) for n in (16, 17, 20, 21)})
SAYS.update({f"bare_clock-t{n}": ([], _HI_NOT_DIGITS) for n in range(17, 30)})
SAYS.update({f"bare_clock-h{n:02d}": ([], _HI_NOT_DIGITS) for n in range(10, 16)})
SAYS.update({f"bare_clock-c{n}": (["दशमलव"], []) for n in (13, 15, 17, 18)})
SAYS.update({f"mixed_fraction-t{n}": ([w], ["/"]) for n, w in zip(range(20, 33), ["साढ़े चार", "ढाई", "साढ़े पाँच", "डेढ़", "साढ़े छह", "सवा सात", "साढ़े आठ", "ढाई",
             "साढ़े तीन", "साढ़े चार", "ढाई", "साढ़े छह", "மூன்றரை"])})
SAYS.update({f"mixed_fraction-h{n:02d}": ([w], ["/"]) for n, w in zip(range(9, 15), ["ढाई बीघा", "साढ़े तीन", "साढ़े चार", "डेढ़", "ढाई", "साढ़े पाँच"])})


RAW_SYMBOLS = "½¼¾⅓⅔⅛⅜⅝⅞⅕⅙⅐⅑⅒⅖⅗⅘⅚⁄²³°℃℉≥≤≠≈±÷×⩾⩽∓"


def apply_says():
    for r in ROWS:                                                  # unicode_math: no raw symbol of the key tokens may reach the voice
        if r["family"] == "unicode_math" and r["kind"] != "contrast":
            toks = r["text"].split()
            raw = {c for e in r["expect"] for t in toks[e["i"]:e["j"]] for c in t if c in RAW_SYMBOLS}
            r["not_says"] = sorted(set(r.get("not_says", [])) | raw)
    by_id = {r["id"]: r for r in ROWS}
    for rid, (says, nots) in SAYS.items():
        assert rid in by_id, rid
        if says: by_id[rid]["says"] = list(says)
        if nots: by_id[rid]["not_says"] = list(nots)


OUT = HERE / "cases.jsonl"


# ------------------------------------------------------------------------------------------------------------------ unit_shapes
# 1 Dec, from a user-reported failure ("dimensions 40 x 30 x 20 cm." left unread) and a probe of ~100 measure shapes: every tagger since
# V2 splits these. A number with its unit is ONE MEASURE (dimensions and products too); several ₹ amounts are separate MONEY spans.
F = "unit_shapes"
add(F, "target", HI, [
    ("parcel ka size [[MEASURE 40 x 30 x 20 cm.]]", ["चालीस बाई तीस बाई बीस सेंटीमीटर"]),
    ("box [[MEASURE 20x10x5 cm]] ka hai", ["बीस बाई दस बाई पाँच सेंटीमीटर"]),
    ("kamra [[MEASURE 12 ft x 10 ft]] ka hai", ["बारह बाई दस फ़ीट"]),
    ("table [[MEASURE 120 x 60 cm]] ki hai", ["एक सौ बीस बाई साठ सेंटीमीटर"]),
    ("dawa [[MEASURE 2 x 500 mg]] leni hai", ["दो into पाँच सौ मिलीग्राम"]),
    ("pack [[MEASURE 6 x 1 litre]] ka hai", ["छह into एक लीटर"]),
    ("parcel ka wazan [[MEASURE 220 V]] hai"),
    ("adapter [[MEASURE 45 W]] ka hai"),
    ("charger [[MEASURE 65 W]] ka milega"),
    ("battery [[MEASURE 5000 mAh]] ki hai"),
    ("pipe ki lambai [[MEASURE 5 CM]] hai", ["पाँच सेंटीमीटर"]),
    ("camera [[MEASURE 20 MP]] ka hai"),
    ("height [[MEASURE 5 ft 8 in]] hai", ["पाँच फ़ीट आठ इंच"]),
    ("plot [[MEASURE 1200 sq. ft.]] ka hai", ["वर्ग फ़ुट"]),
    ("motor [[MEASURE 1.5 kW]] ki hai"),
    ("router [[MEASURE 2.4 GHz]] par chal raha hai"),
    ("total [[MONEY ₹2,499]] [[MONEY (₹1,999]] + [[MONEY ₹500]] delivery) hai", ["दो हज़ार चार सौ निन्यानवे रुपये"]),
    ("bill [[MONEY ₹1,200]] + [[MONEY ₹216]] GST hai"),
    # slip probe (1 Dec, eval/experiments/slip_probe/REPORT.md)
    ("time [[MEASURE 1h 30m]] lagega", ["एक घंटे तीस मिनट"]),
    ("delivery mein [[MEASURE 2h45m]] lagenge", ["दो घंटे पैंतालीस मिनट"]),
    ("temperature [[RANGE -5°C to 10°C]] rahega"),
    ("resistor [[MEASURE 50 Ω]] ka hai"),
    ("dose [[MEASURE 5 mg/kg]] hai"),
    ("run [[MEASURE 12.5 km]] [[MEASURE (7.8 mi)]] ka tha"),
])
add(F, "target", TA, [
    ("parcel size [[MEASURE 40 x 30 x 20 cm.]]", ["நாற்பது பை முப்பது பை இருபது சென்டிமீட்டர்"]),
    ("adapter [[MEASURE 45 W]] தான்"),
    ("battery [[MEASURE 5000 mAh]] இருக்கு"),
    ("total [[MONEY ₹2,499]] [[MONEY (₹1,999]] + [[MONEY ₹500]] delivery)"),
])
add(F, "heldout", HI, [                                       # held-out units (heldout_vocab.json "units") in the same shapes
    "plot [[MEASURE 40 x 60 गज]] ka hai",
    "zameen [[MEASURE 2 x 5 बीघा]] hai",
    "recipe mein [[MEASURE 2 x 1 tbsp]] cheeni daalo",
    "godown mein [[MEASURE 3 x 50 क्विंटल]] gehun hai",
    "[[MEASURE 4 x 2 dozen]] ande bheje gaye",
    "plot [[MEASURE 30 x 40 गज]] ka hai",
])
add(F, "contrast", HI, [
    "flat [[CARDINAL 3]] [[LETTERS BHK]] ka hai",
    "salary [[MONEY 12 LPA]] hai",
    "[[CARDINAL 2]] tablets lene hain",
    "match [[MEASURE 16.3 overs]] tak chala",
    "[[MONEY ₹500]] aur [[MONEY ₹200]] dono bhej diye",
    "support [[SCORE 24x7]] milta hai",
    "lambai [[MEASURE 5 cm.]]",
    ("version [[ID v2.3.1]] aaya hai", ["version two point three point one"], ["version version"]),
    "[[MONEY ₹2,499]] total hai",
])
add(F, "contrast", TA, [
    "[[CARDINAL 2]] tablets சாப்பிடுங்க",
    "[[MONEY ₹500]] மற்றும் [[MONEY ₹200]] அனுப்பியாச்சு",
])


# ------------------------------------------------------------------------------------------------------------------ spoken_lang
# The plain-word lang is the language the word is SPOKEN in (2 Dec convention, dataset_generation/data/final_v7/spoken_lang.py): an
# Indian word in Latin letters is hi / ta even inside an English sentence ("2 Paneer Tikka and 1 Butter Naan"), so it is transliterated
# and the voice says it the Indian way. Target: Indian words (food, culture, address) in English and code-mixed replies. Contrast:
# English words stay en in Hinglish / Tanglish and in English. Held-out: Indian words absent from the relabelling prompt's examples
# (heldout_vocab.json `indian_words`). `paise` inside an amount is a MONEY span (the renderer's reading), not tested here.
F = "spoken_lang"
add(F, "target", HI, [
    "Priyanka and Arjun ordered 2 {{hi Paneer}} {{hi Tikka}} and 1 Butter {{hi Naan}} from Swiggy",
    "Your order of 3 {{hi naan}} and 1 {{hi paneer}} butter {{hi masala}} will arrive in 25 minutes",
    "We wish you a very happy {{hi Diwali}} and a prosperous new year",
    "Please pay the traffic {{hi challan}} before the due date",
    "The {{hi biryani}} and {{hi raita}} combo is out of stock today",
    "Your {{hi chai}} and {{hi samosa}} will be ready in 5 minutes",
    "Thank you {{hi ji}} for your patience",
    "The {{hi puja}} items will be delivered before the function",
    "Add one plate of {{hi dal}} {{hi makhani}} with two {{hi roti}}",
])
add(F, "target", TA, [
    "Your order of 2 {{ta dosa}} and 1 {{ta idli}} is out for delivery",
    "Happy {{ta Pongal}} to you and your family",
    "The {{ta sambar}} {{ta vadai}} combo is ready",
    "Thank you {{ta anna}} for the quick payment",
    "Ungaloda order la 2 butter {{ta naan}} irukku, delivery sikiram varum",
])
add(F, "contrast", HI, [
    "aapka {{en bill}} generate ho gaya hai",
    "apna {{en order}} {{en number}} check kar lijiye",
    "{{en delivery}} kal tak ho jayegi",
    "please {{en confirm}} kar dijiye",
    "Your {{en order}} will arrive in 25 minutes",
    "The {{en butter}} chicken is out of stock",
    "Please share your {{en ticket}} {{en number}}",
    "{{en payment}} fail ho gaya, dobara try kijiye",
])
add(F, "contrast", TA, [
    "unga {{en bill}} ready aagiduchu",
    "{{en delivery}} naalaikku varum",
    "Your {{en ticket}} is confirmed sir",
    "unga {{en payment}} success aagiduchu",
])
add(F, "heldout", HI, [
    "Your order of {{hi rajma}} chawal and 2 {{hi jalebi}} is on the way",
    "The {{hi thali}} comes with {{hi kheer}} as dessert",
    "Two plates of {{hi chole}} {{hi bhature}} have been packed",
    "Please carry your {{hi dupatta}} for the temple visit",
])
add(F, "heldout", TA, [
    "Your order of {{ta kozhukattai}} and {{ta athirasam}} is on the way",
    "Two glasses of {{ta panakam}} have been packed",
    "The {{ta kuzhambu}} is extra spicy today",
    "Fresh {{ta nungu}} is available only this week sir",
])
# more rows (2 Dec, overnight): targets use words the C5 data teaches, held-out words occur in 0 training rows (hits.py over C7n's files)
add(F, "target", HI, [
    "Your {{hi gurudwara}} visit is confirmed for Sunday morning",
    "We have added extra {{hi ghee}} to your {{hi paratha}} as requested",
    "The {{hi kurta}} and {{hi lehenga}} will be delivered by Friday",
    "Sorry {{hi bhaiya}}, the {{hi kulfi}} is out of stock",
    "Your {{hi aadhaar}} update request has been received",
    "Please collect your {{hi tiffin}} from the reception",
    "One {{hi lassi}} and two {{hi samosa}} cost 120 rupees",
    "Order mein 2 {{hi paneer}} {{hi paratha}} aur ek coke hai",
])
add(F, "target", TA, [
    "Your {{ta appam}} and {{ta payasam}} order is ready for pickup",
    "Sorry {{ta akka}}, the {{ta parotta}} will take ten more minutes",
    "The {{ta kovil}} festival parking opens at 6 pm",
    "Please draw the {{ta kolam}} design before the inspection",
    "Unga order la 3 {{ta idli}} and 1 {{ta vadai}} irukku",
])
add(F, "contrast", HI, [
    "Your {{en refund}} for the {{en combo}} has been processed",
    "Add one {{en cheese}} {{en pizza}} to the order",
    "The {{en delivery}} {{en partner}} is waiting at the gate",
])
add(F, "contrast", TA, [
    "Your {{en coupon}} has been applied to the {{en bill}}",
    "unga {{en refund}} process aagiduchu",
])
add(F, "heldout", HI, [
    "Your {{hi malpua}} and {{hi rabri}} will be delivered by 8 pm",
    "Two boxes of {{hi ghevar}} have been dispatched",
    "The {{hi thepla}} and {{hi dhokla}} combo is today's special",
    "One plate of {{hi litti}} {{hi chokha}} has been added to your cart",
    "Fresh {{hi imarti}} and {{hi gajak}} are back in stock",
])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-train", metavar="PATH", help="print, per held-out word, how many rows of this train jsonl contain it (must be < 5)")
    a = ap.parse_args(argv)
    if a.check_train:
        from tagger.tests.regress import run
        hits = run.train_hits(a.check_train, run.load_vocab())
        bad = {w: n for ws in hits.values() for w, n in ws.items() if n >= run.MAX_TRAIN_HITS}
        for k, ws in hits.items():
            print(k + ": " + ", ".join(f"{w} {n}" for w, n in ws.items()))
        print(f"TOO COMMON (>= {run.MAX_TRAIN_HITS}): {bad or 'none'}")
        raise SystemExit(1 if bad else 0)
    apply_says()
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))
    with OUT.open("w", encoding="utf-8") as f:
        for r in ROWS:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{len(ROWS)} rows -> {OUT}")


if __name__ == "__main__":
    main()
