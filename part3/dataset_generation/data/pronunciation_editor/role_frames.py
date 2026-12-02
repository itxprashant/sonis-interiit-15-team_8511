"""Two orders per construction. p is the intended field, q the distractor.

These are authored mechanical examples, not human naturalness judgments.
Quoted role labels are deliberately fixed across languages' training and dev
families; both roles occur exactly once in either order.
"""

ROLES = {"en": ("reference code", "item count"), "hi": ("पहचान कोड", "कुल गिनती"),
         "ta": ("அடையாளக் குறியீடு", "மொத்த எண்ணிக்கை")}
VALUE = {"en": "The recorded value is {x}.", "hi": "दर्ज मान {x} है।", "ta": "பதிவு செய்யப்பட்ட மதிப்பு {x}."}
TRAIN = ("assignment", "occupancy", "correction", "permission", "attribution", "handover")
DEV = ("route", "ordinal_reference", "exception", "counterfactual", "mark_key", "column_lookup")

# First rendering mentions the positive role first; the second reverses it.
FRAMES = {
    "assignment": {
        "en": ("Enter the value under {p}; ignore the heading {q}.", "Ignore the heading {q}; enter the value under {p}."),
        "hi": ("मान {p} में लिखें; {q} शीर्षक को अनदेखा करें।", "{q} शीर्षक को अनदेखा करें; मान {p} में लिखें।"),
        "ta": ("மதிப்பை {p} புலத்தில் எழுதவும்; {q} தலைப்பைப் புறக்கணிக்கவும்.", "{q} தலைப்பைப் புறக்கணிக்கவும்; மதிப்பை {p} புலத்தில் எழுதவும்.")},
    "occupancy": {
        "en": ("The field {p} contains the value; {q} is empty.", "The field {q} is empty; {p} contains the value."),
        "hi": ("{p} वाले खाने में मान भरा है; {q} वाला खाना खाली है।", "{q} वाला खाना खाली है; {p} वाले खाने में मान भरा है।"),
        "ta": ("{p} புலத்தில் மதிப்பு உள்ளது; {q} புலம் காலியாக உள்ளது.", "{q} புலம் காலியாக உள்ளது; {p} புலத்தில் மதிப்பு உள்ளது.")},
    "correction": {
        "en": ("The corrected heading is {p}; the draft wrongly said {q}.", "The draft wrongly said {q}; the corrected heading is {p}."),
        "hi": ("सही किया गया शीर्षक {p} है; मसौदे में गलती से {q} लिखा था।", "मसौदे में गलती से {q} लिखा था; सही किया गया शीर्षक {p} है।"),
        "ta": ("திருத்தப்பட்ட தலைப்பு {p}; வரைவில் தவறாக {q} என்று இருந்தது.", "வரைவில் தவறாக {q} என்று இருந்தது; திருத்தப்பட்ட தலைப்பு {p}.")},
    "permission": {
        "en": ("Use is authorized under {p} and forbidden under {q}.", "Use is forbidden under {q} and authorized under {p}."),
        "hi": ("{p} के लिए उपयोग की अनुमति है और {q} के लिए मनाही है।", "{q} के लिए उपयोग की मनाही है और {p} के लिए अनुमति है।"),
        "ta": ("{p} புலத்தில் பயன்படுத்த அனுமதி உண்டு; {q} புலத்தில் பயன்படுத்தத் தடை உள்ளது.", "{q} புலத்தில் பயன்படுத்தத் தடை உள்ளது; {p} புலத்தில் பயன்படுத்த அனுமதி உண்டு.")},
    "attribution": {
        "en": ("The signed record names {p}; an unverified rumor names {q}. Trust the signed record.", "An unverified rumor names {q}; the signed record names {p}. Trust the signed record."),
        "hi": ("हस्ताक्षरित अभिलेख में {p} है; अपुष्ट खबर में {q} है। हस्ताक्षरित अभिलेख मानें।", "अपुष्ट खबर में {q} है; हस्ताक्षरित अभिलेख में {p} है। हस्ताक्षरित अभिलेख मानें।"),
        "ta": ("கையொப்பமிட்ட பதிவில் {p} உள்ளது; உறுதியாகாத தகவலில் {q} உள்ளது. கையொப்பமிட்ட பதிவை ஏற்கவும்.", "உறுதியாகாத தகவலில் {q} உள்ளது; கையொப்பமிட்ட பதிவில் {p} உள்ளது. கையொப்பமிட்ட பதிவை ஏற்கவும்.")},
    "handover": {
        "en": ("The incoming team now uses {p}; the outgoing team used {q}. Use the current team's reading.", "The outgoing team used {q}; the incoming team now uses {p}. Use the current team's reading."),
        "hi": ("नई टीम अब {p} मानती है; पुरानी टीम {q} मानती थी। वर्तमान टीम का अर्थ लें।", "पुरानी टीम {q} मानती थी; नई टीम अब {p} मानती है। वर्तमान टीम का अर्थ लें।"),
        "ta": ("புதிய குழு இப்போது {p} எனக் குறிப்பிடுகிறது; முந்தைய குழு {q} எனக் குறிப்பிட்டது. தற்போதைய குழுவின் பொருளை எடுத்துக்கொள்ளவும்.", "முந்தைய குழு {q} எனக் குறிப்பிட்டது; புதிய குழு இப்போது {p} எனக் குறிப்பிடுகிறது. தற்போதைய குழுவின் பொருளை எடுத்துக்கொள்ளவும்.")},
    "route": {
        "en": ("The entry arrived at {p} from {q}. Read it under its destination.", "The entry left {q} for {p}. Read it under its destination."),
        "hi": ("प्रविष्टि {p} में पहुँची; वह {q} से आई थी। गंतव्य के अनुसार पढ़ें।", "प्रविष्टि {q} से निकलकर {p} में पहुँची। गंतव्य के अनुसार पढ़ें।"),
        "ta": ("பதிவு {p} புலத்தை அடைந்தது; அது {q} புலத்திலிருந்து வந்தது. சென்றடைந்த புலத்தின்படி படிக்கவும்.", "பதிவு {q} புலத்திலிருந்து {p} புலத்தை அடைந்தது. சென்றடைந்த புலத்தின்படி படிக்கவும்.")},
    "ordinal_reference": {
        "en": ("The headings in order are {p} and {q}. The value belongs under the former.", "The headings in order are {q} and {p}. The value belongs under the latter."),
        "hi": ("क्रम से शीर्षक {p} और {q} हैं। मान पहले शीर्षक का है।", "क्रम से शीर्षक {q} और {p} हैं। मान दूसरे शीर्षक का है।"),
        "ta": ("வரிசையாக உள்ள தலைப்புகள் {p} மற்றும் {q}. மதிப்பு முதல் தலைப்புக்குரியது.", "வரிசையாக உள்ள தலைப்புகள் {q} மற்றும் {p}. மதிப்பு இரண்டாவது தலைப்புக்குரியது.")},
    "exception": {
        "en": ("Of the headings {p} and {q}, only the latter is excluded. Use the remaining heading.", "Of the headings {q} and {p}, only the former is excluded. Use the remaining heading."),
        "hi": ("{p} और {q} में से केवल दूसरा शीर्षक बाहर है। बचा हुआ शीर्षक लें।", "{q} और {p} में से केवल पहला शीर्षक बाहर है। बचा हुआ शीर्षक लें।"),
        "ta": ("{p} மற்றும் {q} ஆகிய தலைப்புகளில் இரண்டாவது மட்டுமே விலக்கப்பட்டுள்ளது. மீதமுள்ள தலைப்பைப் பயன்படுத்தவும்.", "{q} மற்றும் {p} ஆகிய தலைப்புகளில் முதல் தலைப்பு மட்டுமே விலக்கப்பட்டுள்ளது. மீதமுள்ள தலைப்பைப் பயன்படுத்தவும்.")},
    "counterfactual": {
        "en": ("In reality the field is {p}; if the form were different it would be {q}.", "If the form were different the field would be {q}; in reality it is {p}."),
        "hi": ("वास्तव में खाना {p} है; अगर फ़ॉर्म अलग होता तो यह {q} होता।", "अगर फ़ॉर्म अलग होता तो खाना {q} होता; वास्तव में यह {p} है।"),
        "ta": ("உண்மையில் புலம் {p}; படிவம் வேறாக இருந்திருந்தால் அது {q} ஆக இருந்திருக்கும்.", "படிவம் வேறாக இருந்திருந்தால் புலம் {q} ஆக இருந்திருக்கும்; உண்மையில் அது {p}.")},
    "mark_key": {
        "en": ("Labels: {p} has a star, {q} has a circle. The value belongs to the starred label.", "Labels: {q} has a circle, {p} has a star. The value belongs to the starred label."),
        "hi": ("चिह्न: {p} पर तारा है और {q} पर गोला है। मान तारे वाले शीर्षक का है।", "चिह्न: {q} पर गोला है और {p} पर तारा है। मान तारे वाले शीर्षक का है।"),
        "ta": ("குறிகள்: {p} அருகே நட்சத்திரம் உள்ளது; {q} அருகே வட்டம் உள்ளது. நட்சத்திரமிட்ட தலைப்புக்கே மதிப்பு உரியது.", "குறிகள்: {q} அருகே வட்டம் உள்ளது; {p} அருகே நட்சத்திரம் உள்ளது. நட்சத்திரமிட்ட தலைப்புக்கே மதிப்பு உரியது.")},
    "column_lookup": {
        "en": ("Left column: {p}; right column: {q}. The value was read from the left column.", "Right column: {q}; left column: {p}. The value was read from the left column."),
        "hi": ("बायाँ स्तंभ: {p}; दायाँ स्तंभ: {q}। मान बाएँ स्तंभ से लिया गया है।", "दायाँ स्तंभ: {q}; बायाँ स्तंभ: {p}। मान बाएँ स्तंभ से लिया गया है।"),
        "ta": ("இடது நிரல்: {p}; வலது நிரல்: {q}. மதிப்பு இடது நிரலிலிருந்து எடுக்கப்பட்டது.", "வலது நிரல்: {q}; இடது நிரல்: {p}. மதிப்பு இடது நிரலிலிருந்து எடுக்கப்பட்டது.")},
}
