import contextlib
import io

with contextlib.redirect_stdout(io.StringIO()):
    from eval.scoring.p3_score import fact_said
T = [
 ({"type":"amount","v":4500,"scale":None}, "आज ही चार हजार पांच सो रुपे जमा कर दीजिये", True),
 ({"type":"id","s":"482913"}, "उस लिंक पर क्लिक करके OTAB482913 डालिये।", True),
 ({"type":"date","d":20,"mo":3,"y":None}, "will be credited by 20th March.", True),
 ({"type":"date","d":5,"mo":11,"y":2026}, "डू डेट 5 नवेंबर 2026 है।", True),
 ({"type":"amount","v":3.5,"scale":"lakh"}, "आपकी पोलिची का कोवर 3.5 लाक रुपीज है।", True),
 ({"type":"amount","v":2.5,"scale":"crore"}, "आपका टोटल बिल 2.5 क्रॉर रुपीज है", True),
 ({"type":"time","h":4,"m":30}, "आपकी ट्रेन साड़े चार बजे निकलेगी", True),
 ({"type":"id","s":"4521873690"}, "पन फोर फाइव टू वन एट सेवन थी सिक्स नाइन जेरू है", True),
 ({"type":"amount","v":1250,"scale":None}, "में कोर्स और डेसर्ट एक हजार दोसो पचास रुपे का है।", True),
 ({"type":"id","s":"41342082"}, "आपका application number for 1342082 है", True),
 ({"type":"date","d":15,"mo":1,"y":2025}, "आपके पेत का वैक्सिनेशन 15th जैनुरी 2025 को है।", True),
 ({"type":"id","s":"6963207685"}, "मोबाइल नमबर 696-32076 एट फिव जुड़ा है।", True),
 ({"type":"date","d":25,"mo":6,"y":2026}, "appointment 25th Jan 2026 को 7 बजे है", False),
 ({"type":"id","s":"8204417765"}, "परे 204417765 12 दिसेंबर", False),
 ({"type":"time","h":6,"m":30}, "बारह दिसंबर को साड़े चह बजे किराया", True),
 ({"type":"date","d":3,"mo":3,"y":2025}, "वैक्सिनेशन थर्ड मार्च 2025 को है।", True),
 ({"type":"amount","v":2450,"scale":None}, "के साथ 2450 रुपे", True),
 ({"type":"time","h":16,"m":30}, "train 4:30 PM", True),
 ({"type":"amount","v":4500,"scale":None}, "நான்கு ஆயிரம் ஐந்து நூறு ரூபாய்", True),
 ({"type":"amount","v":4500,"scale":None}, "आज ही चार हजार रुपे जमा कर दीजिये", False),
 ({"type":"id","s":"482913"}, "OTP 482 931 डालिये", False),
 ({"type":"date","d":15,"mo":8,"y":None}, "receipt जब अग टाका जे जी", False),
 ({"type":"time","h":4,"m":30}, "four thirty", True),
 ({"type":"time","h":9,"m":15}, "सवा नौ बजे", True),
 ({"type":"pct","v":7.25}, "सवा सात प्रतिशत", True),
]
ok = 0
for f, t, want in T:
    got = fact_said(f, t); ok += got == want
    if got != want: print("MISMATCH", f, t, got)
print(ok, "/", len(T))
T2 = [({"type":"time","h":6,"m":0,"ap":"pm"}, "आज six P M तक", True),
      ({"type":"time","h":22,"m":15}, "log in हुए हैं twenty two fifteen पे", True),
      ({"type":"time","h":17,"m":5}, "से seventeen oh five पे निकलेगी", True),
      ({"type":"time","h":9,"m":0}, "boarding nine o'clock पे", True),
      ({"type":"time","h":16,"m":0}, "at sixteen hundred", True),
      ({"type":"time","h":21,"m":30}, "twenty one thirty पे", True),
      ({"type":"time","h":11,"m":30,"ap":"pm"}, "eleven thirty P M के बाद", True),
      ({"type":"time","h":7,"m":5}, "seven oh five तक", True),
      ({"type":"time","h":23,"m":47}, "zero two twenty three forty seven अगर", True),
      ({"type":"date","d":22,"mo":3,"y":2027}, "exam twenty second March twenty twenty seven को", True),
      ({"type":"num","n":2.5}, "weight two point five kg", True),
      ({"type":"time","h":6,"m":30}, "six P M", False),
      ({"type":"time","h":4,"m":30}, "चार बजे", False)]
ok2 = 0
for f, t, want in T2:
    got = fact_said(f, t); ok2 += got == want
    if got != want: print("MISMATCH2", f, t, got)
print(ok2, "/", len(T2))

# ---- Tamil: real ASR transcripts and renderer output of eval v2 run v1 (ported from PR #5, e6dddfd)
# Tamil (eval v2 run v1, real ASR transcripts and renderer output): English number words in Tamil script, glued case
# suffixes, spelling variants, spaced tens. Negatives: the false matches found while building this.
T3 = [({"type":"amount","v":24000,"scale":None}, "பிரீமியம் இருபத்தி நான்காயிரம் ரூபாய் நவம்பர் ஒன்று", True),
      ({"type":"amount","v":22500,"scale":None}, "டுயிஷன் ஃபீ இருபத்தி ரெண்டாயிரத்து ஐந்நூறு ரூபாய்", True),
      ({"type":"amount","v":53000,"scale":None}, "ஐம்பத்து மூன்றாயிரம் அந்த", True),
      ({"type":"amount","v":1200,"scale":None}, "மெயின்டனன்ஸ் ஆயிரத்து இருந்நூறு ரூபாய்", True),
      ({"type":"amount","v":5000,"scale":None}, "போன் வாங்க ஐந்தாயிரம்குள்ளே ஒரு பெஸ்ட் போன்", True),
      ({"type":"date","d":20,"mo":12,"y":2025}, "டிசம்பர் இருபது இரண்டாயிரத்து இருபத்தைந்துக்கு புக்கிங்", True),
      ({"type":"amount","v":22000,"scale":None}, "டிசம்பர் இருபது இரண்டாயிரத்து இருபத்தைந்துக்கு", False),
      ({"type":"time","h":18,"m":45}, "போர்டிங் எயிட்டீன் ஃபோர்ட்டிஃபைவ் க்குத் தொடங்கும்", True),   # glued English
      ({"type":"time","h":4,"m":30,"ap":"pm"}, "रिक्वेस्ट फोरथर्टी पी एम पर हुई थी", True),
      ({"type":"time","h":5,"m":45,"ap":"pm"}, "कल फाइव फोर्टीफाइव पी एम का है", True),
      ({"type":"date","d":10,"mo":1,"y":None}, "ஜனவரி பத்துக்குப் பிறகு கேன்சல்", True),
      ({"type":"date","d":31,"mo":12,"y":2026}, "டிசம்பர் முப்பத்தொன்னு இரண்டாயிரத்து இருபத்தாறு", True),
      ({"type":"time","h":11,"m":0,"ap":"am"}, "வெரிஃபிகேஷன் கால் இலவன் ஏ எம்க்கு வரும்", True),
      ({"type":"pct","v":24.0}, "ரேட் டுவெண்ட்டி ஃபோர் பர்சன்ட்", True),
      ({"type":"pct","v":8.5}, "ரேட் எய்ட் பாயிண்ட் ஃபைவ் பர்சன்ட் பேலன்ஸ்", True),
      ({"type":"amount","v":5001,"scale":None}, "ஐந்தாயிரம்குள்ளே ஒரு பெஸ்ட் போன்", False),
      ({"type":"time","h":19,"m":40,"ap":"pm"}, "கேட் ட்வென்டி டூ செவன் ஃபோர்ட்டி பிஎம்க்கு ரிப்போர்ட் பண்ணுங்க", True),
      ({"type":"time","h":11,"m":0,"ap":"am"}, "செக் அவுட் டிசம்பர் பதினான்கு காலை இலவன் ஏ எம்", True),
      ({"type":"time","h":11,"m":0}, "ராஜேஷ் பதினொரு மணிக்கு வருவார்.", True),
      ({"type":"time","h":12,"m":17}, "இரவு பன்னிரெண்டு மணி பதினேழு நிமிடம் எக்", True),
      ({"type":"time","h":3,"m":22}, "மூன்று மணி இருபத்தி ரெண்டு நிமிடம் இப்படி", True),
      ({"type":"time","h":10,"m":54}, "பத்து மணி ஐம்பத்து நான்கு நிமிடம் ரொம்ப", True),
      ({"type":"time","h":7,"m":0,"ap":"am"}, "காலையில் செவன் ஏஎம்குள்ள லாப்க்கு வந்துடுங்க", True),
      ({"type":"date","d":15,"mo":11,"y":None}, "நவம்பர் பதினைந்துக்குள் செலுத்தவும்.", True),
      ({"type":"date","d":10,"mo":1,"y":None}, "ஜனவரி பத்துக்கு பிறகு cancel", True),
      ({"type":"date","d":5,"mo":10,"y":None}, "ஃபிஃப்த் அக்டோபர் ரேட் எய்ட் பாயிண்ட் ஃபைவ்", True),
      ({"type":"num","n":3}, "platform மூன்றுல வரும்", True),
      ({"type":"num","n":24}, "web check-in இருபத்துநான்கு மணி நேரம் முன்னாடி", True),
      ({"type":"num","n":2014}, "இரண்டாயிரத்துப் பதினான்கை தொடர்ந்து", True),
      ({"type":"amount","v":12450,"scale":None}, "இப்போது பன்னிரெண்டாயிரத்து நானூற்றி ஐம்பது ரூபாய் பேலன்ஸ்", True),
      ({"type":"amount","v":350,"scale":None}, "முன்னூற்று ஐம்பது ரூபாய் ரீசார்ஜ்", True),
      ({"type":"amount","v":38250,"scale":None}, "தேர்ட்டி எய்ட் தௌசண்ட் டூ ஹண்ட்ரட் ஃபிஃப்டி ருபீஸ்", True),
      ({"type":"amount","v":32,"scale":"lakh"}, "பேலன்ஸ் தேர்ட்டி டூ லேக் ருபீஸ் ஆட்டோ", True),
      ({"type":"time","h":9,"m":0,"ap":"am"}, "நாளை நைன் ஏ எம் முதல் டூ பி எம் வரை", True),
      ({"type":"time","h":14,"m":0,"ap":"pm"}, "நாளை நைன் ஏ எம் முதல் டூ பி எம் வரை", True),
      ({"type":"time","h":13,"m":0,"ap":"pm"}, "டெலிவரி ஸ்லாட் தி நேம் டு ஒன் பி எம் ஓகேவா", True),
      ({"type":"time","h":2,"m":0}, "டெலிவரி ஸ்லாட் தி நேம் டு ஒன் பி எம் ஓகேவா", False),   # டு = "to", not two
      ({"type":"num","n":5000}, "ப்ரோ மோட்டோ எச் ஃபிஃப்டி ஆண்ட்ராய்ட் சிக்ஸ்டீன் அப்டேட்", False),
      ({"type":"num","n":8}, "2014-ஐத் தொடர்ந்து 2nd முறை", False),
      ({"type":"num","n":24}, "இருபத்து நான்கு மணி நேரம்", True),
      ({"type":"time","h":4,"m":0}, "இருபத்துநான்கு மணி நேரம்", False),
      ({"type":"num","n":14}, "போர்டிங் பாஸ் ரெடி", False),
      ({"type":"time","h":11,"m":0}, "ராஜேஷ் எலெவன் ஓ க்ளாக்கு வருவார்", True),
      ({"type":"time","h":5,"m":0}, "அன்று ஃபைவ் ஓ கிளாக் மணிக்கு ஸ்டார்ட்", True),
      ({"type":"time","h":23,"m":0,"ap":"pm"}, "ரெஸ்டாரண்ட் எலெவன் பிஎம்முக்கு மூடப்பட்டுவிட்டது", True),
      ({"type":"time","h":18,"m":0,"ap":"pm"}, "சாயந்திரம் சிக்ஸ் பிஎம்க்குள்ளே வரும்", True)]
ok3 = 0
for f, t, want in T3:
    got = bool(fact_said(f, t)); ok3 += got == want
    if got != want: print("MISMATCH3", f, t, got)
print(ok3, "/", len(T3))

# ---- audit 2026-11-06: scale compounding, IDs read as cardinals, Tamil ordinal days and thousands the renderer never writes
T4 = [({"type":"amount","v":500,"scale":"crore"}, "पाँच सौ करोड़ रुपये", True),
      ({"type":"amount","v":250,"scale":"crore"}, "दो सौ पचास करोड़ रुपये", True),
      ({"type":"amount","v":1986,"scale":"crore"}, "एक हज़ार नौ सौ छियासी करोड़ रुपये", True),
      ({"type":"amount","v":150,"scale":"lakh"}, "एक सौ पचास लाख रुपये", True),
      ({"type":"amount","v":100,"scale":"crore"}, "एक सौ करोड़ रुपये", True),
      ({"type":"amount","v":5000000000,"scale":None}, "five hundred crore rupees", True),
      ({"type":"amount","v":10000000,"scale":None}, "five hundred crore rupees", False),
      ({"type":"amount","v":15000000,"scale":None}, "one crore fifty lakh rupees", True),
      ({"type":"amount","v":5000000,"scale":None}, "fifty lakh rupees", True),
      ({"type":"amount","v":2,"scale":"crore"}, "दो सौ करोड़", False),
      ({"type":"amount","v":20000,"scale":"crore"}, "बीस हज़ार करोड़", True),
      ({"type":"amount","v":2300000,"scale":None}, "twenty three lakh", True),
      ({"type":"amount","v":2000000,"scale":None}, "twenty three lakh", False),
      ({"type":"id","s":"8841"}, "eight thousand eight hundred forty one", False),     # a cardinal is not the ID
      ({"type":"id","s":"8841"}, "eight eight four one", True),
      ({"type":"id","s":"4521"}, "forty five twenty one", True),
      ({"type":"date","d":2,"mo":8,"y":None}, "ஆகஸ்ட் இரண்டாம் தேதி", True),
      ({"type":"date","d":28,"mo":4,"y":2025}, "ஏப்ரல் இருபத்தெட்டாம் தேதி இரண்டாயிரத்து இருபத்தைந்து", True),
      ({"type":"date","d":27,"mo":2,"y":2026}, "இருபத்தி ஏழாம் பிப்ரவரி இரண்டாயிரத்து இருபத்தி ஆறு", True),
      ({"type":"date","d":3,"mo":2,"y":None}, "இருபத்தி ஏழாம் பிப்ரவரி", False),
      ({"type":"amount","v":5000,"scale":None}, "ஐயாயிரம் ரூபாய்", True),
      ({"type":"amount","v":53000,"scale":None}, "ஐம்பத்து மூன்றாயிரம் அந்த", True),
      ({"type":"time","h":0,"m":45}, "पौने एक बजे", True),                              # midnight
      ({"type":"amount","v":100,"scale":None}, "सौ रुपये", True),                       # a lone scale word
      ({"type":"amount","v":500,"scale":None}, "सौ रुपये", False),
      ({"type":"amount","v":9,"scale":None}, "आपका card नौ से अठारह घंटे", True),             # the fuzzy matcher reads "card" as crore: not before a number
      ({"type":"amount","v":10000009,"scale":None}, "आपका card नौ से अठारह घंटे", False),
      ({"type":"range","a":{"type":"amount","v":100,"scale":None,"raw":100.0,"first":True},"b":{"type":"amount","v":500,"scale":None,"raw":500.0}}, "एक सौ से पाँच सौ रुपये", True),
      ({"type":"range","a":{"type":"amount","v":100,"scale":None,"raw":100.0},"b":{"type":"amount","v":500,"scale":None,"raw":500.0}}, "five hundred to one hundred rupees", False),   # order
      ({"type":"range","a":{"type":"amount","v":100,"scale":None,"raw":100.0},"b":{"type":"amount","v":500,"scale":None,"raw":500.0}}, "एक सौ रुपये", False),                  # one end missing
      ({"type":"range","a":{"type":"amount","v":200000,"scale":None,"raw":200000.0,"first":True},"b":{"type":"amount","v":300000,"scale":None,"raw":300000.0}}, "दो से तीन लाख", True),
      ({"type":"range","a":{"type":"date","d":11},"b":{"type":"date","d":13}}, "நவம்பர் பதினொன்று முதல் பதிமூன்று வரை", True),
      ({"type":"range","a":{"type":"time","h":15,"m":0},"b":{"type":"time","h":17,"m":0}}, "three p m to five p m", True),
      ({"type":"date","d":31,"mo":8,"y":None}, "ஆகஸ்ட் முப்பத்தொரு", True),
      ({"type":"id","s":"7477616508"}, "seven four double seven six one six five zero eight", True),
      ({"type":"id","s":"7477616508"}, "seven four seven six one six five zero eight", False),
      ({"type":"id","s":"18004194332"}, "eighteen hundred four one nine four three three two", True),
      ({"type":"id","s":"800"}, "eight hundred", False),
      ({"type":"id","s":"5550"}, "triple five zero", True),
      ({"type":"amount","v":6351952,"scale":None}, "அறுபத்து மூன்று லட்சத்து ஐம்பத்து ஒன்றாயிரத்து தொள்ளாயிரத்து ஐம்பத்து இரண்டு ரூபாய்", True),
      ({"type":"amount","v":41362,"scale":None}, "நாற்பத்தொரு ஆயிரத்து முந்நூற்று அறுபத்திரண்டு ரூபாய்", True)]
ok4 = 0
for f, t, want in T4:
    got = bool(fact_said(f, t)); ok4 += got == want
    if got != want: print("MISMATCH4", f, t, got)
print(ok4, "/", len(T4))


def test_value_scorer_cases():
    """every case above; before 2026-11-06 the script only printed MISMATCH and could not fail"""
    assert ok == len(T) and ok2 == len(T2) and ok3 == len(T3) and ok4 == len(T4)
