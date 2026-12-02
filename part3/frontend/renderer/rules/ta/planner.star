# Tamil: planner cue lexicons (Tamil-script rows; see rules/en/planner.star for how the planner reads them).

lexicon("cue_address", ["delivery-க்கு", "ஊர்", "கிராமம்", "தெரு", "நகர்", "மாவட்டம்", "முகவரி", "ரோடு", "வீடு"])
lexicon("cue_bank", ["கணக்கு", "தொகை", "பணம்", "ஸ்டேட்மென்ட்"])
lexicon("cue_medical", ["டாக்டர்", "மருத்துவமனை", "மருத்துவர்"])
lexicon("cue_train", ["டிக்கெட்", "ரயில்"])
lexicon("cue_run", ["ஓட்டம்", "ரன்"])
lexicon("cue_ledger", ["பாஸ்புக்", "ஸ்டேட்மென்ட்"])
lexicon("cue_money_word", ["ரூ", "ரூபாய்"])
lexicon("cue_product", ["கார்", "பைக்", "போன்", "மொபைல்", "லேப்டாப்"])
lexicon("cue_count_noun", ["மாத்திரை", "மாத்திரைகள்"])
lexicon("cue_number_word", ["அஞ்சு", "அறுபது", "ஆறு", "இரண்டு", "இருபது", "எட்டு", "ஏழு", "ஐந்து", "ஐம்பது", "ஒன்பது", "ஒன்று", "ஒரு", "நான்கு",
    "நாற்பது", "நாலு", "பதினைந்து", "பத்து", "முப்பது", "மூணு", "மூன்று", "ரெண்டு"])
lexicon("cue_district_noun", ["ஏரியா"])
lexicon("cue_id", ["ஆர்டர்", "எண்", "ஓடிபி", "கணக்கு", "கோட்", "டிக்கெட்", "டோக்கன்", "பதிவு", "பின்", "புகார்"])
lexicon("cue_head_count", ["உறுப்பினர்கள்", "குடும்பங்கள்", "நபர்", "நபர்கள்", "நோயாளிகள்", "பயணிகள்", "பயனர்கள்", "பேர்", "மக்கள்", "மாணவர்கள்",
    "வாக்குகள்"])
lexicon("cue_total", ["மொத்த", "மொத்தம்"])
lexicon("cue_time", ["இரவு", "காலை", "மணி", "மணிக்கு", "மாலை"])
lexicon("cue_unit_after_number", ["ஆயிரம்", "கிலோ", "கோடி", "சதவீதம்", "ரூபாய்", "லட்சம்"])
lexicon("cue_duration", ["ஆகும்", "எடுக்கும்", "காத்திருக்க", "காத்திருப்பு", "தாமதம்", "மொத்தம்"])
lexicon("cue_clock_word", ["மணிக்கு", "மணி"])
lexicon("hours_word_cs", ["மணிநேரம்"])

# D7: `1:10 மணி நேரம்` is one DATETIME span the spoken Tamil way: the phrase row names the language whose `duration_style` is "time"
lexicon("duration_hour", {"மணி நேரம்": {"lang": "ta"}})
# glued endings that make `hrs-க்கு` an "at" reading; க்குள் / குள் / ற்குள் (within) are not
lexicon_stems("ending_at_cs", {"ku": {}, "kku": {}, "க்கு": {}, "கு": {}, "ற்கு": {}})
lexicon_stems("ending_within_cs", {"க்குள்": {}, "குள்": {}, "ற்குள்": {}})

language(terms = {"minute_word": "நிமிடம்"}, duration_style = "time")    # D13 `min` meaning minutes; D7 keeps h:mm மணி நேரம் as one span
# shape repairs (D19-D25, 1 Dec)
lexicon("cue_roman_head", ["நிலை", "பகுதி", "வகுப்பு"])
lexicon("cue_and", ["matrum", "மற்றும்"])
