"""Reading a transcript conservatively: native words in order, spelled codes, glued endings."""
from eval.experiments.prosody_research import transcript as T

WORDS = ["உங்கள்", "home", "loan", "க்கு", "இரண்டரை", "கோடி", "ரூபாய்", "sanction", "ஆகியுள்ளது", "அதில்", "processing", "fee", "ஒரு", "லட்சத்து", "இருபத்தைந்தாயிரம்", "ரூபாய்", "மட்டும்"]


def test_native_words_found_in_order_and_a_dropped_phrase_is_counted():
    full = "உங்கள் ஹோம் லோன்க்கு இரண்டரை கோடி ரூபாய் சாங்ஷன் ஆகியுள்ளது அதில் ப்ரொசெஸ்ஸிங் ஃபீ ஒரு லட்சத்து இருபத்தைந்தாயிரம் ரூபாய் மட்டும்"
    got = T.native_recall(WORDS, full)
    assert got["found"] == got["expected"] - 1 and got["omitted"] == ["க்கு"]          # the ending was written onto the stem
    cut = "உங்கள் ஹோம் லோன்க்கு இரண்டரை கோடி ரூபாய் சேங்ஷன் ஆகியுள்ளது அதில் ப்ரொசெஸ்டு இருபத்தைந்தாயிரம் ரூபாய் மட்டும்"
    got = T.native_recall(WORDS, cut)
    assert got["omitted"] == ["க்கு", "ஒரு", "லட்சத்து"]                               # "one lakh" is not in the transcript
    again = full + " அதில் ப்ரொசெஸ்ஸிங் ஃபீ ஒரு லட்சத்து"
    assert sorted(T.native_recall(WORDS, again)["repeated"]) == sorted(["அதில்", "ஒரு", "லட்சத்து"])   # said once more
    assert T.native_recall(WORDS, full)["repeated"] == []                              # transliterated English words are not repeats


def test_a_colloquial_spelling_is_the_same_word():
    got = T.native_recall(["இரண்டாயிரத்து", "இருபத்தாறு"], "ரெண்டாயிரத்து இருபத்தாறு")
    assert got["found"] == 2


def test_spelled_code_is_read_from_digit_and_letter_names_in_either_script():
    heard = "உங்கள் கஸ்டமர் ஐடி ஜீரோ ஜீரோ ஃபோர் ஃபைவ் ஒன் டூ ரெஜிஸ்டர்ட் மொபைல் நம்பர் நைன் எய்ட் ஃபோர் ஜீரோ ஒன் டூ த்ரீ ஃபோர் ஃபைவ் சிக்ஸ் என்று"
    assert T.code_heard("004512", heard) == {"distance": 0, "heard": "004512", "exact": True}
    assert T.code_heard("9840123456", heard)["exact"]
    dropped = heard.replace("ஜீரோ ஜீரோ ஃபோர்", "ஜீரோ ஃபோர்")
    assert T.code_heard("004512", dropped)["distance"] == 1
    assert T.code_heard("004512", "உங்கள் ஐடி 004512 ஆகும்")["exact"]                    # an ASR that writes digits
    assert T.code_heard("tn09bx4521", "டி என் ஜீரோ நைன் பி எக்ஸ் ஃபோர் ஃபைவ் டூ ஒன்")["exact"]
    assert T.code_heard("047921", "ज़ीरो फोर सेवन नाइन टू वन")["exact"]
    assert T.code_heard("047921", "எந்த எண்ணும் இல்லை")["distance"] == 6


def test_glued_endings_are_fused_separate_or_absent():
    words = ["உங்கள்", "account", "ல்", "இருந்து", "ஐந்நூறு", "ரூபாய்", "debit", "ஆகி", "merchant", "க்கு", "U", "P", "I", "ல்", "transfer", "செய்யப்பட்டது"]
    glued = [2, 9, 13]
    fused = "உங்கள் அக்கவுண்ட்டிலிருந்து ஐந்நூறு ரூபாய் டெபிட் ஆகி மெர்ச்சன்ட்க்கு யு பி ஐயில் ட்ரான்ஸ்ஃபர் செய்யப்பட்டது"
    assert [e["form"] for e in T.endings(words, glued, fused)] == ["fused", "fused", "fused"]
    apart = "உங்கள் அக்கவுண்ட் ல் இருந்து ஐந்நூறு ரூபாய் டெபிட் ஆகி மர்ச்சன்ட் கீ யு பி ஐ ல் ட்ரான்ஸ்ஃபர் செய்யப்பட்டது"
    got = T.endings(words, glued, apart)
    assert [e["form"] for e in got] == ["separate", "separate", "separate"] and got[1]["heard"] == "கீ"
    gone = "உங்கள் அக்கவுண்ட் இருந்து ஐந்நூறு ரூபாய் டெபிட் ஆகி மெர்ச்சன்ட்க்கு யுபிஐ ட்ரான்ஸ்ஃபர் செய்யப்பட்டது"
    assert [e["form"] for e in T.endings(words, glued, gone)] == ["absent", "fused", "absent"]


def test_only_dropped_phrases_and_real_words_count_as_omitted_content():
    words = ["உங்கள்", "account", "ல்", "இருந்து", "ஐந்நூறு", "ரூபாய்", "debit", "ஆகி", "merchant", "க்கு", "U", "P", "I", "ல்", "transfer", "செய்யப்பட்டது"]
    heard = "உங்கள் அக்கவுண்ட்டிலிருந்து ஐந்நூறு ரூபாய் டெபிட் ஆகி மெர்ச்சன்ட்க்கு யு பி ஐயில் ட்ரான்ஸ்ஃபர் செய்யப்பட்டது"
    assert T.omitted_content(words, [2, 9, 13], T.native_recall(words, heard)) == {"runs": [], "singles": []}
    cut = "உங்கள் ஹோம் லோன்க்கு இரண்டரை கோடி ரூபாய் சேங்ஷன் ஆகியுள்ளது அதில் ப்ரொசெஸ்டு இருபத்தைந்தாயிரம் ரூபாய் மட்டும்"
    got = T.omitted_content(WORDS, [3], T.native_recall(WORDS, cut))
    assert got == {"runs": [["ஒரு", "லட்சத்து"]], "singles": []}
    assert T.native_recall(["हो", "गया"], "होम हो गया")["repeated"] == []            # "होम" (home) is not "हो" said twice


def test_the_last_symbol_of_a_code_may_carry_the_ending_the_text_glues_onto_it():
    heard = "உங்கள் வெஹிக்கிள் நம்பர் டி என் ஜீரோ நைன் பி எக்ஸ் ஃபோர் ஃபைவ் டூ ஒன்னுக்கு ரோட் டேக்ஸ் செலுத்தப்பட்டது"
    assert T.code_heard("tn09bx4521", heard)["distance"] == 1                    # as first written: ஒன்னுக்கு names nothing
    assert T.code_heard("tn09bx4521", heard, ending=True)["exact"]               # the text says one-க்கு: one, with its ending
    lost = "டி என் ஜீரோ நைன் பி எக்ஸ் ஃபோர் ஃபைவ் ஒன்னுக்கு ரோட் டேக்ஸ்"                 # a digit really missing is still an error
    assert T.code_heard("tn09bx4521", lost, ending=True)["distance"] == 1
    plain = "ஓடிபி ஜீரோ ஃபோர் செவன் நைன் டூ வந்து இதை யாரிடமும் ஷேர் செய்யாதீர்கள்"       # வந்து is a word, not "one" with an ending
    assert T.code_heard("047921", plain, ending=True)["distance"] == 1


def test_names_written_together_are_read_only_when_asked():
    heard = "வண்டியின் டிஎன் டூ டூ சி கே ஃபோர் ஜீரோ செவன் ஒன்"
    assert not T.code_heard("TN22CK4071", heard)["exact"]                       # the reading declared first: T and N are missing
    assert T.code_heard("TN22CK4071", heard, split=True)["exact"]               # டிஎன் is T N written as one word
    assert T.code_heard("GB20451", "ஜிபி டூ ஜீரோ ஃபோர் ஃபைவ் ஒன்", split=True)["exact"]
    assert T.code_heard("TN306672", "टीएन थ्री ज़ीरो सिक्स सिक्स सेवन टू", split=True)["exact"]
    # a dropped digit is an error under either reading
    assert not T.code_heard("TN22CK4071", "டிஎன் டூ சி கே ஃபோர் ஜீரோ செவன் ஒன்", split=True)["exact"]
    assert T.code_heard("TN22CK4071", "டிஎன் டூ சி கே ஃபோர் ஜீரோ செவன் ஒன்", split=True)["distance"] == 1
    # a word that is not a run of names stays no symbol, and a single name is looked up as before
    assert T.split_names("உங்கள்") is None and T.split_names("ஹோட்டல்") is None
    assert T.symbols_of("ஹோட்டல் புக்கிங் ஒன்", split=True) == [set(), set(), {"1"}]
    assert len(T.split_names("ஜிபி")) == 2 and len(T.split_names("பிஎன்ஆர்")) == 3


def test_a_second_recognisers_digits_and_capitals_are_spread_out_before_they_are_read():
    from eval.experiments.prosody_research import second_asr as W
    assert W.spread("வண்டி எண் TN22CK4071.") == "வண்டி எண் T N 2 2 C K 4 0 7 1."
    assert W.spread("booking ID HB-77 0319 confirm") == "booking I D H B 7 7 0 3 1 9 confirm"          # a word in small letters stays a word
    assert T.code_heard("TN22CK4071", W.spread("வண்டி எண் TN 22 CK 4071"), split=True)["exact"]
    assert not T.code_heard("TN22CK4071", W.spread("வண்டி எண் TN 2 CK 4071"), split=True)["exact"]
    assert T.code_heard("4210937865", W.spread("PNR 4210937865 கன்ஃபர்ம்"), split=True)["exact"]
    assert W.spread("number TN09BX4521க்கு road tax") == "number T N 0 9 B X 4 5 2 1 க்கு road tax"       # an ending written onto the code
    assert T.code_heard("TN09BX4521", W.spread("TN09BX4521க்கு"), split=True)["exact"]


def test_a_code_the_reader_wrote_as_two_groups_is_found_as_one():
    from eval.experiments.prosody_research import code_time as C
    case = {"words": ["hotel", "booking", "H", "B", "seven", "seven", "zero", "three", "one", "nine", "ok"],
                "groups": [{"tokens": [2, 3, 4, 5], "words": ["H", "B", "seven", "seven"]}, {"tokens": [6, 7, 8, 9], "words": ["zero", "three", "one", "nine"]}],
                "boundaries": [{"left": i, "right": i + 1, "mark": "minor" if i == 3 else "none"} for i in range(10)]}
    got = C.code_groups(case, [{"cls": "ID", "value": {"chars": "HB770319"}}, {"cls": "MONEY", "value": {}}])
    assert len(got) == 1 and got[0]["tokens"] == [2, 3, 4, 5, 6, 7, 8, 9] and got[0]["commas"] == 1 and got[0]["chars"] == "hb770319"
    assert C.spelled(["T", "N", "two", "two"]) == "tn22"


def test_the_code_sheet_draws_a_fixed_sample_and_reads_what_a_person_typed():
    from eval.experiments.prosody_research import code_sheet as K

    def row(n, **kw):
        base = {"run": "r", "id": f"c{n}.A.v3_x_ta.r0", "voice": "v3_x_ta", "lang": "ta", "arm": "A", "case": f"c{n}", "kind": "fact", "rep": 0, "chars": "tn22ck4071",
                    "doubled": 1, "plan": True, "code_syllable_share": 0.8, "declared": False, "split": False, "judged": False, "heard": "tnck4071"}
        return dict(base, **kw)
    rows = [row(n) for n in range(30)] + [row(40 + n, chars="gb20451", doubled=0, plan=False, split=True, heard="gb20451") for n in range(12)]
    rows += [row(60, arm="Pj"), row(60, arm="Pj", chars="9840123456")]                 # a clip with two codes is never on the sheet
    assert K.stratum_of(rows[0]) == "alone_plan" and K.stratum_of(rows[30]) == "fused"
    assert K.stratum_of(row(1, plan=False)) == "alone_one" and K.stratum_of(row(1, chars="hb770319")) == "aitch"
    assert K.stratum_of(row(1, doubled=0, plan=False)) == "missed" and K.stratum_of(row(1, doubled=0, split=True, declared=True)) == "exact"
    first, again = K.sample(rows, "s1"), K.sample(rows, "s1")
    assert first == again and [r["id"] for r in first] != [r["id"] for r in K.sample(rows, "s2")]     # seeded by the sheet's name
    assert sum(r["stratum"] == "alone_plan" for r in first) == K.STRATA["alone_plan"][0] and sum(r["stratum"] == "fused" for r in first) == 8
    assert not any(r["case"] == "c60" for r in first)
    assert K.typed_code(" TN-22 ck 4071 ") == "tn22ck4071" and K.typed_code("TN?2CK4071") == "tn?2ck4071"
    assert len({K.blind("s1", r) for r in first}) == len(first)

