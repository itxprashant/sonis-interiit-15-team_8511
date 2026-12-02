"""Offline tests: catalogues add up, briefs are deterministic, the worked examples pass the validator, the placeholder
checks catch mistakes, and the whole pipeline runs end to end with the fake model (no GPU, no gemma_v1 needed)."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from eval.generator.abbreviations import ABBREVIATIONS, for_pair
from eval.generator.briefs import build
from eval.generator.const import SLICES, TARGET
from eval.generator.prompts import EX_HI, EX_TA
from eval.generator.samplers import verhoeff_digit
from eval.generator.traps import TRAPS, check_totals
from eval.generator.validate import check_gold, fill

REPO = Path(__file__).resolve().parents[2]


def test_totals():
    check_totals(TARGET)
    assert [sum(v[i] for v in TARGET.values()) for i in (0, 1)] == [400, 400]
    assert all(SLICES[k][i] >= TARGET[k][i] for k in TARGET for i in (0, 1))         # oversampled for cleaning
    assert len({t["id"] for t in TRAPS}) == len(TRAPS)
    assert len({a["abbr"] for a in ABBREVIATIONS}) == len(ABBREVIATIONS)


def test_briefs_deterministic_and_complete():
    a, b = build(), build()
    assert a == b
    for pair in ("hi-en", "ta-en"):
        used = {x["abbr"] for r in a if r["pair"] == pair for x in r["abbrs"]}
        assert used == {x["abbr"] for x in for_pair(pair)}             # every abbreviation appears at least once
    for r in a:
        if r["slice"] in ("trap", "abbr"): assert r["facts"] or any(t["has_fact"] for t in TRAPS if t["id"] == r["trap"])
        for f in r["facts"]:
            if f["kind"] == "aadhaar": s = f["surface"].replace(" ", ""); assert verhoeff_digit(s[:-1]) == s[-1]


def test_worked_examples_pass_validator():
    for ex in (EX_HI, EX_TA):
        assert len(ex["text"].split()) <= 40
        assert check_gold({"pair": ex["pair"], "text": ex["text"]}, ex["answer"]) == ([], [])


def test_fill_catches_mistakes():
    brief = {"pair": "hi-en", "facts": [{"key": "F1", "surface": "₹500", "kind": "amount"}], "extras": [], "abbrs": [], "names": []}
    assert fill(brief, "Aapka refund {F1} aa gaya.") == ("Aapka refund ₹500 aa gaya.", [])
    _, errs = fill(brief, "Aapka refund 500 aa gaya.")
    assert any("exactly once" in e for e in errs) and any("ONLY through the placeholders" in e for e in errs)
    _, errs = fill(brief, "आपका refund {F1} आ गया.")
    assert any("Latin" in e for e in errs)


def test_fake_pipeline_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, EVAL_SET_OUT=d, GEMMA_V1=os.path.join(d, "missing.jsonl.gz"))
        p = subprocess.run([sys.executable, "-m", "eval.generator.run", "all", "--fake", "--limit", "1"], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=600, check=False)
        assert p.returncode == 0, p.stderr[-2000:]
        with open(os.path.join(d, "final.jsonl"), encoding="utf-8") as handle:
            final = [json.loads(l) for l in handle]
        assert final and {r["slice"] for r in final} == {"legacy", "grid", "trap", "abbr"}
        assert all(r["split"] in ("midterm", "dev", "test") for r in final)
        assert os.path.exists(os.path.join(d, "review.csv")) and os.path.exists(os.path.join(d, "midterm.hi-en.inputs.jsonl"))



def test_heard_and_policy_on_smoke_cases():
    """cases the first smoke run got wrong when a Gemma critic judged readings directly"""
    from eval.generator.values import heard_matches as H
    from eval.generator.values import policy_violation as PV
    t = {"cls": "DATETIME", "value": {"kind": "time", "hour": 16, "minute": 30, "period": None}, "surface": "16:30 hrs"}
    assert H(t, "time 04:30 pm") and H(t, "time 04:30 ?")                       # "shaam saade chaar baje" is right
    assert H({"cls": "DATETIME", "value": {"kind": "time", "hour": 6, "minute": 50, "period": None}}, "time 06:45 ?") is False
    assert H({"cls": "DATETIME", "value": {"kind": "date", "day": 12, "month": 11, "year": 2026}}, "date 11/11/2026") is False
    assert H({"cls": "MONEY", "value": {"amount": "2752255", "scale": None, "currency": "INR"}}, "2752255 INR")
    assert H({"cls": "ID", "value": {"chars": "5669 9578 8589"}}, "56669957885 89") is False   # "five six double six nine"
    assert PV({"cls": "MONEY", "surface": "₹1,00,000"}, "one hundred thousand rupees")
    assert PV({"cls": "MONEY", "surface": "₹120,000"}, "one hundred twenty thousand rupees") is None
    assert PV({"cls": "ID", "surface": "TN 09 BK 2210"}, "T N பூஜ்ஜியம் ஒன்பது B K இரண்டு இரண்டு ஒன்று பூஜ்ஜியம்") is None



def test_heard_v2_on_smoke3_cases():
    """smoke run 3: 27 of 30 value drops were parser false positives; exactly these 3 are real"""
    from eval.generator.values import heard_matches as H
    from eval.generator.values import policy_violation as PV
    from eval.scoring.text import norm
    M = lambda a, s=None: {"cls": "MONEY", "value": {"amount": a, "scale": s, "currency": "INR"}}
    assert H(M("100000", "lakh"), "100000 INR") and H(M("4.5", "thousand"), "4500 INR") and H(M("22619"), "MONEY 22619 INR")
    assert H(M("1986.80", "crore"), "1986.80 crore INR") and H(M("2752255"), "2752000 INR") is False
    D = lambda d, m, y=None: {"cls": "DATETIME", "value": {"kind": "date", "day": d, "month": m, "year": y}}
    assert H(D(28, 10), "date --/10/--") is None and H(D(18, 11, 26), "date 11/18/26") and H(D(12, 11, 2026), "date 11/11/2026") is False
    assert H({"cls": "ID", "value": {"chars": "S5/72"}}, "S5BY72")
    assert PV({"cls": "MONEY", "surface": "₹1,20,000"}, "one hundred twenty thousand rupees")
    assert PV({"cls": "MONEY", "surface": "₹2,450"}, "twenty four hundred fifty rupees") is None
    assert norm("காலை பத்து மணி-க்கு") == "காலை பத்து மணி க்கு"          # vowel signs are not separators
    assert PV({"cls": "MONEY", "surface": "8.5 L"}, "எட்டு and a half lakh")                 # one number, two languages
    assert PV({"cls": "MONEY", "surface": "₹500"}, "ஐநூறு rupees") is None
    assert PV({"cls": "DATETIME", "surface": "12 Dec"}, "twelve दिसंबर") is None              # day/month may switch


def test_sweep7_cases():
    """sweep 7: scale synonyms, fiscal-year ends, and the step-by-step second look (keeps right, drops wrong)"""
    from eval.generator.values import heard_matches as H
    from eval.generator.values import parts_match as PM
    from eval.scoring.text import malayalam_to_tamil
    M = lambda a, s=None: {"cls": "MONEY", "value": {"amount": a, "scale": s, "currency": "INR"}}
    assert H(M("18.5", "lac"), "18.5 lakh INR") and H(M("18.5", "lac"), "1850000 INR")
    fy = {"cls": "RANGE", "value": {"from": {"kind": "year", "year": 2015}, "to": {"kind": "year", "year": 2016}}}
    assert H(fy, "year 2015 to year 16") and H(fy, "year 15 to year 16")
    I = lambda c: {"cls": "ID", "value": {"chars": c}}
    assert PM(I("REG-90821044"), ["R", "E", "G", "90", "82", "1", "0", "44"])             # right, first look got it wrong
    assert PM(I("50712290184"), ["50", "0", "71", "22", "90", "0", "1", "84"]) is False   # zeros inserted
    assert PM(I("UK-481"), ["U", "K", "4", "80", "1"]) is False                          # 4801, not 481
    assert PM(M("3.25", "crore"), ["3 crore", "25 lakh", "INR"]) and PM(M("1.2", "crore"), ["1.5 crore", "INR"]) is False
    assert malayalam_to_tamil("നാലു") == "நாலு"


def test_sweep9_cases():
    """sweep 9 (280 rows): unnamed foreign currency, bare-hour ranges, digit-by-digit amounts, Tamil suffix fusion"""
    from eval.generator.values import heard_matches as H
    from eval.generator.values import policy_violation as PV
    from eval.scoring.text import appears_in
    assert H({"cls": "MONEY", "value": {"amount": "15000", "scale": None, "currency": "SSP"}}, "15000 INR")   # currency unnamed
    assert H({"cls": "MONEY", "value": {"amount": "15000", "scale": None, "currency": "SSP"}}, "15000 USD") is False
    t9_6 = {"cls": "RANGE", "value": {"from": {"kind": "time", "hour": 9, "minute": 0}, "to": {"kind": "time", "hour": 6, "minute": 0}}}
    assert H(t9_6, "9 to 6")
    assert PV({"cls": "MONEY", "surface": "15000"}, "one five zero zero zero")
    assert PV({"cls": "ID", "surface": "15000"}, "one five zero zero zero") is None
    assert appears_in("முக்கால்", "முக்காலுக்கும் எடுத்துட்டான்") and not appears_in("two four", "two five four")

def test_balance_briefs():
    """scarce classes only, every reply keeps an official fact, nothing from the classes that are already large"""
    from eval.generator.balance import FACT_CLASSES, OTHER_CLASSES, briefs_for
    need = {c: 40 for c in FACT_CLASSES + OTHER_CLASSES}
    b = briefs_for("ta-en", need, 40); b2 = briefs_for("ta-en", need, 40)
    assert b == b2 and len({r["id"] for r in b}) == 40
    plain = [r for r in b if not r["trap"]]; hard = [r for r in b if r["trap"]]
    assert 10 <= len(hard) <= 14
    for r in plain:
        assert len(r["facts"]) == 1 and r["facts"][0]["cls"] in FACT_CLASSES
        assert len({x["cls"] for x in r["extras"]}) == 2 and all(x["cls"] in OTHER_CLASSES for x in r["extras"])
    for r in hard:
        assert r["facts"] and r["note"] and "{a}" not in r["place"] and "{b}" not in r["place"]


def test_hard_cases_are_well_formed():
    from eval.generator.const import OTHER_KINDS
    from eval.generator.rare import FACT_KIND, HARD
    assert len({h["id"] for h in HARD}) == len(HARD)
    for h in HARD:
        for items in h["items"] + h["items_ta"]:
            assert all(c in FACT_KIND or c in OTHER_KINDS for _, c in items) and "{a}" in h["place"]
            assert ("{b}" in h["place"]) == (len(items) == 2), h["id"]


def test_planted_class_is_enforced():
    brief = {"facts": [], "extras": [{"key": "X1", "surface": "1/2", "cls": "FRACTION"}], "abbrs": [], "names": []}
    row = {"pair": "hi-en", "text": "ek 1/2 tablet", "brief": brief}
    span = {"surface": "1/2", "preferred": "half", "readings": ["half"], "forbidden": []}
    ok, _ = check_gold(row, {"facts": [], "others": [dict(span, kind="FRACTION")], "names": [], "normalised": "ek half tablet"})
    bad, _ = check_gold(row, {"facts": [], "others": [dict(span, kind="CARDINAL")], "names": [], "normalised": "ek half tablet"})
    assert not any("kind FRACTION" in e for e in ok) and any("kind FRACTION" in e for e in bad)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"): fn(); print("ok", name)


def test_reading_problem_devr_audit_cases():
    """dev-R G7 audit: wrong values Gemma's two looks kept; code reads the number words (eval/generator/readings.py)"""
    from eval.generator.readings import amount_of, digits_of, settle
    from eval.generator.readings import reading_problem as RP
    T = lambda h, m: {"cls": "DATETIME", "value": {"kind": "time", "hour": h, "minute": m}}
    assert RP(T(12, 15), "साढ़े बारह बजे") and RP(T(12, 15), "सवा बारह बजे") is None
    assert RP(T(9, 50), "पौने दस बजे") and RP(T(9, 45), "पौने दस बजे") is None and RP(T(12, 45), "रात पौने एक बजे") is None
    assert RP(T(7, 50), "ஏழரை மணி") and RP(T(9, 15), "ஒன்பதரைக்கு") and RP(T(19, 30), "ஏழரை மணி") is None
    assert RP(T(7, 45), "ஏழே முக்கால் மணி") is None and RP(T(9, 30), "half past nine") is None
    assert RP(T(0, 10), "பத்து நிமிடம்") is None                                       # a duration, not a clock
    M = lambda a, s=None: {"cls": "MONEY", "value": {"amount": a, "scale": s, "currency": "INR"}}
    assert RP(M("3.25", "lakh"), "साढ़े तीन लाख रुपये") and RP(M("3.25", "lakh"), "सवा तीन लाख रुपये") is None
    assert RP(M("3.25", "lac"), "மூன்று லட்சத்து இருபத்தையாயிரம் ரூபாய்") is None
    assert RP(M("96051"), "தொண்ணூறாயிரத்து அறுநூற்று ஐம்பத்து ஒன்று ரூபாய்")
    assert amount_of("எட்டு லட்சத்து எழுபத்தி ஒன்றாயிரத்து எழுநூற்று எண்பத்தாறு ரூபாய் எழுபத்தெட்டு பைசா") == 871786.78
    assert amount_of("रुपये बहत्तर हज़ार दो सौ अड़सठ और चालीस पैसे") == 72268.4 and amount_of("पचास पैसे") == 0.5
    assert amount_of("six ninety nine rupees") == 699 and amount_of("nineteen ninety eight") == 1998
    assert amount_of("डेढ़ सौ रुपये") == 150 and amount_of("இரண்டரை லட்சம் ரூபாய்") == 250000
    D = lambda d, m: {"cls": "DATETIME", "value": {"kind": "date", "day": d, "month": m}}
    assert RP(D(28, 2), "सत्ताईस फरवरी") and RP(D(28, 6), "अठाइस जून बीस छब्बीस") is None
    assert RP(D(21, 8), "ஆகஸ்ட் இருபத்தியொன்றாம் தேதி இரண்டாயிரத்து இருபத்தேழு") is None
    I = lambda c: {"cls": "ID", "value": {"chars": c}}
    assert RP(I("781778"), "seven eight one seven double seven eight") and RP(I("781778"), "seven eight one double seven eight") is None
    assert RP(I("4340397931"), "forty three forty zero thirty nine seventy nine thirty one")
    assert RP(I("12199"), "एक सौ इक्कीस बाई निन्यानवे") is None and "18005848700" in digits_of("eighteen hundred five eight four eight seven zero zero")
    assert RP(I("254850"), "दो पाँच चार आठ पाँच ओ") is None and RP(I("OD2331"), "O D two double three one") is None
    f = {"cls": "MONEY", "surface": "₹3.25 lakh", "value": {"amount": "3.25", "scale": "lakh", "currency": "INR"}, "preferred": "साढ़े तीन लाख रुपये",
             "readings": ["साढ़े तीन लाख रुपये", "तीन लाख पच्चीस हज़ार रुपये", "three point two five lakh rupees"], "dropped": []}
    assert settle(f) == ["preferred_replaced:₹3.25 lakh"] and f["preferred"] == "तीन लाख पच्चीस हज़ार रुपये"


def test_settle_row_counts_and_measures():
    from eval.generator.readings import settle_row
    row = {"planted": [{"surface": "209198", "meaning": "count_big"}],
               "facts": [{"cls": "ID", "surface": "209198", "value": {"chars": "209198"}, "preferred": "two lakh nine thousand one hundred ninety eight",
                           "readings": ["two lakh nine thousand one hundred ninety eight", "two zero nine one nine eight"]}],
               "others": [{"kind": "CARDINAL", "surface": "400906", "preferred": "four lakh nine thousand sixty",
                            "readings": ["four lakh nine thousand sixty", "four hundred thousand nine hundred six"]},
                       {"kind": "MEASURE", "surface": "21k", "preferred": "twenty one kilometre", "readings": ["twenty one kilometre", "twenty one k"]},
                       {"kind": "MEASURE", "surface": "78 kmph", "preferred": "seventy eight kilometres per hour",
                            "readings": ["seventy eight kilometres per hour", "बहत्तर किलोमीटर प्रति घंटा"]}]}
    flags = settle_row(row)
    assert not row["facts"] and "count_not_id:209198" in flags
    big, cnt, run, speed = row["others"][0], row["others"][3], row["others"][1], row["others"][2]
    assert cnt["readings"] == ["two lakh nine thousand one hundred ninety eight"]
    assert big["preferred"] == "four hundred thousand nine hundred six" and len(big["readings"]) == 1
    assert run["readings"] == ["twenty one kilometre", "twenty one k"]            # a 21k run: 'k' is not a thousand here
    assert speed["readings"] == ["seventy eight kilometres per hour"]


def test_reading_checks_round1_audit():
    from eval.generator.readings import fraction_of, reading_problem, settle_row
    assert fraction_of("மூன்றில் எட்டு பங்கு") == (8, 3) and fraction_of("three eighths") == (3, 8) and fraction_of("ஒன்றரை") == (3, 2)
    year = {"cls": "DATETIME", "surface": "1906", "value": {"kind": "year", "year": 1906}}
    assert reading_problem(year, "nineteen oh six") is None and reading_problem(year, "ஆயிரத்து தொள்ளாயிரத்து ஆறு") is None
    assert reading_problem(year, "one nine zero six") and reading_problem(year, "ஒன்பதாம் நூற்று ஆறு")
    clock = {"cls": "DATETIME", "surface": "4:15", "value": {"kind": "time", "hour": 4, "minute": 15}}
    assert reading_problem(clock, "காலாறு மணி") and reading_problem(clock, "half to four") and not reading_problem(clock, "நாலே கால் மணி")
    rng = {"cls": "RANGE", "surface": "8-10 மணி", "value": {"from": {"kind": "time", "hour": 8}, "to": {"kind": "time", "hour": 10}}}
    assert reading_problem(rng, "eight to ten hours") and not reading_problem(rng, "eight to ten o clock")
    row = {"planted": [], "facts": [], "others": [
        {"kind": "FRACTION", "surface": "3/8", "preferred": "மூன்றில் எட்டு பங்கு", "readings": ["மூன்றில் எட்டு பங்கு", "three eighths", "எட்டில் மூன்று"]},
        {"kind": "MEASURE", "surface": "3:45 hours", "preferred": "three hours forty five minutes",
             "readings": ["three hours forty five minutes", "three point four five hours", "तीन बजकर पैंतालीस मिनट"]},
        {"kind": "CARDINAL", "surface": "99*", "preferred": "ninety nine not out", "readings": ["ninety nine not out", "ninety nine star"]}]}
    settle_row(row)
    frac, dur, star = row["others"]
    assert frac["readings"] == ["three eighths", "எட்டில் மூன்று"] and frac["preferred"] == "எட்டில் மூன்று"
    assert dur["readings"] == ["three hours forty five minutes"] and star["readings"] == ["ninety nine not out"]


def test_settle_row_round2_audit():
    from eval.generator.readings import settle_row
    row = {"planted": [], "facts": [
        {"cls": "MONEY", "surface": "35,554", "value": {"amount": 35554, "currency": "INR"}, "preferred": "முப்பத்தையிரத்து ஐந்நூற்று ஐம்பத்து நான்கு ரூபாய்",
             "readings": ["முப்பத்தையிரத்து ஐந்நூற்று ஐம்பத்து நான்கு ரூபாய்", "thirty five thousand five hundred fifty four rupees"]}],
        "others": [{"kind": "PLAIN", "surface": "w/o", "preferred": "with by out", "readings": ["with by out", "with slash out"]},
                {"kind": "ID", "surface": "match-க்கு", "preferred": "match-க்கு", "readings": ["match-க்கு"]},
                {"kind": "CARDINAL", "surface": "8-9", "preferred": "eight to nine", "readings": ["eight to nine", "eightth to ninth"]}]}
    flags = settle_row(row)
    assert row["facts"][0]["preferred"].startswith("thirty five thousand")
    assert [s["surface"] for s in row["others"]] == ["w/o", "8-9"] and "stray_span:match-க்கு" in flags
    assert row["others"][0]["readings"] == [] and "no_reading_left:w/o" in flags and row["others"][1]["readings"] == ["eight to nine"]


def test_extra_slice():
    from eval.generator import extra
    from eval.generator import prompts as P
    a, b = extra.build(), extra.build()
    assert a == b and len({x["id"] for x in a}) == len(a) and all(x["id"].startswith("extra:") for x in a)
    eng = [x for x in a if x.get("english_only")]
    assert eng and all(not x["extras"] for x in eng) and {x["pair"] for x in eng} == {"hi-en", "ta-en"}
    thin = [x for x in a if not x.get("english_only")]
    assert all(2 <= len(x["extras"]) <= 3 and len(x["facts"]) == 1 for x in thin)
    assert {x["cls"] for t in thin for x in t["extras"]} == {"CARDINAL", "ORDINAL", "FRACTION"}   # SCORE is planted as CARDINAL
    assert any(x.get("shape") for t in thin for x in t["extras"])
    mixed = P.write_messages(thin[0], ["ref"]); en = P.write_messages(eng[0], ["ref"])
    assert "LATIN letters" in mixed[0]["content"] and "ENTIRELY in English" not in mixed[0]["content"]
    assert "ENTIRELY in English" in en[0]["content"] and "LATIN letters" not in en[0]["content"] and len(en) == 2


def test_clean_pins_extra_rows_to_test(tmp_path):
    from eval.curation import clean as C
    with open(C.RAW_BALANCE / "final.jsonl", encoding="utf-8") as handle:
        rows = [json.loads(l) for l in handle][:20]
    for i, r in enumerate(rows): r.update(id=f"extra:{r['pair']}:{i:04d}", status="ok", flags=[])
    (tmp_path / "final.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    old, C.RAW_EXTRA = C.RAW_EXTRA, tmp_path
    try: final, _ = C.build(write=False)
    finally: C.RAW_EXTRA = old
    assert {r["split"] for r in final if r["id"].startswith("extra:")} == {"test"}
