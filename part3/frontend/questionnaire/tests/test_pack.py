"""Smoke tests on a tiny hand-written answer set (test fixture written by the code author, not native-reviewed)."""
from frontend.questionnaire.pack import Pack

A = [
    ("t1", "4 baje", {"h": 4, "m": 0}, "चार बजे"),
    ("t2", "7 बजे", {"h": 7, "m": 0}, "सात बजे"),
    ("t3", "4:30", {"h": 4, "m": 30}, "साढ़े चार बजे"),
    ("t4", "1:30", {"h": 1, "m": 30}, "डेढ़ बजे"),
    ("t5", "6:15", {"h": 6, "m": 15}, "सवा छह बजे"),
    ("t6", "9:45", {"h": 9, "m": 45}, "पौने दस बजे"),
    ("t7", "4:20", {"h": 4, "m": 20}, "चार बजकर बीस मिनट"),
    ("t8", "11:05", {"h": 11, "m": 5}, "ग्यारह बजकर पाँच मिनट"),
    ("t9", "6 pm", {"h": 6, "m": 0, "ap": "pm"}, "शाम छह बजे"),
    ("t10", "7 PM", {"h": 7, "m": 0, "ap": "pm"}, "शाम सात बजे"),
    ("t11", "9 am", {"h": 9, "m": 0, "ap": "am"}, "सुबह नौ बजे"),
    ("t12", "10:30 am", {"h": 10, "m": 30, "ap": "am"}, "सुबह साढ़े दस बजे"),
]
ANSWERS = [{"id": i, "family": "time", "lang": "hi", "written": w, "meaning": m, "spoken": s} for i, w, m, s in A]


def test_reads_seen_and_unseen_values():
    p = Pack.build(ANSWERS)
    assert p.read("5:30", "time", "hi").text == "साढ़े पाँच बजे"
    assert p.read("2:30", "time", "hi").text in ("ढाई बजे", "साढ़े दो बजे")
    assert p.read("8:10", "time", "hi").text == "आठ बजकर दस मिनट"
    assert p.read("3 बजे", "time", "hi").text == "तीन बजे"


def test_misses_unseen_shape_and_traces():
    p = Pack.build(ANSWERS)
    assert p.read("4 o'clock", "time", "hi").reason == "miss"
    r = p.read("5:30", "time", "hi")
    assert r.trace["answers"] and r.trace["recogniser"].startswith("rec.time")


def test_inconsistent_answer_rejected():
    bad = ANSWERS + [{"id": "x", "family": "time", "lang": "hi", "written": "5:30", "meaning": {"h": 6, "m": 30}, "spoken": "साढ़े छह बजे"}]
    p = Pack.build(bad)
    assert ("x", "digits do not carry the stated meaning") in p.rejected


def test_symbol_currency_and_inconsistent_words():
    """A currency symbol contradicting the stated currency rejects the answer; a word whose answers disagree with what
    the regexes extract is dropped, so its forms miss instead of being misread."""
    am = [{"id": f"a{i}", "family": "amount", "lang": "hi", "written": w, "meaning": m, "spoken": s} for i, (w, m, s) in enumerate([
        ("₹500", {"v": "500", "cur": "INR"}, "पाँच सौ रुपये"), ("₹700", {"v": "700", "cur": "INR"}, "सात सौ रुपये"),
        ("₹900", {"v": "900", "cur": "INR"}, "नौ सौ रुपये"), ("$120", {"v": "120", "cur": "INR"}, "एक सौ बीस रुपये"),
        ("5 million", {"v": "5", "scale": "million", "cur": "USD"}, "पाँच मिलियन डॉलर"),
        ("300 rupees", {"v": "300", "cur": "INR"}, "तीन सौ रुपये"), ("400 rupees", {"v": "400", "cur": "INR"}, "चार सौ रुपये"),
        ("600 rupees", {"v": "600", "cur": "INR"}, "छह सौ रुपये")])]
    p = Pack.build(am, min_precision=0.7, min_support=2)
    assert ("a3", "currency symbol contradicts the stated currency") in p.rejected
    assert p.read("$45", "amount", "hi").text is None
    assert p.read("7 million", "amount", "hi").text is None
    assert p.read("₹800", "amount", "hi").text == "आठ सौ रुपये"


def test_json_round_trip():
    import json

    from frontend.questionnaire.pack import from_json, to_json
    p = Pack.build(ANSWERS)
    q = from_json(json.loads(json.dumps(to_json(p), ensure_ascii=False)))
    for t in ("5:30", "2:30", "8:10", "3 बजे", "8 pm", "8:30 pm", "4 o'clock"):
        a, b = p.read(t, "time", "hi"), q.read(t, "time", "hi")
        assert (a.text, a.reason) == (b.text, b.reason)
