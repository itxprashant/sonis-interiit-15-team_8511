from frontend.common.reading.pipeline import Frontend, detag


def money_run(s):
    labs=["B-MONEY.ta"]+["I-MONEY.ta"]*(len(s.split())-1)
    trace={};tagged,facts=Frontend(None).render_labels(s,"ta-en",labs,trace=trace)
    return detag(tagged),[s[i["start"]:i["end"]] for i in trace["source_items"]],facts


def test_neighbouring_amount_keeps_its_own_marker_and_attached_digit():
    for a,b in (("ரூ.4.50 கோடி","ரூ.2.125 கோடி"),("₹4.50 கோடி","ரூ. 2.125 கோடி")):
        s,groups,fs=money_run(a+" "+b)
        assert groups==[a,b] and [f["spec"]["v"] for f in fs]==[4.5,2.125]
        assert s=="நான்கரை கோடி ரூபாய் இரண்டு புள்ளி ஒன்று இரண்டு ஐந்து கோடி ரூபாய்"


def test_sentence_stop_range_and_terminal_currency_suffix_survive():
    s,groups,_=money_run("ரூ.4.50 கோடி. ரூ.2.5 கோடி.")
    assert groups==["ரூ.4.50 கோடி.","ரூ.2.5 கோடி."] and s.count(".")==2
    s,_,_=money_run("ரூ. 4.50 கோடி முதல் ரூ. 5 கோடி வரை")
    assert "முதல்" in s and "வரை" in s
    s,groups,_=money_run("4.50 கோடி ரூ.")
    assert len(groups)==1 and "ரூபாய்" in s
