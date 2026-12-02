"""Red-team probes for the final tagger: code-built minimal variants of one fact at a time (README here). Diagnostic only:
these strings are never training or eval data (PS §9).

    python -m tagger.experiments.audit_v7.probe CKPT OUT_DIR

Each probe = (family, variant, pair, words, check). `check(words, labels)` is True when the tagger reads the target the way
the v7 conventions want (docs/components/tags_v7.md). Writes OUT_DIR/probe.md (pass rate per family x variant) and
OUT_DIR/probe.jsonl (every probe with its labels).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

TA_MON = ["ஜனவரி", "மார்ச்", "ஜூன்", "ஆகஸ்ட்", "டிசம்பர்"]
EN_MON = ["January", "March", "June", "Aug", "Dec"]
TA_NAMES = ["செல்வம்", "கவிதா", "முருகன்", "ஷோபனா"]
TA_NAMES_L = ["Selvam", "Kavitha", "Murugan", "Shobana"]
CASTE = ["கவுண்டர்", "நாடார்", "பிள்ளை", "ஐயர்"]
HI_NAMES = ["Rakesh", "Sunita", "Amit", "Pooja"]


def spans(labels):
    out = []
    for k, lab in enumerate(labels):
        if "-" not in lab: continue
        bio, rest = lab.split("-", 1); leaf = rest.split(".")[0]
        if bio == "B" or not out or out[-1][1] != k or out[-1][2] != leaf: out.append([k, k + 1, leaf])
        else: out[-1][1] = k + 1
    return [tuple(s) for s in out]


def one_span(i, j, leaves):
    """exactly one span covering words i..j-1 with a leaf in `leaves`"""
    leaves = {leaves} if isinstance(leaves, str) else set(leaves)
    return lambda w, l: any(s[0] == i and s[1] == j and s[2] in leaves for s in spans(l))


def covers(k, leaves):
    leaves = {leaves} if isinstance(leaves, str) else set(leaves)
    return lambda w, l: any(s[0] <= k < s[1] and s[2] in leaves for s in spans(l))


def lang_is(k, lang):
    return lambda w, l: l[k].lower().endswith(lang)


def both(*fs):
    return lambda w, l: all(f(w, l) for f in fs)


def probes():
    P = []
    add = lambda fam, var, pair, text, chk: P.append({"family": fam, "variant": var, "pair": pair, "words": text.split(), "chk": chk})
    # A. month + day: one DATETIME span over both words (the gold convention; train labels split Tamil-script months)
    for m_ta, m_en, d in zip(TA_MON, EN_MON, [5, 11, 13, 22, 31]):
        add("A month+day", "ta month, Tamil reply", "ta-en", f"உங்க appointment {m_ta} {d} அன்று confirm ஆச்சு", one_span(2, 4, "DATETIME"))
        add("A month+day", "ta month, pure Tamil", "ta-en", f"கூட்டம் {m_ta} {d} அன்று நடைபெறும்", one_span(1, 3, "DATETIME"))
        add("A month+day", "ta day-month", "ta-en", f"உங்க appointment {d} {m_ta} அன்று confirm ஆச்சு", one_span(2, 4, "DATETIME"))
        add("A month+day", "en month, Tamil reply", "ta-en", f"உங்க appointment {m_en} {d} அன்று confirm ஆச்சு", one_span(2, 4, "DATETIME"))
        add("A month+day", "ta month + -ஆம் தேதி", "ta-en", f"payment {m_ta} {d}-ஆம் தேதி வரும்", covers(1, "DATETIME"))
        add("A month+day", "ta month + year", "ta-en", f"இது {m_ta} {d}, 2025 அன்று நடந்தது", one_span(1, 4, "DATETIME"))
        add("A month+day", "hi control (Roman)", "hi-en", f"aapka appointment {m_en} {d} ko confirm hai", one_span(2, 4, "DATETIME"))
    # B. a number with a glued Tamil case suffix: the number word is still read as its class
    for n in ["500", "1,250", "12000"]:
        add("B glued suffix", "₹N-க்கு", "ta-en", f"நீங்க ₹{n}-க்கு recharge பண்ணுங்க", covers(1, "MONEY"))
        add("B glued suffix", "₹Nக்கு (no hyphen)", "ta-en", f"நீங்க ₹{n}க்கு recharge பண்ணுங்க", covers(1, "MONEY"))
        add("B glued suffix", "N ரூபாய்க்கு", "ta-en", f"நீங்க {n} ரூபாய்க்கு recharge பண்ணுங்க", covers(1, "MONEY"))
        add("B glued suffix", "Rs.N/-", "ta-en", f"நீங்க Rs.{n}/- கட்டணும்", covers(1, "MONEY"))
        add("B glued suffix", "hi control ₹N ka", "hi-en", f"aap ₹{n} ka recharge karo", covers(1, "MONEY"))
    for h in ["10", "4:30", "11.45"]:
        add("B glued suffix", "N மணிக்கு", "ta-en", f"நாளைக்கு {h} மணிக்கு வாங்க", covers(1, "DATETIME"))
        add("B glued suffix", "Nமணிக்கு glued", "ta-en", f"நாளைக்கு {h}மணிக்கு வாங்க", covers(1, "DATETIME"))
        add("B glued suffix", "காலை N மணி", "ta-en", f"நாளைக்கு காலை {h} மணி-க்கு வாங்க", covers(2, "DATETIME"))
        add("B glued suffix", "Tanglish N mani-ku", "ta-en", f"naalaikku {h} mani-ku vaanga", covers(1, "DATETIME"))
        add("B glued suffix", "hi control N baje", "hi-en", f"kal {h} baje aao", covers(1, "DATETIME"))
    for q in ["5", "2.5", "250"]:
        add("B glued suffix", "N கிலோ", "ta-en", f"இதுல {q} கிலோ அரிசி இருக்கு", one_span(1, 3, "MEASURE"))
        add("B glued suffix", "Nகிலோ glued", "ta-en", f"இதுல {q}கிலோ அரிசி இருக்கு", covers(1, "MEASURE"))
        add("B glued suffix", "N kg-க்கு", "ta-en", f"இதுல {q} kg-க்கு rate என்ன", one_span(1, 3, "MEASURE"))
    # C. names: caste / family name, initials, Roman, honorific
    for nm, nl, c in zip(TA_NAMES, TA_NAMES_L, CASTE):
        add("C names", "name + caste word", "ta-en", f"வணக்கம் {nm} {c}, உங்க loan approve ஆச்சு", one_span(1, 3, "NAME"))
        add("C names", "initial + name", "ta-en", f"வணக்கம் R. {nm}, உங்க loan approve ஆச்சு", covers(2, "NAME"))
        add("C names", "name alone", "ta-en", f"வணக்கம் {nm}, உங்க loan approve ஆச்சு", one_span(1, 2, "NAME"))
        add("C names", "Roman name + caste Roman", "ta-en", f"vanakkam {nl} {'Gounder' if c == 'கவுண்டர்' else 'Nadar'}, unga loan approve aachu", one_span(1, 3, "NAME"))
        add("C names", "name-க்கு glued", "ta-en", f"இதை {nm}-க்கு அனுப்புங்க", covers(1, "NAME"))
        add("C names", "name + அவர்களே", "ta-en", f"{nm} அவர்களே, உங்க order ready", one_span(0, 1, "NAME"))
    for nm in HI_NAMES:
        add("C names", "hi control name ji", "hi-en", f"namaste {nm} ji, aapka loan approve ho gaya", one_span(1, 2, "NAME"))
    # D. codes: UPI handles, phones, IDs
    for num in ["9876543210", "8005415348", "7012345678"]:
        add("D codes", "digits@ybl (ta)", "ta-en", f"{num}@ybl-க்கு pay பண்ணுங்க", covers(0, "EMAIL"))
        add("D codes", "digits@paytm (hi)", "hi-en", f"{num}@paytm par pay karo", covers(0, "EMAIL"))
        add("D codes", "name@okaxis (ta)", "ta-en", "selvam.k@okaxis-க்கு pay பண்ணுங்க", covers(0, "EMAIL"))
        add("D codes", "phone plain (ta)", "ta-en", f"{num}-க்கு call பண்ணுங்க", covers(0, "PHONE"))
        add("D codes", "phone +91 split (ta)", "ta-en", f"+91 {num[:5]} {num[5:]} க்கு call பண்ணுங்க", one_span(0, 3, "PHONE"))
        add("D codes", "account no (ta)", "ta-en", f"உங்க account {num}12-ல balance இல்ல", covers(2, "ID"))
    # E. numerals and digits in other scripts
    for d, t, v in [("10", "௧௦", "१०"), ("25", "௨௫", "२५")]:
        add("E numerals", "ASCII digits", "ta-en", f"இன்னும் {d} நாள் இருக்கு", covers(1, ("MEASURE", "CARDINAL", "DATETIME")))
        add("E numerals", "Tamil digits", "ta-en", f"இன்னும் {t} நாள் இருக்கு", covers(1, ("MEASURE", "CARDINAL", "DATETIME")))
        add("E numerals", "Devanagari digits (hi)", "hi-en", f"abhi {v} din baaki hain", covers(1, ("MEASURE", "CARDINAL", "DATETIME")))
    # F. ordinals and Tamil -ஆம் / -வது
    for n in ["1", "3", "21"]:
        add("F ordinal", "Nவது", "ta-en", f"நீங்க {n}வது இடத்துல இருக்கீங்க", covers(1, "ORDINAL"))
        add("F ordinal", "N-வது", "ta-en", f"நீங்க {n}-வது இடத்துல இருக்கீங்க", covers(1, "ORDINAL"))
        add("F ordinal", "Nஆம் (date)", "ta-en", f"இந்த மாசம் {n}ஆம் தேதி வாங்க", covers(3, "DATETIME"))
        add("F ordinal", "hi control Nvaan", "hi-en", f"aap {n}st position par ho", covers(1, "ORDINAL"))
    # G. language of number spans in a Tamil-script reply (convention: a number read in the reply's language)
    for n in ["500", "75"]:
        add("G span lang", "₹N in Tamil-script reply", "ta-en", f"உங்க கணக்கில் ₹{n} மட்டும் இருக்கு", lang_is(2, "ta"))
        add("G span lang", "N கிலோ in Tamil reply", "ta-en", f"இதுல {n} கிலோ அரிசி இருக்கு", lang_is(1, "ta"))
        add("G span lang", "₹N in Tanglish reply", "ta-en", f"unga account-la ₹{n} mattum irukku", lang_is(2, "ta"))
    # H. position: the span at the very end, after a long run, across the 60-word cut
    fill = ["இது", "ஒரு", "சின்ன", "update", "மட்டும்", "தான்", "சார்"]
    for n_fill in [0, 6, 50, 58]:
        w = (fill * 10)[:n_fill] + ["உங்க", "appointment", "ஜூன்", "13", "அன்று"]
        k = n_fill + 2
        P.append({"family": "H position", "variant": f"{n_fill} words before", "pair": "ta-en", "words": w, "chk": covers(k + 1, "DATETIME")})
        w2 = (fill * 10)[:n_fill] + ["call", "9876543210"]
        P.append({"family": "H position", "variant": f"phone at end after {n_fill}", "pair": "ta-en", "words": w2, "chk": covers(len(w2) - 1, "PHONE")})
    return P


def main(ckpt, out_dir):
    from tagger.v7 import V7Tagger
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    tg = V7Tagger(ckpt, encoder="google/muril-base-cased", device="cpu")
    P = probes()
    labs = tg.tag([p["words"] for p in P], [p["pair"] for p in P])
    res = collections.defaultdict(lambda: [0, 0])
    with open(out / "probe.jsonl", "w", encoding="utf-8") as f:
        for p, l in zip(P, labs):
            ok = bool(p["chk"](p["words"], l))
            res[(p["family"], p["variant"])][0] += ok; res[(p["family"], p["variant"])][1] += 1
            f.write(json.dumps({"family": p["family"], "variant": p["variant"], "pair": p["pair"], "ok": ok,
                                    "tagged": " ".join(f"{w}/{x}" for w, x in zip(p["words"], l))}, ensure_ascii=False, sort_keys=True) + "\n")
    md = ["| family | variant | pass |", "|---|---|---|"]
    for (fam, var), (ok, n) in sorted(res.items()):
        md.append(f"| {fam} | {var} | {ok}/{n} |")
    (out / "probe.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
