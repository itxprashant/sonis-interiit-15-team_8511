"""Inputs of the optional-directions study (CPU, laptop). Each command writes under ``inputs/``.

    python -m eval.experiments.ps_optional.build probe      # §4.3 S1: minimal-pair names x carriers x written forms
    python -m eval.experiments.ps_optional.build fixword    # §4.1 W1: names said wrong, in reply carriers
    python -m eval.experiments.ps_optional.build realedit   # §4.1 W2: names that replace a word of a real recording
    python -m eval.experiments.ps_optional.build s2         # §4.3 S2: real names corrected by their sounds
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

from eval.experiments.ps_optional import inventory as I
from eval.experiments.ps_optional import pairs as P

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"

# One carrier per language; the name is the second word (word index 1) and is followed by a fixed right context.
CARRIER = {"hi": "नमस्ते {name} जी, आपकी बुकिंग कन्फर्म हो गई है।",
           "ta": "வணக்கம் {name}, உங்கள் முன்பதிவு உறுதி செய்யப்பட்டது."}
NAME_WORD = 1
# the written forms tried in each carrier (D in a Tamil sentence and T1 in a Hindi one are inline other-script names)
FORMS = {"hi": ("D", "L0", "L1", "T1"), "ta": ("T0", "T1", "T2", "D", "L0", "L1")}
# the script each judge reads a name in
ALIGN_FORM = {"hi": "D", "ta": "T1"}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def tid_of(lang, form, sounds) -> str:
    return hashlib.sha1(f"{lang}|{form}|{sounds}".encode()).hexdigest()[:12]


def cmd_probe(a):
    texts, pairs_out, skipped = {}, [], Counter()
    for lang, forms in FORMS.items():
        for form in forms:
            for s in P.names():
                name = I.render(s, form)
                tid = tid_of(lang, form, s)
                texts[tid] = {"tid": tid, "lang": lang, "form": form, "sounds": s, "name": name,
                                  "text": CARRIER[lang].format(name=name),
                                  "align_text": CARRIER[lang].format(name=I.render(s, ALIGN_FORM[lang])),
                                  "deva": I.render(s, "D"), "tamil": I.render(s, "T1"), "ipa": I.ipa(s)}
            for c in P.contrasts():
                ta, tb = tid_of(lang, form, c["a"]), tid_of(lang, form, c["b"])
                if texts[ta]["text"] == texts[tb]["text"]:
                    skipped[(lang, form, c["sub"])] += 1            # the form cannot write this contrast
                    continue
                pairs_out.append(dict(c, lang=lang, form=form, a_tid=ta, b_tid=tb))
    rows = sorted(texts.values(), key=lambda r: (r["lang"], r["form"], r["sounds"]))
    # a text that two forms write the same way is one clip (same text, voice, seed): keep the first, point the rest
    first = {}
    for r in rows:
        key = (r["lang"], r["text"])
        if key in first:
            r["same_as"] = first[key]
        else:
            first[key] = r["tid"]
    write_jsonl(INPUTS / "probe_s1_texts.jsonl", rows)
    write_jsonl(INPUTS / "probe_s1_pairs.jsonl", pairs_out)
    stats = {"texts": len(rows), "distinct_texts": len(first), "pairs": len(pairs_out),
                 "pairs_by": Counter(f"{p['lang']}/{p['form']}/{p['cls']}" for p in pairs_out),
                 "not_written": {f"{l}/{f}/{s}": n for (l, f, s), n in sorted(skipped.items())}}
    (INPUTS / "probe_s1_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                                encoding="utf-8")
    print(json.dumps({"texts": len(rows), "distinct": len(first), "pairs": len(pairs_out)}, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------------------ fixword
WF_INPUTS = HERE.parent / "written_form" / "inputs"
# reply carriers with the name early, in the middle and late (the name's word index is computed from the template)
FIX_CARRIERS = {
    "hi-en": [("नमस्ते {name} जी, आपकी बुकिंग कन्फर्म हो गई है और टिकट आपके नंबर पर भेज दिया गया है।", 1),
              ("आपकी बुकिंग {name} के नाम पर है, और टिकट आपके नंबर पर भेज दिया गया है।", 2),
              ("आपकी बुकिंग कन्फर्म हो गई है, कृपया कल सुबह डॉक्टर {name} से मिलें।", 10)],
    "ta-en": [("வணக்கம் {name}, உங்கள் முன்பதிவு உறுதி செய்யப்பட்டது, டிக்கெட் உங்கள் எண்ணுக்கு அனுப்பப்பட்டுள்ளது.", 1),
              ("உங்கள் முன்பதிவு {name} என்ற பெயரில் உள்ளது, டிக்கெட் உங்கள் எண்ணுக்கு அனுப்பப்பட்டுள்ளது.", 2),
              ("உங்கள் முன்பதிவு உறுதி செய்யப்பட்டது, நாளை காலை மருத்துவர் {name} அவர்களைச் சந்திக்கவும்.", 7)],
}
HI_FLIPS = ("ASP", "ASPV", "VOI", "VLEN", "RET")
TA_FLIPS = ("LIQ:l-lx", "LIQ:l-zh", "LIQ:lx-zh", "RHO", "EO")


def cmd_fixword(a):
    """W1 items. Names: Aksharantar test named entities of Indian origin with their gold native spelling and IndicXlit's
    beam (the written-form study's N1 and N2 lists). Each name gets one wrong written form W:
      lat   (Hindi) the Latin name, which the voice reads its own way: a real error of the voice
      xlit  IndicXlit's top choice where it differs from gold: a real error of the frontend's transliterator
      flip  the gold spelling with one property changed (aspiration, voicing, length, retroflex in Hindi; ல/ள/ழ, ர/ற,
            short/long e/o in Tamil): a planted error the S1 judges can decide
    and the fix is always the gold spelling G."""
    from eval.experiments.ps_optional.probe_job import DEVA_FLIPS, TAMIL_FLIPS, twins
    rng = random.Random(4)
    with open(WF_INPUTS / "names_n1_xlit.jsonl", encoding="utf-8") as _fh:
        n1 = [json.loads(l) for l in _fh]
    with open(WF_INPUTS / "names_n2_xlit.jsonl", encoding="utf-8") as _fh:
        n2 = [json.loads(l) for l in _fh]
    for r in n1 + n2:
        r["gold"] = unicodedata.normalize("NFC", r["gold"])
        r["x1"] = unicodedata.normalize("NFC", r["xlit"][0][0])
    used, items = set(), []

    def take(pool, kind, n, pair):
        pool = [r for r in pool if r["key"] not in used]
        rng.shuffle(pool)
        got = 0
        for r in pool:
            if got >= n:
                break
            if kind == "lat":
                wrong, align, cls = r["key"].capitalize(), r["x1"], None
            elif kind == "xlit":
                if r["x1"] == r["gold"]:
                    continue
                wrong, align, cls = r["x1"], r["x1"], None
            else:
                flips = DEVA_FLIPS if pair == "hi-en" else TAMIL_FLIPS
                opts = [(c, tw) for c in (HI_FLIPS if pair == "hi-en" else TA_FLIPS) for _, tw in twins(r["gold"], flips[c])]
                if not opts:
                    continue
                cls, wrong = rng.choice(opts)
                align = wrong
            used.add(r["key"])
            items.append({"pair": pair, "kind": kind, "key": r["key"], "gold": r["gold"], "wrong": wrong, "align_wrong": align, "cls": cls,
                              "x1": r["x1"]})
            got += 1

    hi2 = [r for r in n2 if r["pair"] == "hi-en"]
    ta1 = [r for r in n1 if r["pair"] == "ta-en"]
    take(hi2, "xlit", a.per_kind, "hi-en")
    take(hi2, "flip", a.per_kind, "hi-en")
    take(hi2, "lat", a.per_kind, "hi-en")
    take(ta1, "xlit", a.per_kind, "ta-en")
    take(ta1, "flip", a.per_kind, "ta-en")
    for pair in ("hi-en", "ta-en"):
        mine = [it for it in items if it["pair"] == pair]
        for k, it in enumerate(mine):
            tmpl, _ = FIX_CARRIERS[pair][k % 3]
            word = next(i for i, w in enumerate(tmpl.split()) if "{name}" in w)
            it.update(item=hashlib.sha1(f"w1|{pair}|{it['key']}".encode()).hexdigest()[:10], template=k % 3, word=word,
                      text_wrong=tmpl.format(name=it["wrong"]), text_gold=tmpl.format(name=it["gold"]),
                      align_wrong=tmpl.format(name=it["align_wrong"]))
    write_jsonl(INPUTS / "fixword_w1.jsonl", items)
    print(json.dumps({"items": len(items), "by": Counter(f"{i['pair']}/{i['kind']}" for i in items),
                          "flips": Counter(i["cls"] for i in items if i["cls"])}, ensure_ascii=False))


def cmd_fixword_c(a):
    """W1c (confirmation on fresh names): Hindi names from N2's list not used in W1 (40 `xlit` where IndicXlit's top
    choice differs from gold, 40 `lat`), Tamil names from Aksharantar's test named entities not in N1/N2 (80 `xlit`,
    IndicXlit beam-8 of run `w1c_xlit2`), in the same three carriers per language, seed 4."""
    tag = getattr(a, "tag", "w1c")
    rng = random.Random(f"4|{tag}")
    w1 = {json.loads(l)["key"] for f in ("fixword_w1.jsonl", "fixword_w1c.jsonl") if (INPUTS / f).exists() and (tag != "w1c" or f == "fixword_w1.jsonl")
          for l in open(INPUTS / f, encoding="utf-8")}  # noqa: SIM115 - handle kept open or lazy (frozen study)
    with open(WF_INPUTS / "names_n2_xlit.jsonl", encoding="utf-8") as _fh:
        n2 = [json.loads(l) for l in _fh]
    with open(INPUTS / "names_w1c_xlit.jsonl", encoding="utf-8") as _fh:
        tc = [json.loads(l) for l in _fh]
    tc = [r for r in tc if r["key"] not in w1]
    for r in n2 + tc:
        r["gold"] = unicodedata.normalize("NFC", r["gold"])
        r["x1"] = unicodedata.normalize("NFC", r["xlit"][0][0])
    hi = [r for r in n2 if r["pair"] == "hi-en" and r["key"] not in w1]
    rng.shuffle(hi)
    rng.shuffle(tc)
    items, used = [], set()
    for kind, pool, n, pair in (("xlit", hi, 40, "hi-en"), ("lat", hi, 40, "hi-en"), ("xlit", tc, 80, "ta-en")):
        got = 0
        for r in pool:
            if got >= n or r["key"] in used:
                continue
            if kind == "xlit" and r["x1"] == r["gold"]:
                continue
            wrong = r["key"].capitalize() if kind == "lat" else r["x1"]
            used.add(r["key"])
            items.append({"pair": pair, "kind": kind, "key": r["key"], "gold": r["gold"], "wrong": wrong, "align_wrong": r["x1"], "cls": None, "x1": r["x1"]})
            got += 1
    for pair in ("hi-en", "ta-en"):
        for k, it in enumerate([i for i in items if i["pair"] == pair]):
            tmpl, _ = FIX_CARRIERS[pair][k % 3]
            word = next(i for i, w in enumerate(tmpl.split()) if "{name}" in w)
            it.update(item=hashlib.sha1(f"{tag}|{pair}|{it['key']}".encode()).hexdigest()[:10], template=k % 3, word=word,
                      text_wrong=tmpl.format(name=it["wrong"]), text_gold=tmpl.format(name=it["gold"]),
                      align_wrong=tmpl.format(name=it["align_wrong"]))
    write_jsonl(INPUTS / f"fixword_{tag}.jsonl", items)
    print(json.dumps({"items": len(items), "by": Counter(f"{i['pair']}/{i['kind']}" for i in items)}))


def cmd_fixsound(a):
    """W5: S2's Tamil-side names (Hindi-origin, with a voiced or aspirated stop) in their Tamil reply carriers. The source
    writes the name's sounds in Tamil script (what a Tamil reply writes today); the fix is what ``correct.py`` renders
    from the same sounds for a Tamil reply (the S1 map's choice); twins: S2's voicing and aspiration twins."""
    from eval.experiments.ps_optional.correct import load_map, render_for
    smap = load_map()
    with open(INPUTS / "probe_s2_texts.jsonl", encoding="utf-8") as _fh:
        texts = [json.loads(l) for l in _fh]
    with open(INPUTS / "probe_s2_pairs.jsonl", encoding="utf-8") as _fh:
        pairs = [json.loads(l) for l in _fh]
    # W5: Tamil replies, the name in Tamil script (T1); W5b (--side hi): Hindi replies, a Tamil name with ழ in Devanagari
    # with ल (Dl: what a Hindi reply writes today); the fix is the map's form for the reply's language either way
    lang, src_form, prefix, out = ("ta", "T1", "w5", "fixsound_w5.jsonl") if a.side == "ta" else ("hi", "Dl", "w5b", "fixsound_w5b.jsonl")
    items, forms = [], Counter()
    for t in texts:
        if t["lang"] != lang or t["form"] != src_form or t["judge_only"]:
            continue
        tw = [{"cls": p["cls"], "sounds": p["b"]} for p in pairs if p["a_tid"] == t["tid"]]
        if not tw:
            continue
        choice = render_for(t["sounds"], lang, smap)["choice"]
        forms[choice["form"]] += 1
        tmpl = t["template"]
        items.append({"item": f"{prefix}{t['item']}", "pair": f"{lang}-en", "kind": "sound", "key": t["item"], "sounds": t["sounds"], "twins": tw,
                          "wrong": t["name"], "gold": choice["text"], "gold_form": choice["form"], "src_form": src_form, "word": t["word"],
                          "template": tmpl, "text_wrong": tmpl.format(name=t["name"]), "text_gold": tmpl.format(name=choice["text"]),
                          "align_wrong": tmpl.format(name=t["name"])})
    write_jsonl(INPUTS / out, items)
    print(json.dumps({"items": len(items), "forms": forms, "twins": Counter(x["cls"] for it in items for x in it["twins"])}))


def cmd_realedit(a):
    """W2's new words: gold native spellings of Aksharantar Indian-origin names (N2's Hindi list, N1's Tamil list), 3-10
    characters, shuffled (seed 4)."""
    rng = random.Random(4)
    out = []
    for lang, f, pair in (("hi", "names_n2_xlit.jsonl", "hi-en"), ("ta", "names_n1_xlit.jsonl", "ta-en")):
        with open(WF_INPUTS / f, encoding="utf-8") as _fh:
            rows = [json.loads(l) for l in _fh]
        rows = [r for r in rows if r["pair"] == pair and 3 <= len(unicodedata.normalize("NFC", r["gold"])) <= 10]
        rng.shuffle(rows)
        out += [{"lang": lang, "key": r["key"], "gold": unicodedata.normalize("NFC", r["gold"])} for r in rows]
    write_jsonl(INPUTS / "realedit_names.jsonl", out)
    print(json.dumps({"names": len(out), "by": Counter(r["lang"] for r in out)}))


AK = HERE.parents[2] / "outputs" / "ps_optional" / "aksharantar"
TAMIL_ZH_NAMES = [("அழகு", "azhagu"), ("அழகேசன்", "azhagesan"), ("அழகர்சாமி", "azhagarsamy"), ("அழகப்பன்", "azhagappan"),
                  ("அழகம்மை", "azhagammai"), ("தமிழ்செல்வன்", "tamizhselvan"), ("தமிழரசன்", "tamizharasan"), ("தமிழரசி", "tamizharasi"),
                  ("தமிழ்ச்செல்வி", "tamizhselvi"), ("எழில்", "ezhil"), ("எழிலரசி", "ezhilarasi"), ("எழிலன்", "ezhilan"),
                  ("பழனி", "pazhani"), ("பழனிவேல்", "pazhanivel"), ("பழனிசாமி", "pazhanisamy"), ("குழலி", "kuzhali"),
                  ("பூங்குழலி", "poonguzhali"), ("மொழி", "mozhi"), ("யாழினி", "yazhini"), ("யாழ்மொழி", "yazhmozhi"),
                  ("மகிழன்", "magizhan"), ("மகிழ்நன்", "magizhnan"), ("வழுதி", "vazhudhi"), ("இளங்கோவழகன்", "ilangovazhagan")]
STOPS_VOICED = {"g": "k", "gh": "kh", "j": "c", "jh": "ch", "dx": "tx", "dxh": "txh", "d": "t", "dh": "th", "b": "p", "bh": "ph"}
DEASPIRATE = {"kh": "k", "gh": "g", "ch": "c", "jh": "j", "txh": "tx", "dxh": "dx", "th": "t", "dh": "d", "ph": "p", "bh": "b"}


def s2_twins(syms, kind):
    """One twin per property to judge: Hindi names, each aspirated stop deaspirated (ASP) and each voiced stop devoiced
    (VOI); Tamil names, each ழ as ல (ZH)."""
    out = []
    for k, x in enumerate(syms):
        if kind == "hindi":
            if x in DEASPIRATE:
                out.append(("ASP", syms[:k] + [DEASPIRATE[x]] + syms[k + 1:]))
            if x in STOPS_VOICED:
                out.append(("VOI", syms[:k] + [STOPS_VOICED[x]] + syms[k + 1:]))
        elif x == "zh":
            out.append(("ZH", syms[:k] + ["l"] + syms[k + 1:]))
    return out


def cmd_s2(a):
    """S2: real Indian-origin names whose sounds the reply's own script cannot write. Hindi names (Aksharantar test,
    gold Devanagari, with a voiced or aspirated stop) in the Tamil reply carriers: written in Tamil script (T1), inline
    Devanagari (D) or Latin (L0). Tamil names with ழ (Aksharantar test, gold Tamil) in the Hindi carriers: the usual
    Hindi spelling with ल for ழ (`Dl`), Latin with zh (L0), inline Tamil (T1). Names not in the N1/N2 lists, seed 4."""
    rng = random.Random(4)
    used = {json.loads(l)["key"] for f in ("names_n1_xlit.jsonl", "names_n2_xlit.jsonl") for l in open(WF_INPUTS / f, encoding="utf-8")}  # noqa: SIM115 - handle kept open or lazy (frozen study)
    texts, pairs = {}, []

    def add(lang, form, syms, name, item, tmpl, word, judge_only=False):
        sounds = " ".join(syms)
        tid = hashlib.sha1(f"s2|{lang}|{form}|{item}|{sounds}".encode()).hexdigest()[:12]
        align = I.render(sounds, "D" if lang == "hi" else "T1")
        texts[tid] = {"tid": tid, "lang": lang, "form": form, "sounds": sounds, "name": name, "item": item, "template": tmpl, "word": word,
                          "text": tmpl.format(name=name), "align_text": tmpl.format(name=align), "deva": I.render(sounds, "D"),
                          "tamil": I.render(sounds, "T1"), "ipa": I.ipa(sounds), "judge_only": judge_only}
        return tid

    for lang, src, kind, pair in (("ta", "hin_test.json", "hindi", "ta-en"), ("hi", None, "tamil", "hi-en")):
        if src:
            with open(AK / src, encoding="utf-8") as _fh:
                rows = [json.loads(l) for l in _fh]
            rows = [r for r in rows if r["source"] == "AK-NEI" and r["english word"] not in used]
        else:                      # Aksharantar's Tamil named entities have ழ in 2 of 1,216: common Tamil names with ழ instead
            rows = [{"native word": w, "english word": k} for w, k in TAMIL_ZH_NAMES]
        rng.shuffle(rows)
        chosen = []
        for r in rows:
            gold = unicodedata.normalize("NFC", r["native word"])
            syms = I.deva_symbols(gold) if kind == "hindi" else I.tamil_symbols(gold)
            if not syms or not set(syms) <= I.SYMBOLS:
                continue
            tw = s2_twins(syms, kind)
            if not tw or len(syms) < 3:
                continue
            chosen.append((r, gold, syms, tw))
            if len(chosen) >= a.per_side:
                break
        for k, (r, gold, syms, tw) in enumerate(chosen):
            tmpl, _ = FIX_CARRIERS[pair][k % 3]
            word = next(i for i, w in enumerate(tmpl.split()) if "{name}" in w)
            item = f"{lang}{k:03d}"
            plain = {"zh": "l", "nn": "n", "lx": "l", "rx": "r", "e": "ee", "o": "oo"}   # the usual Hindi spelling of a Tamil name
            forms = {"T1": syms, "D": syms, "L0": syms} if kind == "hindi" else \
                    {"Dl": [plain.get(x, x) for x in syms], "L0": syms, "T1": syms}
            for form, fs in forms.items():
                rend = "D" if form == "Dl" else form
                spoken = gold if (kind == "tamil" and form == "T1") else I.render(" ".join(fs), rend)   # inline Tamil: the gold
                own = add(lang, form, syms, spoken, item, tmpl, word)
                for cls, t in tw:
                    twin = add(lang, form, t, I.render(" ".join(t), rend), item, tmpl, word, judge_only=True)
                    pairs.append({"cls": cls, "sub": cls, "item": item, "lang": lang, "form": form, "a": " ".join(syms), "b": " ".join(t),
                                      "a_tid": own, "b_tid": twin, "gold": gold, "key": r["english word"]})
    rows = sorted(texts.values(), key=lambda t: (t["lang"], t["item"], t["form"], t["judge_only"]))
    write_jsonl(INPUTS / "probe_s2_texts.jsonl", rows)
    write_jsonl(INPUTS / "probe_s2_pairs.jsonl", pairs)
    print(json.dumps({"texts": len(rows), "spoken": sum(not t["judge_only"] for t in rows), "pairs": len(pairs),
                          "by": Counter(f"{p['lang']}/{p['form']}/{p['cls']}" for p in pairs)}, ensure_ascii=False))


# W7: brand terms (the PS's "a mispronounced name or brand term"). Latin as an agent's text would carry it; the fix is
# a native-script respelling (Devanagari / Tamil script), the form the written-form study found to work better in Tamil.
# One whitespace token each; `acr`: an acronym said as letter names.
BRANDS = [
    ("Flipkart", "फ्लिपकार्ट", "ஃபிளிப்கார்ட்", "word"), ("Amazon", "अमेज़न", "அமேசான்", "word"),
    ("Swiggy", "स्विगी", "ஸ்விக்கி", "word"), ("Zomato", "ज़ोमैटो", "ஸொமாட்டோ", "word"),
    ("PhonePe", "फ़ोनपे", "ஃபோன்பே", "word"), ("Paytm", "पेटीएम", "பேடிஎம்", "word"),
    ("Airtel", "एयरटेल", "ஏர்டெல்", "word"), ("Jio", "जियो", "ஜியோ", "word"),
    ("Vodafone", "वोडाफ़ोन", "வோடஃபோன்", "word"), ("Myntra", "मिंत्रा", "மிந்த்ரா", "word"),
    ("Nykaa", "नायका", "நைக்கா", "word"), ("Ola", "ओला", "ஓலா", "word"),
    ("Uber", "उबर", "ஊபர்", "word"), ("Rapido", "रैपिडो", "ரேபிடோ", "word"),
    ("MakeMyTrip", "मेकमाईट्रिप", "மேக்மைட்ரிப்", "word"), ("Meesho", "मीशो", "மீஷோ", "word"),
    ("BigBasket", "बिगबास्केट", "பிக்பாஸ்கெட்", "word"), ("Zepto", "ज़ेप्टो", "ஜெப்டோ", "word"),
    ("Blinkit", "ब्लिंकिट", "பிளிங்கிட்", "word"), ("Dunzo", "डंज़ो", "டன்சோ", "word"),
    ("Ajio", "अजियो", "அஜியோ", "word"), ("Snapdeal", "स्नैपडील", "ஸ்நாப்டீல்", "word"),
    ("Lenskart", "लेंसकार्ट", "லென்ஸ்கார்ட்", "word"), ("Practo", "प्रैक्टो", "பிராக்டோ", "word"),
    ("Cred", "क्रेड", "க்ரெட்", "word"), ("Groww", "ग्रो", "க்ரோ", "word"),
    ("Zerodha", "ज़ेरोधा", "செரோதா", "word"), ("Policybazaar", "पॉलिसीबाज़ार", "பாலிசிபஜார்", "word"),
    ("Netflix", "नेटफ्लिक्स", "நெட்ஃபிளிக்ஸ்", "word"), ("Hotstar", "हॉटस्टार", "ஹாட்ஸ்டார்", "word"),
    ("Spotify", "स्पॉटिफ़ाई", "ஸ்பாட்டிஃபை", "word"), ("WhatsApp", "व्हाट्सऐप", "வாட்ஸ்அப்", "word"),
    ("Google", "गूगल", "கூகுள்", "word"), ("Samsung", "सैमसंग", "சாம்சங்", "word"),
    ("Kotak", "कोटक", "கோடக்", "word"), ("Axis", "ऐक्सिस", "ஆக்சிஸ்", "word"),
    ("Indigo", "इंडिगो", "இண்டிகோ", "word"), ("Decathlon", "डेकाथलॉन", "டெகாத்லான்", "word"),
    ("Dominos", "डोमिनोज़", "டோமினோஸ்", "word"), ("Reliance", "रिलायंस", "ரிலையன்ஸ்", "word"),
    ("Infosys", "इंफ़ोसिस", "இன்ஃபோசிஸ்", "word"), ("Bajaj", "बजाज", "பஜாஜ்", "word"),
    ("IRCTC", "आईआरसीटीसी", "ஐஆர்சிடிசி", "acr"), ("HDFC", "एचडीएफसी", "ஹெச்டிஎஃப்சி", "acr"),
    ("ICICI", "आईसीआईसीआई", "ஐசிஐசிஐ", "acr"), ("SBI", "एसबीआई", "எஸ்பிஐ", "acr"),
    ("LIC", "एलआईसी", "எல்ஐசி", "acr"), ("BSNL", "बीएसएनएल", "பிஎஸ்என்எல்", "acr"),
]
BRAND_CARRIERS = {
    "hi-en": ["आपका {name} अकाउंट अपडेट हो गया है, धन्यवाद।",
              "कृपया {name} ऐप खोलें और अपना रेफरेंस नंबर देखें।",
              "आपकी शिकायत {name} की टीम को भेज दी गई है, और जवाब जल्द आएगा।"],
    "ta-en": ["உங்கள் {name} கணக்கு புதுப்பிக்கப்பட்டது, நன்றி.",
              "தயவுசெய்து {name} செயலியைத் திறந்து உங்கள் குறிப்பு எண்ணைப் பார்க்கவும்.",
              "உங்கள் புகார் {name} குழுவுக்கு அனுப்பப்பட்டுள்ளது, விரைவில் பதில் வரும்."],
}


def cmd_brands(a):
    """W7 items: every brand in both pairs; `wrong` the Latin brand, `gold` its native-script respelling; the source is
    aligned to the respelling (MMS has no Latin), so `align_wrong` = `text_gold`; template by a hash per pair."""
    items = []
    for pair, col in (("hi-en", 1), ("ta-en", 2)):
        for b in BRANDS:
            lat, gold, shape = b[0], b[col], b[3]
            k = int(hashlib.sha1(f"w7|{pair}|{lat}".encode()).hexdigest(), 16) % 3
            tmpl = BRAND_CARRIERS[pair][k]
            word = next(i for i, w in enumerate(tmpl.split()) if "{name}" in w)
            items.append({"item": hashlib.sha1(f"w7|{pair}|{lat}".encode()).hexdigest()[:10], "pair": pair, "kind": "lat", "shape": shape,
                              "key": lat.lower(), "wrong": lat, "gold": gold, "x1": gold, "cls": None, "template": k, "word": word,
                              "text_wrong": tmpl.format(name=lat), "text_gold": tmpl.format(name=gold), "align_wrong": tmpl.format(name=gold)})
    write_jsonl(INPUTS / "fixword_w7.jsonl", items)
    print(json.dumps({"items": len(items), "by": Counter(f"{i['pair']}/{i['shape']}" for i in items),
                          "templates": Counter(f"{i['pair']}/{i['template']}" for i in items)}))


def cmd_demo(a):
    """``fix_word.py`` demo cases: two per tested path, picked by a hash of the item (not by how the edit came out), all
    in the team speaker's voice; audio paths relative to the workspace's ``runs``. Our replies (W1d, broken units, by
    spelling; W7 brands; W5 / W5b by sounds) are edited with the voice's prompt as in those runs; real recordings (W2b)
    without a prompt, as in W2b."""
    rj = lambda f: [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]  # noqa: SIM115 - handle kept open or lazy (frozen study)
    h = lambda x: hashlib.sha1(f"demo|{x}".encode()).hexdigest()
    sha = lambda x: hashlib.sha1(x.encode()).hexdigest()[:16]
    rid = lambda item, voice, arm: sha(f"w1|{item}|{voice}|{arm}")
    runs = HERE.parents[2] / "outputs" / "ps_optional" / "runs"
    cases = []
    # W1d: our reply with a name said wrong, fixed by spelling (broken units by W1's definition, from W1d's measures)
    w1d = {it["item"]: it for it in rj(INPUTS / "fixword_w1d.jsonl")}
    mea = {r["id"]: r for r in rj(runs / "w1d_member_k" / "out" / "measure.jsonl")}
    for pair in ("hi-en", "ta-en"):
        lang = pair[:2]
        voice = f"member_k_pvcmix_{lang}"
        ok = []
        for it in w1d.values():
            s_, g_ = mea.get(rid(it["item"], voice, "src"), {}), mea.get(rid(it["item"], voice, "regen"), {})
            if it["pair"] == pair and s_.get("gop_gold") is not None and g_.get("gop_gold") is not None and s_["gop_gold"] < g_["gop_gold"] - 0.25:
                ok.append(it)
        it = min(ok, key=lambda x: h(x["item"]))
        cases.append({"name": f"reply_{lang}_name", "note": "our reply, a name said wrong, fixed by spelling (W1d)", "lang": lang, "voice": voice,
                          "audio": f"w1d_member_k/out/raw/{rid(it['item'], voice, 'src')}.flac", "text": it["text_wrong"],
                          "align_text": it["align_wrong"], "word": it["word"], "new": it["gold"]})
    # W7: a Latin brand in our reply, fixed by its native respelling
    for pair in ("hi-en", "ta-en"):
        lang = pair[:2]
        voice = f"member_k_pvcmix_{lang}"
        it = min((x for x in rj(INPUTS / "fixword_w7.jsonl") if x["pair"] == pair), key=lambda x: h(x["item"]))
        cases.append({"name": f"reply_{lang}_brand", "note": "our reply, a Latin brand, fixed by its native respelling (W7)", "lang": lang,
                          "voice": voice, "audio": f"w7_member_k/out/raw/{rid(it['item'], voice, 'src')}.flac", "text": it["text_wrong"],
                          "align_text": it["align_wrong"], "word": it["word"], "new": it["gold"]})
    # W5 / W5b: fixed by sounds (the S1 map writes the word)
    for fname, run, lang, note in (("fixsound_w5.jsonl", "w5_member_k", "ta", "a Hindi name in a Tamil reply, fixed by its sounds (W5)"),
                                   ("fixsound_w5b.jsonl", "w5b_member_k", "hi", "a Tamil name with ழ in a Hindi reply, fixed by its sounds (W5b)")):
        voice = f"member_k_pvcmix_{lang}"
        its = sorted((x for x in rj(INPUTS / fname) if x["gold_form"] != x.get("src_form", "T1")), key=lambda x: h(x["item"]))[:2]
        for k, it in enumerate(its):
            cases.append({"name": f"sounds_{lang}_{k}", "note": note, "lang": lang, "voice": voice, "audio": f"{run}/out/raw/{rid(it['item'], voice, 'src')}.flac",
                              "text": it["text_wrong"], "align_text": it["align_wrong"], "word": it["word"], "sounds": it["sounds"]})
    # W2b: a real studio recording, one word replaced, no prompt
    w2b = rj(runs / "w2b_main" / "out" / "items.jsonl")
    for lang in ("hi", "ta"):
        it = min((x for x in w2b if x["lang"] == lang), key=lambda x: h(x["item"]))
        cases.append({"name": f"real_{lang}", "note": "a real studio recording (IndicTTS), one word replaced (W2b)", "lang": lang,
                          "audio": f"w2b_main/out/orig/{it['item']}.wav", "text": it["text_old"], "word": it["word"], "new": it["new"]})
    write_jsonl(INPUTS / "demo_fix_word.jsonl", cases)
    for c in cases:
        print(c["name"], "|", c["text"].split()[c["word"]], "->", c.get("new") or c.get("sounds"))


# W8: fresh Tamil items for the length guard (README W8): brands not in BRANDS, Tamil respellings; one token each
BRANDS_W8 = [
    ("Bisleri", "பிஸ்லெரி", "word"), ("Britannia", "பிரிட்டானியா", "word"), ("Cadbury", "கேட்பரி", "word"),
    ("Colgate", "கோல்கேட்", "word"), ("Dettol", "டெட்டால்", "word"), ("Dabur", "டாபர்", "word"),
    ("Haldiram", "ஹல்டிராம்", "word"), ("Horlicks", "ஹார்லிக்ஸ்", "word"), ("Lakme", "லாக்மே", "word"),
    ("Maggi", "மேகி", "word"), ("Nestle", "நெஸ்லே", "word"), ("Pepsodent", "பெப்சோடென்ட்", "word"),
    ("Raymond", "ரேமண்ட்", "word"), ("Titan", "டைட்டன்", "word"), ("Tanishq", "தனிஷ்க்", "word"),
    ("Bata", "பாட்டா", "word"), ("Puma", "பூமா", "word"), ("Adidas", "அடிடாஸ்", "word"),
    ("Nike", "நைக்", "word"), ("Sony", "சோனி", "word"), ("Philips", "பிலிப்ஸ்", "word"),
    ("Whirlpool", "வேர்ல்பூல்", "word"), ("Godrej", "கோத்ரெஜ்", "word"), ("Havells", "ஹேவல்ஸ்", "word"),
    ("Hyundai", "ஹூண்டாய்", "word"), ("Maruti", "மாருதி", "word"), ("Mahindra", "மஹிந்திரா", "word"),
    ("Toyota", "டொயோட்டா", "word"), ("Honda", "ஹோண்டா", "word"), ("Yamaha", "யமஹா", "word"),
    ("Bosch", "போஷ்", "word"), ("Lenovo", "லெனோவோ", "word"), ("Xiaomi", "ஷியோமி", "word"),
    ("Oppo", "ஒப்போ", "word"), ("Vivo", "விவோ", "word"), ("Realme", "ரியல்மி", "word"),
    ("OnePlus", "ஒன்ப்ளஸ்", "word"), ("Apollo", "அப்போலோ", "word"), ("Medplus", "மெட்ப்ளஸ்", "word"),
    ("Pharmeasy", "ஃபார்மீசி", "word"), ("Instamart", "இன்ஸ்டாமார்ட்", "word"), ("Starbucks", "ஸ்டார்பக்ஸ்", "word"),
    ("KFC", "கேஎஃப்சி", "acr"), ("PNB", "பிஎன்பி", "acr"), ("IOB", "ஐஓபி", "acr"),
    ("UPI", "யூபிஐ", "acr"), ("TVS", "டிவிஎஸ்", "acr"), ("ACT", "ஏசிடி", "acr"),
]


def cmd_fixword_w8(a):
    """W8 items (Tamil only): 48 brands not in W7 (Latin -> Tamil respelling, W7's carriers) and 80 Tamil names of the
    W1c pool used in none of W1/W1c/W1d, the wrong form IndicXlit's *second* choice (its top choice equals gold for
    nearly all of them), W1's carriers; templates in turn, seed 4."""
    rng = random.Random("4|w8")
    used = {json.loads(l)["key"] for f in ("fixword_w1.jsonl", "fixword_w1c.jsonl", "fixword_w1d.jsonl") for l in open(INPUTS / f, encoding="utf-8")}  # noqa: SIM115 - handle kept open or lazy (frozen study)
    w7 = {b[0] for b in BRANDS}
    items = []
    for k, (lat, gold, shape) in enumerate(BRANDS_W8):
        assert lat not in w7
        tmpl = BRAND_CARRIERS["ta-en"][k % 3]
        word = next(i for i, w in enumerate(tmpl.split()) if "{name}" in w)
        items.append({"item": hashlib.sha1(f"w8|brand|{lat}".encode()).hexdigest()[:10], "pair": "ta-en", "kind": "lat", "shape": shape, "subset": "brand",
                          "key": lat.lower(), "wrong": lat, "gold": gold, "x1": gold, "cls": None, "template": k % 3, "word": word,
                          "text_wrong": tmpl.format(name=lat), "text_gold": tmpl.format(name=gold), "align_wrong": tmpl.format(name=gold)})
    with open(INPUTS / "names_w1c_xlit.jsonl", encoding="utf-8") as _fh:
        pool = [json.loads(l) for l in _fh]
    n = lambda x: unicodedata.normalize("NFC", x)
    pool = [r for r in pool if r["key"] not in used and len(r["xlit"]) > 1 and n(r["xlit"][1][0]) != n(r["gold"])]
    rng.shuffle(pool)
    for k, r in enumerate(pool[:80]):
        tmpl, _ = FIX_CARRIERS["ta-en"][k % 3]
        word = next(i for i, w in enumerate(tmpl.split()) if "{name}" in w)
        wrong, gold = n(r["xlit"][1][0]), n(r["gold"])
        items.append({"item": hashlib.sha1(f"w8|name|{r['key']}".encode()).hexdigest()[:10], "pair": "ta-en", "kind": "xlit", "subset": "name",
                          "key": r["key"], "wrong": wrong, "gold": gold, "x1": wrong, "cls": None, "template": k % 3, "word": word,
                          "text_wrong": tmpl.format(name=wrong), "text_gold": tmpl.format(name=gold), "align_wrong": tmpl.format(name=wrong)})
    write_jsonl(INPUTS / "fixword_w8.jsonl", items)
    print(json.dumps({"items": len(items), "by": Counter(f"{i['subset']}/{i['kind']}" for i in items)}))


def cmd_realedit_brands(a):
    """W2c: the brand respellings as the new words of real recordings (Hindi: W7's 48; Tamil: W7's and W8's 96)."""
    rows = [{"gold": b[1], "key": b[0].lower(), "latin": b[0], "lang": "hi"} for b in BRANDS]
    rows += [{"gold": b[2], "key": b[0].lower(), "latin": b[0], "lang": "ta"} for b in BRANDS]
    rows += [{"gold": b[1], "key": b[0].lower(), "latin": b[0], "lang": "ta"} for b in BRANDS_W8]
    write_jsonl(INPUTS / "realedit_brands.jsonl", rows)
    print(json.dumps({"rows": len(rows), "by": Counter(r["lang"] for r in rows)}))


def cmd_l2(a):
    """L2 (README): a listening check of the S2 map. Tamil replies with a Hindi-origin name; per name one twin pair (one
    property: ASP names first, then VOI, by a hash order), three clips in the team speaker's voice: T1 (the name in Tamil
    script, from `s2_main`), D_a (the name in inline Devanagari, from `s2_main`) and D_b (the twin written in inline
    Devanagari: synthesised by ``probe_job`` from ``probe_l2_texts.jsonl`` under the same seed as D_a)."""
    rj = lambda f: [json.loads(l) for l in open(INPUTS / f, encoding="utf-8") if l.strip()]  # noqa: SIM115 - handle kept open or lazy (frozen study)
    texts = {t["tid"]: t for t in rj("probe_s2_texts.jsonl")}
    pairs = [p_ for p_ in rj("probe_s2_pairs.jsonl") if p_["lang"] == "ta" and p_["cls"] in ("VOI", "ASP")]
    h = lambda x: hashlib.sha1(f"l2|{x}".encode()).hexdigest()
    by_item = {}
    for p_ in sorted(pairs, key=lambda q: (q["cls"] != "ASP", h(q["item"] + q["b"]))):
        if p_["form"] == "D" and p_["item"] not in by_item:
            by_item[p_["item"]] = p_
    asp = sorted([q for q in by_item.values() if q["cls"] == "ASP"], key=lambda q: h(q["item"]))
    voi = sorted([q for q in by_item.values() if q["cls"] == "VOI"], key=lambda q: h(q["item"]))
    chosen = (asp + voi)[:a.names] if len(asp) < a.names // 2 else asp[:a.names // 2] + voi[:a.names - a.names // 2]
    out_t, out_p, items = [], [], []
    for d in chosen:
        t1 = next(q for q in pairs if q["form"] == "T1" and q["item"] == d["item"] and q["b"] == d["b"])
        ta, tb = texts[d["a_tid"]], texts[d["b_tid"]]
        out_t.append(dict(ta, judge_only=True))
        out_t.append(dict(tb, judge_only=False))
        out_p.append(d)
        items.append({"item": d["item"], "cls": d["cls"], "key": d["key"], "a": d["a"], "b": d["b"], "name_a": ta["name"], "name_b": tb["name"],
                          "t1_tid": t1["a_tid"], "da_tid": d["a_tid"], "db_tid": d["b_tid"]})
    write_jsonl(INPUTS / "probe_l2_texts.jsonl", out_t)
    write_jsonl(INPUTS / "probe_l2_pairs.jsonl", out_p)
    write_jsonl(INPUTS / "listen_l2_items.jsonl", items)
    print(len(items), "names:", sum(i["cls"] == "ASP" for i in items), "ASP,", sum(i["cls"] == "VOI" for i in items), "VOI")
    for i in items[:6]:
        print(" ", i["cls"], i["name_a"], "/", i["name_b"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe")
    fw = sub.add_parser("fixword")
    fw.add_argument("--per-kind", type=int, default=40)
    sub.add_parser("realedit")
    fs = sub.add_parser("fixsound")
    fs.add_argument("--side", choices=("ta", "hi"), default="ta")
    fc = sub.add_parser("fixword-c")
    fc.add_argument("--tag", default="w1c")
    s2 = sub.add_parser("s2")
    s2.add_argument("--per-side", type=int, default=60)
    sub.add_parser("brands")
    sub.add_parser("demo")
    sub.add_parser("fixword-w8")
    sub.add_parser("realedit-brands")
    l2 = sub.add_parser("l2")
    l2.add_argument("--names", type=int, default=24)
    a = p.parse_args(argv)
    {"probe": cmd_probe, "fixword": cmd_fixword, "realedit": cmd_realedit, "s2": cmd_s2, "fixword-c": cmd_fixword_c, "fixsound": cmd_fixsound, "l2": cmd_l2, "brands": cmd_brands, "demo": cmd_demo, "fixword-w8": cmd_fixword_w8, "realedit-brands": cmd_realedit_brands}[a.cmd](a)


if __name__ == "__main__":
    main()
