"""P1 meta-pattern sweep. Reads gemma_v1 (train), eval validation gold, hand-written (aggregate only).
Run: python -m tagger.experiments.two_level.p1.sweep_meta   -> meta_patterns.md + meta_patterns_tables.json
Spans = maximal runs of one non-PLAIN tag over mask==1 tokens (adjacent same-class facts are merged in the data)."""
import collections
import gzip
import itertools
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
C = collections.Counter
CONN = {"to","se","-","–","—","/","x","X","aur","or","and","la","il","mudhal","varai","tak","till","ya","से","तक","और","या","तो","முதல்","வரை","மற்றும்","to.","upto","thru"}
SCALE = {"k","lakh","lakhs","lac","crore","cr","crores","million","billion","hazaar","hazar","thousand","हज़ार","हजार","लाख","करोड़","करोड","ஆயிரம்","லட்சம்","கோடி","m","bn","mn","l"}
CUR = {"rs","rs.","rupees","rupaye","rupee","rupya","rupay","inr","dollars","dollar","usd","रुपए","रुपये","रुपया","रु","रु.","ரூபாய்","ரூ","ரூ.","₹"}
MON = {"jan","january","feb","february","mar","march","apr","april","may","jun","june","jul","july","aug","august","sep","sept","september","oct","october","nov","november","dec","december","जनवरी","फरवरी","मार्च","अप्रैल","मई","जून","जुलाई","अगस्त","सितंबर","अक्टूबर","नवंबर","दिसंबर","ஜனவரி","பிப்ரவரி","மார்ச்","ஏப்ரல்","மே","ஜூன்","ஜூலை","ஆகஸ்ட்","செப்டம்பர்","அக்டோபர்","நவம்பர்","டிசம்பர்"}
TW = {"baje","bje","बजे","o'clock","oclock","am","pm","a.m.","p.m.","மணி","மணிக்கு","बजकर","minute","mins"}
DUR = {"din","days","day","saal","sal","years","year","yrs","mahine","months","month","ghante","ghanta","hours","hour","hrs","minutes","min","minute","mins","seconds","sec","hafte","weeks","week","दिन","साल","वर्ष","महीने","घंटे","घंटा","मिनट","सेकंड","हफ्ते","நாள்","நாட்கள்","வருடம்","ஆண்டு","மாதம்","மணி","நிமிடம்","நிமிடங்கள்","வாரம்"}
UNIT = {"kg","km","m","cm","mm","gb","mb","kb","tb","mbps","kmph","km/h","l","ltr","litre","liter","ml","g","gm","gram","grams","kilo","kilometer","metre","meter","mah","mp","ghz","hz","w","kw","watt","units","unit","°c","°f","celsius","degree","degrees","sqft","sq","bhk","किलो","किमी","ग्राम","लीटर","मीटर","கிலோ","கிமீ","லிட்டர்","மீட்டர்","जीबी","एमबी","fps","rpm","bpm","cc","ft","inch","inches","feet","x","times"}
TITLE = {"mr","mrs","ms","dr","shri","shree","smt","prof","sri","sh","miss","mr.","mrs.","ms.","dr.","श्री","श्रीमती","डॉ","डॉ.","श्रीमान","திரு","திருமதி","டாக்டர்","sir","madam","ji","जी","saab","sahab"}
NUMW = {"ek","do","teen","char","chaar","paanch","panch","chhe","chah","saat","aath","nau","das","gyarah","barah","terah","chaudah","pandrah","solah","satrah","atharah","bees","tees","chalis","pachas","sau","hazar","one","two","three","four","five","six","seven","eight","nine","ten","एक","दो","तीन","चार","पाँच","पांच","छह","सात","आठ","नौ","दस","ஒன்று","இரண்டு","மூன்று","நான்கு","ஐந்து","ஆறு","ஏழு","எட்டு","ஒன்பது","பத்து"}
NUMCLS = {"CARDINAL","ORDINAL","FRACTION","MONEY","MEASURE","DATETIME","RANGE","PHONE","ID"}
NAT = re.compile(r"[^\x00-\x7F]")

def tk(t, in_span=False):
    s = t.strip(".,;:!?()[]{}\"'“”‘’<>*")
    l = s.lower()
    if not s: return "sym"
    if "@" in s: return "email"
    if l.startswith(("http", "www.")) or re.search(r"\.(com|in|org|net)\b", l): return "url"
    if re.fullmatch(r"\d+", s):
        n = len(s); return f"D{n}" if n <= 6 else ("D7-9" if n <= 9 else ("D10" if n == 10 else "D11+"))
    if re.fullmatch(r"\+\d[\d\- ]*", s): return "plusD"
    if re.fullmatch(r"\d{1,3}(,\d{2,3})+(\.\d+)?", s): return "Dcomma"
    if re.fullmatch(r"\d+\.\d+", s): return "Ddec"
    if re.fullmatch(r"[\d.,]+\s*%", s) or s.endswith("%"): return "D%"
    if re.fullmatch(r"(₹|\$|€|£|rs\.?|inr)\s?\d[\d,.]*[a-z]*", l) : return "curD"
    if re.fullmatch(r"\d[\d,.]*(₹|\$)", s): return "Dcur"
    if re.fullmatch(r"\d{1,2}[:.]\d{2}(:\d{2})?\s*(am|pm)?", l) and ":" in s or re.fullmatch(r"\d{1,2}[:.]\d{2}\s*(am|pm)", l): return "time"
    if re.fullmatch(r"\d{1,2}\s*(am|pm)", l): return "Dampm"
    if re.fullmatch(r"\d{1,4}([/.-])\d{1,2}\1\d{2,4}", s): return "date3"
    if re.fullmatch(r"\d{1,2}(st|nd|rd|th)", l) : return "Dord"
    if re.fullmatch(r"\d+(\.\d+)?[-–—]\d+(\.\d+)?", s): return "D-D"
    if re.fullmatch(r"\d+/\d+", s): return "D/D"
    if re.fullmatch(r"\d[\d,.]*\s?(k|l|m|cr|lakh|lac|crore|mn|bn)", l): return "Dscale"
    if re.fullmatch(r"\d[\d,.]*\s?°?[a-zA-Z/²³]+", s) : return "Dunit"
    if re.search(r"\d", s) and re.search(r"[A-Za-z]", s): return "alnum"
    if re.search(r"\d", s) and NAT.search(s): return "natD"
    if re.search(r"\d", s): return "digmix"
    if re.fullmatch(r"([A-Za-z]\.){2,}[A-Za-z]?\.?", t.strip(",;:!?()")) or re.fullmatch(r"(Mr|Mrs|Ms|Dr|Prof|St|Rs|No|Sh|Smt|Jr|Sr|vs|etc|Govt)\.", t.strip(",;:!?()")): return "dotted"
    if NAT.search(s): return "nat"
    if re.fullmatch(r"[A-Z]{2,}s?", s): return "CAPS"
    if re.fullmatch(r"[A-Z][a-z]+", s): return "Cap"
    if re.fullmatch(r"[a-z]+", s): return "low"
    if re.search(r"[A-Za-z]", s): return "mixcase"
    return "sym"

def wk(t):
    """word kind inside a multi-token span"""
    l = t.lower().strip(".,;:!?()")
    for name, lex in (("SCALE",SCALE),("CUR",CUR),("MON",MON),("TW",TW),("DUR",DUR),("UNIT",UNIT)):
        if l in lex or t in lex: return name
    if l in CONN: return "CONN"
    return None

def skel(toks):
    out = []
    for t in toks:
        k = tk(t)
        if k in ("low","Cap","nat","CAPS","mixcase"):
            k = wk(t) or {"low":"W","Cap":"W","nat":"N","CAPS":"CAPS","mixcase":"W"}[k]
        if not out or out[-1] != k: out.append(k)
    return "+".join(out)

def spans_of(r):
    toks, tags, _langs, mask = r["tokens"], r["tags"], r["langs"], r.get("mask") or [1]*len(r["tokens"])
    out, i, n = [], 0, len(toks)
    while i < n:
        if tags[i] != "PLAIN" and mask[i]:
            j = i
            while j+1 < n and tags[j+1] == tags[i] and mask[j+1]: j += 1
            out.append((tags[i], i, j+1)); i = j+1
        else: i += 1
    return out

def load():
    tr, ncl = [], 0
    with gzip.open(ROOT/"dataset_generation/data/tagging_pool/gemma_v1.jsonl.gz", "rt") as _fh3:
        for l in _fh3:
            r = json.loads(l)
            if r["id"].startswith("claude_synth") or r["source"].startswith("claude_synth"): ncl += 1; continue
            if r["split"] == "train": tr.append(r)
    with open(ROOT/"eval/data/clean/splits.json") as _fh2:
        sp = json.load(_fh2)
    with open(ROOT/"eval/data/clean/final.jsonl") as _fh1:
        val = [r for r in map(json.loads, _fh1) if sp.get(r["id"]) == "validation"]
    with open(ROOT/"eval/data/handwritten/final.jsonl") as _fh:
        hw = [json.loads(l) for l in _fh]
    return tr, val, hw, ncl

def subkind(cls, toks):
    sk = skel(toks); ks = [tk(t) for t in toks]; txt = " ".join(toks)
    if cls == "CARDINAL":
        if len(toks)==1 and ks[0]=="D4" and 1900 <= int(re.sub(r"\D","",toks[0])) <= 2100: return "yearlike_D4"
        if ks[0] in ("D1","D2","D3") and len(toks)==1: return "small_digits"
        if ks[0] in ("D4","D5","D6","D7-9","Dcomma","Ddec") and len(toks)==1: return "big_or_sep_digits"
        if any(k in ("SCALE",) for k in sk.split("+")): return "num+scale"
        if all(k in ("N","W") for k in sk.split("+")): return "number_words"
        return "other"
    if cls == "ID":
        d = re.sub(r"\D", "", txt)
        if len(toks)==1 and re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", toks[0]): return "pan"
        if re.fullmatch(r"(\+?91)?[6-9]\d{9}", d) and len(d) in (10,12): return "phone_like"
        if len(toks)==1 and ks[0]=="D6": return "pin6"
        if len(toks)==1 and ks[0] in ("D4","D5","D7-9","D10","D11+"): return f"digits_only_{ks[0]}"
        if "alnum" in ks: return "alnum_code"
        if len(toks)>1: return "multi_token"
        return "other"
    if cls == "DATETIME":
        if "time" in ks or "Dampm" in ks or "TW" in sk.split("+"): return "time"
        if "DUR" in sk.split("+") and "MON" not in sk: return "duration"
        if "date3" in ks or "MON" in sk.split("+") or "D/D" in ks: return "date"
        if len(toks)==1 and ks[0]=="D4": return "year_D4"
        if len(toks)==1 and ks[0] in ("D1","D2"): return "day_or_hour_bare"
        return "other"
    if cls == "MEASURE":
        parts = sk.split("+")
        if "D%" in parts or any(t.lower().strip(".,") in ("percent","%","प्रतिशत","फीसदी","शतक") for t in toks): return "percent"
        if "DUR" in parts: return "duration_unit"
        if "UNIT" in parts or "Dunit" in parts: return "unit"
        if "CUR" in parts: return "money_like"
        return "other"
    if cls == "MONEY":
        parts = sk.split("+")
        if "curD" in parts: return "symbol_prefix"
        if "CUR" in parts and "SCALE" in parts: return "num+scale+cur_word"
        if "CUR" in parts: return "num+cur_word"
        if "SCALE" in parts or "Dscale" in parts: return "num+scale"
        return "other"
    if cls == "RANGE":
        if "D-D" in ks: return "symbol_dash_num"
        if "curD" in ks: return "money_range"
        if "time" in ks: return "time_range"
        if "CONN" in sk.split("+"): return "word_joined"
        return "other"
    if cls == "ABBREVIATION":
        if any(w.lower().strip(".,") in TITLE for w in toks): return "title"
        if ks[0] == "dotted": return "dotted_short"
        if ks[0] == "CAPS": return "caps_acronym"
        if ks[0] in ("low","Cap"): return "word_short_form"
        return "other"
    if cls == "LETTERS":
        return "caps_spelled" if ks[0]=="CAPS" else "other"
    if cls == "NAME":
        return "multi_token" if len(toks) > 1 else "single_token"
    return "all"

def main():
    tr, val, hw, ncl = load()
    sets = {"train": tr, "val": val, "hw": hw}
    T = {"n_rows": {k: len(v) for k, v in sets.items()}, "claude_synth_excluded": ncl}
    # ---- spans
    span_cls = {k: C() for k in sets}; span_cp = {k: C() for k in sets}
    shapes = {k: collections.defaultdict(C) for k in sets}
    shape_ex = collections.defaultdict(list)
    subk = {k: collections.defaultdict(C) for k in sets}
    pair_c = {k: C() for k in sets}; pair_src = C(); pair_ex = collections.defaultdict(list)
    unit_split = {k: C() for k in sets}; title_name = {k: C() for k in sets}; numw = {k: C() for k in sets}
    ex_subk = collections.defaultdict(list)
    for dn, rows in sets.items():
        for r in rows:
            toks, tags = r["tokens"], r["tags"]; sp = spans_of(r)
            for c, a, b in sp:
                span_cls[dn][c] += 1; span_cp[dn][(c, r["pair"])] += 1
                sk = skel(toks[a:b]); shapes[dn][c][sk] += 1
                sbk = subkind(c, toks[a:b]); subk[dn][c][sbk] += 1
                if dn != "hw" and len(shape_ex[(dn,c,sk)]) < 2: shape_ex[(dn,c,sk)].append(" ".join(toks[max(0,a-2):b+2]))
                if dn != "hw" and len(ex_subk[(dn,c,sbk)]) < 2: ex_subk[(dn,c,sbk)].append(" ".join(toks[max(0,a-2):b+2]))
            for (c1,a1,b1),(c2,a2,b2) in itertools.pairwise(sp):
                gap = toks[b1:a2]
                if len(gap) == 0: key = (c1, "∅", c2)
                elif len(gap) == 1 and (gap[0] in CONN or gap[0].lower() in CONN): key = (c1, gap[0].lower(), c2)
                else: continue
                full = key + (r["pair"],); pair_c[dn][full] += 1
                if dn == "train": pair_src[key + (r["source"],)] += 1
                if dn != "hw" and len(pair_ex[(dn,key)]) < 2: pair_ex[(dn,key)].append(" ".join(toks[max(0,a1-1):b2+1]))
            for c, a, b in sp:
                if c in NUMCLS and b < len(toks) and tags[b] == "PLAIN" and (toks[b].lower().strip(".,") in UNIT|DUR|CUR|SCALE):
                    unit_split[dn][(c, "unit" if toks[b].lower().strip(".,") in UNIT else "dur" if toks[b].lower().strip(".,") in DUR else "cur/scale")] += 1
                if c == "NAME" and a > 0 and tags[a-1] == "PLAIN" and toks[a-1].lower().strip(".,") in TITLE: title_name[dn]["PLAIN-title + NAME"] += 1
            for i, t in enumerate(toks):
                if re.fullmatch(r"[^\W\d]+[-–][^\W\d]+", t) and all(p.lower() in NUMW for p in re.split(r"[-–]", t)): numw[dn][tags[i]] += 1
    # ---- Q3 token-level shape x tag (train)
    tokshape = collections.defaultdict(C); tokex = {}
    for r in tr:
        toks, tags, langs = r["tokens"], r["tags"], r["langs"]
        for i, t in enumerate(toks):
            k = tk(t)
            if k in ("Cap",) and i == 0: k = "Cap_first"
            if k == "Cap" and langs[i] == "en": k = "Cap_en"
            tokshape[k][tags[i]] += 1
            if tags[i] == "PLAIN" and k not in ("low","nat","sym","Cap_first") and len(tokex.setdefault(k, [])) < 3: tokex[k].append(" ".join(toks[max(0,i-2):i+3]))
    # D4 plain by year-likeness
    d4 = C()
    for r in tr:
        for i, t in enumerate(r["tokens"]):
            if re.fullmatch(r"\d{4}", t): d4[(("year-like" if 1900 <= int(t) <= 2100 else "other4"), r["tags"][i])] += 1
    # NAME spans containing digits / PLAIN capitalised
    name_digit = sum(1 for r in tr for c,a,b in spans_of(r) if c=="NAME" and any(re.search(r"\d", t) for t in r["tokens"][a:b]))
    # ---- Q5 reading lang
    def rules(r, a, b, pair):
        toks, tags, langs = r["tokens"], r["tags"], r["langs"]
        plain = [i for i in range(len(toks)) if tags[i]=="PLAIN" and not re.search(r"\d", toks[i]) and re.search(r"\w", toks[i])]
        main = pair.split("-")[0]
        prev = next((langs[i] for i in reversed(plain) if i < a), None); nxt = next((langs[i] for i in plain if i >= b), None)
        nb = [langs[i] for i in plain if a-3 <= i < b+3]; sm = [langs[i] for i in plain]
        maj = lambda L, d: C(L).most_common(1)[0][0] if L else d
        pv = prev or nxt or main
        nbr3 = maj(nb, pv)
        scr = next((("hi" if re.search(r"[ऀ-ॿ]", t) else "ta") for t in toks[a:b] if re.search(r"[ऀ-ॿ஀-௿]", t)), None)
        return {"always_en": "en", "pair_main": main, "prev_plain": pv, "next_plain": nxt or pv, "nbr3_majority": nbr3, "sent_majority": maj(sm, main), "script_else_nbr3": scr or nbr3}
    lang_stats = {k: collections.defaultdict(C) for k in sets}; lang_unif = {k: C() for k in sets}; lang_dist = {k: collections.defaultdict(C) for k in sets}
    for dn, rows in sets.items():
        for r in rows:
            for c, a, b in spans_of(r):
                if c not in NUMCLS: continue
                L = r["langs"][a:b]; gold = C(L).most_common(1)[0][0]
                lang_unif[dn][(c, len(set(L)) == 1)] += 1; lang_dist[dn][c][gold] += 1
                for name, v in rules(r, a, b, r["pair"]).items():
                    lang_stats[dn][(c, name)][v == gold] += 1
    # ---- misc
    mixed = {k: C() for k in sets}; punct = {k: C() for k in sets}; dens = {k: C() for k in sets}
    for dn, rows in sets.items():
        for r in rows:
            sp = spans_of(r); dens[dn][min(len(sp), 6)] += 1
            for c, a, b in sp:
                if len(set(r["langs"][a:b])) > 1: mixed[dn][c] += 1
                for t in r["tokens"][a:b]:
                    if re.search(r"[\d]", t) and re.search(r"^[(\[“\"']|[.,;:!?)\]”\"']$", t): punct[dn][c] += 1
    # ---- val facts kinds
    fk = C()
    for r in val:
        for f in r["facts"]:
            v = f["value"]; fk[(f["cls"], v.get("kind") if isinstance(v, dict) and "kind" in v else "-")] += 1
    ok = C((o["kind"]) for r in val for o in r["others"])
    rs = C(("word_joined" if re.search(r"[^\W\d_]", f["surface"]) else "symbol") for r in val for f in r["facts"] if f["cls"] == "RANGE")
    d10 = {dn: C() for dn in sets}
    for dn, rows in sets.items():
        for r in rows:
            for i, t in enumerate(r["tokens"]):
                if re.fullmatch(r"\d{10}", t): d10[dn][(r["tags"][i], "starts6-9" if t[0] in "6789" else "starts0-5")] += 1
    # ---- write tables
    def tj(d): return {("|".join(map(str,k)) if isinstance(k, tuple) else k): v for k, v in d.items()}
    T["span_cls"] = {k: dict(v) for k, v in span_cls.items()}
    T["span_cls_pair"] = {k: tj(v) for k, v in span_cp.items()}
    T["shapes"] = {k: {c: dict(v.most_common()) for c, v in d.items()} for k, d in shapes.items()}
    T["shape_examples_train"] = {"|".join(k[1:]): v for k, v in shape_ex.items() if k[0]=="train"}
    T["subkinds"] = {k: {c: dict(v.most_common()) for c, v in d.items()} for k, d in subk.items()}
    T["subkind_examples"] = {"|".join(k): v for k, v in ex_subk.items()}
    T["compositions"] = {k: tj(v) for k, v in pair_c.items()}
    T["composition_by_source_train"] = tj(pair_src)
    T["composition_examples"] = {"|".join((k[0],)+k[1]): v for k, v in pair_ex.items()}
    T["unit_split_PLAIN_unit_after_numeric_span"] = {k: tj(v) for k, v in unit_split.items()}
    T["token_shape_x_tag_train"] = {k: dict(v.most_common()) for k, v in tokshape.items()}
    T["token_shape_plain_examples"] = tokex
    T["D4_tags_train"] = tj(d4); T["name_spans_with_digit_train"] = name_digit
    T["lang_rule_agreement"] = {dn: {f"{c}|{n}": dict(v) for (c, n), v in d.items()} for dn, d in lang_stats.items()}
    T["lang_gold_dist"] = {dn: {c: dict(v) for c, v in d.items()} for dn, d in lang_dist.items()}
    T["lang_uniform_in_span"] = {dn: tj(v) for dn, v in lang_unif.items()}
    T["mixed_lang_spans"] = {k: dict(v) for k, v in mixed.items()}; T["punct_attached_numeric_tokens"] = {k: dict(v) for k, v in punct.items()}
    T["spans_per_row"] = {k: dict(v) for k, v in dens.items()}; T["val_fact_kinds"] = tj(fk); T["val_range_surface"] = dict(rs); T["D10_tag_by_start"] = {k: tj(v) for k, v in d10.items()}; T["val_others_kinds"] = dict(ok)
    T["hyphen_numword_tags"] = {k: dict(v) for k, v in numw.items()}; T["title_name"] = {k: dict(v) for k, v in title_name.items()}
    (OUT/"meta_patterns_tables.json").write_text(json.dumps(T, ensure_ascii=False, sort_keys=True, indent=1))
    write_md(T, sets, tokshape)

SUG = {'NUM.date': 'keep (val 229)', 'NUM.time': 'keep', 'NUM.year': 'keep as sub-tag but val support tiny (20); 8k train are mostly bare years', 'NUM.duration': 'merge with MEASURE.duration (train marks durations as MEASURE, 12k)', 'NUM.duration(unit)': 'keep: one duration kind (DATETIME 167 + MEASURE 12k)', 'NUM.percent': 'keep (cheap, surface-detectable)', 'NUM.measure(unit)': 'keep; unit kind from lexicon, not tagger', 'NUM.money symbol-prefix': 'merge into money (surface read style, not tag)', 'NUM.money word/scale': 'merge into money; scale is an attribute', 'NUM.money num+cur_word': 'merge into money', 'NUM.cardinal small': 'keep as cardinal base', 'NUM.cardinal big/sep': 'merge with cardinal', 'NUM.cardinal year-like': 'drop (142)', 'NUM.cardinal words': 'drop (328; val 6)', 'NUM.range symbol': 'keep as structure=range', 'NUM.range money': 'drop as separate; money range = range x money kind', 'NUM.range word-joined': 'structure, from connector rule (v4a)', 'CODE.phone-like (under ID)': 'fix: ~5.8k ID look like phones; needs rule', 'CODE.pan': 'keep via regex (surface rule), no learned tag', 'CODE.pin6': 'merge into digits-read style', 'CODE.alnum': 'keep (largest CODE kind)', 'CODE.digits-only': 'read-style attribute', 'ABBR.title': 'keep (93% of train ABBR)', 'ABBR.dotted short': 'merge with short-form', 'ABBR.caps acronym': 'n/a here (caps go to LETTERS)', 'ABBR.word short form': 'keep; val 58 vs train 40: needs data', 'NAME.multi-token': 'BIO extent, not sub-tag', 'NAME.single': 'BIO extent, not sub-tag'}

def pct(a, b): return f"{100*a/b:.1f}%" if b else "-"

def write_md(T, sets, tokshape):
    L = []; A = L.append
    sc = T["span_cls"]; classes = sorted(sc["train"], key=lambda c: -sc["train"][c])
    A("# P1 meta-pattern sweep (generated by sweep_meta.py; full tables in meta_patterns_tables.json)\n")
    A(f"Rows: train(a) {T['n_rows']['train']:,} (gemma_v1 split=train, claude_synth excluded: {T['claude_synth_excluded']:,} rows dropped from the whole pool), "
      f"validation(b) {T['n_rows']['val']:,}, hand-written(c) {T['n_rows']['hw']} (counts only, no text).")
    A("A span = maximal run of one non-PLAIN tag. Adjacent facts of the same class are merged by the labelling, so they are invisible here "
      "(only different-class or connector-separated pairs show).\n")
    A("## 4. Class x pair support (spans)\n")
    A("| class | train hi-en | train ta-en | train all | val hi-en | val ta-en | val all | hw all | flag |\n|---|---|---|---|---|---|---|---|---|")
    cp = T["span_cls_pair"]
    for c in classes:
        g = lambda d, p, cp=cp, c=c: cp[d].get(f"{c}|{p}", 0)
        flag = "TRAIN<500" if sc["train"][c] < 500 else ("train ta-en<500" if g("train","ta-en") < 500 else "")
        A(f"| {c} | {g('train','hi-en'):,} | {g('train','ta-en'):,} | {sc['train'][c]:,} | {g('val','hi-en')} | {g('val','ta-en')} | {sc['val'].get(c,0)} | {sc['hw'].get(c,0)} | {flag} |")
    A("\nPer-pair flags: classes where one pair has <500 train spans are marked above. Val facts by kind (gold `value.kind`): "
      + ", ".join(f"{k.replace('|','/')}={v}" for k, v in sorted(T["val_fact_kinds"].items())) + ".\n")
    A("## 1. Compositions (adjacent or connector-joined spans of different class, train / val / hw)\n")
    comp = T["compositions"]; keys = collections.defaultdict(lambda: C())
    for d in ("train","val","hw"):
        for k, v in comp[d].items():
            key, pair = k.rsplit("|", 1); keys[key][(d, pair)] += v
    ranked = sorted(keys.items(), key=lambda kv: -sum(v for (d,_), v in kv[1].items() if d=="train"))
    A("| pair (A, joiner, B) | train hi-en | train ta-en | val hi-en | val ta-en | hw | example (train) | example (val) |\n|---|---|---|---|---|---|---|---|")
    ex = T["composition_examples"]
    for key, cnt in ranked[:40]:
        g = lambda d, p, cnt=cnt: cnt.get((d, p), 0)
        a, j, b = key.split("|")
        e1 = (ex.get(f"train|{key.split('|')[0]}|{key.split('|')[1]}|{key.split('|')[2]}") or [""])[0]
        e2 = (ex.get(f"val|{key.split('|')[0]}|{key.split('|')[1]}|{key.split('|')[2]}") or [""])[0]
        A(f"| {a} {j} {b} | {g('train','hi-en')} | {g('train','ta-en')} | {g('val','hi-en')} | {g('val','ta-en')} | {g('hw','hi-en')+g('hw','ta-en')} | {e1[:60]} | {e2[:60]} |")
    A("\nBy source (train), top 10 pairs, top 4 sources each:")
    bs = T["composition_by_source_train"]; per = collections.defaultdict(C)
    for k, v in bs.items():
        key, src = k.rsplit("|", 1); per[key][src] += v
    for key, cn in sorted(per.items(), key=lambda kv: -sum(kv[1].values()))[:10]:
        A(f"- {key.replace('|',' ')}: " + ", ".join(f"{s}={n}" for s, n in cn.most_common(4)))
    A("\nNumber span followed by a PLAIN unit/currency/duration/scale word (unit split across tags), train / val / hw:")
    us = T["unit_split_PLAIN_unit_after_numeric_span"]
    allk = sorted({k for d in us.values() for k in d}, key=lambda k: -us["train"].get(k, 0))
    for k in allk[:14]: A(f"- {k.replace('|',' + PLAIN ')}: {us['train'].get(k,0)} / {us['val'].get(k,0)} / {us['hw'].get(k,0)}")
    A(f"\nPLAIN title word before NAME (train/val/hw): {T['title_name']['train'].get('PLAIN-title + NAME',0)} / {T['title_name']['val'].get('PLAIN-title + NAME',0)} / {T['title_name']['hw'].get('PLAIN-title + NAME',0)}. "
      f"Hyphenated number-word tokens (do-teen type), tag given: train {T['hyphen_numword_tags']['train']}, val {T['hyphen_numword_tags']['val']}, hw {T['hyphen_numword_tags']['hw']}.\n")
    A("## 2. Surface shapes and implied sub-kinds per class (train; val in brackets; hw in braces)\n")
    for c in classes:
        n = sc["train"][c]
        A(f"### {c}  (train {n:,}, val {sc['val'].get(c,0)}, hw {sc['hw'].get(c,0)})")
        sk = T["subkinds"]
        A("sub-kinds: " + "; ".join(f"{k} {v:,} ({pct(v,n)}) [{sk['val'].get(c,{}).get(k,0)}] {{{sk['hw'].get(c,{}).get(k,0)}}}" for k, v in list(sk["train"][c].items())[:9]))
        A("top skeletons: " + "; ".join(f"`{k}` {v:,} [{T['shapes']['val'].get(c,{}).get(k,0)}]" for k, v in list(T["shapes"]["train"][c].items())[:8]) + "\n")
    A("Sub-kind examples (train, window of 2 tokens each side):")
    for k, v in list(T["subkind_examples"].items()):
        if k.startswith("train|") and k.split("|")[1] in ("CARDINAL","ID","DATETIME","ABBREVIATION") : A(f"- {k.replace('|',' / ')[6:]}: {v[0][:70]}")
    A("\n## 3. Confusers (token level, train): shape -> tag distribution\n")
    A("| token shape | n | PLAIN | top non-PLAIN tags | PLAIN example |\n|---|---|---|---|---|")
    for k, d in sorted(tokshape.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(d.values())
        if k in ("low","nat","sym","Cap_first") or n < 2000: continue
        top = ", ".join(f"{t} {pct(v,n)}" for t, v in d.most_common(4) if t != "PLAIN")
        A(f"| {k} | {n:,} | {pct(d.get('PLAIN',0),n)} | {top} | {(T['token_shape_plain_examples'].get(k) or [''])[0][:50]} |")
    d4 = T["D4_tags_train"]
    A("\n4-digit tokens by tag (train): " + "; ".join(f"{k.replace('|',' -> ')} {v:,}" for k, v in sorted(d4.items(), key=lambda kv: -kv[1])[:10]))
    A(f"\nNAME spans containing a digit token (train): {T['name_spans_with_digit_train']:,}\n")
    A("## 5. Reading language of numeric spans: agreement of rules with gold span lang (train / val / hw)\n")
    la = T["lang_rule_agreement"]; rulesn = ["always_en","pair_main","prev_plain","next_plain","nbr3_majority","sent_majority","script_else_nbr3"]
    A("| class | n train | gold=en train/val/hw | " + " | ".join(rulesn) + " |\n|---|---|---|" + "---|"*len(rulesn))
    for c in sorted(NUMCLS, key=lambda c: -sc["train"].get(c, 0)):
        ld = T["lang_gold_dist"]
        def g(d, c=c, ld=ld): x = ld[d].get(c, {}); return pct(x.get("en", 0), sum(x.values()))
        cells = []
        for n in rulesn:
            r3 = []
            for d in ("train", "val", "hw"):
                s = la[d].get(f"{c}|{n}", {}); r3.append(pct(s.get(True, 0), sum(s.values())))
            cells.append("/".join(r3))
        A(f"| {c} | {sc['train'].get(c,0):,} | {g('train')}/{g('val')}/{g('hw')} | " + " | ".join(cells) + " |")
    A("\nSpans whose tokens carry more than one lang value: " + "; ".join(f"{d} {sum(T['mixed_lang_spans'][d].values())}" for d in ("train","val","hw")) + f" (train by class: {dict(sorted(T['mixed_lang_spans']['train'].items(), key=lambda kv:-kv[1])[:6])}).\n")
    A("## 6. Other recurring structure\n")
    A(f"- Val RANGE facts by surface: {T['val_range_surface']}.")
    A("- 10-digit tokens by tag and first digit (train / val / hw): " + "; ".join(f"{d}: " + ", ".join(f"{k.replace('|','/')} {v}" for k, v in T["D10_tag_by_start"][d].items()) for d in ("train","val","hw")))
    A(f"- Numeric tokens with punctuation glued on (`2018.`, `(5000)`): train {sum(T['punct_attached_numeric_tokens']['train'].values()):,}, val {sum(T['punct_attached_numeric_tokens']['val'].values())}, hw {sum(T['punct_attached_numeric_tokens']['hw'].values())}. Extent depends on tokenisation.")
    for d in ("train","val","hw"):
        sp = T["spans_per_row"][d]; tot = sum(sp.values())
        A(f"- Spans per row ({d}): " + ", ".join(f"{k}:{pct(v,tot)}" for k, v in sorted(sp.items(), key=lambda kv: int(kv[0]))))
    A(f"- Val `others` kinds (non-fact items in gold): {T['val_others_kinds']}.")
    A("\n## Implications for schema v5\n")
    A("Counts are spans in the class that fit the sub-kind rule (heuristic skeleton rules in `subkind()`), not human labels.\n")
    sk = T["subkinds"]
    A("| candidate sub-tag | train | val | hw | suggestion |\n|---|---|---|---|---|")
    rows = [("NUM.date","DATETIME","date"),("NUM.time","DATETIME","time"),("NUM.year","DATETIME","year_D4"),("NUM.duration","DATETIME","duration"),("NUM.duration(unit)","MEASURE","duration_unit"),
            ("NUM.percent","MEASURE","percent"),("NUM.measure(unit)","MEASURE","unit"),("NUM.money symbol-prefix","MONEY","symbol_prefix"),("NUM.money word/scale","MONEY","num+scale+cur_word"),("NUM.money num+cur_word","MONEY","num+cur_word"),
            ("NUM.cardinal small","CARDINAL","small_digits"),("NUM.cardinal big/sep","CARDINAL","big_or_sep_digits"),("NUM.cardinal year-like","CARDINAL","yearlike_D4"),("NUM.cardinal words","CARDINAL","number_words"),
            ("NUM.range symbol","RANGE","symbol_dash_num"),("NUM.range money","RANGE","money_range"),("NUM.range word-joined","RANGE","word_joined"),
            ("CODE.phone-like (under ID)","ID","phone_like"),("CODE.pan","ID","pan"),("CODE.pin6","ID","pin6"),("CODE.alnum","ID","alnum_code"),("CODE.digits-only","ID","digits_only_D10"),
            ("ABBR.title","ABBREVIATION","title"),("ABBR.dotted short","ABBREVIATION","dotted_short"),("ABBR.caps acronym","ABBREVIATION","caps_acronym"),("ABBR.word short form","ABBREVIATION","word_short_form"),
            ("NAME.multi-token","NAME","multi_token"),("NAME.single","NAME","single_token")]
    for name, c, k in rows:
        t, v, h = sk["train"].get(c, {}).get(k, 0), sk["val"].get(c, {}).get(k, 0), sk["hw"].get(c, {}).get(k, 0)
        sug = SUG.get(name, "")
        A(f"| {name} | {t:,} | {v} | {h} | {sug} |")
    (OUT/"meta_patterns.md").write_text("\n".join(L) + "\n")

if __name__ == "__main__": main()
