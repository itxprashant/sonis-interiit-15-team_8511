"""Reading shapes: how a language says each class, learned from the answers to the designed forms, the same way for
every language.

Every answer to a designed form (its meaning is known) is matched against the strings the meaning must produce, made
with the language's own generated number core and agreed words: the hour, the minutes, the hour with its fraction
(quantity(4.5): साढ़े चार, நான்கரை), the next hour, the part of the day, the day, its ordinal, the month, the year, the
amount and its pieces, the scale word, the currency word. What matches becomes a slot, everything else a literal:
"शाम साढ़े चार बजे" for 4:30 pm -> [P] [Q] बजे. Templates are voted per condition (the minute class and am / pm for times;
whole / decimal / scaled / foreign amounts; the date's parts), one vote per (form, model); a template is decided at
>= 2 votes and >= 1.5 x the runner-up. Lexical answers become the language's words the same way (>= 2 models, else the
best-supported answer).
"""
from __future__ import annotations

import collections
import importlib
import itertools
import re

from eval.experiments.questionnaire.langgen import borrow as B
from eval.experiments.questionnaire.langgen.ask import (
    FORMS,
    FORMS2,
    FORMS3,
    FORMS4,
    FORMS5,
    FORMS6,
    FORMS8,
    FORMS12B,
    QTY,
    WORDS,
    WRITTEN,
)
from eval.experiments.questionnaire.langgen.core import candidates
from eval.experiments.questionnaire.langgen.spec import LANGS

PART_HOURS = {"morning": 9, "afternoon": 14, "evening": 18, "night": 22}


# ------------------------------------------------------------------------------------------------------------ words
def words(code, votes):
    """the language's spoken words (L) and the romanised spellings of the parser's words (W)"""
    lg = LANGS[code]
    out, written = {}, {}
    for key, _ in WORDS:
        c = candidates(votes.get(key, []), lg)
        if c:
            w, _sc = max(c.items(), key=lambda kv: kv[1])
            out[key] = w
    for key, _ in WRITTEN:
        sp = collections.Counter()
        for v in votes.get(f"W.{key}", []):
            for x in [v.main] + v.alts:
                if x and re.fullmatch(r"[A-Za-z][A-Za-z' -]*", x) and len(x) <= 20:
                    sp[x.lower()] += 1
        written[key] = [w for w, n in sp.most_common() if n >= 2 or n == sp.most_common(1)[0][1]][:6]
    return out, written


# ------------------------------------------------------------------------------------------------------------ slots
def year_hundreds(core, y):
    """a year said as its hundreds and the rest (उन्नीस सौ अट्ठानवे): the language's hundred word as in two hundred
    (दो सौ), where it is a separate word; None for a language whose hundreds are one word (இருநூறு)"""
    from frontend.questionnaire.langlib import hundred_word
    h = hundred_word(core)
    if not h or not 1000 <= y < 10000 or not (y // 100) % 10:
        return None
    return f"{core.cardinal(y // 100)} {h}" + (f" {core.cardinal(y % 100)}" if y % 100 else "")


def answers_words(core):
    """(whole, word): the readings real text re-decided (core_engine T["real_from"]: 2 दो -> दू), new -> the answers' own,
    for whole readings and for one-word numbers inside longer ones"""
    was = {core.NUM[int(v)]: w for v, w in ((getattr(core, "T", None) or {}).get("real_from") or {}).items()
           if int(v) in core.NUM}
    return was, {n: w for n, w in was.items() if " " not in n and " " not in w}


def slot_strings(cls, m, core, w):
    """slot name -> the string(s) it stands for, for one form's meaning; where real text re-decided a number, a slot also
    stands for the reading in the answers' own word (an answer saying दो बजे still fills {H})"""
    card, qty, ordn = core.cardinal, core.quantity, core.ordinal
    whole, word = answers_words(core)
    s = {}
    def put(name, val):
        if val:
            s.setdefault(name, [])
            if val not in s[name]:
                s[name].append(val)
            if (whole or word) and name in NUMERIC:
                alt = whole.get(val) or " ".join(word.get(x, x) for x in val.split(" "))
                if alt not in s[name]:
                    s[name].append(alt)
    if cls == "range":
        lo, hi = m["lo"], m["hi"]
        for name, end in (("LO", lo), ("HI", hi)):
            x = end.get("h", end.get("d", end.get("v")))
            if x is not None:
                put(name, card(int(x)) if float(x).is_integer() else qty(x))
                if "h" in end:
                    put(name, card(x % 12 or 12))
        if lo.get("mo") or hi.get("mo"):
            put("MO", w.get(f"month.{hi.get('mo') or lo.get('mo')}"))
        if m.get("scale"):
            put("SC", w.get(f"sheet.{m['scale']}"))
            put("SCC", scale_comb(core, m["scale"], w))
        if m.get("cur") == "INR":
            put("CUR", w.get("sheet.currency_major"))
        if m.get("unit"):
            put("U", w.get("sheet.percent") if m["unit"] == "percent" else w.get(f"unit.{m['unit']}"))
        for part in ("morning", "afternoon", "evening", "night"):
            word = w.get({"morning": "sheet.morning", "evening": "sheet.evening", "afternoon": "part.afternoon",
                          "night": "part.night"}[part])
            put(f"P.{part}", word)
        return s
    if cls == "time":
        h12 = m["h"] % 12 or 12
        put("H", card(h12))
        if w.get("_hour_suffix"):
            put("HX", card(h12) + w["_hour_suffix"])      # the hour with the language's classifier (চার + টা)
        if h12 == 1:
            put("H", w.get("_attr1"))                   # one as said before a noun (ஒரு மணி)
        if m["h"] > 12:
            put("H24", card(m["h"]))
        put("H1", card(h12 % 12 + 1))
        mm = m.get("m", 0)
        if mm:
            put("M", card(mm))
            if mm in (15, 30, 45):
                put("Q", qty(h12 + mm / 60))
    if cls == "time":
        for x in w.get("_ap", {}).get(m.get("ap"), []):
            put("AP", x)
        for part in ("morning", "afternoon", "evening", "night"):
            word = w.get({"morning": "sheet.morning", "evening": "sheet.evening", "afternoon": "part.afternoon",
                          "night": "part.night"}[part]) or (w.get("sheet.night_word") if part == "night" else None)
            put(f"P.{part}", word)
    if cls == "date":
        if m.get("d"):
            put("D", card(m["d"]))
            put("DO", ordn(m["d"]))
            put("DA", apply_day_form(card(m["d"]), w.get("_da")))
        if m.get("mo"):
            put("MO", w.get(f"month.{m['mo']}"))
        if m.get("y"):
            put("Y", card(m["y"]))
            put("YP", f"{card(m['y'] // 100)} {card(m['y'] % 100)}")
            put("YH", year_hundreds(core, m["y"]))
    if cls == "year":
        put("Y", card(m["y"]))
        put("YP", f"{card(m['y'] // 100)} {card(m['y'] % 100)}")
        put("YH", year_hundreds(core, m["y"]))
    if cls == "amount":
        v = m["v"]
        if float(v).is_integer():
            put("N", card(int(v)))
            put("NF", card(int(v), followed=True))
            try:
                nc = core.cardinal(int(v), comb_last=True)
            except TypeError:                           # a core written before comb_last
                nc = None
            if nc and nc != card(int(v)):
                put("NC", nc)                           # its last group combining (నలభై ఐదు వేల)
        else:
            put("QV", qty(v))
            put("I", card(int(v)))
            minor = int(round((v - int(v)) * 100))  # noqa: RUF046 - value may be a numpy scalar
            if minor:
                put("MI", card(minor))
        if m.get("scale"):
            ds = m.get("ds") or ""
            qw = written_quantities(core, v, ds) if len(ds) >= 2 else ()
            for x in qw:                                # two written decimals, read as written (9.70: सात शून्य /
                put("QW", x)                            # எழுபது); the plain quantity only where it says otherwise
            if qty(v) not in qw:
                put("QV", qty(v))
            put("SC", w.get(f"sheet.{m['scale']}"))
            put("SCC", scale_comb(core, m["scale"], w))
            mult = {"lakh": 10 ** 5, "crore": 10 ** 7}[m["scale"]]
            if float(v * mult).is_integer():
                put("E", card(int(v * mult)))
        if m["cur"] == "INR":
            put("CUR", w.get("sheet.currency_major"))
            put("MIN", w.get("sheet.currency_minor"))
        else:
            put("FX", w.get(f"currency.{m['cur']}"))
    if cls in ("percent", "measure"):
        v = m["v"]
        put("QV", qty(v))
        if float(v).is_integer():
            put("NF", card(int(v), followed=True))
        put("U", w.get("sheet.percent") if m["unit"] == "percent" else w.get(f"unit.{m['unit']}"))
    if cls == "ordinal":
        put("O", ordn(m["n"]))
        put("N", card(m["n"]))
    if cls == "code":
        put("DG", core.digits(m["s"]))
    return s


NUMERIC = {"H", "HX", "H24", "H1", "M", "Q", "D", "DO", "DA", "Y", "YP", "YH", "N", "NF", "QV", "I", "MI", "E", "LO", "HI", "DG"}


GROUP = {"HX": "H", "H24": "H", "H1": "H", "Q": "H", "DO": "D", "DA": "D", "YP": "Y", "NF": "N", "E": "N", "QV": "N"}   # one value


def edits(a, b, cap=2):
    """Levenshtein distance, stopping above cap"""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def close(span, vt):
    """a written span says a number's reading vt in another spelling: the same words, each at most one edit apart (3+
    letters), or the words fused into one (spaces dropped, at most two edits, 8+ letters)"""
    if len(span) == len(vt):
        return all(x == y or (min(len(x), len(y)) >= 3 and edits(x, y, 1) <= 1) for x, y in zip(span, vt))
    if len(span) == 1 and len(vt) > 1:
        j = "".join(vt)
        return len(j) >= 8 and edits(span[0], j, 2) <= 2
    return False


def template(reading, slots):
    """the reading as a list of slot names and literal words; slots matched longest first, exactly, else (number
    slots) in a close spelling (see close)"""
    toks = reading.split()
    alts = sorted(((name, val.split()) for name, vals in slots.items() for val in vals), key=lambda x: -len(x[1]))
    out, i = [], 0
    while i < len(toks):
        for name, vt in alts:
            if toks[i:i + len(vt)] == vt:
                # one string can fill several slots (22:10: the 12-hour hour and the minutes are both ten): each
                # occurrence takes a slot the reading has not used yet
                same = [n for n, x in alts if x == vt]
                used = {GROUP.get(x[1:-1], x[1:-1]) for x in out if x.startswith("{")}
                name = next((n for n in same if GROUP.get(n, n) not in used), name)
                out.append("{" + name + "}")
                i += len(vt)
                break
        else:
            for name, vt in alts:
                if name in NUMERIC:
                    k = len(vt) if close(toks[i:i + len(vt)], vt) else 1 if len(vt) > 1 and close(toks[i:i + 1], vt) else 0
                    if k:
                        out.append("{" + name + "}")
                        i += k
                        break
            else:
                out.append(toks[i])
                i += 1
    return tuple(out)


def canon(t):
    """one spelling for slot sequences that say the same: the count and the scale word of a whole scaled amount are the
    whole number ({N} {SC} = {E}); the number with its last group combining is the number ({NC} = {N}: which form goes
    before the currency word is decided apart, cur_comb)"""
    t = tuple("{N}" if x == "{NC}" else x for x in t)
    out, i = [], 0
    while i < len(t):
        if t[i] in ("{N}", "{NF}") and i + 1 < len(t) and t[i + 1] == "{SC}":
            out.append("{E}")
            i += 2
        else:
            out.append(t[i])
            i += 1
    return tuple(out)


def carries(cls, m, t):
    """a template must say the meaning's values: a day, a year, an hour (a reading made only of literal words, such as
    an English ordinal written in the script, cannot carry another day)"""
    if cls == "date":
        if m.get("d") and not {"{D}", "{DO}", "{DA}"} & set(t):
            return False
        if m.get("y") and not {"{Y}", "{YP}", "{YH}"} & set(t):
            return False
    if cls == "time" and not {"{H}", "{HX}", "{H24}", "{H1}", "{Q}"} & set(t):
        return False
    # ₹17,141.50 must say its rupees, not only its paise
    return not (cls == "amount" and m["v"] >= 1 and not {"{N}", "{NF}", "{NC}", "{E}", "{QV}", "{I}", "{QW}"} & set(t))


def cond_of(cls, m, s):
    if cls == "time":
        mm = m.get("m", 0)
        mc = "0" if mm == 0 else str(mm) if mm in (15, 30, 45) else "x"
        apc = "ap" if m.get("ap") else ("h24" if m["h"] > 12 else "none")
        return (mc, apc)
    if cls == "date":
        return ("d" if m.get("d") else "") + ("mo" if m.get("mo") else "") + ("y" if m.get("y") else "")
    if cls == "year":                       # a year's reading is decided per century asked (1947, 1998 / 2010, 2025)
        return f"year.{m['y'] // 100}"
    if cls == "amount":
        if m["cur"] != "INR":
            return "foreign"
        if m.get("scale"):
            return "scaled" if not float(m["v"]).is_integer() else "scaled_int"
        return "int" if float(m["v"]).is_integer() else "decimal" if m["v"] >= 1 else "paise"
    if cls == "range":
        return "date" if "d" in m["lo"] else "time" if "h" in m["lo"] else (m.get("unit") or ("amount" if m.get("cur") else "number"))
    return cls


def decided(c, k=2, ratio=1.5):
    top = c.most_common(2)
    if not top:
        return None
    first, n = top[0]
    second = top[1][1] if len(top) > 1 else 0
    return first if n >= k and n >= ratio * second else None


def learn(code, votes, core, w):
    """class -> condition -> (decided template or None, Counter of templates), and the part-of-day words per hour"""
    lg = LANGS[code]
    CUR[0] = code
    tpl = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    numwords = {x for n in range(101) for x in [core.NUM[n]] if " " not in x}
    rejected = collections.Counter()
    part_votes = collections.defaultdict(collections.Counter)
    pos = collections.Counter()                         # where the part-of-day word goes (see round2)
    examples = collections.defaultdict(list)
    lakh = core.cardinal(10 ** 5).split()
    w["_attr1"] = lakh[0] if len(lakh) > 1 and lakh[0] != core.cardinal(1) else None
    w["_ap"] = ap_letters(code, votes, core, w)
    w["code.plus"] = code_plus(code, votes, core)
    w["_qw"] = decimal_mode(code, votes, core)
    fam_scaled = collections.Counter()
    nc_count = collections.Counter()
    w["_da"] = day_form(code, votes, core)
    w["_hour_suffix"] = hour_suffix(code, votes, core)
    def written_decimals(surface):
        x = re.search(r"\d[.](\d+)", surface)
        return x.group(1) if x else ""
    for item, (cls, surface, m) in [(f"C{i:03d}", f) for i, f in enumerate(FORMS)] + \
                                    [(f"C4{i:03d}", f[:3]) for i, f in enumerate(FORMS4)] + \
                                    [(f"C5{i:03d}", f[:3]) for i, f in enumerate(FORMS5)]:     # rounds 4-5: plain forms too
        if cls == "amount":
            m = dict(m, ds=written_decimals(surface))
        for v in votes.get(item, []):
            if not v.ok(lg):
                continue
            s = slot_strings(cls, m, core, w)
            raw = template(v.main, s)
            if cls == "amount" and m.get("scale") and not float(m["v"]).is_integer():
                fam_scaled[("scaled2" if written_dp(surface) >= 2 else "scaled", family(raw, w))] += 1   # every reading
                                                            # votes on keeping the scale, usable or not
            if any(x in numwords for x in raw) or not carries(cls, m, raw):   # a number word left as a literal: a value
                rejected[cls] += 1                                              # the meaning lacks; or a value not said
                continue
            t = tuple("{P}" if x.startswith("{P.") else x for x in raw)      # which part: counted per hour below
            t = canon(t)
            key = cond_of(cls, m, s)
            if cls == "date":
                key += ord_tag(surface, m)
            if key == "scaled" and written_dp(surface) >= 2:     # two written decimals: asked and decided apart
                key = "scaled2"
            tpl[cls][key][t] += 1
            if cls == "amount" and "NC" in s:               # where the combining number differs from the plain one
                nc_count["comb" if "{NC}" in raw else "plain" if {"{N}", "{NF}"} & set(raw) else "other"] += 1
            if len(examples[(cls, key, t)]) < 2:
                examples[(cls, key, t)].append((surface, v.model, v.main))
            for x in (raw if cls == "time" else ()):
                if x.startswith("{P."):
                    h24 = m["h"] % 12 + (12 if m.get("ap") == "pm" else 0) if m.get("ap") else m["h"]
                    part_votes[h24][x[3:-1]] += 1
            parts_in = [x[3:-1] for x in raw if x.startswith("{P.")] if cls == "time" else []
            if parts_in and (t[0] == "{P}" or not m.get("ap")):  # a part word after a written am / pm may copy its place
                pos[(parts_in[0], "before" if t[0] == "{P}" else "after")] += 1
    out = {cls: {key: (decided(c), c) for key, c in by.items()} for cls, by in tpl.items()}
    out["_hour_attr"] = hour_attr(code, votes, core, w)
    out["_cur_comb"] = cur_comb(nc_count, code)
    out["_range_month_first"] = range_month_first(code, votes, core, w)
    out["_rejected"] = dict(rejected)
    for key in ("scaled", "scaled2"):
        scaled_family(out, collections.Counter({f: n for (k, f), n in fam_scaled.items() if k == key}), key, code)
    round2(code, votes, core, w, out, numwords, examples, part_votes, pos)
    parts = {h: c.most_common(1)[0][0] for h, c in part_votes.items()}
    return out, parts, examples


def load_core(code):
    return importlib.import_module(f"frontend.questionnaire.generated.{code}_core")


CUR = [None]         # the language being learned (set by learn): the dynamic rounds' forms differ per language


def later_forms():
    """(item prefix, forms) of the designed rounds after round 1, each form (class, surface, meaning, written tag), and
    the dynamic rounds asked for the language being learned (followup.py: its failures and splits)"""
    out = (("C2", FORMS2), ("C3", FORMS3), ("C4", FORMS4), ("C5", FORMS5), ("C8", FORMS8), ("CB", FORMS12B))
    if CUR[0]:
        from eval.experiments.questionnaire.langgen.followup import dynamic_forms
        out += tuple(dynamic_forms(CUR[0]))
    return out


def all_forms():
    return (("C", [f[:3] + (None,) for f in FORMS]),) + later_forms()


def ap_letters(code, votes, core, w):
    """the am / pm letters as the answers write them (பி எம், पीएम): the runs of literal words in readings of times
    written with am / pm, between slots and known words, that hold a word only one of am / pm has and end like a run of the other (am and pm share their last
    letter: ஏ எம் / பி எம்). Most common first."""
    lg = LANGS[code]
    known = {x for x in w.values() if isinstance(x, str)}
    runs = {"am": collections.Counter(), "pm": collections.Counter()}
    toks = {"am": collections.Counter(), "pm": collections.Counter()}
    for prefix, forms in all_forms():
        for i, (cls, _surface, m, _tag) in enumerate(forms):
            if cls != "time" or not m.get("ap"):
                continue
            for v in votes.get(f"{prefix}{i:03d}", []):
                if not v.ok(lg):
                    continue
                run = []
                for x in template(v.main, slot_strings(cls, m, core, w)) + ("{}",):
                    if x.startswith("{") or x in known:
                        if run:
                            runs[m["ap"]][" ".join(run)] += 1
                            toks[m["ap"]].update(run)
                        run = []
                    else:
                        run.append(x)
    out = {}
    for ap, other in (("am", "pm"), ("pm", "am")):
        own = {t for t in toks[ap] if not toks[other][t]}
        ends = {r[-2:] for r, n in runs[other].items() if n >= 2}      # am and pm end in the same letter (M)
        out[ap] = [r for r, n in runs[ap].most_common() if n >= 2 and len(r.split()) <= 3 and set(r.split()) & own
                   and r[-2:] in ends]
    return out


def apply_day_form(cardinal, rule):
    """the day form of a cardinal (rule = (ending cut, suffix)) on its last word: இரண்டு -> இரண்டாம்"""
    if not rule or not cardinal:
        return None
    cut, suf = rule
    ws = cardinal.split()
    if cut and not ws[-1].endswith(cut):
        return None
    ws[-1] = ws[-1][:len(ws[-1]) - len(cut)] + suf
    return " ".join(ws)


def day_form(code, votes, core):
    """the form a day takes in dates when it is not the cardinal or the core's ordinal (மார்ச் இரண்டாம் தேதி): words of
    date readings that start like the day's cardinal (all but at most its last 2 letters) and end otherwise. The (cut,
    suffix) rule seen most, >= 3 times on >= 2 different days, is the language's day form."""
    lg = LANGS[code]
    seen, days = collections.Counter(), collections.defaultdict(set)
    for prefix, forms in all_forms():
        for i, (cls, _surface, m, _tag) in enumerate(forms):
            if cls != "date" or not m.get("d"):
                continue
            last = core.cardinal(m["d"]).split()[-1]
            ordl = core.ordinal(m["d"]).split()[-1]
            for v in votes.get(f"{prefix}{i:03d}", []):
                if not v.ok(lg):
                    continue
                for tok in v.main.split():
                    if tok in (last, ordl):
                        continue
                    k = 0
                    while k < min(len(tok), len(last)) and tok[k] == last[k]:
                        k += 1
                    if k >= max(2, len(last) - 2) and len(tok) > k:
                        rule = (last[k:], tok[k:])
                        seen[rule] += 1
                        days[rule].add(m["d"])
    best = [r for r, n in seen.most_common() if n >= 3 and len(days[r]) >= 2]
    return best[0] if best else None


def code_plus(code, votes, core):
    """the word for '+' before a country code (round 6's phone numbers): the first word of the readings when it is not a
    digit word, most common over the answers and samples (>= 2), else None (the general word for plus is kept)"""
    lg = LANGS[code]
    digits = {core.NUM[d] for d in range(10)}
    c = collections.Counter()
    for i, _f in enumerate(FORMS6):
        for v in votes.get(f"C6{i:03d}", []):
            for txt in [v.main] + v.samples:
                ws = (txt or "").split()
                if ws and ws[0] not in digits and lg.share(ws[0]) >= 0.8:
                    c[ws[0]] += 1
    top = c.most_common(1)
    return top[0][0] if top and top[0][1] >= 2 else None


def range_month_first(code, votes, core, w):
    """day ranges written day first (10-12 Nov) read with the month before the first day (நவம்பர் பத்து முதல்
    பன்னிரண்டு வரை) depart from the writing, as dates do: >= 3 such readings from >= 2 models say the month once,
    first"""
    lg = LANGS[code]
    n, models = 0, set()
    for prefix, forms in (("C", [f[:3] + (None,) for f in FORMS]), ("C2", FORMS2)):
        for i, (cls, _surface, m, _tag) in enumerate(forms):
            if cls != "range" or "d" not in m["lo"]:
                continue
            for v in votes.get(f"{prefix}{i:03d}", []):
                if not v.ok(lg):
                    continue
                raw = template(v.main, slot_strings(cls, m, core, w))
                firsts = [x for x in raw if x in ("{MO}", "{LO}")]
                if firsts and firsts[0] == "{MO}":
                    n += 1
                    models.add(v.model)
    return {"n": n, "models": sorted(models), "use": n >= 3 and len(models) >= 2}


def hour_suffix(code, votes, core):
    """a classifier the language glues to the hour of a clock time (Bengali চার + টা = চারটা): the readings of times
    hold the hour's cardinal with the same short ending (1-3 letters) for >= 3 different hours, from >= 2 models, in
    >= 20% of the time readings; else None (the hour is its cardinal)"""
    lg = LANGS[code]
    suf, hours, models, readings = collections.Counter(), collections.defaultdict(set), collections.defaultdict(set), 0
    for prefix, forms in all_forms():
        for i, (cls, _surface, m, _tag) in enumerate(forms):
            if cls != "time":
                continue
            h12 = m["h"] % 12 or 12
            card = core.cardinal(h12)
            if " " in card:
                continue
            for v in votes.get(f"{prefix}{i:03d}", []):
                if not v.ok(lg):
                    continue
                readings += 1
                for t in (v.main or "").split():
                    if t.startswith(card) and 1 <= len(t) - len(card) <= 3:
                        x = t[len(card):]
                        suf[x] += 1
                        hours[x].add(h12)
                        models[x].add(v.model)
    for x, n in suf.most_common(1):
        if len(hours[x]) >= 3 and len(models[x]) >= 2 and n >= 0.2 * readings:
            return x
    return None


def cur_comb(n, code=None):
    """whether a whole amount's last group combines before the currency word (నలభై ఐదు వేల రూపాయలు): the readings of
    the forms where the combining number differs from the plain one, {NC} against {N} / {NF} (>= 2 and more)"""
    own = "comb" if n["comb"] >= 2 and n["comb"] > n["plain"] else "plain"
    if code:
        own = B.decide(code, "cur_comb", {"comb": n["comb"], "plain": n["plain"]}, own)
    return {"comb": n["comb"], "plain": n["plain"], "use": own == "comb"}


def hour_attr(code, votes, core, w):
    """whether the hour one is said in its attributive form before the clock word (மதியம் ஒரு மணி): readings of
    times at one o'clock with that form before the clock word, against the cardinal there (>= 2 and more)"""
    a1, clock = w.get("_attr1"), w.get("sheet.clock_word")
    if not a1 or not clock:
        return {"attr": 0, "card": 0, "use": False}
    lg, stem = LANGS[code], clock[:max(2, len(clock) - 2)]
    n = collections.Counter()
    for prefix, forms in all_forms():
        for i, (cls, _surface, m, _tag) in enumerate(forms):
            if cls != "time" or m["h"] % 12 != 1:
                continue
            for v in votes.get(f"{prefix}{i:03d}", []):
                if not v.ok(lg):
                    continue
                ws = v.main.split()
                for a, b in itertools.pairwise(ws):
                    if b.startswith(stem):
                        n["attr" if a == a1 else "card" if a == core.cardinal(1) else "other"] += 1
    own = "attr" if n["attr"] >= 2 and n["attr"] > n["card"] else "card"
    own = B.decide(code, "hour_attr", {"attr": n["attr"], "card": n["card"]}, own)
    return {"attr": n["attr"], "card": n["card"], "use": own == "attr"}


def family(raw, w):
    """a scaled amount's reading keeps the written scale word ({SC} and no smaller scale word: दो पॉइंट फाइव लाख,
    ढाई लाख) or says the whole number ({E}, or a smaller scale word: दो लाख पचास हज़ार)"""
    smaller = {w.get(k) for k in ("sheet.thousand", "sheet.lakh") if w.get(k)}
    if "{E}" in raw:
        return "expanded"
    if "{SC}" in raw or "{SCC}" in raw:
        return "expanded" if any(x in smaller for x in raw) else "kept"
    return "other"


def times_of(out):
    return out.get("time", {})


def scale_comb(core, scale, w):
    """the scale word's combining form (లక్షల, before the currency word: మూడున్నర లక్షల రూపాయలు), where the core
    learned one that differs from the word"""
    r = core.T.get("rule", {}).get(f"{scale}|comb")
    return r[1] if r and r[0] == "compose" and r[1] != w.get(f"sheet.{scale}") else None


def written_quantities(core, v, ds):
    """a decimal with its written decimals ds, digit by digit and as a number"""
    point = core.T.get("point") or "point"
    return (f"{core.cardinal(int(v))} {point} {core.digits(ds)}", f"{core.cardinal(int(v))} {point} {core.cardinal(int(ds))}")


def decimal_mode(code, votes, core):
    """how two written decimals are read: digit by digit (दो पाँच) or as a number (இருபத்தைந்து), from the readings of
    two-decimal quantities and scaled amounts where the two differ (>= 2 and more), else None"""
    LANGS[code]
    n = collections.Counter()
    items = [(f"Q{x}", float(x), str(x).split(".")[1]) for x in QTY if "." in str(x) and len(str(x).split(".")[1]) >= 2]
    for prefix, forms in (("C4", FORMS4), ("C5", FORMS5)):
        for i, f in enumerate(forms):
            x = re.search(r"(\d+)[.](\d+)", f[1])
            if f[0] == "amount" and f[2].get("scale") and x and len(x.group(2)) >= 2:
                items.append((f"{prefix}{i:03d}", float(x.group(0)), x.group(2)))
    for item, v, ds in items:
        ds = ds or str(v).split(".")[1]
        d, num = written_quantities(core, v, ds)
        if d == num:
            continue
        for vote in votes.get(item, []):
            for txt in [vote.main] + vote.samples:
                t = " " + " ".join((txt or "").split()) + " "
                n["digits"] += f" {d} " in t
                n["number"] += f" {num} " in t
    top = n.most_common(2)
    mode = top[0][0] if top and top[0][1] >= 2 and (len(top) < 2 or top[0][1] > top[1][1]) else None
    return {"votes": dict(n), "mode": mode}


def written_dp(surface):
    """the digits written after the decimal point (₹3.20 lakh: 2)"""
    m = re.search(r"\d[.](\d+)", surface)
    return len(m.group(1)) if m else 0


def scaled_family(out, fam, key="scaled", code=None):
    """a decimal scaled amount (₹2.5 lakh): the family most readings take decides (>= 3 and 1.5 x the other), then its
    most voted template that says the value (kept: {QV} {SC}; expanded: {E}; a tie: the currency word where whole
    amounts put it), else one made from the whole-amount template ({N} -> {QV} {SC} or {E})"""
    out.setdefault("_scaled_family", {})[key] = dict(fam)
    k, e = fam["kept"], fam["expanded"]
    want = "kept" if k >= 3 and k >= 1.5 * e else "expanded" if e >= 3 and e >= 1.5 * k else None
    if code:
        want = B.decide(code, f"scaled.{key}", {"kept": k, "expanded": e}, want)
    if not want:
        return
    am = out.setdefault("amount", {})
    _t0, c = am.get(key, (None, collections.Counter()))
    need = () if want == "kept" else ("{E}",)
    says = {"{QV}", "{QW}"} if want == "kept" else {"{E}"}
    base = am.get("int", (None,))[0]
    cur_first = bool(base) and "{CUR}" in base and base.index("{CUR}") == 0
    # most voted first; a tie goes to the decimals as written (the questions ask to say every value the form shows),
    # then to the currency word's place in whole amounts
    fits = sorted((x for x in c if all(y in x for y in need) and says & set(x) and family(x, {}) == want
                   and (want != "kept" or {"{SC}", "{SCC}"} & set(x))),
                  key=lambda x: (-c[x], "{QW}" not in x, ("{CUR}" in x and x.index("{CUR}") == 0) != cur_first))
    if fits:
        am[key] = (fits[0], c)
        return
    if base:
        rep = ["{QV}", "{SC}"] if want == "kept" else ["{E}"]
        t = tuple(y for x in base for y in (rep if x in ("{N}", "{NF}") else [x]))
        am[key] = (t, c)


def round2(code, votes, core, w, out, numwords, examples, part_votes, pos):
    """rounds 2 and 3, where the written form cannot be mirrored:
      dates    each date is written in both orders (15 Nov, Nov 15). A reading in the order it was written may only mirror
               the writing; one that departs from it (written day first, said month first) cannot, so these departures
               decide the language's order (>= 3, from >= 2 models, and twice the other way); the direct question (day
               or month first) only when no reading departs at all. Later rounds' date templates join round 1's counts.
      times    24-hour times (16:00; round 3 asks them the everyday 12-hour way, with the part of the day where one is
               used). Their writing shows no part of the day, so the part said with each hour and where it goes are the
               language's. Where >= 3 readings say a time with a part-of-day word, am / pm times are said with it, not
               with the letters (the language's own words over its letters): per minute class, the most voted template
               with the part word where the language puts it, else the class's plain template with the part word added
               there."""
    lg = LANGS[code]
    h24 = collections.Counter()
    native = collections.defaultdict(collections.Counter)    # minute class -> templates with a part word, no am / pm written
    flips = collections.Counter()                           # read order where it departs from the written order
    flip_models = collections.defaultdict(set)
    for prefix, forms in all_forms():
        for i, (cls, surface, m, tag) in enumerate(forms):
            if cls not in ("date", "time") or (cls == "time" and prefix == "C") or prefix in ("C4", "C5"):   # plain forms, counted in learn
                continue
            for v in votes.get(f"{prefix}{i:03d}", []):
                if not v.ok(lg):
                    continue
                raw = template(v.main, slot_strings(cls, m, core, w))
                if cls == "date":
                    if "{MO}" in raw and len(raw) > 1 and m.get("d"):
                        read = "month" if raw[0] == "{MO}" else "day"
                        written = "day" if re.match(r"(the )?\d", surface) else "month"
                        if read != written:
                            flips[read] += 1
                            flip_models[read].add(v.model)
                    if prefix != "C" and not any(x in numwords for x in raw) and carries(cls, m, raw):
                        out.setdefault("date", {}).setdefault(cls_key("date", m) + ord_tag(surface, m),
                                                              (None, collections.Counter()))[1][canon(raw)] += 1
                    continue
                if any(x in numwords for x in raw) or not carries(cls, m, raw):
                    continue
                t = canon(tuple("{P}" if x.startswith("{P.") else x for x in raw))
                mm = m.get("m", 0)
                mc = "0" if mm == 0 else str(mm) if mm in (15, 30, 45) else "x"
                parts_in = [x[3:-1] for x in raw if x.startswith("{P.")]
                for x in parts_in:
                    part_votes[m["h"]][x] += 1
                if "{P}" in t:
                    native[mc][t] += 1
                    pos[(parts_in[0], "before" if t[0] == "{P}" else "after")] += 1
                if tag == "h24":
                    h24[(mc, t)] += 1
    for key, (_t, c) in out.get("date", {}).items():
        out["date"][key] = (decided(c), c)
    order = collections.Counter()
    for v in votes.get("S.date_order", []):
        if v.main:
            order["month" if "month" in v.main.lower() else "day" if "day" in v.main.lower() else None] += 1
    # the language's order: readings that depart from the writing (mirroring never does); the direct question only
    # when no reading departs at all
    (want, n), = flips.most_common(1) or [(None, 0)]
    other = sum(flips.values()) - n
    if not (n >= 3 and n >= 2 * other and len(flip_models[want]) >= 2):
        want = None
    if want is None and not flips and order and len(order) == 1:
        want = next(iter(order))
    if want:
        for key, (t, c) in out.get("date", {}).items():
            if "d" not in key or "mo" not in key:
                continue
            fits = [(x, k) for x, k in c.most_common() if k >= 2 and "{MO}" in x and (x[0] == "{MO}") == (want == "month")]
            if fits and (t is None or (t[0] == "{MO}") != (want == "month")):
                out["date"][key] = (fits[0][0], c)
                examples[("date", key, fits[0][0])].append(("round 2", "order", str(dict(flips))))
            elif t is not None and (t[0] == "{MO}") != (want == "month") and "{MO}" in t:
                rest = tuple(x for x in t if x != "{MO}")
                out["date"][key] = (("{MO}",) + rest if want == "month" else rest[:1] + ("{MO}",) + rest[1:], c)
    out["_date_flips"] = {k: (n, sorted(flip_models[k])) for k, n in flips.items()}
    out["_date_order"] = want
    out["_date_order_answers"] = dict(order)
    # times: 24-hour readings as written (round 2, no nudge) join the 24-hour counts
    for (mc, t), n in h24.items():
        out.setdefault("time", {}).setdefault((mc, "h24"), (None, collections.Counter()))[1][t] += n
    for key, (_t, c) in out.get("time", {}).items():
        if key[1] == "h24":
            out["time"][key] = (decided(c), c)
    # 24-hour times: whether the language keeps the 24-hour number (పదహారు గంటలు) or says the 12-hour one, over all
    # minute classes of the unnudged 24-hour readings. Unless they clearly convert, a class left undecided keeps the
    # written number (its most voted {H24} template, else its plain template with the 24-hour number) instead of
    # falling back to the am / pm one
    fam = collections.Counter()
    for (_mc, apc), (_t, c) in list(times_of(out).items()):
        if apc == "h24":
            for x, n in c.items():
                fam["keep" if "{H24}" in x else "convert"] += n
    out["_h24_family"] = dict(fam)
    own = "convert" if fam["convert"] >= 3 and fam["convert"] >= 1.5 * fam["keep"] else "keep"
    if B.decide(code, "h24", {"keep": fam["keep"], "convert": fam["convert"]}, own) == "keep":   # unless they clearly convert, the
                                                                          # written number is kept (value-preserving)
        tm = out.setdefault("time", {})
        for mc in ("0", "15", "30", "45", "x"):
            t, c = tm.get((mc, "h24"), (None, collections.Counter()))
            if t is not None:
                continue
            keep = [x for x, n in c.most_common() if "{H24}" in x and n >= 2]
            base = tm.get((mc, "none"), (None,))[0]
            t = keep[0] if keep else (tuple("{H24}" if x == "{H}" else x for x in base if x not in ("{P}", "{AP}"))
                                       if base and "{H}" in base else None)
            if t:
                tm[(mc, "h24")] = (t, c)
    # the part of the day over the am / pm letters; where it goes is learned per part (a language may say the morning
    # word after the hour and the night word before it)
    times = out.setdefault("time", {})
    word_n = sum(sum(c.values()) for c in native.values()) + sum(
        n for (mc, apc), (t, c) in times.items() if apc == "ap" for x, n in c.items() if "{P}" in x)
    total = collections.Counter()
    for (_part, wh), n in pos.items():
        total[wh] += n
    overall = "before" if total["before"] >= total["after"] else "after"
    first = []
    for part in sorted(PART_HOURS):
        b, a = pos[(part, "before")], pos[(part, "after")]
        own = ("before" if b >= a else "after") if b + a else overall
        if B.decide(code, f"part.{part}", {"before": b, "after": a}, own) == "before":
            first.append(part)
    if word_n >= 3:
        for mc in ("0", "15", "30", "45", "x"):
            old = times.get((mc, "ap"), (None, collections.Counter()))
            cands = collections.Counter(native.get(mc, {}))
            cands.update({x: n for x, n in old[1].items() if "{P}" in x})
            got = {}
            for where in ("before", "after"):
                fits = [x for x, n in cands.most_common() if n >= 2 and (x[0] == "{P}") == (where == "before")]
                if fits:
                    got[where] = fits[0]
                    continue
                base = (times.get((mc, "none"), (None,))[0] or (times.get(("x", "none"), (None,))[0] if mc != "0" else None)
                        or (old[0] if old[0] and "{AP}" in old[0] else None))    # else the letter reading without its letters
                if base:
                    base = tuple(x for x in base if x not in ("{P}", "{AP}"))
                    got[where] = ("{P}",) + base if where == "before" else base + ("{P}",)
            if overall in got:
                times[(mc, "ap")] = (got[overall], old[1])
                for where, t in got.items():
                    times[(mc, "ap_" + where)] = (t, cands)
                examples[("time", (mc, "ap"), got[overall])].append(("rounds 2-3", "part word", str(dict(cands))))
    out["_part_words"] = {"readings": word_n, "position": {f"{p} {w}": n for (p, w), n in sorted(pos.items())},
                          "overall": overall, "first": first}
    out["_native_times"] = {mc: dict(c) for mc, c in native.items()}


def ord_tag(surface, m):
    """a day with its month written as an ordinal (20th Jul 2025) is a shape of its own: '_ord'"""
    return "_ord" if m.get("d") and m.get("mo") and re.search(r"\d(?:st|nd|rd|th)(?![a-z])", surface, re.IGNORECASE) else ""


def cls_key(cls, m):
    return ("d" if m.get("d") else "") + ("mo" if m.get("mo") else "") + ("y" if m.get("y") else "")
