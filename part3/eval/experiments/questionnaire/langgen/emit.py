"""Write a span-renderer language from the decisions, the same way for every language.

    python -m eval.experiments.questionnaire.langgen.emit --lang ta [--models ...]

Writes
    frontend/questionnaire/generated/<code>_core.{py,json}       the number core (core.py): the tables are json, the reader is core_engine.py
    frontend/questionnaire/generated/<code>_functions.{py,json}  the language's words as json data; the helpers (lg_month, lg_part,
                                                                 lg_code ...) are frontend/questionnaire/langlib.py, shared
    outputs/questionnaire/langgen/rules_<code>/            a copy of frontend/renderer/rules where <code>/ is the generated
                                                           language (only language.star); the engine reads it with
                                                           RIME_RENDERER_RULES=<that folder>
Round 13 answers (``langgen/cues.py``, with round 12's duration answers) add, in the same folder, planner.star (cue lexicons, hours and minutes, duration_style,
minute_word), words.star (the lexicons hi and ta fill that te and kn lacked), text.star (sentence continuers, glued endings, letter
names, symbols, reads_codes, translit, sentence_marks), tables.star (part_word, day_parts, marks, joins) and codes.star (the code
reader), and the overlay tables frontend/data/lang/<code>/*.tsv (short forms, function words, titles, units, currencies).
The shared grammar (rules/common, rules/lib) and the shared data tables are the engine's and stay as they are; the
generated folder supplies the language's own lexicons (the written words it recognises) and every reader. A class or
condition the answers did not decide is read in English (a declared gap, counted in the folder's header).
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import shutil
from pathlib import Path

from eval.experiments.questionnaire.langgen import core as C
from eval.experiments.questionnaire.langgen import shapes as S
from eval.experiments.questionnaire.langgen.answers import MODELS, load
from eval.experiments.questionnaire.langgen.spec import LANGS

ROOT = Path(__file__).resolve().parents[4]
RULES = ROOT / "frontend" / "renderer" / "rules"
GEN = ROOT / "frontend" / "questionnaire" / "generated"
VARIANTS = ROOT / "outputs" / "questionnaire" / "langgen"
DATA_LANG = ROOT / "frontend" / "data" / "lang"

PARTS = {"morning": "sheet.morning", "afternoon": "part.afternoon", "evening": "sheet.evening", "night": "part.night"}

# ------------------------------------------------------------------------------------------------ slot expressions
TIME = {"H": "cardinal(h % 12 or 12)", "HX": "lg_hx(h)", "H24": "cardinal(h)", "H1": "cardinal((h % 12 or 12) % 12 + 1)", "M": "cardinal(m)",
        "Q": "quantity((h % 12 or 12) + m / 60)", "P": "lg_part(h, ap, part)", "AP": "lg_ap(ap, h)",
        "HA": "lg_attr(cardinal(h % 12 or 12))"}
DATE = {"D": "cardinal(d)", "DO": "ordinal(d)", "DA": "lg_dayform(d)", "MO": "lg_month(mo)", "Y": "lg_year(y)",
        "YP": "lg_year(y)", "YH": "lg_year(y)"}
AMOUNT = {"N": "cardinal(int(n))", "NF": "cardinal(int(n), followed = True)", "NC": "lg_comb_last(n)", "QV": "quantity(n)", "I": "cardinal(int(n))",
          "MI": "cardinal(minor_of(n))", "SC": "lg_scale(scale)", "E": "cardinal(int(round(n * lg_mult(scale))))",
          "CUR": "lg_cur(next_starts('currency'), cur_written)", "MIN": "lg_word('sheet.currency_minor')", "FX": "lg_currency(cur)",
          "QW": "lg_qw(n, written_text())", "SCC": "lg_scale_comb(scale)"}
MEASURE = {"QV": "quantity(n)", "NF": "cardinal(int(n), followed = True)", "U": "lg_unit(unit, None, v.get('unit_written'))"}


TAIL = {}            # the clock word, the date noun and the rupee word -> their lexicon (set by build)
HOUR_ATTR = [False]  # the hour one before the clock word in its attributive form (set by build)
CUR_COMB = [False]   # a whole amount's last group combining before the currency word (set by build)
NOUN_DA = [False]    # a day before the date noun takes the day form (set by build, from noun_day)


def say(tpl, exprs):
    """a template (slot names and literals) as a say-string; None if it has a slot the reader cannot fill. A last
    literal that is the clock word, the date noun or the rupee word is said unless the reply writes that word next
    (7:50 மணிக்கு, Dec 12 தேதிக்குள், 500 ರೂಪಾಯಿ), as the currency slot is"""
    out = []
    for k, x in enumerate(tpl):
        lex = next((v for w, v in TAIL.items() if x == w or (len(w) >= 3 and x.startswith(w))), None)
        if k == len(tpl) - 1 and lex and not x.startswith("{"):
            out.append("{lg_unless('" + x.replace("'", "") + "', next_starts('" + lex + "'))}")
            continue
        if x.startswith("{") and x.endswith("}"):
            name = x[1:-1]
            if name not in exprs:
                return None
            out.append("{" + exprs[name] + "}")
        else:
            out.append(x.replace('"', '\\"').replace("{", "").replace("}", ""))
    return " ".join(out)


def pick(dec, *keys, plurality=True):
    """the decided template of the first key that has one; else (plurality) the most voted template with >= 2 votes"""
    for k in keys:
        t = dec.get(k, (None,))[0]
        if t:
            return t
    if plurality:
        for k in keys:
            c = dec.get(k, (None, collections.Counter()))[1]
            if c and c.most_common(1)[0][1] >= 2:
                return c.most_common(1)[0][0]
    return None


def year_shapes(dec):
    """{century: "pairs" / "hundreds" / "cardinal"} from the year readings decided per century asked (1998 उन्नीस सौ
    अट्ठानवे, 2025 दो हज़ार पच्चीस); {} when no century is decided (langlib then reads the cardinal)"""
    out = {}
    for key in sorted(dec):
        if key.startswith("year."):
            t = pick(dec, key)
            if t:
                out[key[5:]] = "pairs" if "{YP}" in t else "hundreds" if "{YH}" in t else "cardinal"
    return out


# ------------------------------------------------------------------------------------------------ readers
def attr_hour(t):
    """{H} right before a literal word (the clock word) as {HA}, where the language says one there attributively"""
    if t is None or not HOUR_ATTR[0]:
        return t
    return tuple("{HA}" if x == "{H}" and k + 1 < len(t) and not t[k + 1].startswith("{") else x for k, x in enumerate(t))


def time_cases(dec):
    cases, gaps = [], []
    for mc, cond in (("0", "m == 0"), ("30", "m == 30"), ("15", "m == 15"), ("45", "m == 45"),
                     ("x", "m not in (0, 15, 30, 45)")):
        for apc, acond in (("ap", "ap"), ("none", "not ap and h <= 12"), ("h24", "not ap and h > 12")):
            alt = {"ap": ("none",), "none": ("ap",), "h24": ("ap", "none")}[apc]
            t = pick(dec, (mc, apc), *[(mc, a) for a in alt])
            if t is None and mc in ("15", "30", "45"):
                t = pick(dec, ("x", apc), *[("x", a) for a in alt])
            if t is not None and apc == "none":
                t = tuple(x for x in t if x not in ("{P}", "{AP}"))
            t = attr_hour(t)
            before, after = (attr_hour(dec.get((mc, w), (None,))[0]) for w in ("ap_before", "ap_after"))
            if apc != "none" and t is not None and t in (before, after) and before and after and before != after:
                sb, sa = say(before, TIME), say(after, TIME)     # the part word where the language puts that part
                if sb and sa:
                    cases.append(f"    case(when = '{cond} and {acond} and lg_part_first(h, ap, part)', say = \"{sb}\"),")
                    cases.append(f"    case(when = '{cond} and {acond}', say = \"{sa}\"),")
                    continue
            s = say(t, TIME) if t else None
            if s:
                cases.append(f"    case(when = '{cond} and {acond}', say = \"{s}\"),")
            else:
                gaps.append(f"time {mc}/{apc}")
    return cases, gaps


def amount_cases(dec):
    cases, gaps = [], []
    for key, cond in (("foreign", 'cur != "INR" and lg_currency(cur)'),
                      ("scaled2", "scale and not is_int(n) and lg_dp(written_text()) >= 2"), ("scaled", "scale and not is_int(n)"),
                      ("scaled_int", "scale"), ("paise", "not is_int(n) and n < 1"), ("decimal", "not is_int(n)"),
                      ("int", "True")):
        t = pick(dec, key, *({"scaled": ("scaled_int",), "scaled_int": ("scaled",)}.get(key, ())))
        if key == "scaled2" and t is None:                         # undecided: as one written decimal is said
            continue
        if t is not None and key in ("int", "foreign"):            # its last group combining before the currency word
            t = tuple(("{NC}" if CUR_COMB[0] else "{N}") if x in ("{N}", "{NF}", "{NC}") and k + 1 < len(t)
                      and (t[k + 1] in ("{CUR}", "{FX}") or not t[k + 1].startswith("{")) else x for k, x in enumerate(t))
        if key == "foreign" and t is None:                         # undecided: the number and the currency's own word
            t = ("{N}", "{FX}")                                    # (value-preserving)
            gaps.append("amount foreign (default: number + currency word)")
        if t is None and key == "paise":                          # no agreement: the decimal reading from its paise on
            base = pick(dec, "decimal")
            t = base[base.index("{MI}"):] if base and "{MI}" in base else None
        if t is None and key in ("scaled", "scaled_int"):
            base = pick(dec, "int")                               # no agreement: the whole number, as whole amounts are said
            t = tuple("{E}" if x in ("{N}", "{NF}") else x for x in base) if base else None
            if t:
                gaps.append(f"amount {key} (default: the whole number)")
        s = say(t, AMOUNT) if t else None
        if s:
            cases.append(f"    case(when = '{cond}', say = \"{s}\"),")
        else:
            gaps.append(f"amount {key}")
        if key == "foreign":                                       # a foreign currency never falls to a rupee template
            cases.append('    case(when = \'cur != "INR"\', value = \'read_in("en", v)\'),')
    return cases, gaps


def date_cases(dec):
    cases, gaps = [], []
    for key, cond in (("dmoy_ord", "d and mo and y and lg_ordinal_written(written_text())"),
                      ("dmo_ord", "d and mo and lg_ordinal_written(written_text())")):
        t = pick(dec, key)                     # a day written as an ordinal: its own decision, where the answers made one
        if key == "dmo_ord" and t:
            t = tuple(x for x in t if x not in ("{Y}", "{YP}", "{YH}"))
        if t is None and key == "dmoy_ord":    # undecided: the day and month as decided for ordinals, then the year
            base = pick(dec, "dmo_ord")
            t = tuple(x for x in base if x not in ("{Y}", "{YP}", "{YH}")) + ("{Y}",) if base else None
        s = say(t, DATE) if t else None
        if s:
            cases.append(f"    case(when = '{cond}', say = \"{s}\"),")
    for key, cond in (("dmoy", "d and mo and y"), ("dmo", "d and mo"), ("moy", "mo and y")):
        t = pick(dec, key, *{"dmoy": (), "dmo": ("dmoy",), "moy": ()}[key])
        if key == "dmo" and t:
            t = tuple(x for x in t if x not in ("{Y}", "{YP}", "{YH}"))
        if NOUN_DA[0] and key == "dmo" and t and "{D}" in t:     # the reply writes the date noun next (Dec 12 தேதிக்குள்):
            tn = tuple("{DA}" if x == "{D}" else x for x in t)    # the day as said before the noun
            sn = say(tn, DATE)
            if sn:
                cases.append(f"    case(when = '{cond} and next_starts(\"date_noun\")', say = \"{sn}\"),")
        if t is None and key == "dmoy":                            # undecided: the day and month as decided, then the year
            base = pick(dec, "dmo")
            t = (tuple(base) + ("{Y}",)) if base else None
        if t is None and key == "moy":
            t = ("{MO}", "{Y}")
        s = say(t, DATE) if t else None
        if s:
            cases.append(f"    case(when = '{cond}', say = \"{s}\"),")
        else:
            gaps.append(f"date {key}")
    return cases, gaps


def noun_day(dec_date, words):
    """how a day is said before the date noun (தேதி): the learned day form ('DA') where the answers put it there at least
    as often as the cardinal"""
    noun = words.get("sheet.date_noun")
    if not noun or not words.get("_da"):
        return "D"
    stem = noun[:max(2, len(noun) - 2)]
    n = collections.Counter()
    for (_t, c) in dec_date.values():
        for x, k in c.items():
            for a, b in itertools.pairwise(x):
                if a in ("{D}", "{DA}") and not b.startswith("{") and b.startswith(stem):
                    n[a[1:-1]] += k
    return "DA" if n["DA"] and n["DA"] >= n["D"] else "D"


def range_parts(c_all, words):
    """(joiner, closer) per range kind, and the language's joiner over all ranges: the literal words the answers put
    between the two ends and after the last slot. A candidate holding another word of the reading (a scale, currency,
    unit or month word: ಲಕ್ಷದಿಂದ is the lakh word with an ending) is not a joiner; a closer counts when at least 40% of
    the kind's readings have it."""
    content = {w for k, w in words.items() if k.startswith(("sheet.thousand", "sheet.lakh", "sheet.crore", "sheet.currency",
                                                            "unit.", "month.", "sheet.percent", "scale.", "sheet.clock_word",
                                                            "sheet.morning", "sheet.evening", "part.")) and w}
    stems = {w[:max(3, len(w) - 2)] for w in content}
    def strip(lit):
        """the literal without the words the ends' own readings already say (a unit, the clock word, a currency)"""
        return " ".join(tok for tok in lit.split() if not any(tok.startswith(st) for st in stems))
    def clean(lit):
        return bool(lit)
    joins, _closes, per = collections.Counter(), {}, {}
    for key, (_dec, c) in c_all.items():
        jk, ck, total = collections.Counter(), collections.Counter(), 0
        for tpl, n in c.items():
            if "{LO}" not in tpl or "{HI}" not in tpl or tpl.index("{HI}") < tpl.index("{LO}"):
                continue
            i, j = tpl.index("{LO}"), tpl.index("{HI}")
            joiner = strip(" ".join(x for x in tpl[i + 1:j] if not x.startswith("{")))
            last = max(k for k, x in enumerate(tpl) if x.startswith("{"))
            closer = strip(" ".join(x for x in tpl[last + 1:] if not x.startswith("{")))
            total += n
            if clean(joiner):
                jk[joiner] += n
                joins[joiner] += n
            if clean(closer):
                ck[closer] += n
        per[key] = (jk, ck, total)
    join_all = joins.most_common(1)[0][0] if joins else (words.get("sheet.range_to") or "to")
    # a closer is the language's when at least two kinds of range end with it (pm letters close only clock times)
    kinds_of = collections.Counter(cl for jk, ck, total in per.values() for cl in ck if cl)
    out = {}
    for key, (jk, ck, total) in per.items():
        j = jk.most_common(1)[0][0] if jk and jk.most_common(1)[0][1] >= 2 else join_all
        cl = ck.most_common(1)[0][0] if ck and ck.most_common(1)[0][1] >= max(2, 0.4 * total) else ""
        out[key] = (j, cl if cl and kinds_of[cl] >= 2 else "", True)
    return out, join_all


def readers(code, dec, words, parts, code_native, named_codes=False):
    rp, join_all = range_parts(dec.get("range", {}), words)
    gaps = []
    tc, g = time_cases(dec.get("time", {}))
    gaps += g
    ac, g = amount_cases(dec.get("amount", {}))
    gaps += g
    dc, g = date_cases(dec.get("date", {}))
    gaps += g
    year = year_shapes(dec.get("year", {}))
    pct = pick(dec.get("percent", {}), "percent")
    meas = pick(dec.get("measure", {}), "measure")

    L = []
    L.append('reader("number", cases = [')
    L.append('    case(when = "scale and is_int(round(n * lg_mult(scale), 4))", say = "{cardinal(int(round(n * lg_mult(scale))))}"),')
    L.append('    case(when = "scale", say = "{quantity(n)} {lg_scale(scale)}"),')
    L.append('    case(when = "not is_int(n)", say = "{quantity(n)}"),')
    L.append('    case(say = "{cardinal(int(n))}"),')
    L.append("])")
    L.append("# amounts: " + ", ".join(f"{k} {' '.join(v[0]) if v[0] else '(undecided)'}" for k, v in sorted(dec.get("amount", {}).items())))
    L.append('reader("amount", cases = [')
    L += ac
    L.append('    case(value = \'read_in("en", v)\'),')
    L.append("])")
    L.append("# times: the cases decided per minute class and am / pm (a part of the day written in the reply is said as written)")
    L.append('reader("time", cases = [')
    # the clock word written in the reply (1 மணிக்கு): the hour before it as the hour-one answers say it (ஒரு மணி)
    hour = TIME["HA"] if (dec.get("_hour_attr") or {}).get("use") else TIME["H"]
    L.append(f'    case(when = "bare_clock", value = \'{hour} if m == 0 else join([cardinal(h % 12 or 12), cardinal(m)])\'),')
    # a clock word that spells the language's hour unit with the word after it (4:30 மணி நேரம்: மணிநேரம்) is a duration
    if dec.get("_duration"):
        L.append('    case(when = "clock and not bare_clock and m and lg_hour_unit(clock, next())", value = \'lg_unless_written(use("duration", {"kind": "duration", "h": h, "m": m}), next())\'),')
    # the clock word written inside the span (7:15 மணிக்கு): the decided reading, then the written word with its ending
    L.append('    case(when = "clock and not bare_clock", value = \'lg_clock_written(use("time", merge(v, {"clock": None})), clock)\'),')
    L += tc
    L.append('    case(value = \'read_in("en", v)\'),')
    L.append("])")
    L.append('reader("clock", args = ["h", "m"], cases = [case(value = \'use("time", {"kind": "time", "h": h, "m": m})\')])')
    L.append('reader("part", args = ["t"], cases = [case(value = \'lg_part(t["h"], t.get("ap"), t.get("part"))\')])')
    L.append("# dates")
    L.append('reader("date", cases = [')
    L += dc
    L.append('    case(when = "mo", say = "{lg_month(mo)}"),')
    day = "lg_dayform(d)" if noun_day(dec.get("date", {}), words) == "DA" else "cardinal(d)"
    L.append(f'    case(when = "d and noun", say = "{{{day}}} {{lg_noun(noun)}}"),   # the date noun the reply writes, in the language\'s script')
    t = pick(dec.get("date", {}), "d")
    s = say(t, DATE) if t else None
    if s:                              # a lone day written as an ordinal (15th, the 3rd), the shape the answers read
        L.append(f'    case(when = "d and lg_ordinal_written(written_text())", say = "{s}"),')
    if (dec.get("_hour_attr") or {}).get("use"):     # a bare number before the clock word is an hour (1 மணிக்கு: ஒரு மணி)
        L.append('    case(when = "d and next_starts(\'clock_word\')", say = "{lg_attr(cardinal(d))}"),')
    L.append('    case(when = "d", say = "{cardinal(d)}"),   # a bare number (10 மணிக்கு): the cardinal')
    L.append('    case(value = \'read_in("en", v)\'),')
    L.append("])")
    L.append('reader("day", cases = [case(say = "{cardinal(d)}")])')
    L.append('reader("year", cases = [case(say = "{lg_year(y)}")])' + ("" if year else "   # undecided: the cardinal"))
    L.append('reader("fy", cases = [case(say = "{lg_year(y)} {cardinal(to_y % 100)}")])')
    L.append('reader("weekday", cases = [case(when = "not nth and lg_weekday(wd)", say = "{lg_weekday(wd)}"), case(value = \'read_in("en", v)\')])')
    L.append('reader("ordinal", cases = [case(say = "{ordinal(int(n))}")])')
    L.append("# measures and percentages")
    L.append('reader("measure", cases = [')
    for t, cond in ((pct, 'unit == "percent"'), (meas, "lg_unit(unit)")):
        s = say(t, MEASURE) if t else None
        if s:
            L.append(f'    case(when = \'{cond}\', say = "{s}"),')
    L.append('    case(value = \'read_in("en", v)\'),')
    L.append("])")
    L.append("# ranges: the joiner (and the closing word) the answers put between and after the ends, per kind")
    L.append('reader("range", cases = [')
    def close(cl):                     # the closing word, unless the reply writes it next (... 14.08.2011 வரை)
        return f" {{'' if next_in('range_closed_by') else lg_unless_next('{cl}', next())}}" if cl else ""
    month_first = (dec.get("_range_month_first") or {}).get("use")
    for key, of in (("date", "date"), ("time", "time"), ("amount", "amount")):
        if key in rp:
            j, cl, _ = rp[key]
            if key == "date" and month_first:  # a month both ends share, said once before the first (as the answers do)
                L.append(f'''    case(when = 'of == "date" and lo.get("d") and hi.get("d") and hi.get("mo") and lo.get("mo", hi["mo"]) == hi["mo"] and not hi.get("y") and not hi.get("noun")', say = "{{lg_month(hi['mo'])}} {{cardinal(lo['d'])}} {j or join_all} {{cardinal(hi['d'])}}{close(cl)}"),''')
            if key == "date" and day == "lg_dayform(d)":      # days with the date noun written once (6-7 தேதி): the
                L.append(f'''    case(when = 'of == "date" and hi.get("noun") and not hi.get("mo")', say = "{{read(range_lo(lo, hi))}} {j or join_all} {{cardinal(hi['d'])}} {{lg_noun(hi['noun'])}}{close(cl)}"),''')
                                                              # day form is not used on one end only
            L.append(f'    case(when = \'of == "{of}"\', say = "{{read(range_lo(lo, hi))}} {j or join_all} {{read(hi)}}{close(cl)}"),')
    other = collections.Counter(cl for k, (j, cl, _) in rp.items() if k not in ("date", "time", "amount") and cl)
    cl_all = other.most_common(1)[0][0] if other and other.most_common(1)[0][1] >= 2 else ""
    L.append(f'    case(say = "{{read(range_lo(lo, hi))}} {join_all} {{read(hi)}}{close(cl_all)}"),')
    L.append("])")
    L.append('reader("seq", cases = [case(value = "join(read_each(items))")])')
    L.append('reader("score", cases = [case(value = "say_score(parts, {}, attr)")])')
    L.append("# marks before a value (more than, less than, about, plus or minus): the words the answers put around it")
    L.append('reader("marks", args = ["v", "inner"], cases = [case(value = \'join([lg_mark(mark, approx, 0), term("minus") if neg else "", inner, term("plus") if plus else "", lg_mark(mark, approx, 1)])\')])')
    if named_codes:
        L.append("# the code reader is rules/<code>/codes.star (round 13: letter names, say_named_code)")
    elif code_native:
        L.append("# codes and phone numbers with the language's digit words (the answers said them so)")
        # a number in a product, model or medicine name (ID.model from the planner: iPhone 15, Dolo 650): read in English
        # where round 12's answers said it with English number words (round12.names); a language's own words there
        # would need a reader of its own (none yet: a declared gap, read in English)
        if any(x != "en" for x in (dec.get("_names") or {}).values()):
            gaps.append("numbers in names (decided in the language's words; read in English)")
        L.append('reader("code", cases = [case(when = \'attr == "model"\', value = \'read_in("en", v)\'), case(when = "keys", value = \'read_in("en", v)\'), case(value = "lg_code(s, groups)")])')
    else:
        L.append('reader("code", cases = [case(value = \'read_in("en", v)\')])')
    # durations written like a clock (3:45 hrs): the templates round 12's answers decided (round12.durations), per minute
    # class, else the pooled one; whole hours (4:00 hrs) were not asked and stay English
    dur = dec.get("_duration") or {}
    def dx_of(t):                  # the attributive one (ஒரு மணி) only where the hour word follows the hours
        k = t.index("{H}") if "{H}" in t else -1
        attr = HOUR_ATTR[0] and 0 <= k < len(t) - 1 and not t[k + 1].startswith("{")
        return {"H": "lg_attr(cardinal(h))" if attr else "cardinal(h)", "M": "cardinal(m)", "Q": "quantity(h + m / 60)"}
    durc = []
    general = dur.get("x") or dur.get("all")
    for mc in ("15", "30", "45"):
        s_ = say(dur[mc], dx_of(dur[mc])) if mc in dur and dur[mc] != general else None   # only where it differs
        if s_:
            durc.append(f'    case(when = "m == {mc}", say = "{s_}"),')
    for key in ("x", "all"):
        s_ = say(dur[key], dx_of(dur[key])) if key in dur else None
        if s_:
            durc.append(f'    case(when = "m", say = "{s_}"),')
            break
    if durc:
        L.append("# durations written like a clock (3:45 hrs), as round 12's answers read them")
        L.append('reader("duration", cases = [')
        L += durc
        L.append('    case(value = \'read_in("en", v)\'),')
        L.append("])")
    else:
        gaps.append("durations")
    for kind in ("decade", "rate", "handle", "url", "version", "letters", "ip", "fraction") + (() if durc else ("duration",)):
        L.append(f'reader("{kind}", cases = [case(value = \'read_in("en", v)\')])')
    L.append("title_reader(reader, case)")
    L.append("short_sense_reader(reader, case)")
    return L, gaps


def star(x):
    """a Starlark literal (Python's repr is one: quotes, True / False)"""
    return repr(x)


def lexicons(words, written, stems=None):
    stems = stems or {}
    def ws(key, wkey=None):
        xs = [words[key]] if words.get(key) else []
        return xs + [w for w in written.get(wkey or "", []) if w not in xs]
    L = []
    cur = ws("sheet.currency_major", "rupees")
    if cur:
        L.append(f'lexicon("currency", {star({w: {"cur": "INR"} for w in cur})})')
    stem = stems.get("sheet.currency_major")
    if stem:                                                   # an inflected written rupee word (రూపాయల) is still one
        L.append(f'lexicon_stems("currency", {star({stem: {"cur": "INR"}})})   # the common start of the agreed spellings')
    for key, name in (("sheet.clock_word", "clock_word"), ("sheet.date_noun", "date_noun")):
        if stems.get(key):                                     # 5 గంటలకు: the clock word with an ending
            L.append(f'lexicon_stems("{name}", {star({stems[key]: {"word": words[key]}})})')
    paise = ws("sheet.currency_minor", "paise")
    if paise:
        L.append(f'lexicon("minor_unit", {star({w: {"cur": "INR"} for w in paise})})')
    for name, key, wkey in (("clock_word", "sheet.clock_word", "clock_word"), ("range_joiner", "sheet.range_to", "range_to"),
                            ("range_close", "sheet.range_close", "range_close"), ("date_noun", "sheet.date_noun", "date_noun"),
                            ("and_word", "sheet.and_", None), ("night_word", "part.night", "night")):
        xs = ws(key, wkey)
        if xs:
            L.append(f"lexicon({json.dumps(name)}, {star(xs)})")
    scale = {}
    for sc in ("thousand", "lakh", "crore"):
        for w in ws(f"sheet.{sc}", sc):
            scale.setdefault(w, {"scale": sc})
    if scale:
        L.append(f'lexicon("scale_word", {star(scale)})')
    period = {}
    for part, key in PARTS.items():
        ap = "am" if part == "morning" else "pm"
        for w in ws(key, part):
            period.setdefault(w, {"ap": ap, "part": part, "night": part == "night"})
    if period:
        L.append(f'lexicon("period", {star(period)})')
    months = {words[f"month.{i}"]: {"mo": i} for i in range(1, 13) if words.get(f"month.{i}")}
    if months:
        L.append(f'lexicon("month", {star(months)})')
    days = {words[f"weekday.{i}"]: {"wd": i} for i in range(1, 8) if words.get(f"weekday.{i}")}
    if days:
        L.append(f'lexicon("weekday", {star(days)})')
    return L


FUNCTIONS = '''"""{name} words for the generated readers (data only), GENERATED by eval/experiments/questionnaire/langgen/emit.py from
questionnaire answers ({models}). Not native-reviewed. The data is the file next to this one ({code}_functions.json,
frontend/questionnaire/langdata.py): WORDS, PARTS (24-hour hour -> the part of the day the answers said with it), PART_FIRST (the
parts whose word the answers put before the hour), YEAR ({{century: "pairs" | "hundreds" | "cardinal"}}, or one for every year), BLOCK (the Unicode block), JOINS, MARKS (mark -> words
before, after; langgen/marks.py), ENGLISH_MARKS. The helper code (lg_*, tidy) is the same for every language and lives in
frontend/questionnaire/langlib.py; the functions below are its output for this language's data."""
from __future__ import annotations

from frontend.questionnaire import langdata as _langdata
from frontend.questionnaire import langlib as _langlib
from frontend.questionnaire.generated import {code}_core as CORE

_D = _langdata.load(__file__)
WORDS, PARTS, PART_FIRST, YEAR = _D["WORDS"], _D["PARTS"], _D["PART_FIRST"], _D["YEAR"]
BLOCK, JOINS, MARKS, ENGLISH_MARKS = _D["BLOCK"], _D["JOINS"], _D["MARKS"], _D["ENGLISH_MARKS"]

globals().update(_langlib.build(CORE, WORDS, PARTS, PART_FIRST, YEAR, BLOCK, MARKS, ENGLISH_MARKS, JOINS))   # lg_*, tidy
'''


def functions_module(code, name, models):
    """The text of ``generated/<code>_functions.py``: it reads the data file and binds the names of langlib."""
    return FUNCTIONS.format(name=name, models=models, code=code)


def functions_data(words, parts, first, year, block, joins, marks, english_marks):
    """The data of ``generated/<code>_functions.json`` (see ``functions_module``)."""
    return {"WORDS": words, "PARTS": parts, "PART_FIRST": list(first), "YEAR": year, "BLOCK": tuple(block), "JOINS": joins, "MARKS": marks,
                "ENGLISH_MARKS": english_marks}


def word_stems(code, votes, words):
    """the common start of a word's native spellings over the answers (main, alternatives, samples), when it is at least
    3 letters and shorter than the word: the language writes the word with endings (రూపాయలు, రూపాయల, రూపాయి)"""
    lg = LANGS[code]
    out = {}
    for key in ("sheet.currency_major", "sheet.clock_word", "sheet.date_noun"):
        w = words.get(key)
        if not w:
            continue
        forms = {w}
        for v in votes.get(key, []):
            for x in [v.main] + v.alts + v.samples:
                if x and lg.share(x) >= 0.8 and " " not in x and C.lcp(x, w) >= 3:
                    forms.add(x)
        if len(forms) >= 2:
            p = min(forms, key=len)
            for f in forms:
                p = p[:C.lcp(p, f)]
            if 3 <= len(p) < len(w):
                out[key] = p
    return out


def missing_lexicons(root, code, text) -> str:
    """Every lexicon the shared grammar uses must be declared somewhere: one only the replaced hand-written language declared
    (Tamil's decade_suffix) is declared empty here, so the generated language has none of its words. -> the lines to append to
    ``text`` (the language.star of ``code`` under ``root``)"""
    import re as _re
    used = set()
    for f in (root / "common").glob("*.star"):
        used |= set(_re.findall(r'lex\("([a-z_]+)"\)', f.read_text(encoding="utf-8")))
    declared = set()
    for f in root.rglob("*.star"):
        if f.parent.name == code:
            continue
        declared |= set(_re.findall(r'(?:lexicon|lexicon_stems|table_lexicon)\(\s*"([a-z_]+)"', f.read_text(encoding="utf-8")))
    declared |= set(_re.findall(r'(?:lexicon|lexicon_stems)\(\s*"([a-z_]+)"', text))
    missing = sorted(used - declared)
    return "".join(f'lexicon("{m}", [])   # used by the shared grammar; no word from the answers\n' for m in missing)


def add_to_index(root, code):
    """add ``code`` to ``languages(...)`` of the rules root's index.star"""
    idx = (root / "index.star").read_text(encoding="utf-8")
    if f'"{code}"' not in idx:
        import re as _re
        idx = _re.sub(r"languages\(([^)]*)\)", lambda m: f'languages({m.group(1)}, "{code}")', idx, count=1)
        (root / "index.star").write_text(idx, encoding="utf-8")


def build(code, models, write=True, cues=None, data_root=None):
    lg = LANGS[code]
    votes = load(code, models)
    tables = C.learn(code, votes)
    if write:
        C.write(tables, models)
    import importlib
    core = importlib.reload(importlib.import_module(f"frontend.questionnaire.generated.{code}_core"))
    words, written = S.words(code, votes)
    from eval.experiments.questionnaire.langgen.followup import (
        word_decisions,  # the dynamic rounds' word questions
    )
    for key, ws in word_decisions(code, models).items():
        written[key] = list(written.get(key, [])) + [w for w in ws if w not in written.get(key, [])]
    dec, parts, _examples = S.learn(code, votes, core, words)
    from eval.experiments.questionnaire.langgen import (
        round12 as R12,  # durations and numbers in names (round 12)
    )
    dec["_duration"], _ = R12.durations(code, votes, core, words)
    dec["_names"], _ = R12.names(code, votes, core)
    stems = word_stems(code, votes, words)
    HOUR_ATTR[0] = bool(dec.get("_hour_attr", {}).get("use"))
    NOUN_DA[0] = noun_day(dec.get("date", {}), words) == "DA"
    CUR_COMB[0] = bool(dec.get("_cur_comb", {}).get("use"))
    TAIL.clear()
    for key, lex in (("sheet.clock_word", "clock_word"), ("sheet.date_noun", "date_noun"),
                     ("sheet.currency_major", "currency")):
        for x in (words.get(key), stems.get(key)):
            if x:
                TAIL[x] = lex
    codes = dec.get("code", {}).get("code", (None, collections.Counter()))[1]
    native = sum(n for t, n in codes.items() if "{DG}" in t)
    code_native = native >= 2 and native >= sum(codes.values()) / 2
    year = year_shapes(dec.get("year", {})) or "cardinal"
    from eval.experiments.questionnaire.langgen import cue_answers as CA
    from eval.experiments.questionnaire.langgen import seeds as SD
    lists = CA.load_lists(code, models, seeds_of=SD.seeds_of)
    cues = any(k.startswith("KB.") for k in lists) if cues is None else cues      # round 13 answered: the cue step runs
    L, gaps = readers(code, dec, words, parts, code_native, named_codes=cues)
    head = [f"# {lg.name}: GENERATED by eval/experiments/questionnaire/langgen/emit.py from questionnaire answers",
            f"# ({', '.join(models)}). Not native-reviewed. Undecided (read in English): {', '.join(gaps) or 'none'}.",
            'load("//lib/readers.star", "short_sense_reader", "title_reader")',
            "language(",
            f'    name = "{lg.name}",',
            f"    script = [0x{lg.block[0]:04X}, 0x{lg.block[1]:04X}],",
            f"    digit_zero = 0x{lg.digit_zero:04X},",
            f'    untagged_fact_lang = "{code}",']
    if code_native:
        head.append('    reads_codes = ["code"],')
    from eval.experiments.questionnaire.langgen import joins as J
    # a reply's ending glues to the reading's last word: a number word, a scale word, or the last word of a decided
    # template (the minute word: 3:50க்குள்ள -> ... நிமிடத்துக்குள்ள), so joins are learned for those words too
    tails = set()
    for cls in ("time", "date", "amount"):
        for val in (dec.get(cls) or {}).values():
            t = val[0] if isinstance(val, tuple) and val else None
            if t and not t[-1].startswith("{"):
                tails.add(t[-1])
    for t in (dec.get("_duration") or {}).values():
        if t and not t[-1].startswith("{"):
            tails.add(t[-1])
    join_map, join_rules = J.learn(code, core, [core.cardinal(10 ** 3), core.cardinal(10 ** 5), core.cardinal(10 ** 7)]
                                   + sorted(tails))
    from eval.experiments.questionnaire.langgen import marks as MK
    mark_words, _ = MK.learn(code, votes, core, words)
    answered = J.from_answers(code, core, votes, J.forms9(code, lg))       # round 9: the digit words, from the answers
    join_map.update(answered)
    terms = {k: words.get(v) for k, v in (("to", "sheet.range_to"), ("and", "sheet.and_"), ("minus", "sheet.minus"),
                                          ("plus", "sheet.plus"), ("point", "sheet.decimal_point"),
                                          ("rupees", "sheet.currency_major"), ("paise", "sheet.currency_minor")) if words.get(v)}
    head.append(f"    terms = {json.dumps(terms, ensure_ascii=False)},")
    head.append(")")
    from frontend.renderer.pipeline import XLIT_AS
    if code in XLIT_AS:                # a language that borrows a transliterator (Bhojpuri: Hindi's): its romanised words are converted
        head.append(f"# a romanised {lg.name} word is converted to its script by the {XLIT_AS[code]} transliterator (pipeline.XLIT_AS)")
        head.append("language(translit = True)")
    head.append(f'numerals("frontend.questionnaire.generated.{code}_core")')
    head.append('functions("frontend.renderer.codes")')
    head.append(f'functions("frontend.questionnaire.generated.{code}_functions")')
    if join_map:                       # case endings glued to numbers, joined as the language's text writes them
        head.append(f'hook("tidy", "frontend.questionnaire.generated.{code}_functions:tidy")   # {len(join_map)} joins, '
                    f'{len(join_rules)} rules from real text, {len(answered)} from answers (langgen/joins.py)')
    text = "\n".join(head + lexicons(words, written, word_stems(code, votes, words)) + L) + "\n"
    GEN.mkdir(parents=True, exist_ok=True)
    from frontend.questionnaire import langdata
    (GEN / f"{code}_functions.py").write_text(functions_module(code, lg.name, ", ".join(models)), encoding="utf-8")
    (GEN / f"{code}_functions.json").write_text(langdata.dumps(functions_data(
        words, parts, dec.get("_part_words", {}).get("first", []), year, lg.block, join_map, mark_words, MK.ENGLISH)), encoding="utf-8")
    root = VARIANTS / f"rules_{code}"
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(RULES, root, ignore=shutil.ignore_patterns("__pycache__"))
    if (root / code).exists():
        shutil.rmtree(root / code)
    (root / code).mkdir()
    (root / code / "language.star").write_text(text + missing_lexicons(root, code, text), encoding="utf-8")
    (root / code / "__init__.py").touch()
    add_to_index(root, code)
    if cues:                                    # round 13: planner.star, words.star, text.star, tables.star, codes.star, data overlay
        fn = functions_data(words, parts, dec.get("_part_words", {}).get("first", []), year, lg.block, join_map, mark_words, MK.ENGLISH)
        emit_cues(code, models, root, data_root, lists=lists, words=words, fn_data=fn,
                  digit_words={core.NUM[i] for i in range(10)}, corpus=text_counts(code))
    return root, gaps, dec, words, written, parts, code_native


def text_counts(code):
    """how often each word of the language occurs as a token in its real text ({} where there is none: Kannada)"""
    from eval.experiments.questionnaire.langgen import corpus
    try:
        return {w: n for w, n in corpus.phrases(code).items() if " " not in w}
    except Exception:  # noqa: BLE001 - broad catch kept as in the run
        return {}


def emit_cues(code, models, root, data_root=None, lists=None, singles=None, words=None, fn_data=None, digit_words=(), corpus=None,
              run=None):
    """The round 13 step: learn the cue lexicons, the language() keys, the tables and the data rows from the answers, write
    ``<root>/<code>/{planner,words,text,tables,codes}.star`` and the overlay ``<data_root>/<code>/*.tsv`` (default frontend/data/lang).
    -> ``learned`` (``langgen/cues.py``)"""
    from eval.experiments.questionnaire.langgen import cue_answers as CA
    from eval.experiments.questionnaire.langgen import cues as CU
    from eval.experiments.questionnaire.langgen import seeds as SD
    kw = {"run": run} if run else {}
    lists = lists if lists is not None else CA.load_lists(code, models, seeds_of=SD.seeds_of, **kw)
    singles = singles if singles is not None else load(code, models, **kw)
    learned = CU.learn(code, lists, singles, models, words, fn_data, digit_words, corpus)
    CU.write_rules(code, LANGS[code].name, learned, models, root)
    CU.write_data(code, learned, data_root or DATA_LANG)
    return learned


def build_all(codes, models, borrow=True):
    """every language in two passes (borrowing.py): pass 1 records each language's own structural decisions with
    nothing borrowed (outputs/.../own_decisions.json); pass 2 builds each language, a split decision taking a prior
    from its relatives' own decisions (borrowed.json lists what changed)"""
    from eval.experiments.questionnaire.langgen import borrow as B
    B.ACTIVE[0] = False
    B.OWN.clear()
    for code in codes:
        build(code, models, write=not (GEN / f"{code}_core.py").exists())   # a new language's core is written first
    VARIANTS.mkdir(parents=True, exist_ok=True)
    B.save(VARIANTS / "own_decisions.json")
    B.load(VARIANTS / "own_decisions.json")
    B.REPORT.clear()
    B.ACTIVE[0] = borrow
    try:
        out = {code: build(code, models) for code in codes}
    finally:
        B.ACTIVE[0] = False
    sim = {a: {b: round(B.similarity(a, b), 2) for b in codes if b != a} for a in codes}
    with open(VARIANTS / "borrowed.json", "w") as _fh:
        json.dump({"borrowed": dict(B.REPORT), "similarity": sim, "alpha": B.ALPHA, "on": borrow},
                  _fh, ensure_ascii=False, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, help="a language code, or 'all' (hi, ta, te, kn with borrowing)")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--no-cues", action="store_true", help="skip the round 13 step (planner.star ...) even when its answers exist")
    ap.add_argument("--data-root", default=None, help="where the overlay tables are written (default frontend/data/lang)")
    ap.add_argument("--no-borrow", action="store_true", help="with --lang all: every language from its own answers only")
    ap.add_argument("--langs", default="hi,ta,te,kn", help="with --lang all: the languages built together (borrowing)")
    a = ap.parse_args()
    if a.lang == "all":
        for code, (root, gaps, _dec, _words, _written, _parts, native) in build_all(
                a.langs.split(","), a.models.split(","), borrow=not a.no_borrow).items():
            print(f"{code}: rules root {root}; codes in the language's digits: {native}; undecided: {gaps}")
        return
    root, gaps, _dec, _words, _written, _parts, native = build(a.lang, a.models.split(","), cues=False if a.no_cues else None,
                                                           data_root=Path(a.data_root) if a.data_root else None)
    print(f"{a.lang}: rules root {root}; codes in the language's digits: {native}; undecided: {gaps}")


if __name__ == "__main__":
    main()
