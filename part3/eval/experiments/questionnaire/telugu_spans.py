"""Telugu for the span renderer (``frontend/renderer``, the final system), from the questionnaire's decisions.

The decisions are the ones ``telugu_rules.py`` compiles into the regex rule book's Telugu
(``frontend/common/reading/rules/te``): the decision sheet's words and cues, the readers learned from the answers, the decided
flags of its context module, the answer-derived number core (``verbalisers/telugu.py``) and the te columns of the shared
tables. This module writes the same decisions in the span renderer's format (``frontend/renderer/rules/te``: lexicons,
terms and readers in ``language.star``, helpers in ``functions.py``) and adds te to ``index.star``. Every Telugu word comes
from those sources. A value kind the answers did not decide is read in English (``read_in("en", v)``), a declared gap.

    python -m eval.experiments.questionnaire.telugu_rules --models ...   # the decisions (regex rule book)
    python -m eval.experiments.questionnaire.telugu_spans                 # the span renderer's Telugu

Each translated decision is checked against the compiled rule book first (``need``), so a recompile with different votes
fails here instead of silently writing a reading the answers no longer support.
"""
from __future__ import annotations

import json
import re

from shared.paths import ROOT

OUT = ROOT / "frontend" / "renderer" / "rules" / "te"
INDEX = OUT.parent / "index.star"
SCALES = {1000: "thousand", 10 ** 5: "lakh", 10 ** 7: "crore", 10 ** 6: "million", 10 ** 9: "billion"}
# kinds the English rule book reads; Telugu reads the decided ones and hands the rest to English
EN_ONLY = ("decade", "duration", "rate", "handle", "url", "version", "letters", "ip")
MODELS = ["sarvam", "gemma4_e4b", "qwen27b", "gemma4_31b", "deepseek_v32"]   # the voters of the decisions


def need(cond, what):
    if not cond:
        raise SystemExit(f"telugu_spans: the compiled decisions no longer contain {what}; re-check before writing")


def q(s):
    return json.dumps(s, ensure_ascii=False)


def old_language():
    from frontend.common.reading.rulebook import rulebook
    return rulebook().languages["te"]


def old_cases(L, name):
    r = L["readers"].get(name)
    return (r or {}).get("cases") or []


def translate_cases(cases, fallback, rename=None):
    """Copy generated cases whose fields the span renderer's value shares (time: h, m, ap); the English hand-off becomes
    read_in("en", v); ``rename`` maps reader calls of the regex engine to the span renderer's."""
    out = []
    for c in cases:
        when, val, say = c.get("when"), c.get("value"), c.get("say")
        if val and val.startswith("reader_of('en'"):
            out.append(f"    case(value = {q(fallback)}),")
            continue
        for a, b in (rename or {}).items():
            when = when.replace(a, b) if when else when
            val = val.replace(a, b) if val else val
        lets = "{" + ", ".join(f"{q(k)}: {q(v)}" for k, v in (c.get("let") or [])) + "}" if c.get("let") else None
        parts = ([f"when = {q(when)}"] if when else []) + ([f"let = {lets}"] if lets else []) + \
                ([f"say = {q(say)}"] if say is not None else [f"value = {q(val)}"])
        out.append(f"    case({', '.join(parts)}),   # {c['id']}")
    return out


def main():
    import frontend.common.reading.rules.te.context as C
    from frontend.common.reading import tables
    from frontend.common.reading.verbalisers import telugu as T
    L = old_language()
    words, cues = L["words"], L["cues"]
    cur, paise = words["currency_major"], words["currency_minor"]
    to_w, close_w = words["range_to"], words["range_close"]

    # ---- lexicons: the sheet's cue words and the te rows of the scale table
    need(cues.get("currency_tail") and cues.get("paise_word"), "the rupee and paise cue words")
    lex = [f'lexicon("currency", {q({w: {"cur": "INR"} for w in cues["currency_tail"]})})']
    if C._STEM:                                   # M6: a written rupee word is said as written, endings kept
        lex.append(f'lexicon_stems("currency", {q({C._STEM: {"cur": "INR"}})})   # common prefix of the agreed rupee words')
    foreign = {r["te_major"]: {"cur": r["code"]} for r in tables.rows("currencies")
               if r.get("te_major") and re.match("[ఀ-౿]", r["te_major"]) and r["code"] != "INR"}
    if foreign:
        lex.append(f'lexicon("currency", {q(foreign)})   # the agreed foreign currency words (round 6 lexical)')
    lex.append(f'lexicon("minor_unit", {q({w: {"cur": "INR"} for w in cues["paise_word"]})})')
    scale_rows = {}
    for r in tables.rows("scale_words"):
        w, mult = r.get("word") or "", int(r.get("multiplier") or 0)
        if re.match("[ఀ-౿]", w) and mult in SCALES:
            scale_rows[w] = {"scale": SCALES[mult]}
    need(scale_rows, "Telugu rows in scale_words.tsv")
    lex.append(f'lexicon_stems("scale_word", {q(scale_rows)})   # the number core\'s scale forms; a glued ending stays')
    need(C._CLOCK, "the agreed clock word")
    lex.append(f'lexicon_stems("clock_word", {q({C._CLOCK: {"word": C._CLOCK}})})   # the agreed clock word, endings kept')
    if cues.get("date_noun"):
        lex.append(f'lexicon_stems("date_noun", {q({w: {"word": w} for w in cues["date_noun"]})})')
    months = {name: {"mo": mo} for mo, name in enumerate(tables.month_names()["te"]) if name and re.match("[ఀ-౿]", name)}
    need(len(months) == 12, "the twelve agreed Telugu month names")
    lex.append(f'lexicon("month", {q(months)})   # the agreed month names (round 6 lexical, 12 / 12)')
    names, _, _ = tables.weekdays()
    wds = {r["te"]: {"wd": d} for d, r in names.items() if r.get("te") and re.match("[ఀ-౿]", r["te"])}
    if wds:
        lex.append(f'lexicon("weekday", {q(wds)})   # the agreed weekday names (round 6 lexical, 7 / 7)')
    # round 17: written forms the tagger's spans hold in real text, decided by the models (recognised only; what is
    # said is unchanged)
    from eval.experiments.questionnaire.telugu_gaps import decisions as gap_decisions
    from eval.experiments.questionnaire.telugu_gaps import votes as gap_votes
    gaps = gap_decisions(MODELS)
    gv = {w: dict(c) for w, c in gap_votes(MODELS).items()}
    note = lambda ws: "   # round 17: " + ", ".join(f"{w} {gv.get(w)}" for w in ws) if ws else ""
    lex.append(f'lexicon("range_joiner", {q([to_w] + [w for w in gaps.get("range_joiner", []) if w != to_w])}){note(gaps.get("range_joiner"))}')
    lex.append(f'lexicon("range_close", {q([close_w] + [w for w in gaps.get("range_close", []) if w != close_w])}){note(gaps.get("range_close"))}')
    if gaps.get("currency"):
        lex.append(f'lexicon("currency", {q({w: {"cur": "INR"} for w in gaps["currency"]})}){note(gaps["currency"])}')
    if gaps.get("clock_word"):
        lex.append(f'lexicon("clock_word", {q(gaps["clock_word"])}){note(gaps["clock_word"])}')
    if cues.get("night_word"):
        lex.append(f'lexicon("night_word", {q(cues["night_word"])})')
    lex.append(f'lexicon("and_word", {q([words["and_"]])})')

    # ---- readers
    rd = []
    rd.append("# Numbers: integers by the answer-derived number core, decimals as quantities (round 5); a scale word written\n"
              "# in Telugu with an ending (8.4 కోట్లతో) stays as written after the number (round 5 hook).")
    rd.append('reader("number", cases = [\n'
              '    case(when = "scale_as", value = \'join([(cardinal(int(n), followed = True) if is_int(n) else quantity(n)[0]), scale_as])\'),\n'
              '    case(when = \'scale in ("million", "billion")\', value = \'join([(cardinal(int(n), followed = True) if is_int(n) else quantity(n)[0]), scale_te(scale, True)])\'),\n'
              '    case(when = "scale and is_int(n * scale_mult(scale))", say = "{cardinal(int(n * scale_mult(scale)))}"),\n'
              '    case(when = "scale", say = "{quantity(n)[0]} {scale_te(scale, False)}"),\n'
              '    case(when = "not is_int(n)", say = "{quantity(n)[0]}"),\n'
              '    case(say = "{cardinal(int(n))}"),\n])')

    # amounts: the regex rule book's decided cases, in its order
    am = old_cases(L, "amount")
    has = lambda pat: any(pat in (c.get("when") or "") + (c.get("say") or "") + (c.get("value") or "") for c in am)
    need(has("rupee") or has(cur), "the rupee-word amount cases")
    need(has('scale == "crore"') and has("కోట్ల"), "the crore amount case")
    need(has('scale == "lakh"'), "the lakh amount case")
    need(has("paise"), "the paise case")
    comb = {s: T.FORMS[(s, "many", "comb")] for s in ("thousand", "lakh", "crore") if (s, "many", "comb") in T.FORMS}
    # the whole number of rupees, combining (round 5: 113 : 6); a decimal without a scale as a quantity
    whole = '(cardinal(int(n * scale_mult(scale) + 0.5), followed = True) if is_int(round(n * scale_mult(scale), 2)) ' \
            'else (quantity(n)[0] + " " + scale_te(scale, True) if scale else quantity(n)[0]))'
    keep = '(cardinal(int(n), followed = True) if is_int(n) else quantity(n)[0])'   # the number as written, then a word
    tail = f'(cur_written if cur_written and not cur_first else ("" if next_starts("currency") or bare else {q(cur)}))'
    rd.append(f"# Amounts (rounds 5-6): the number combining before the rupee word, which follows it ({cur}); paise with\n"
              f"# {paise} after the rupees; crore amounts with {comb.get('crore')} (decimals as quantities); a rupee word the\n"
              "# reply writes is said as written (M6) and not doubled; a scale word written in Telugu with an ending, and million /\n"
              "# billion (round 6 lexical: known words, not converted), stay words after the number; a foreign currency in\n"
              "# Telugu when the answers agreed a word.")
    rd.append('reader("amount", cases = [\n'
              f'    case(when = \'cur != "INR" and currency_words(cur)[0] and not scale and is_int(n)\', say = "{{cardinal(int(n), followed = True)}} {{currency_words(cur)[0]}}"),\n'
              '    case(when = \'cur != "INR"\', value = \'read_in("en", v)\'),\n'
              f'    case(when = "scale_as", value = {q("join([" + keep + ", scale_as, " + tail + "])")}),\n'
              f'    case(when = \'scale in ("million", "billion")\', value = {q("join([" + keep + ", scale_te(scale, True), " + tail + "])")}),\n'
              f'    case(when = \'next_starts("currency")\', value = {q(whole)}),\n'
              f'    case(when = \'cur_written == {q(cur)} and not cur_first and not scale and not is_int(n)\', say = "{{cardinal(int(n))}} {cur} {{cardinal(minor_of(n))}} {paise}"),\n'
              f'    case(when = "cur_written and not cur_first", value = {q("join([" + whole + ", cur_written])")}),\n'
              f'    case(when = "minor and not n", say = "{{cardinal(minor)}} {paise}"),\n'
              f'    case(when = "minor", say = "{{cardinal(int(n))}} {cur} {{cardinal(minor)}} {paise}"),\n'
              f'    case(when = "not scale and not is_int(n) and int(n) == 0", say = "{{cardinal(minor_of(n))}} {paise}"),   # paise alone (round 6)\n'
              f'    case(when = "not scale and not is_int(n)", say = "{{cardinal(int(n))}} {cur} {{cardinal(minor_of(n))}} {paise}"),\n'
              f'    case(when = \'scale == "crore" and not is_int(n)\', say = "{{quantity(n)[0]}} {comb["crore"]} {cur}"),\n'
              f'    case(value = {q("join([" + whole + ", " + q(cur) + "])")}),\n])')

    # clock and time: the generated cases copied (the values share h, m, ap); a written clock word stays after the reading
    ck, tm = old_cases(L, "clock"), old_cases(L, "time")
    need(ck and tm, "the generated clock and time readers")
    ren = {"reader_of('te', 'clock')(h, m)": 'use("clock", h, m)'}
    rd.append("# Clock times: the cases learned from the answers (rulebook_readers.py; rounds 1-6), copied; a clock word the\n"
              "# reply writes (5 గంటలకు) is said after the reading, as written.")
    rd.append('reader("clock", args = ["h", "m"], cases = [\n' +
              "\n".join(translate_cases(ck, 'read_in("en", {"kind": "time", "h": h, "m": m})', ren)) + "\n])")
    rd.append('reader("time_core", cases = [\n' + "\n".join(translate_cases(tm, 'read_in("en", v)', ren)) + "\n])")
    rd.append('reader("time", cases = [\n'
              '    case(when = "clock", value = \'join([use("time_core", v), clock])\'),\n'
              '    case(value = \'use("time_core", v)\'),\n])')

    # dates
    dt = old_cases(L, "date")
    need(any("{cardinal(d)} {month_name(mo)}" in (c.get("say") or "") for c in dt), "the day-month date shape")
    ds = old_cases(L, "date_special")
    y1 = next((c for c in ds if "1000 <= y" in (c.get("when") or "")), None)
    yr = '(cardinal(y).replace("ఒక వేయి", "వెయ్యి", 1) if 1000 <= y and y < 2000 else cardinal(y))' if y1 and \
        'replace("ఒక వేయి", "వెయ్యి", 1)' in (y1.get("say") or "") else "cardinal(y)"
    ordinal_day = 'ordinal(d) if matches("[0-9](st|nd|rd|th)", written) else cardinal(d)' if C._ORDINAL_DATES else "cardinal(d)"
    rd.append(f"# Dates day first (round 6, 14 forms), a day written as an ordinal said as one (2nd March; {C._ORDINAL_DATES}),\n"
              "# the full year (two-digit years contested, the full year kept), 1xxx years with వెయ్యి (4 forms).")
    rd.append('reader("date", cases = [\n'
              f'    case(when = "noun and d", let = {{"dd": {q(ordinal_day)}}}, say = "{{dd}} {{noun}}"),\n'
              f'    case(when = "d and mo", let = {{"dd": {q(ordinal_day)}}}, say = \'{{dd}} {{month_name(mo)}}{{" " + {yr} if y else ""}}\'),\n'
              f'    case(when = "mo", say = \'{{month_name(mo)}}{{" " + {yr} if y else ""}}\'),\n'
              '    case(when = "d", let = {"dd": ' + q(ordinal_day) + '}, say = "{dd}"),\n'
              '    case(value = \'read_in("en", v)\'),\n])')
    rd.append('reader("day", cases = [case(say = "{cardinal(d)}")])')
    rd.append(f'reader("year", cases = [case(say = {q("{" + yr + "}")})])')
    rd.append('reader("fy", cases = [case(say = "{cardinal(y)} {cardinal(to_y)}")])   # year ranges: both years in full (2 forms)')
    rd.append("# Weekdays: the table's Telugu names (register: native Telugu, team decision 29 Nov)")
    rd.append('reader("weekday", cases = [\n    case(when = "nth", value = \'read_in("en", v)\'),\n'
              '    case(when = "weekday_name(wd)", say = "{weekday_name(wd)}"),\n    case(value = \'read_in("en", v)\'),\n])')

    # ordinals, fractions, percent and units
    od = old_cases(L, "ordinal")
    if od:
        rd.append('reader("ordinal", cases = [case(say = "{ordinal(int(n))}")])   # round 10, 4 forms')
    fr = old_cases(L, "fraction")
    if fr:
        rd.append('reader("fraction", cases = [\n' + "\n".join(translate_cases(fr, 'read_in("en", v)')) + "\n])")
    pc = old_cases(L, "percent")
    pct = next((c["say"] for c in pc if c.get("say")), None)
    need(pct and "{quantity(v)[0]}" in pct, "the percent reading")
    pct_word = pct.replace("{quantity(v)[0]}", "").strip()
    rd.append(f"# Measures: percent with {pct_word} (round 7); a unit whose table word is Telugu (round 10: units in Telugu\n"
              f"# {C._UNITS_IN_TELUGU}) after the number, which combines before it (500 ml); other units in English.")
    rd.append('reader("measure", cases = [\n'
              f'    case(when = \'unit == "percent"\', say = "{{quantity(n)[0]}} {pct_word}"),\n'
              + ('    case(when = "te_unit(unit, n != 1, unit_written)", say = \'{use("number", {"n": n, "scale": scale}) if scale or not is_int(n) else cardinal(int(n), followed = True)} {te_unit(unit, n != 1, unit_written)}\'),\n'
                 if C._UNITS_IN_TELUGU else "") +
              '    case(value = \'read_in("en", v)\'),\n])')

    # ranges
    aclose = C._AMOUNT_RANGE_CLOSE.get("to")
    rd.append(f"# Ranges with {to_w}; a weekday range and a 'to' amount range close with {close_w} (rounds 9-12); a day range in one\n"
              "# month says the month once, after the second day (round 6).")
    dr = old_cases(L, "date_day_range")
    rng = ['reader("range", cases = [']
    if dr:
        rng.append(f'    case(when = \'of == "date" and lo.get("d") and lo.get("mo") and lo.get("mo") == hi.get("mo")\', '
                   f'say = \'{{cardinal(lo["d"])}} {to_w} {{cardinal(hi["d"])}} {{month_name(hi["mo"])}} {close_w}\'),')
    if C._WEEKDAY_RANGE_CLOSE:
        rng.append(f'    case(when = \'of == "weekday"\', say = "{{read(lo)}} {to_w} {{read(hi)}} {C._WEEKDAY_RANGE_CLOSE}"),')
    if aclose:
        rng.append(f'    case(when = \'of == "amount" and joined_by_to(joiner)\', say = "{{read(range_lo(lo, hi))}} {to_w} {{read(hi)}} {aclose}"),')
    rng.append(f'    case(say = "{{read(range_lo(lo, hi))}} {to_w} {{read(hi)}}"),\n])')
    rd.append("\n".join(rng))

    # codes, marks, sequences, and the English hand-offs
    rd.append(f"# Codes and phone numbers with Telugu digit words (round 6: {C._CODES_IN_TELUGU}), the sheet's {C._PLUS or 'plus'} for +, letters\n"
              "# named when every letter of the code has an agreed name (round 12); USSD codes in English (round 11).")
    rd.append('reader("code", cases = [\n'
              '    case(when = "keys", value = \'read_in("en", v)\'),   # USSD (*121#): its keys in English (round 11, 3 : 0)\n'
              + ('    case(when = "say_code_te(s, groups)", value = "say_code_te(s, groups)"),\n' if C._CODES_IN_TELUGU else "")
              + '    case(value = \'read_in("en", v)\'),\n])')
    rd.append('reader("marks", args = ["v", "inner"], cases = [\n'
              f'    case(value = \'join(["approximately" if approx else "", {q(words["minus"])} if neg else "", inner, {q(words["plus"])} if plus else ""])\'),\n])')
    rd.append('reader("seq", cases = [case(value = "join(read_each(items))")])')
    rd.append("# Scores (round 10: scores 3 / 3 in Telugu numbers): every number in Telugu, the relation word as the engine joins it")
    rd.append('reader("score", cases = [case(value = "say_score(parts, {}, attr)")])')
    rd.append("# Not decided by the answers (or decided in English-in-Telugu-script, which the register row excludes): English.")
    for k in EN_ONLY:
        rd.append(f'reader({q(k)}, cases = [case(value = \'read_in("en", v)\')])')

    sym = words.get("standalone_symbols") or {}
    terms = {"to": to_w, "and": words["and_"], "minus": words["minus"], "plus": words["plus"], "point": words["decimal_point"],
             "rupees": cur, "paise": paise}
    head = ("# Telugu: GENERATED by eval/experiments/questionnaire/telugu_spans.py from the questionnaire's decisions (the regex\n"
            "# rule book's Telugu, compiled by telugu_rules.py from five models' answers); not native-reviewed. Every word is an\n"
            "# agreed answer, a table's te column or the answer-derived number core; undecided kinds are read in English.\n")
    lang = (head + "language(\n    name = \"Telugu\",\n    script = [0x0C00, 0x0C7F],\n    digit_zero = 0x0C66,\n"
            "    untagged_fact_lang = \"en\",              # a number the tagger missed is read in English\n"
            "    other_native_as_english = False,        # no tagger knows Telugu: a native label (hi / ta) in a Telugu reply is Telugu\n"
            + ("    reads_codes = True,                     # round 6: codes and phone numbers with Telugu digit words\n"
               if C._CODES_IN_TELUGU else "")
            + f"    symbols = {q(sym)},\n    terms = {q(terms)},\n)\n"
            "numerals(\"frontend.common.reading.verbalisers.telugu\")\n"
            "functions(\"frontend.renderer.codes\")\n"
            "functions(\"frontend.renderer.rules.te.functions\")\n"
            "hook(\"tidy\", \"frontend.renderer.rules.te.functions:tidy\")   # a final scale form before a Telugu word combines (round 5)\n\n"
            + "\n".join(lex) + "\n\n" + "\n".join(rd) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "__init__.py").write_text("", encoding="utf-8")
    (OUT / "language.star").write_text(lang, encoding="utf-8")
    (OUT / "functions.py").write_text(FUNCTIONS.format(letters=C._LETTERS, plus=C._PLUS), encoding="utf-8")
    t = INDEX.read_text(encoding="utf-8")
    if '"te"' not in t:
        INDEX.write_text(re.sub(r'languages\(([^)]*)\)', lambda m: f'languages({m.group(1)}, "te")', t, count=1), encoding="utf-8")
    print("wrote", sorted(p.name for p in OUT.iterdir()), "; index:", INDEX.read_text(encoding="utf-8").strip().splitlines()[-1])


FUNCTIONS = '''"""Python helpers the Telugu readers call by name. GENERATED by eval/experiments/questionnaire/telugu_spans.py."""
from __future__ import annotations

import re

from frontend.common.reading import tables
from frontend.common.reading.verbalisers import telugu as T

_TE = re.compile(r"[\\u0C00-\\u0C7F]")
_LETTERS = {letters!r}   # agreed letter names (round 12): used only when every letter of a code has one
_PLUS = {plus!r}   # the sheet's word for plus (+91)
_MULT = {{"thousand": 1000, "lakh": 10 ** 5, "crore": 10 ** 7, "million": 10 ** 6, "billion": 10 ** 9, "lakh crore": 10 ** 12}}


def scale_mult(scale):
    return _MULT.get(scale, 1)


def scale_te(scale, comb):
    """The number core's scale word (లక్షలు, final; లక్షల before another word); million / billion from the scale table."""
    w = T.FORMS.get((scale, "many", "comb" if comb else "final"))
    if w:
        return w
    for r in tables.rows("scale_readings"):
        if r["scale"] == scale and r.get("te"):
            return r["te"]
    return scale or ""


def te_unit(unit, plural, written=None):
    """The unit's word in Telugu from the shared unit tables (their te / te_plural columns, agreed answers), or None when
    it has none in Telugu script (the measure is then read in English)."""
    from frontend.renderer import lexicons as LX
    w = LX.unit_word(unit, "te", plural, written) or ""
    return w if _TE.match(w) else None


_COMB = {{T.FORMS[(n, "many", "final")]: T.FORMS[(n, "many", "comb")]
         for n in ("hundred", "thousand", "lakh", "crore") if (n, "many", "final") in T.FORMS and (n, "many", "comb") in T.FORMS}}
_NUMBER_WORDS = set(T.NUM.values()) | {{w for f in T.FORMS.values() for w in f.split()}}


def tidy(s):
    """Round 5 (MULT_COMB, 113 : 6 forms): a final scale form (వందలు, వేలు, లక్షలు, కోట్లు) before a Telugu word that is not a
    number word takes its combining form (వందల గంటలకు, వేల రూపాయల). Telugu script only, so other languages are untouched."""
    words = s.split(" ")
    bare = [re.sub(r"</?(?:en|hi|ta|te)>", "", w) for w in words]      # language tags may sit on either word
    for i in range(len(words) - 1):
        w, nxt = bare[i], bare[i + 1]
        if w in _COMB and _TE.match(nxt) and nxt not in _NUMBER_WORDS:
            words[i] = words[i].replace(w, _COMB[w])
    return " ".join(words)


def joined_by_to(joiner):
    """The range was written with 'to' (not a dash): the answers close such an amount range (round 9)."""
    w = joiner.get("written") if isinstance(joiner, dict) else joiner
    return (w or "").strip().lower() == "to"


def say_code_te(s, groups=None):
    """A phone number or code with Telugu digit words, the sheet's word for +, letters by their agreed names when all of
    them have one (else None: the code is read in English). USSD codes (* #) are left to English (round 11)."""
    from frontend.common.reading.tags import identifier
    s = s or ""
    if re.search(r"[*#]", s) or not re.search(r"\\d", s):
        return None
    plus = s.startswith("+") and bool(_PLUS)
    core = s[1:] if plus else s
    core = re.sub(r"[\\s-]", "", core)
    if not re.fullmatch(r"[0-9A-Za-z]+", core):
        return None
    letters = re.findall(r"[A-Za-z]", core)
    if letters and not all(c.upper() in _LETTERS for c in letters):
        return None
    if groups and plus and groups[0] > 0 and sum(groups) == len(core) + 1:
        groups = [groups[0] - 1] + list(groups[1:])
    if groups and sum(groups) != len(core):
        groups = None
    said = identifier.spell(core.upper(), groups, digit=lambda d: T.NUM[d])
    said = re.sub(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", lambda m: _LETTERS[m.group(1)], said)
    return (_PLUS + " " + said) if plus else said
'''


if __name__ == "__main__":
    main()
