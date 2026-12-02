"""Designed replies that show a learned cue word does its job: a positive and a negative per planner decision, and one probe per
reader whose words moved out of Python (docs/plans/rules_decoupling.md section 5.4, step 5). The replies are built from the
language's own rows (the first single word of each lexicon it declares), never from an eval row; English words and numbers are the
frame. A probe whose lexicon has no row for the language is reported ``missing`` (a gap the answers left), not passed.

    RIME_RENDERER_RULES=outputs/questionnaire/langgen/rules_kn python -m eval.experiments.questionnaire.langgen.cue_probes --lang kn
    (RIME_LANG_DATA=<overlay dir> when the data overlay is not frontend/data/lang)

Each planner probe says what must happen: ``fires`` (the decision id, and its meaning) or ``silent`` (no decision at all). Positives
and negatives come in pairs so that a lexicon that is too wide (a cue that fires everywhere) fails as surely as one that is empty.
Exit status 1 when any probe fails or is missing.
"""
from __future__ import annotations

import argparse
import json
import sys


def own_rows(E, code, name, stems=False):
    """the rows (or stems) of lexicon ``name`` that a rule file of ``code`` declares (a surface other languages share counts)"""
    rows, st = E.lexicons.get(name, ({}, {}))
    by, sby = E._by_lang.get(name, ({}, {}))
    src, tab = (st, sby) if stems else (rows, by)
    return sorted(k for k in src if code in tab.get(k, ()))


def pick(E, code, name, stems=False, phrase=False):
    """one row of a lexicon for the language: a single word (a two-word row when ``phrase``), a native one first"""
    rs = [r for r in own_rows(E, code, name, stems) if (" " in r) == phrase]
    rs.sort(key=lambda r: (r.isascii(), len(r)))
    return rs[0] if rs else None


def neutral(E, code, lg_block):
    """a word of the language's script that no lexicon holds"""
    lo = lg_block[0]
    for a in range(0x15, 0x30):
        w = "".join(chr(lo + x) for x in (a, 0x3E, a + 1))
        if not any(E.lexicon_has(n, w) for n in E.lexicons):
            return w
    return chr(lo + 0x15) * 3


def planner_probes(E, code, block):
    """-> [(id, decision, polarity, needs, text, labels, expect)]; ``needs`` are the placeholders a probe needs a row for"""
    X = code.upper()
    w = {n: pick(E, code, n) for n in ("cue_ledger", "cue_address", "cue_district_noun", "cue_minimum_noun", "cue_number_word", "cue_run",
                                      "cue_steps", "duration_hour", "duration_minute", "cue_duration", "after_unit_stop", "cue_clock_word",
                                      "cue_head_count", "cue_id", "cue_total", "cue_time", "cue_unit_after_number", "cue_money_word",
                                      "cue_function_extra", "cue_label_word")}
    w["hour_phrase"] = pick(E, code, "duration_hour", phrase=True)
    w["ending_at"] = pick(E, code, "ending_at_cs", stems=True)
    w["ending_within"] = pick(E, code, "ending_within_cs", stems=True)
    w["N"] = neutral(E, code, block)
    P = []

    def add(pid, decision, polarity, needs, text, labels, expect):
        P.append((pid, decision, polarity, tuple(needs), text.format(**{k: v or "" for k, v in w.items()}), labels, expect))
    ab, _N = "B-ABBREVIATION.en", f"{X}"
    # D13 short forms: the sense words
    add("D13-debit+", "D13", "+", ["cue_ledger"], "{cue_ledger} Dr 500", [X, ab, f"B-CARDINAL.{code}"], ("fires", "debit"))
    add("D13-debit-", "D13", "-", ["cue_ledger"], "{N} Dr 500", [X, ab, f"B-CARDINAL.{code}"], ("silent",))
    add("D13-drive+", "D13", "+", ["cue_address"], "{cue_address} Dr {N}", [X, ab, X], ("fires", "drive"))
    add("D13-drive-", "D13", "-", ["cue_address"], "{N} Dr {N}", [X, ab, X], ("silent",))
    add("D13-district+", "D13", "+", ["cue_district_noun"], "Dt. {cue_district_noun} {N}", [ab, X, X], ("fires", "district"))
    add("D13-district-", "D13", "-", ["cue_district_noun"], "Dt. {N} {N}", [ab, X, X], ("silent",))
    add("D13-minimum+", "D13", "+", ["cue_minimum_noun"], "min {cue_minimum_noun} {N}", [ab, X, X], ("fires", "minimum"))
    add("D13-minimum-", "D13", "-", ["cue_minimum_noun"], "min {N} {N}", [ab, X, X], ("silent",))
    add("D13-minutes+", "D13", "+", ["cue_number_word"], "{cue_number_word} min {N}", [X, ab, X], ("fires", "minutes"))
    add("D13-minutes-", "D13", "-", ["cue_number_word"], "5 min {N}", [f"B-CARDINAL.{code}", ab, X], ("silent",))
    # D12 5k in a run
    add("D12-run+", "D12", "+", ["cue_run"], "{cue_run} 10k {N}", [X, f"B-CARDINAL.{code}", X], ("fires", "km"))
    add("D12-steps-", "D12", "-", ["cue_run", "cue_steps"], "{cue_run} 10k {cue_steps}", [X, f"B-CARDINAL.{code}", X], ("silent",))
    add("D12-norun-", "D12", "-", ["cue_run"], "{N} 10k {N}", [X, f"B-CARDINAL.{code}", X], ("silent",))
    # D7 a clock-shaped duration
    m = f"B-MEASURE.{code}"
    add("D7-nohour-", "D7", "-", ["cue_duration"], "{cue_duration} 2:15 {N} {N}", [X, f"B-DATETIME.{code}", f"I-DATETIME.{code}", X], ("silent",))
    add("D7-cue+", "D7", "+", ["cue_duration", "duration_hour"], "{cue_duration} 2:15 {duration_hour} {N}", [X, f"B-DATETIME.{code}", f"I-DATETIME.{code}", X], ("fires", "duration"))
    add("D7-nocue-", "D7", "-", ["cue_duration", "duration_hour"], "{N} 2:15 {duration_hour} {N}", [X, f"B-DATETIME.{code}", f"I-DATETIME.{code}", X], ("silent",))
    add("D7-stop-", "D7", "-", ["duration_hour", "after_unit_stop"], "{N} 2:15 {duration_hour} {after_unit_stop}", [X, m, f"I-MEASURE.{code}", X], ("silent",))
    add("D7-after+", "D7", "+", ["duration_hour"], "{N} 2:15 {duration_hour} {N}", [X, m, f"I-MEASURE.{code}", X], ("fires", "duration"))
    add("D7-clockword-", "D7", "-", ["duration_hour", "cue_clock_word"], "{N} 2:15 {duration_hour} {cue_clock_word}", [X, m, f"I-MEASURE.{code}", X], ("silent",))
    add("D7-at-", "D7", "-", ["duration_hour", "ending_at"], "{N} 2:15 {duration_hour}-{ending_at} {N}", [X, m, f"I-MEASURE.{code}", X], ("silent",))
    add("D7-within+", "D7", "+", ["duration_hour", "ending_within"], "{N} 2:15 {duration_hour}-{ending_within} {N}", [X, m, f"I-MEASURE.{code}", X], ("fires", "duration"))
    if E.policy(code, "duration_style") == "time":
        add("D7-phrase+", "D7", "+", ["hour_phrase"], "{N} 1:10 {hour_phrase} {N}", [X, m, f"I-MEASURE.{code}", f"I-MEASURE.{code}", X], ("fires", "duration"))
    # D17 a head count is no ID
    add("D17-head+", "D17", "+", ["cue_head_count"], "{N} 12000 {cue_head_count}", [X, f"B-ID.{code}", X], ("fires", "count"))
    add("D17-idcue-", "D17", "-", ["cue_head_count", "cue_id"], "{cue_id} 12000 {cue_head_count}", [X, f"B-ID.{code}", X], ("silent",))
    add("D17-total+", "D17", "+", ["cue_total"], "{cue_total} 45000 {N}", [X, f"B-ID.{code}", X], ("fires", "count"))
    add("D17-nototal-", "D17", "-", ["cue_total"], "{N} 45000 {N}", [X, f"B-ID.{code}", X], ("silent",))
    # D18 a dotted time
    add("D18-time+", "D18", "+", ["cue_time"], "{N} 2.45 {cue_time}", [X, f"B-CARDINAL.{code}", X], ("fires", "clock"))
    add("D18-unit-", "D18", "-", ["cue_time", "cue_unit_after_number"], "{cue_time} 2.45 {cue_unit_after_number}", [X, f"B-CARDINAL.{code}", X], ("silent",))
    add("D18-money-", "D18", "-", ["cue_time", "cue_money_word"], "{cue_money_word} 2.45 {cue_time}", [X, f"B-CARDINAL.{code}", X], ("silent",))
    add("D18-nocue-", "D18", "-", ["cue_time"], "{N} 2.45 {N}", [X, f"B-CARDINAL.{code}", X], ("silent",))
    # D16 a function word is never a name
    add("D16-function+", "D16", "+", ["cue_function_extra"], "{N} {cue_function_extra} {N}", [X, f"B-NAME.{code}", X], ("fires", "plain"))
    add("D16-name-", "D16", "-", ["cue_function_extra"], "{cue_function_extra} {N} {N}", [X, f"B-NAME.{code}", X], ("silent",))
    return P, w


def run_planner(code, block, only=None):
    from frontend.planner import plan
    from frontend.renderer.engine import engine
    E = engine()
    out = []
    probes, w = planner_probes(E, code, block)
    for pid, decision, polarity, needs, text, labels, expect in probes:
        if only and not pid.startswith(only):
            continue
        gap = [n for n in needs if not w.get(n)]
        if gap:
            out.append({"id": pid, "decision": decision, "polarity": polarity, "status": "missing", "text": text, "needs": gap})
            continue
        p = plan(text.split(), labels, f"{code}-en")
        ds = list(p.decisions)
        if expect[0] == "silent":
            ok = not ds
        else:
            ok = any(d["decision"] == decision and (len(expect) < 2 or d["meaning"] == expect[1]) for d in ds)
        out.append({"id": pid, "decision": decision, "polarity": polarity, "status": "pass" if ok else "FAIL", "text": text,
                        "got": [(d["decision"], d["meaning"]) for d in ds]})
    return out


def _codes_star(code) -> str:
    import os
    from pathlib import Path
    root = Path(os.environ.get("RIME_RENDERER_RULES") or Path(__file__).resolve().parents[4] / "frontend" / "renderer" / "rules")
    p = root / code / "codes.star"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def run_readers(code, block):
    """one probe per reader whose words moved out of Python: the code reader (letter names, digit words), sentence continuers, glued
    endings, short forms, titles, unit words, symbols, tables"""
    from frontend.common import scripts, short_forms
    from frontend.common.reading import tables
    from frontend.renderer import lexicons
    from frontend.renderer.engine import engine
    from frontend.renderer.render import render
    E = engine()
    X = code.upper()
    N = neutral(E, code, block)
    out = []

    def add(pid, ok, got="", missing=False):
        out.append({"id": pid, "decision": "reader", "polarity": "+", "status": "missing" if missing else ("pass" if ok else "FAIL"), "text": "", "got": got})
    names = E.policy(code, "letter_names")
    num = E.numerals(code)
    if names:
        d = lambda c: num.digit(int(c))
        got = render(f"{N} B12 {N}", [X, "B-ID.en", X], f"{code}-en", None, None)
        want = f"{names['B']} {d('1')} {d('2')}" if "B" in names else None
        add("R-code-letter-names+", want is not None and want in got, got, want is None)
        gap = next((c for c in "QXZJKWYVUOIHGFEDCBA" if c not in names), None)
        if gap:
            got = render(f"{N} {gap}12 {N}", [X, "B-ID.en", X], f"{code}-en", None, None)
            add("R-code-unnamed-letter-", d("1") not in got, got)
        got = render(f"{N} *121# {N}", [X, "B-ID.en", X], f"{code}-en", None, None)
        keys_en = '"keys"' in _codes_star(code)                      # codes.star keeps USSD in English unless 3 models answered natively
        add("R-code-ussd-english-" if keys_en else "R-code-ussd-native+", ("star" in got) == keys_en, got)
    else:
        add("R-code-letter-names+", False, missing=True)
    cont = pick(E, code, "sentence_continuer")
    if cont:
        add("R-continuer+", short_forms.starts_sentence(cont, native=True) is False)
        add("R-continuer-", short_forms.starts_sentence(N, native=True) is True)
    else:
        add("R-continuer+", False, missing=True)
    glued = scripts.lex_rows("glued_ending", code)
    add("R-glued-ending+", bool(glued), ", ".join(glued[:3]), not glued)
    hw = pick(E, code, "hours_word_cs")
    add("R-hours-word-cs+", bool(hw) and E.lexicon_has("hours_word_cs", hw) and not E.lexicon_has("hours_word_cs", N), hw or "", not hw)
    for t in ("part_word", "day_parts", "marks"):
        try:
            add(f"R-table-{t}+", bool(E.table(code, t)))
        except KeyError:
            add(f"R-table-{t}+", False, missing=True)
    sym = E.policy(code, "symbols") if "symbols" in E.languages[code] else {}
    add("R-symbols+", bool(sym), ", ".join(f"{k}={v}" for k, v in list(sym.items())[:3]), not sym)
    # data overlay
    tl = [r for r in tables.rows("name_titles") if r.get("lang") == code]
    add("R-titles+", bool(tl), tl[0]["short"] if tl else "", not tl)
    mu = [r for r in lexicons._measure_rows().values() if r.get(f"{code}_singular")]
    add("R-units+", bool(mu) and bool(lexicons.unit_word(mu[0]["key"], code, False)), mu[0]["key"] if mu else "", not mu)
    cu = [r for r in tables.rows("currencies") if r.get(f"{code}_major")]
    add("R-currencies+", bool(cu), cu[0]["code"] if cu else "", not cu)
    sf = [(k, v) for k, v in short_forms.load()[0].items() if k[1] == code]
    if sf:
        (short, _), (exp, when, _kind, *_) = next(((k, v) for k, v in sf if v[1] == "always"), sf[0])
        got = short_forms.expand([short], 0, code) if when == "always" else short_forms.expand([short, "5"], 0, code)
        add("R-short-form+", bool(got) and exp in got, got or "")
        cn = next(((k, v) for k, v in sf if v[1] == "cue_or_num"), None)
        if cn:
            add("R-short-form-cue_or_num-", short_forms.expand([N, cn[0][0]], 1, code) is None and bool(short_forms.expand([cn[0][0], "5"], 0, code)))
    else:
        add("R-short-form+", False, missing=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--only", default=None, help="run the planner probes whose id starts with this")
    a = ap.parse_args()
    from frontend.renderer.engine import engine
    L = engine().languages[a.lang]
    block = tuple(L["script"])
    res = run_planner(a.lang, block, a.only) + ([] if a.only else run_readers(a.lang, block))
    bad = [r for r in res if r["status"] != "pass"]
    if a.json:
        print(json.dumps(res, ensure_ascii=False, sort_keys=True))
    else:
        for r in res:
            print(f"{r['status']:8} {r['id']:26} {r['text']}  {r.get('got', '')}")
        print(f"{a.lang}: {len(res) - len(bad)}/{len(res)} probes pass; missing {sum(r['status'] == 'missing' for r in res)}, fail {sum(r['status'] == 'FAIL' for r in res)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
