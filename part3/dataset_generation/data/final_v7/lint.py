"""Training rows -> schema v7, then a convention lint (docs/plans/final_tagger_run.md §4.1-4.2). Flags only: nothing is relabelled here.

  python -m dataset_generation.data.final_v7.lint --rows 'outputs/final_v7/data_v6/attrs_*.jsonl' --out outputs/final_v7/lint

Convert (`to_v7`): spans keep leaf, edges and lang; the value of a leaf with a subhead becomes what the v6 attribute pass can vouch for
under the v7 gates: a v6 special value that is still legal stays (ID.as_number, ORDINAL.fem, SCORE.by); a v6 `default` meant only "not the
v6 special value", so it becomes a partial label over the v7 values that v6 never asked (`ORDINAL.default|obl|date`); EMAIL and MEASURE
(no v6 value) become `*` unless the gate leaves `default` alone. A v6 value illegal under v7 becomes `default`.

Lint: every rule of the conventions sheet (B1-B27, A1, C1-C3) that can be read from the written shape, as a check on the stored labels.
A hit says "this row's label of this form may break convention X"; the second read (Qwen v7, then Gemma v7 on disagreement) decides.
Outputs in --out: rows_v7.jsonl (every row, converted, + `lint`: [rule ids]), hits.jsonl ({id, source, rule, i, j, form, stored}),
counts.md (hits per rule x source, rows hit per source).
"""
from __future__ import annotations

import argparse
import collections
import glob
import itertools
import json
import re
from pathlib import Path

from shared import tags_v7 as T

V6_ASKED = {"ORDINAL": {"default", "fem"}, "ID": {"default", "as_number"}, "SCORE": {"default", "by"}}


def to_v7(row):
    out = dict(row)
    spans = []
    for s in row["spans"]:
        leaf, words, lang = s["leaf"], row["tokens"][s["i"]:s["j"]], row["langs"][s["i"]]
        legal = T.allowed(leaf, words, lang)
        v6 = T.value_of(s.get("s"))
        if len(legal) <= 1: v = "default"
        elif leaf in V6_ASKED and v6 in legal and v6 != "default": v = v6
        elif leaf in V6_ASKED and v6 == "default":
            rest = [x for x in legal if x not in V6_ASKED[leaf] or x == "default"]
            v = "|".join(rest) if len(rest) > 1 else "default"
        elif leaf in V6_ASKED: v = "default"                       # v6 special value illegal under v7
        else: v = "*"
        spans.append({"i": s["i"], "j": s["j"], "leaf": leaf, "s": f"{leaf}.{v}"})
    out["spans"] = spans
    T.check_row(out)
    return out


# --------------------------------------------------------------------------------------------------------------- word lists
def _set(s): return {w.lower() for w in s.split()}


NUM_WORDS = _set("""ek do teen tin char chaar paanch panch chhe chheh chah saat aath nau das gyarah barah pandrah bees tees chalis pachas
 sau hazaar hazar dedh dhai dhaai saade sawa paune aadha adha one two three four five six seven eight nine ten eleven twelve fifteen
 twenty thirty forty fifty hundred half एक दो तीन चार पांच पाँच छह छः सात आठ नौ दस बीस तीस सौ डेढ़ ढाई साढ़े सवा पौने आधा
 ஒரு ஒன்று இரண்டு ரெண்டு மூன்று மூணு நான்கு நாலு ஐந்து அஞ்சு ஆறு ஏழு எட்டு ஒன்பது பத்து இருபது முப்பது நூறு அரை""")
UNIT_PREFIX = ("din", "dino", "hafte", "hafta", "ghant", "minute", "min", "mins", "saal", "mahin", "km", "kg", "litre", "liter", "hour",
               "hr", "day", "week", "month", "year", "दिन", "हफ्त", "हफ़्त", "सप्ताह", "घंट", "मिनट", "साल", "महीन", "வருஷ", "வருட",
               "மாத", "நாள்", "நாட்க", "நிமிட", "மணி", "கிலோ", "லிட்டர்", "வாரம", "வாரத்")
DATE_CLOSERS = ("tareekh", "tarikh", "तारीख", "तारीख़", "தேதி", "baje", "बजे", "மணி")
JOINERS = _set("se to till tak - – se-lekar முதல் லிருந்து இருந்து")
SHORT_FORMS = {"dr": None, "cr": None, "st.": None, "p.a.": None, "pa": None, "fy": None, "ay": None, "cod": None, "asap": None, "pls": None,
               "plz": None, "thx": None, "ext.": None, "ext": None}
TITLES = _set("dr dr. mr mr. mrs mrs. ms ms. prof prof. smt smt. shri sri thiru thiru. tmt tmt. capt capt. col col. adv adv. er er.")
COMMON_AS_NAME = _set("abhi khushi zara prasad pooja puja aarti aasha asha jyoti shanti kiran deepak raja rani anand prem")
PLACE_WORDS = _set("college school hospital nagar road rd rd. street st. grove mall station airport bank university institute colony "
                   "marg chowk tower towers apartments society layout puram salai theatre temple masjid church")
LOWER_CODES = _set("upi pnr otp sms id")
WORD_CODES = _set("pin pan sim")
WEEKDAY = r"(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)(?:day)?"
PH_WEEK_RANGE = re.compile(rf"^{WEEKDAY}[-–]{WEEKDAY}[.,;:!?]?$", re.IGNORECASE)
WEEKDAY_TOK = re.compile(rf"^{WEEKDAY}[.,;:!?]?$", re.IGNORECASE)
ORD = re.compile(r"^\d+(st|nd|rd|th|वां|वीं|वें|வது|ஆம்|ம்)[.,;:!?]?$", re.IGNORECASE)
DM = re.compile(r"^\d{1,2}/\d{1,2}[.,;:!?]?$")
HMM = re.compile(r"^\d{1,2}:\d{2}[.,;:!?]?$")
NK = re.compile(r"^\d+(\.\d+)?\s?k[.,;:!?]?$", re.IGNORECASE)
DOSE = re.compile(r"^\d-\d-\d[.,;:!?]?$")
XY = re.compile(r"^\d+/\d+[.,;:!?]?$")
SEATCODE = re.compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z]{0,2}\d{1,3}[A-Za-z]{0,2}[.,;:!?]?$")
DIGITS = re.compile(r"^\d+[.,;:!?]?$")
FYNN = re.compile(r"^(FY|AY)['’]?\d{2,4}[.,;:!?]?$", re.IGNORECASE)
YY_RANGE = re.compile(r"^\d{4}[-–]\d{2}[.,;:!?]?$")
QN = re.compile(r"^Q[1-4][.,;:!?]?$")
CURRENCY = re.compile(r"(₹|rs\.?|inr|rupay|rupee|rupaye|रुपय|रुपए|ரூ|cashback|refund|salary|payment|paise|cash|fee|fees|price|amount|loan|emi)", re.IGNORECASE)
RACE = re.compile(r"(run|race|marathon|walk|ride|cycl|daud|ஓட்ட)", re.IGNORECASE)
AMPM = re.compile(r"\d\s*(am|pm|a\.m\.|p\.m\.|hrs)\b|^(am|pm|a\.m\.|p\.m\.)", re.IGNORECASE)
NATIVE_CLOCK = re.compile(r"(baje|बजे|மணி)", re.IGNORECASE)
TA_SUFFIXED_EN = re.compile(r"^[A-Za-z][A-Za-z.]*-?[஀-௿]+[.,;:!?]?$")
VEHICLE = [re.compile(p) for p in (r"^[A-Z]{2}$", r"^\d{1,2}$", r"^[A-Z]{1,3}$", r"^\d{4}[.,;:!?]?$")]


def low(w): return w.lower().strip(".,;:!?()'\"“”‘’")


def stripp(w): return w.strip(",;:!?()'\"“”‘’")


# -------------------------------------------------------------------------------------------------------------------- rules
def lint(row):
    """-> [(rule, i, j, form)]"""
    toks, tags, langs = row["tokens"], row["tags"], row["langs"]
    n, hits = len(toks), []
    sp = sorted(row["spans"], key=lambda s: s["i"])
    span_at = {}
    for s in sp:
        for k in range(s["i"], s["j"]): span_at[k] = s
    def H(rule, i, j=None): hits.append((rule, i, j if j is not None else i + 1, " ".join(toks[i:(j if j is not None else i + 1)])))
    def nxt(k): return low(toks[k + 1]) if k + 1 < n else ""
    for k, w in enumerate(toks):
        lw, t = low(w), tags[k]
        if ORD.match(w):
            if nxt(k) in {"ko", "tak", "se", "को", "तक", "से"}:
                if t != "DATETIME": H("B2_day_ko", k)
            elif t not in ("ORDINAL", "DATETIME"): H("B1_ordinal", k)
        if DM.match(w) and nxt(k) in {"ko", "tak", "se", "को", "तक", "से", "தேதி"} and t != "DATETIME": H("B2_dm_date", k)
        if DM.match(w) and t == "FRACTION" and nxt(k) not in {"hissa", "bhaag", "हिस्सा", "भाग", "share", "part", "பங்கு"}: H("B2_fraction_share", k)
        if lw in TITLES and t == "TITLE":
            s = span_at.get(k); e = s["j"] if s else k + 1
            if e >= n or tags[e] != "NAME": H("B3_title_no_name", k)
        if lw in SHORT_FORMS and t != "SHORT" and not (lw in ("dr", "dr.") and k + 1 < n and tags[k + 1] == "NAME"):
            if lw in ("dr",) and t == "TITLE": pass                       # Dr before a name: checked by B3
            else: H("B3_short_form", k)
        if lw == "min" and k + 1 < n and re.match(r"^[₹\d]", toks[k + 1]) and t != "SHORT": H("B3_min", k)
        if t == "NAME":
            if lw in COMMON_AS_NAME and w[:1].islower(): H("B6_common_word", k)
            if lw in PLACE_WORDS or (k + 1 < n and low(toks[k + 1]) in PLACE_WORDS and tags[k + 1] in ("NAME", "PLAIN")): H("B5_place", k)
        if PH_WEEK_RANGE.match(w) and t != "RANGE": H("B7_weekday_range", k)
        if WEEKDAY_TOK.match(w) and k + 2 < n and low(toks[k + 1]) in {"to", "se", "-", "till"} and WEEKDAY_TOK.match(toks[k + 2]) \
                and not (t == tags[k + 1] == tags[k + 2] == "RANGE"): H("B7_weekday_range", k, k + 3)
        if lw.startswith(DATE_CLOSERS) and t == "PLAIN" and k > 0 and tags[k - 1] in ("DATETIME", "RANGE"): H("B8_closer_outside", k - 1, k + 1)
        if lw in NUM_WORDS and t == "PLAIN" and k + 1 < n and tags[k + 1] == "MEASURE" and not re.search(r"\d", toks[k + 1]): H("B9_numword_out", k, k + 2)
        if t == "MEASURE" and span_at[k]["i"] == k:
            s = span_at[k]; words = toks[s["i"]:s["j"]]
            if not any(re.search(r"\d", x) for x in words) and not any(low(x) in NUM_WORDS for x in words): H("B10_lone_unit", s["i"], s["j"])
        if t == "CARDINAL" and span_at[k]["i"] == k:
            s = span_at[k]
            if not any(re.search(r"\d", x) for x in toks[s["i"]:s["j"]]) and not re.match(r"^[IVXLC]+$", stripp(w)): H("B10_numword_cardinal", s["i"], s["j"])
        if HMM.match(w) and k + 1 < n and low(toks[k + 1]).startswith(("ghant", "घंट", "hour", "hrs", "மணி")) and k + 2 <= n:
            nxt2 = low(toks[k + 2]) if k + 2 < n else ""
            if (nxt(k).startswith(("ghant", "घंट", "hour", "hrs")) or nxt2.startswith("நேர")) and t != "MEASURE": H("B11_hmm_duration", k, k + 2)
        if NK.match(w) or (DIGITS.match(w) and nxt(k) == "k"):
            ctx = " ".join(toks[max(0, k - 4):k + 5])
            if t == "MONEY" and not CURRENCY.search(ctx): H("B12_nk_money_no_cue", k)
            if t != "MONEY" and CURRENCY.search(ctx) and not RACE.search(ctx): H("B12_nk_money_cue", k)
            if t == "MONEY" and RACE.search(ctx): H("B12_nk_race", k)
        if lw in ("fy", "ay") and t != "SHORT": H("B13_fy_short", k)
        if FYNN.match(w) and t != "DATETIME": H("B13_fy_year", k)
        if YY_RANGE.match(w) and k > 0 and low(toks[k - 1]) in ("fy", "ay") and t != "RANGE": H("B13_fy_range", k)
        if QN.match(w) and t != "LETTERS": H("B13_quarter", k)
        if lw in ("ext", "ext.") and k + 1 < n and DIGITS.match(toks[k + 1]) and tags[k + 1] != "ID": H("B15_ext", k, k + 2)
        if lw in LOWER_CODES and w[:1].islower() and t not in ("LETTERS",): H("B16_lower_code", k)
        if w.strip(".,;:!?") in ("UPI", "PNR", "OTP", "SMS", "ID") and t not in ("LETTERS",): H("B16_code_word", k)
        if lw in WORD_CODES and t == "LETTERS": H("B17_pin_pan_sim", k)
        if DOSE.match(w) and t != "SCORE": H("B18_dose", k)
        if re.match(r"^\d+$", w) and k + 1 < n and re.match(r"^\d/\d+", toks[k + 1]) and tags[k] != "PLAIN" and (span_at.get(k) is not span_at.get(k + 1)):
            H("B19_mixed_split", k, k + 2)
        if XY.match(w) and k > 0 and low(toks[k - 1]) in {"h.no.", "h.no", "plot", "house", "flat", "door", "makaan", "ghar", "no.", "no"} \
                and t != "ID": H("B20_xy_address", k)
        if k > 0 and low(toks[k - 1]) in {"seat", "gate", "coach", "berth", "platform", "bay", "counter", "token", "pf"}:
            if SEATCODE.match(w) and t != "ID": H("B21_seat_letter", k)
            if DIGITS.match(w) and t == "ID": H("B21_seat_digits", k)
        if k > 0 and low(toks[k - 1]) in {"article", "form", "section", "rule", "dhara", "धारा", "sec.", "sec", "schedule"}:
            if DIGITS.match(w) and t == "ID": H("B22_doc_digits", k)
            if re.search(r"\d", w) and re.search(r"[A-Za-z()]", stripp(w)) and t == "CARDINAL": H("B22_doc_alnum", k)
        if lw == "bhk" and t != "LETTERS": H("B23_bhk", k)
        if re.match(r"^\d+bhk[.,]?$", lw) and t != "CARDINAL": H("B23_bhk_glued", k)
        if lw in ("lpa", "cr", "cr.", "crore") and k > 0 and re.search(r"\d", toks[k - 1]) and lw != "crore" and t != "MONEY": H("B24_lpa_cr", k - 1, k + 1)
        if w.strip() == "@" and t == "EMAIL": H("B25_lone_at", k)
        if TA_SUFFIXED_EN.match(w) and langs[k] != "en" and t == "PLAIN": H("C1_en_suffix", k)
        if t != "PLAIN" and span_at[k]["i"] == k:
            s = span_at[k]; text = " ".join(toks[s["i"]:s["j"]])
            if s["leaf"] in ("DATETIME", "RANGE") and AMPM.search(text) and not NATIVE_CLOCK.search(text) and langs[k] != "en": H("C2_ampm_en", s["i"], s["j"])
            if s["leaf"] in ("DATETIME", "RANGE") and NATIVE_CLOCK.search(text) and langs[k] == "en": H("C3_native_clock", s["i"], s["j"])
            if s["leaf"] == "DATETIME" and re.search(r"\d{1,2}[:.]\d{2}|\d\s*(am|pm)\b", text, re.IGNORECASE) and \
                    re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)|\d{1,2}/\d{1,2}", text, re.IGNORECASE) and s["j"] - s["i"] >= 3:
                H("B26_date_time_merged", s["i"], s["j"])
            if s["leaf"] == "ID" and s["j"] - s["i"] >= 2 and sum(len(re.sub(r"\W", "", x)) >= 8 for x in toks[s["i"]:s["j"]]) >= 2:
                H("B26_two_codes", s["i"], s["j"])
    # A1: NUM span + joiner (PLAIN) + NUM span -> one RANGE
    for a, b in itertools.pairwise(sp):
        if b["i"] == a["j"] + 1 and T.PARENT[a["leaf"]] == "NUM" and T.PARENT[b["leaf"]] == "NUM" and low(toks[a["j"]]) in JOINERS \
                and tags[a["j"]] == "PLAIN":
            H("A1_joined_range", a["i"], b["j"])
    # B27: vehicle number split into several spans
    for k in range(n - 3):
        if all(VEHICLE[m].match(toks[k + m]) for m in range(4)):
            ids = {id(span_at.get(k + m)) for m in range(4)}
            if len(ids) > 1: H("B27_vehicle_split", k, k + 4)
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="glob of v6 attribute rows"); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    by_rule, rows_hit, rows_src, dropped = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter(), collections.Counter()
    with open(a.out / "rows_v7.jsonl", "w", encoding="utf-8") as fr, open(a.out / "hits.jsonl", "w", encoding="utf-8") as fh:
        for p in sorted(glob.glob(a.rows)):
            with open(p, encoding="utf-8") as _fh:
                for line in _fh:
                    r = json.loads(line)
                    src = r.get("source", "?")
                    if "claude_synth" in src or "claude_synth" in str(r.get("id")): dropped["claude_synth"] += 1; continue
                    try: r = to_v7(r)
                    except AssertionError: dropped["check_row"] += 1; continue
                    r["file"] = Path(p).stem
                    hits = lint(r)
                    r["lint"] = sorted({h[0] for h in hits})
                    rows_src[src] += 1
                    if hits: rows_hit[src] += 1
                    for rule, i, j, form in hits:
                        by_rule[rule][src] += 1
                        fh.write(json.dumps({"id": r["id"], "source": src, "file": r["file"], "rule": rule, "i": i, "j": j, "form": form,
                                                 "stored": [f"{r['tags'][k]}/{r['langs'][k]}" for k in range(i, j)]}, ensure_ascii=False, sort_keys=True) + "\n")
                    fr.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    srcs = [s for s, _ in rows_src.most_common()]
    lines = ["# Lint of the v6 training rows under the v7 conventions", "",
             f"rows {sum(rows_src.values())}, rows with a hit {sum(rows_hit.values())}; dropped {dict(dropped)}", "",
             "| source | rows | rows hit | share |", "|---|---|---|---|"]
    lines += [f"| {s} | {rows_src[s]} | {rows_hit[s]} | {rows_hit[s] / rows_src[s]:.1%} |" for s in srcs]
    lines += ["", "| rule | hits | " + " | ".join(srcs) + " |", "|---|---|" + "---|" * len(srcs)]
    for rule in sorted(by_rule):
        c = by_rule[rule]
        lines.append(f"| {rule} | {sum(c.values())} | " + " | ".join(str(c[s]) for s in srcs) + " |")
    (a.out / "counts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    main()
