"""Label surgery for the C2 mix (1 Dec): stop the new rows from teaching what the retrains regressed on against B_s4.

    python -m dataset_generation.data.final_v7.surgery --src $W/final_v7/data_c2 --out $W/final_v7/data_c2d --base $W/final_v7/data/train_v7.jsonl

Copies every jsonl of --src (same layout) into --out with three fixes, and writes --out/surgery.md (counts, examples):
A. hrs clocks: a span holding a clock (h:mm, or hhmm) with an hours word (hrs, hr, hrs.) is a clock read in English (DATETIME.en)
   when the hour is 13 or more, it has a leading zero (06:50), it is four digits (1400 hrs), or no duration cue is near; it stays
   MEASURE only with a duration cue (lagega, total, wait, takes, duration, ...). The retrains read `16:30 hrs` as a duration.
B. dotted short forms: a dotted capitalised short form (St. Dr. Jn. Wt. ...) is never NAME or LETTERS. Inside a NAME span it is
   split off as its own span (TITLE before a known person's given name, else SHORT); a lone one becomes SHORT. In rows of the
   original training set (--base) the token takes its original label instead.
D. references: a row whose h:mm / x:y right after a reference word (rule, section, clause, guide, page, chapter, verse, ref ...) is labelled
   DATETIME or RANGE is dropped (v6s has 85 such rows, `rule 4:12` as a clock, against 19 rows of the same pattern as ID / CARDINAL).
C. swaps: an id_contrast row whose new value is year-shaped (19xx / 20xx) is dropped; a fraction swap row whose a/b sits next to a
   date cue (se, tak, ko, तक, से, को, tareekh, தேதி, முதல், வரை) is dropped.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

CLOCK = re.compile(r"^(\d{1,2}):(\d{2})$|^(\d{2})(\d{2})$")
HRS = re.compile(r"^(hrs?|hours?)\.?(?:-.+)?$", re.I)
DURATION_CUE = set("""lagega lagegi lagenge lagta lagti rahega rahegi total wait waiting takes taking duration delay delayed hold
                     within andar ke_andar mein aakum ஆகும் ஆகும் nimisham late""".split())
_KNOWN = set("""St Dr Mt Ft Jn Rd Ave Blk Apt Sr Jr Nr Vill Teh Dist Dt Wt Ht Max Min Govt Dept Approx Qty Bal Tel No Nos Mr Mrs Ms Smt
               Shri Sh Prof Er Adv Capt Col Lt Gen Maj Hon Kum Pvt Ltd Co Corp Inc Bros Ext Sec Vol Fig Ch Pg Addl Asst Jt Dy Supt Insp Const
               Hosp Univ Inst Assn Estd Opp Cnr Stn Rly Mkt Ngr Sect Ph Mob Acct Amt Avl Ref Hrs Mins Secs Kms Yrs Mths Supdt Mgr Regd Engg Secy
               Exe Exec Dist Distt Approx""".split())


_NOT_SHORT = {"no", "num", "etc", "viz", "vs", "tab", "tabs", "docs", "thru", "cod", "fy", "bps", "kwh", "rx", "hb", "abt"}   # words, or the tab homograph


def _table_shorts():
    """keys of the short-form and title tables (frontend/data), capitalised: Govt., Dept., Smt. ... The short-form table mostly stores its
    keys without the dot (supdt, avl, vill): those count too when the table marks them `abbr`, except ordinary words (_NOT_SHORT)."""
    from shared.paths import FRONTEND_DATA
    out = set()
    for name in ("short_forms.tsv", "name_titles.tsv", "titles.tsv"):
        for line in (FRONTEND_DATA / name).read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                cols = line.split("\t"); k = cols[0].strip()
                if k.endswith(".") and k[:-1].isalpha(): out.add(k[:-1].capitalize())
                elif k.isalpha() and len(cols) > 4 and cols[4].strip() == "abbr" and k.lower() not in _NOT_SHORT: out.add(k.capitalize())
    return out


def _heldout_abbrevs():
    """the regression suite's held-out short forms (Ave, Blk, Mfg ...): the surgery never writes a label for them"""
    from shared.paths import TAGGER
    p = TAGGER / "tests" / "regress" / "heldout_vocab.json"
    return {a.strip(".").capitalize() for a in json.load(open(p, encoding="utf-8")).get("abbrevs", [])} if p.exists() else set()


class _Dotted:
    def __init__(self): self.keys = None
    def match(self, t):
        if self.keys is None: self.keys = (_KNOWN | _table_shorts()) - _heldout_abbrevs()
        return t.endswith(".") and t[:-1] in self.keys


DOTTED = _Dotted()                                            # a KNOWN dotted short form, never a name that ends a sentence (Rahul.)
DATE_CUE = {"se", "tak", "ko", "तक", "से", "को", "tareekh", "tarikh", "तारीख", "தேதி", "முதல்", "வரை", "date"}
REF_WORDS = {"rule", "section", "sec", "clause", "guide", "page", "chapter", "ch", "verse", "reference", "ref", "para", "article", "scripture",
             "protocol", "step", "case"}
COLON_NUM = re.compile(r"^\d{1,3}:\d{1,3}[,;.]?$")
FRACTION_FAMILIES = {"mixed_fraction", "unicode_fraction", "unit_variety", "mixed_contrast"}


def person_words():
    from frontend.common import names
    return {k.lower() for k in names.by_latin()}


def strip(t):
    return t.strip(".,;:!?()\"'“”‘’").lower()


def set_span(row, i, j, leaf, lang=None):
    for k in range(i, j):
        row["tags"][k] = leaf
        if lang: row["langs"][k] = lang


def fix_hrs(row, cnt):
    for s in row["spans"]:
        toks = row["tokens"][s["i"]:s["j"]]
        if s["leaf"] == "DATETIME": continue
        # the hours word right after the clock, written in lower or title case (HR in `HR 26 SK 3344` is Haryana: 1 Dec, 37 vehicle
        # numbers were relabelled DATETIME before this check), and a four-digit clock a real time (0000-2359)
        ci = next((k for k, t in enumerate(toks[:-1]) if CLOCK.match(t.strip(".,")) and HRS.match(toks[k + 1].strip(",;"))
                   and toks[k + 1].strip(".,;") not in ("HR", "H.R")), None)
        if ci is None: continue
        m = CLOCK.match(toks[ci].strip(".,"))
        hh = m.group(1) or m.group(3)
        if int(hh) > 23 or int(m.group(2) or m.group(4)) > 59: continue
        near = {strip(t) for t in row["tokens"][max(0, s["i"] - 4):s["j"] + 4]}
        clock = int(hh) >= 13 or hh.startswith("0") or m.group(3) is not None or not (near & DURATION_CUE)
        if not clock: cnt["A_kept_duration"] += 1; continue
        s["leaf"], s["s"] = "DATETIME", "DATETIME.default"
        set_span(row, s["i"], s["j"], "DATETIME", "en"); cnt["A_hrs_clock"] += 1


def fix_dotted(row, cnt, base_row, persons):
    new = []
    for s in sorted(row["spans"], key=lambda s: s["i"]):
        if s["leaf"] not in ("NAME", "LETTERS"): new.append(s); continue
        toks = row["tokens"][s["i"]:s["j"]]
        dots = [k for k, t in enumerate(toks) if DOTTED.match(t)]
        if not dots: new.append(s); continue
        if base_row is not None and base_row["tokens"] == row["tokens"]:     # a row of the original set: its labels for these tokens
            orig = {(b["i"], b["j"]): b for b in base_row["spans"]}
            for k in dots:
                g = s["i"] + k
                row["tags"][g] = base_row["tags"][g]; row["langs"][g] = base_row["langs"][g]
            rest = [k for k in range(len(toks)) if k not in dots]
            for g in sorted({b for b in orig if s["i"] <= b[0] < s["j"] and b[1] - b[0] == 1 and b[0] - s["i"] in dots}):
                new.append(dict(orig[g]))
            cnt["B_restored_base"] += len(dots)
        else:
            rest = [k for k in range(len(toks)) if k not in dots]
            for k in dots:
                g = s["i"] + k
                nxt = strip(row["tokens"][g + 1]) if g + 1 < len(row["tokens"]) else ""
                leaf = "TITLE" if k == 0 and s["leaf"] == "NAME" and nxt in persons else "SHORT"
                new.append(dict(i=g, j=g + 1, leaf=leaf, s=f"{leaf}.default"))
                row["tags"][g] = leaf; row["langs"][g] = "en"
                cnt[f"B_split_{leaf}"] += 1
        # the remaining tokens of the span keep its leaf as runs of consecutive tokens
        run = []
        for k in rest + [None]:
            if k is not None and (not run or k == run[-1] + 1): run.append(k); continue
            if run: new.append(dict(s, i=s["i"] + run[0], j=s["i"] + run[-1] + 1))
            run = [k] if k is not None else []
    for k in range(len(row["tags"])):                                        # tokens no longer in any span are PLAIN
        if not any(x["i"] <= k < x["j"] for x in new): row["tags"][k] = "PLAIN"
    row["spans"] = sorted(new, key=lambda s: s["i"])


def reference_as_time(row):
    toks = row["tokens"]
    return any(s["leaf"] in ("DATETIME", "RANGE") and s["i"] > 0 and COLON_NUM.match(toks[s["i"]]) and strip(toks[s["i"] - 1]) in REF_WORDS
               for s in row["spans"])


def drop_swap(row, family):
    toks = row["tokens"]
    if family == "id_contrast":
        return any(s["leaf"] == "ID" and re.fullmatch(r"(19|20)\d\d", toks[s["i"]].strip(".,")) for s in row["spans"])
    if family in FRACTION_FAMILIES:
        for s in row["spans"]:
            if any("/" in t or re.search("[½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞]", t) for t in toks[s["i"]:s["j"]]):
                around = {strip(t) for t in toks[max(0, s["i"] - 1):s["i"]] + toks[s["j"]:s["j"] + 1]}
                if around & DATE_CUE: return True
    return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True, help="the original training set (B_s4's), for rule B on its rows")
    a = ap.parse_args(argv)
    base = {}
    for line in open(a.base, encoding="utf-8"):
        r = json.loads(line); base[r["id"]] = r
    persons = person_words()
    cnt, ex = collections.Counter(), collections.defaultdict(list)
    for src in sorted(a.src.rglob("*.jsonl")):
        rel = src.relative_to(a.src); dst = a.out / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        family = src.stem
        with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
            for line in f:
                row = json.loads(line)
                if "tokens" not in row or "spans" not in row: g.write(line); continue
                if drop_swap(row, family): cnt[f"C_dropped_{family}"] += 1; continue
                if reference_as_time(row): cnt[f"D_dropped_reference:{rel}"] += 1; continue
                before = json.dumps(row["spans"], sort_keys=True)
                fix_hrs(row, cnt)
                fix_dotted(row, cnt, base.get(row["id"]), persons)
                if json.dumps(row["spans"], sort_keys=True) != before:
                    cnt[f"rows_changed:{rel}"] += 1
                    if len(ex[str(rel)]) < 4: ex[str(rel)].append(" ".join(f"[{t}/{l}]" if l != "PLAIN" else t for t, l in zip(row["tokens"], row["tags"]))[:200])
                g.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    L = ["# label surgery (C2 -> C2d)", "", "| fix | count |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in sorted(cnt.items())]
    for k, v in ex.items(): L += ["", f"examples, {k}:", ""] + [f"- {x}" for x in v]
    (a.out / "surgery.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
