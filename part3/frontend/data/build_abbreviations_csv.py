"""Every abbreviation-like entry the frontend knows, as one CSV: python frontend/data/build_abbreviations_csv.py -> outputs/abbreviations/abbreviations.csv."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, ".")
D = Path("frontend/data")

def rows(name, header=None):
    with open(D / f"{name}.tsv", encoding="utf-8") as handle:
        lines = [l.rstrip("\n") for l in handle if l.strip() and not l.startswith("#")]
    if header is None:
        header, lines = lines[0].split("\t"), lines[1:]
    for l in lines:
        v = l.split("\t")
        yield dict(zip(header, v + [""] * (len(header) - len(v))))

out = []
def add(table, surface, lang, expansion, kind, ambiguity, how, note=""):
    out.append({"table": table, "surface": surface, "lang": lang, "expansion": expansion, "kind": kind,
                    "ambiguity": ambiguity, "resolved_by": how, "note": note})

for r in rows("short_forms", ["short", "lang", "expansion", "when", "kind", "on"]):
    on = "on any word" if r["on"] == "plain" else "only on a word the tagger tagged (SHORT / TITLE)"
    add("short_forms.tsv", r["short"], r["lang"], r["expansion"], f"short form ({r['kind']})", "none (only near-certain forms listed)",
        f"read {on}; when={r['when']}", r["when"])
for r in rows("acronyms", ["token", "reading", "word_form", "domain", "note"]):
    amb = "tie: spelled or said as a word" if r["reading"] == "either" else "none"
    add("acronyms.tsv", r["token"], "en", r["word_form"] or "(letter names)", f"acronym, read {r['reading']}", amb,
        "WFST n-best tie, left to a context scorer (not wired in the default path)" if r["reading"] == "either" else "table", f"domain={r['domain']} {r['note']}".strip())
for r in rows("acronym_caps"):
    add("acronym_caps.tsv", r["token"], "en", "(kept as written)", "acronym in a shouted reply",
        "none", "kept upper-case" if r["keep_caps"] == "1" else "lower-cased", f"keep_caps={r['keep_caps']} common_abbr={r['common_abbr']}")
for name in ("titles",):
    grp = {}
    rs = list(rows(name, ["surface", "lang", "expansion", "cost", "note"]))
    for r in rs: grp.setdefault((r["surface"], r["lang"]), []).append(r)
    for (s, l), g in grp.items():
        costs = [float(x["cost"] or 0) for x in g]
        for r in g:
            amb = "none" if len(g) == 1 else ("tie: equal cost" if costs.count(float(r["cost"] or 0)) > 1 else "several, lowest cost wins")
            add(f"{name}.tsv", s, l, r["expansion"], "title", amb, "WFST: lowest cost; equal cost = tie for a context scorer", f"cost={r['cost']} {r['note']}".strip())
for r in rows("name_titles"):
    add("name_titles.tsv", r["short"], r["lang"], r["spoken"], f"title before a name ({r['mode']})", "none",
        "regex renderer: one row per title; 'Dr.' + capitalised word counts as a title even if tagged PLAIN" if r["dot_cue"] == "1" else "regex renderer: one row per title", f"dot_cue={r['dot_cue']}")
for name in ("units", "unit_words"):
    for r in rows(name):
        add(f"{name}.tsv", r["written"], "en/hi/ta", f"en: {r['en_singular']}/{r['en_plural']}; hi: {r['hi']}; ta: {r['ta']}", "unit",
            "singular vs plural", "English singular for quantities <= 1; otherwise by the reply's language")
for r in rows("measure_units", ["key", "surfaces", "en_singular", "en_plural", "hi_singular", "hi_plural", "ta_singular", "ta_plural", "flags"]):
    for s in r["surfaces"].split(","):
        add("measure_units.tsv", s, "en/hi/ta", f"{r['key']}: en {r['en_singular']}/{r['en_plural']}; hi {r['hi_singular']}; ta {r['ta_singular']}",
            "unit inside a MEASURE span", "none inside a MEASURE span", "WFST MEASURE grammar", f"flags={r['flags']}")
from frontend.planner.senses import FAMILIES

for f in FAMILIES.values():
    add("planner/senses.py", f.core, "/".join(p.split("-")[0] for p in f.pairs), " | ".join(f.senses), "ambiguous family",
        f"{len(f.senses)} meanings; default={f.default}",
        "default path: renderer's surface reading. Planner P1 (runner 'plan'): rules on context cues for Dr/St/Dt/min, 25m/5k, x/y, clock durations. P2 learned resolver: opt-in, not promoted",
        f"act={f.act}")
Path("outputs/abbreviations").mkdir(parents=True, exist_ok=True)
with open("outputs/abbreviations/abbreviations.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)
print(len(out), "rows")
import collections

print(collections.Counter(r["table"] for r in out))
