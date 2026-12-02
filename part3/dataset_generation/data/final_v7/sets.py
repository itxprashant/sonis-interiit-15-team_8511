"""Input sets of the second read (docs/plans/final_tagger_run.md §4.3) from the linted rows, plus the blind eval read.

  python -m dataset_generation.data.final_v7.sets --lint outputs/final_v7/lint --out outputs/final_v7/sets

Rows of the eval validation set (`attrs_val`, source eval_validation) are dropped: eval data never trains.
Two `lang` rules that the conventions state as pure shape are applied by code first (counted): C1 (an English word with a glued Tamil
suffix, PLAIN -> en) and C2 (a DATETIME / RANGE span with am / pm / hrs and no native clock word -> en).

  read.jsonl   every linted row + a 20% sample of the other training rows (rng_for("final_v7_sets", "sample")) + every v5_dev row:
               Gemma v7 and Qwen v7 both read them blind (tag + value pass)
  value.jsonl  the other training rows: value pass only (both models), stored spans kept
  (the eval rows for the blind read come from `python -m eval.curation.labels_v7 blind`)
  sets.md      counts
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from dataset_generation.data.final_v7.lint import AMPM, NATIVE_CLOCK, TA_SUFFIXED_EN
from shared import tags_v7 as T
from shared.rng import rng_for


def lang_fixes(r, cnt):
    langs = list(r["langs"])
    for k, w in enumerate(r["tokens"]):
        if r["tags"][k] == "PLAIN" and TA_SUFFIXED_EN.match(w) and langs[k] != "en": langs[k] = "en"; cnt["C1"] += 1
    for s in r["spans"]:
        text = " ".join(r["tokens"][s["i"]:s["j"]])
        if s["leaf"] in ("DATETIME", "RANGE") and AMPM.search(text) and not NATIVE_CLOCK.search(text) and langs[s["i"]] != "en":
            for k in range(s["i"], s["j"]): langs[k] = "en"
            cnt["C2"] += 1
    r["langs"] = langs
    T.check_row(r)
    return r


def wr(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lint", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample", type=float, default=0.2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rnd = rng_for("final_v7_sets", "sample")
    cnt, read, value, dropped = collections.Counter(), [], [], collections.Counter()
    with open(a.lint / "rows_v7.jsonl", encoding="utf-8") as _fh:
        for line in _fh:
            r = json.loads(line)
            if r["file"] == "attrs_val" or r.get("source") == "eval_validation" or r.get("split") == "validation": dropped["eval_validation"] += 1; continue
            r = lang_fixes(r, cnt)
            if r["lint"]: r["read_why"] = "lint"; read.append(r)
            elif r["file"] == "attrs_v5dev": r["read_why"] = "dev"; read.append(r)
            elif rnd.random() < a.sample: r["read_why"] = "sample"; read.append(r)
            else: value.append(r)
    wr(a.out / "read.jsonl", read); wr(a.out / "value.jsonl", value)
    why = collections.Counter(r["read_why"] for r in read)
    ask = sum(1 for r in value if any(len(T.allowed(s["leaf"], r["tokens"][s["i"]:s["j"]], r["langs"][s["i"]])) > 1 for s in r["spans"]))
    lines = ["# final_v7 second-read sets", "", f"dropped {dict(dropped)}; lang fixes by code: C1 {cnt['C1']} tokens, C2 {cnt['C2']} spans", "",
             f"read.jsonl {len(read)} rows: {dict(why)}", f"value.jsonl {len(value)} rows ({ask} with a span to ask)",
             "eval.jsonl: `python -m eval.curation.labels_v7 blind --out <dir>/eval.jsonl`"]
    (a.out / "sets.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
