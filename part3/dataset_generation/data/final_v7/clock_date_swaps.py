"""Positive examples for two readings the retrains lost against B_s4 (1 Dec): 24-hour clocks written with `hrs`, and day/month dates
written with a slash before a date cue. Value swaps over existing rows (code; labels exact by construction):

    python -m dataset_generation.data.final_v7.clock_date_swaps IN.jsonl OUT_DIR [--cap 2000]

hrs_clock   a one-token DATETIME clock `HH:MM` (no AM / PM in the span) -> `HH:MM hrs` or `HHMM hrs` (one DATETIME span, read in en)
slash_date  a DATETIME `D Mon` / `D Month` span followed by se / tak / ko / से / तक / को / முதல் / வரை / -ல -> `D/M` (one token, the
            span's language kept), so `5/8 se` stays a date next to the fraction swaps.
Only agent-reply rows are swapped (AGENT_ORIGINS: v5s, v6s, v7g, v7mine, cucom_agent). The first run (1 Dec) drew 80% of its hrs rows from
Tanglish social-media chat and the rest partly from scripture (Bible verse numbers 07:12 rewritten as clocks): right labels, wrong register.
An hrs clock is never the reply's first token and never sits next to an AM / PM or clock word (`9:30 hrs PM`, `am 1030 hrs`).
Writes OUT_DIR/hrs_clock.jsonl, OUT_DIR/slash_date.jsonl and stats.md. Randomness through shared.rng.rng_for (seed 4).
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import re
from pathlib import Path

from shared.rng import rng_for

CLOCK = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")
MONTHS = {m: i for i, ms in enumerate(["jan january", "feb february", "mar march", "apr april", "may", "jun june", "jul july",
                                      "aug august", "sep sept september", "oct october", "nov november", "dec december"], 1)
          for m in ms.split()}
AGENT_ORIGINS = {"v5s", "v6s", "v7g", "v7mine", "cucom_agent"}
CLOCK_WORDS = {"am", "pm", "a.m", "p.m", "baje", "bje", "बजे", "मणि", "மணி", "மணிக்கு", "manikku", "mani", "o'clock", "ist", "hrs", "hours"}
REF_WORDS = {"rule", "section", "sec", "clause", "guide", "page", "chapter", "ch", "verse", "reference", "ref", "para", "article", "scripture",
             "protocol", "step", "case", "ratio", "chapter", "version", "v"}
CUE = {"se", "tak", "ko", "से", "तक", "को", "முதல்", "வரை", "tarikh", "tareekh"}


def replace(row, i, j, new_tokens, leaf, lang):
    """the span [i, j) -> new_tokens as one span of `leaf`; later spans shift"""
    d = len(new_tokens) - (j - i)
    r = copy.deepcopy(row)
    r["tokens"] = row["tokens"][:i] + new_tokens + row["tokens"][j:]
    r["tags"] = row["tags"][:i] + [leaf] * len(new_tokens) + row["tags"][j:]
    r["langs"] = row["langs"][:i] + [lang] * len(new_tokens) + row["langs"][j:]
    spans = []
    for s in row["spans"]:
        if s["i"] == i and s["j"] == j: spans.append(dict(s, i=i, j=i + len(new_tokens)))
        elif s["j"] <= i: spans.append(dict(s))
        elif s["i"] >= j: spans.append(dict(s, i=s["i"] + d, j=s["j"] + d))
        else: return None                                            # an overlapping span: leave the row alone
    r["spans"] = spans
    return r


def hrs_clock(row, rng):
    for s in row["spans"]:
        if s["leaf"] != "DATETIME" or s["j"] - s["i"] != 1: continue
        m = CLOCK.match(row["tokens"][s["i"]])
        if not m or s["i"] == 0: continue
        near = [t.strip(".,;:!?()-").lower() for t in row["tokens"][s["i"] - 1:s["i"]] + row["tokens"][s["j"]:s["j"] + 1]]
        if any(t in CLOCK_WORDS or t.startswith(("am", "pm")) for t in near) or near[0] in REF_WORDS: continue
        hh, mm = int(m.group(1)), m.group(2)
        form = rng.choice(["colon", "four"])
        toks = [f"{hh:02d}:{mm}" if hh < 10 and rng.random() < 0.5 else f"{hh}:{mm}", "hrs"] if form == "colon" else [f"{hh:02d}{mm}", "hrs"]
        return replace(row, s["i"], s["j"], toks, "DATETIME", "en")
    return None


def slash_date(row, rng):
    for s in row["spans"]:
        if s["leaf"] != "DATETIME" or s["j"] - s["i"] != 2 or s["j"] >= len(row["tokens"]): continue
        a, b = row["tokens"][s["i"]], row["tokens"][s["i"] + 1].strip(".,").lower()
        nxt = row["tokens"][s["j"]].strip(".,").lower()
        if not (a.isdigit() and 1 <= int(a) <= 31 and b in MONTHS and nxt in CUE): continue
        tok = f"{int(a)}/{MONTHS[b]}" if rng.random() < 0.7 else f"{int(a):02d}/{MONTHS[b]:02d}"
        return replace(row, s["i"], s["j"], [tok], "DATETIME", row["langs"][s["i"]])
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--cap", type=int, default=2000)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    rows = [r for r in rows if r.get("split", "train") == "train" and "claude" not in str(r.get("source", "")) + str(r["id"])
            and str(r["id"]).split(":")[0] in AGENT_ORIGINS]
    stats, ex = collections.Counter(), collections.defaultdict(list)
    for fam, fn in (("hrs_clock", hrs_clock), ("slash_date", slash_date)):
        rng = rng_for("final_v7_swaps", fam)
        cand = [r for r in rows if any(s["leaf"] == "DATETIME" for s in r["spans"])]
        rng.shuffle(cand)
        out = []
        for r in cand:
            new = fn(r, rng)
            if new is None: continue
            new["id"] = f"swap:{fam}:{r['id']}:0"; new["source"] = "swap"; new["file"] = "swaps"
            out.append(new)
            if len(ex[fam]) < 4: ex[fam].append(" ".join(new["tokens"])[:140])
            if len(out) >= a.cap: break
        stats[fam] = len(out)
        with open(a.out / f"{fam}.jsonl", "w", encoding="utf-8") as f:
            for r in out: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    L = ["# clock / date swaps", ""] + [f"- {k}: {v} rows" for k, v in stats.items()]
    for k, v in ex.items(): L += ["", f"examples, {k}:", ""] + [f"- {x}" for x in v]
    (a.out / "stats.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
