"""Assemble the sprint training files from the Gemma v5a labels (tag.py output) and gemma_v1 (local, CPU).

  python -m tagger.experiments.two_level.build_data --labels DIR --v1 gemma_v1.jsonl.gz --out DIR

Inputs in --labels: labels_v1sub_*.jsonl (gemma_v1 rows retagged with prompt v5a), labels_synth*.jsonl (Gemma's synthetic
replies tagged with v5a), rows_v1sub.jsonl (which gemma_v1 rows were retagged). Outputs in --out:
  v5_real_train.jsonl   v1sub, v5a labels, split train          v5_synth_train.jsonl  synthetic, v5a labels, split train, decontaminated
  v5_train.jsonl        both                                    v5_dev.jsonl          dev rows of both (model comparison, never eval)
  v1sub_rule16.jsonl    the SAME rows as v5_real_train, v3e labels moved to v16 by rule (label-source ablation)
  gemma_v1_rule16.jsonl the other gemma_v1 train rows (claude_synth dropped), v3e labels moved to v16 by rule
  build_report.md       counts, class spans, decontamination drops, rule changes
Decontamination (real, synthetic and rule16 rows alike): a row is dropped if it shares an 8-word sequence with any eval reply (clean, every split, and
the hand-written set) or contains an eval PHONE / EMAIL / ID value of 6+ characters with a digit or @.
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import itertools
import json
import re
from pathlib import Path

from frontend.common import short_forms
from shared.paths import EVAL_DATA
from tagger.experiments.two_level.schemes import fine_of, runs

NUMK = {"MONEY", "DATETIME", "MEASURE", "CARDINAL"}
JOIN_WORDS = {"se", "to", "से", "முதல்", "till", "upto"}
SHORT_STEMS = {"pls", "plz", "plzz", "asap", "msg", "govt", "approx", "acct", "accnt", "max", "min", "txn", "pvt", "ltd", "vs", "dept",
               "qty", "amt", "bal", "ref", "avl", "hrs", "mins", "tab", "inj", "syp", "cap", "opp", "stn", "rd", "hosp", "dt"}
NOT_SHORT = {"etc", "ok", "thanku", "gud", "thnx", "thanx", "btw", "ppl", "docs", "thru", "numbr", "num"}


def jl(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip(): yield json.loads(line)


def wr(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def slim(r):
    return {"id": r["id"], "source": r["source"], "pair": r["pair"], "split": r["split"], "tokens": r["tokens"], "tags": r["tags"], "langs": r["langs"]}


def rule16(tokens, tags, langs, change):
    """v3e tags -> v16 by rule (what a careful script can do without an LLM)"""
    t = [fine_of(x) for x in tags]; l = list(langs)
    for i, w in enumerate(tokens):
        core = w.strip(",;:!?()\"'")
        stem = core.rstrip(".").lower()
        nxt_num = i + 1 < len(tokens) and re.match(r"[#(]?\d", tokens[i + 1])
        if t[i] == "PLAIN" and l[i] == "en" and re.search(r"[A-Za-z]", core) and stem not in NOT_SHORT \
                and ("." in core.rstrip(".") or "/" in core or stem in SHORT_STEMS or (stem in ("no", "nos") and nxt_num and core.endswith("."))) \
                and short_forms.expand(tokens, i, "en"):
            t[i] = "SHORT"; change["PLAIN->SHORT"] += 1
        if re.fullmatch(r"\d+(\.\d+)?/\d+[.,]?", w) and t[i] == "RANGE": t[i] = "SCORE"; change["RANGE->SCORE (slash)"] += 1
        if re.fullmatch(r"[0-2]-[0-2]-[0-2][.,]?", w) and t[i] != "PLAIN": t[i] = "SCORE"; change["dose->SCORE"] += 1
    sp = runs(t, l)
    for a, b in itertools.pairwise(sp):                                   # NUM  joiner  NUM  -> one RANGE (v4a / eval definition)
        if a[2] in NUMK and b[2] in NUMK and b[0] == a[1] + 1 and tokens[a[1]].lower() in JOIN_WORDS and t[a[1]] == "PLAIN" \
                and a[1] - a[0] == 1:
            for k in range(a[0], b[1]): t[k] = "RANGE"; l[k] = b[3]
            change["word-joined -> RANGE"] += 1
    return t, l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--v1", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    L, O = Path(a.labels), Path(a.out); O.mkdir(parents=True, exist_ok=True)
    rep = ["# build_data report", ""]

    # eval text for decontamination
    ev_text, ev_facts = [], set()
    for f in [EVAL_DATA / "clean" / "final.jsonl", EVAL_DATA / "handwritten" / "final.jsonl"]:
        if not f.exists(): continue
        for r in jl(f):
            ev_text.append(r["text"].split())
            for fa in r.get("facts", []):
                s = fa.get("surface", "")
                if fa.get("cls") in ("PHONE", "EMAIL", "ID") and len(s) >= 6 and re.search(r"[\d@]", s): ev_facts.add(s)
    grams = {tuple(w[i:i + 8]) for w in ev_text for i in range(len(w) - 7)}

    def bad_status(r): return r.get("status") != "ok" or any(x is None for x in r["tags"]) or any(x is None for x in r["langs"])

    real = [r for f in sorted(glob.glob(str(L / "labels_v1sub*.jsonl"))) for r in jl(f)]
    synth = [r for f in sorted(glob.glob(str(L / "labels_synth*.jsonl"))) for r in jl(f)]
    def contaminated(w):
        if any(tuple(w[i:i + 8]) in grams for i in range(len(w) - 7)): return "8-gram overlap with eval"
        txt = " ".join(w)
        if any(s in txt for s in ev_facts): return "eval fact value"
        return None

    def clean(rs, drops):
        out = []
        for r in rs:
            why = "not ok" if bad_status(r) else contaminated(r["tokens"])
            if why: drops[why] += 1
            else: out.append(slim(r))
        return out

    drops_real, drops = collections.Counter(), collections.Counter()
    real_ok, synth_ok = clean(real, drops_real), clean(synth, drops)
    tr = lambda rs: [r for r in rs if r["split"] == "train"]
    dv = lambda rs: [r for r in rs if r["split"] == "dev"]
    wr(tr(real_ok), O / "v5_real_train.jsonl"); wr(tr(synth_ok), O / "v5_synth_train.jsonl")
    wr(tr(real_ok) + tr(synth_ok), O / "v5_train.jsonl"); wr(dv(real_ok) + dv(synth_ok), O / "v5_dev.jsonl")

    # rule relabel of gemma_v1 (same rows as v1sub, and the rest)
    sub_ids = {r["id"] for r in real_ok}
    change, same, rest = collections.Counter(), [], []
    for r in jl(a.v1):
        if r["source"].startswith("claude_synth") or r["split"] != "train": continue
        why = contaminated(r["tokens"])
        if why: change["dropped: " + why] += 1; continue
        t, l = rule16(r["tokens"], r["tags"], r["langs"], change)
        x = {"id": r["id"], "source": r["source"], "pair": r["pair"], "split": "train", "tokens": r["tokens"], "tags": t, "langs": l}
        (same if r["id"] in sub_ids else rest).append(x)
    wr(same, O / "v1sub_rule16.jsonl"); wr(rest, O / "gemma_v1_rule16.jsonl")

    def spans(rs): return collections.Counter(t for r in rs for s, e, t, _ in runs([fine_of(x) for x in r["tags"]], r["langs"]))
    rep += [f"real (v1sub) labelled {len(real)}, kept {len(real_ok)}; drops {dict(drops_real)}; synthetic labelled {len(synth)}, kept {len(synth_ok)}; drops {dict(drops)}",
            f"eval 8-grams {len(grams)}, eval fact values {len(ev_facts)}",
            (f"v5_real_train {len(tr(real_ok))}, v5_synth_train {len(tr(synth_ok))}, v5_dev {len(dv(real_ok)) + len(dv(synth_ok))}, "
            f"v1sub_rule16 {len(same)}, gemma_v1_rule16 {len(rest)}"), f"rule changes: {dict(change)}", "",
            "| class | real v5a | synth v5a | v1sub rule16 | gemma_v1 rule16 |", "|---|---|---|---|---|"]
    S = [spans(tr(real_ok)), spans(tr(synth_ok)), spans(same), spans(rest)]
    for c in sorted(set().union(*S), key=lambda c: -S[0][c]): rep.append(f"| {c} | " + " | ".join(str(s[c]) for s in S) + " |")
    rows_no_span = [sum(1 for r in rs if all(x == "PLAIN" for x in r["tags"])) / max(len(rs), 1) for rs in (tr(real_ok), tr(synth_ok))]
    rep.append(f"\nrows with no span: real {rows_no_span[0]:.1%}, synth {rows_no_span[1]:.1%}")
    (O / "build_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
