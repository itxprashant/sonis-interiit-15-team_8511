"""Telugu round 2 -> rulebook: Telugu words the approved answers to proposed written forms use as clock, currency or
scale words go into the rulebook's tables; readers are recompiled from rounds 1 + 2.

    python -m eval.experiments.questionnaire.telugu_round2_apply --models sarvam,gemma4_e4b,qwen27b [--write]

An answer to a proposed form is approved when it passes the checks and agrees with 2 of its 3 samples; a form counts when
>= 2 models' approved answers agree on its meaning. A Telugu-script word in such a form gets a role from that meaning:
time -> a clock word (native_cue_words.tsv, kind time); amount with a scale the digits do not carry -> a scale word
(scale_words.tsv, rewrite to lakh / crore / k); otherwise -> a currency word (native_cue_words.tsv, kind currency).
Gate: words already in the tables are skipped; a word needs >= 2 forms.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from eval.experiments.questionnaire.answers import BASE, check
from eval.experiments.questionnaire.telugu import (
    ROUND2,
    ROUND3,
    ROUND4,
    norm,
    te_answers,
)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "frontend" / "data"
TE_WORD = re.compile(r"[ఀ-౿]+")
REWRITE = {"lakh": "lakh", "crore": "crore", "thousand": "k"}


def approved_round2(models, run):
    qs = {q["item"]: q for path in (ROUND2, ROUND3, ROUND4) if path.exists()
          for q in (json.loads(l) for l in open(path, encoding="utf-8"))}  # noqa: SIM115 - handle kept open or lazy (frozen study)
    per = collections.defaultdict(dict)
    for m in models:
        g, s = te_answers(run, m) if False else (None, None)
        g, s = {}, collections.defaultdict(list)
        with open(f"{run}/{m}/answers.jsonl", encoding="utf-8") as _fh:
            for line in _fh:
                x = json.loads(line)
                if x["key"].startswith(("te2|", "te3|", "te4|")):
                    if x["key"].endswith("|s"):
                        s[x["key"][:-2]] = x["texts"]
                    else:
                        g[x["key"]] = x["texts"][0]
        for key, text in g.items():
            item = key.split("|")[2]
            q = qs[item]
            c = check(q["family"], "te", q["surface"], text)
            ss = [check(q["family"], "te", q["surface"], t)["spoken"] for t in s.get(key, [])]
            sc = sum(bool(x) and norm(x) == norm(c["spoken"] or "") for x in ss) / len(ss) if ss else 0
            if all(c[k] for k in BASE + ("aligned", "script_ok")) and sc >= 2 / 3:
                per[item][m] = c
    return qs, per


def table_words(name, col="word"):
    return {l.split("\t")[0] for l in open(DATA / f"{name}.tsv", encoding="utf-8") if l.strip() and not l.startswith("#")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="outputs/questionnaire/answers")
    p.add_argument("--models", required=True)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    qs, per = approved_round2(a.models.split(","), a.run)
    known = table_words("native_cue_words") | table_words("scale_words")
    from eval.experiments.questionnaire.telugu_rules import sheet_answers
    cur_stem = (sheet_answers(a.models.split(","), a.run).get("currency_major", (None,))[0] or "")[:3]
    roles = collections.defaultdict(collections.Counter)
    n_forms = 0
    for item, ms in per.items():
        q = qs[item]
        if q["fmt"] != "I4" or len(ms) < 2:
            continue
        mean = collections.Counter(json.dumps({k: str(v) for k, v in c["meaning"].items()}, sort_keys=True)
                                   for c in ms.values())
        top, n = mean.most_common(1)[0]
        if n < 2:
            continue
        n_forms += 1
        m = json.loads(top)
        digits_scaled = bool(re.search(r"\d\s*(?:k|l|lakh|lac|cr|crore)", q["surface"].lower()))
        # a scale multiplies the number it stands next to: only the word right after the digits can be a scale word
        # (round 3: real text puts content words after the amount, 5 <scale> <noun>; the noun is not a scale)
        nxt = re.search(r"\d[\d,.]*\s*([ఀ-౿]+)", q["surface"])
        scaled = m.get("scale") not in (None, "None") and not digits_scaled
        for w in TE_WORD.findall(q["surface"]):
            if w in known:
                continue
            if q["family"] == "time":
                roles[w]["time"] += 1
            elif scaled and nxt and w == nxt.group(1):
                roles[w]["scale:" + m["scale"]] += 1
            elif q["item"].startswith("te4."):
                # round 4: a currency word must share the stem of the agreed rupee word and the agreed meaning must
                # carry a currency (an inflected form: రూపాయల, రూపాయలను); any other word gets no role
                if cur_stem and w.startswith(cur_stem) and m.get("cur") not in (None, "None"):
                    roles[w]["currency"] += 1
            elif not scaled:
                roles[w]["currency"] += 1
    adds = {w: c.most_common(1)[0] for w, c in roles.items() if c.most_common(1)[0][1] >= 2}
    print(f"approved forms with agreed meanings: {n_forms}; candidate words {dict(roles)}")
    print("additions (>= 2 forms):", adds)
    if a.write and adds:
        nc = DATA / "native_cue_words.tsv"
        s = nc.read_text(encoding="utf-8")
        rows = [f"{w}\t{role}" for w, (role, n) in sorted(adds.items(), key=lambda kv: -len(kv[0]))
                if role in ("time", "currency")]
        if rows:
            s = s.rstrip("\n") + "\n" + "\n".join(rows) + "\n"
            nc.write_text(s, encoding="utf-8")
        sw = DATA / "scale_words.tsv"
        s = sw.read_text(encoding="utf-8")
        mult = {"lakh": 100000, "crore": 10000000, "thousand": 1000}
        srows = [f"{w}\t{mult[role[6:]]}\t1\t1\t{REWRITE[role[6:]]}" for w, (role, n) in adds.items()
                 if role.startswith("scale:") and role[6:] in mult]
        if srows:
            sw.write_text(s.rstrip("\n") + "\n" + "\n".join(srows) + "\n", encoding="utf-8")
        print("wrote", len(rows), "native cue rows,", len(srows), "scale rows")


if __name__ == "__main__":
    main()
