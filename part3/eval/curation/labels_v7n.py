"""labels_v7n: the v7 eval gold under the NAME convention #9 (NAME = any proper noun), as a new overlay next to labels_v7.

  python -m eval.curation.labels_v7n build NAMES_DIR     # NAMES_DIR holds {val,test,devr,hw}.{gemma,qwen}.jsonl (the NAME pass, final_v7/names_eval)

Per row the training-set merge rule (`dataset_generation/data/final_v7/name_merge.py`): a token becomes NAME only where Gemma and Qwen
both put it in a name and its stored tag is PLAIN; a token only one model calls a name (disputed) keeps its stored label; a fact token
keeps its class. labels_v7 stays unchanged (old runs stay comparable). Writes eval/data/labels_v7n/<set>.jsonl + stats.md + REVIEW.md.
"""
from __future__ import annotations

import argparse
import collections
import re

from dataset_generation.data.final_v7.name_merge import merge_row, read_answers
from shared import jsonl
from shared import tags_v7 as T
from shared.paths import FRONTEND_DATA, LABELS_V7, LABELS_V7N

from .labels_v7 import SETS

PUNCT = ".,!?;:()\"'[]{}"
FACT_LEAVES = {"MONEY", "DATETIME", "PHONE", "ID", "EMAIL", "RANGE"}


def strip(w):
    return w.strip(PUNCT)


def word_sets():
    with open(FRONTEND_DATA / "en_words.txt", encoding="utf-8") as opened:
        en = {w.strip().lower() for w in opened if w.strip() and not w.startswith("#")}
    fw = set()
    with open(FRONTEND_DATA / "function_words.tsv", encoding="utf-8") as handle:
        for line in handle:
            if line.strip() and not line.startswith("#"): fw.add(line.split("\t")[0].strip().lower())
    return en, fw


def apply(row, g, q):
    new, outcome = merge_row(row, g, q)
    new = {k: v for k, v in new.items() if k != "name_merge"}
    # merge_row also stores the NAME span edges; recompute the BIO strings from the spans (same function as the base labelling)
    new["labels_v7"] = T.row_labels(new)
    return new, outcome


def build(names_dir):
    en, fw = word_sets()
    LABELS_V7N.mkdir(parents=True, exist_ok=True)
    stats, review = ["# labels_v7n: counts (written by `python -m eval.curation.labels_v7n build`)", ""], ["# labels_v7n review: rows a human should look at", "",
        "NAME convention #9 applied with the name_merge rule. Two kinds of row below; the labels are not changed by this list.", ""]
    total_new = collections.Counter()
    for name, (path, _split) in SETS.items():
        facts = {r["id"]: r.get("facts") or [] for r in jsonl.read(path)}
        G, Q = read_answers(str(names_dir), name, "gemma"), read_answers(str(names_dir), name, "qwen")
        cnt, forms, overlap, common, adjacent = collections.Counter(), collections.Counter(), [], [], []
        out, n_new, n_disp = [], 0, 0
        for row in jsonl.read(LABELS_V7 / f"{name}.jsonl"):
            new, outcome = apply(row, G.get(row["id"]), Q.get(row["id"]))
            cnt[outcome] += 1
            out.append(new)
            added = [k for k, (a, b) in enumerate(zip(row["tags"], new["tags"])) if a != b]
            g, q = G.get(row["id"]), Q.get(row["id"])
            if g is not None and q is not None:
                one = {k for i, j in g for k in range(i, j)} ^ {k for i, j in q for k in range(i, j)}
                n_disp += sum(1 for k in one if row["tags"][k] == "PLAIN")
            n_new += len(added)
            for k in added:
                w = strip(new["tokens"][k]); forms[w] += 1
                if w.lower() in en or w.lower() in fw:
                    common.append((row["id"], k, w, "function word" if w.lower() in fw else "en_words", new["tokens"]))
            for k in added:
                w = strip(new["tokens"][k])
                for f in facts[row["id"]]:
                    surf = f.get("surface") or ""
                    if w and w.lower() in re.split(r"[\s,.\-/:()]+", surf.lower()) or (w and w.lower() in surf.lower() and len(w) > 3):
                        overlap.append((row["id"], k, w, f["cls"], surf, new["tokens"])); break
        for row, new in zip(jsonl.read(LABELS_V7 / f"{name}.jsonl"), out):
            for k, (a, b) in enumerate(zip(row["tags"], new["tags"])):
                if a == b: continue
                for sp in new["spans"]:
                    if sp["leaf"] in FACT_LEAVES and (sp["j"] == k or sp["i"] == k + 1):
                        adjacent.append((row["id"], k, strip(new["tokens"][k]), sp["leaf"], " ".join(new["tokens"][sp["i"]:sp["j"]]), new["tokens"]))
        jsonl.write(LABELS_V7N / f"{name}.jsonl", out)
        stats += [f"## {name}: {len(out)} rows", "", f"- tokens that became NAME: {n_new} (in {cnt['added'] + cnt['disputed']} rows)",
                  f"- disputed tokens (one model only, stored label kept): {n_disp}", "- rows by outcome: " + ", ".join(f"{k} {v}" for k, v in cnt.most_common()), "",
                  "top new NAME forms: " + ", ".join(f"{w} ({n})" for w, n in forms.most_common(60)), ""]
        total_new += forms
        review += [f"## {name}", "", f"### new NAME overlapping a fact surface ({len(overlap)})", ""]
        review += [f"- `{i}` tok {k} `{w}` in {c} fact `{s}`: {' '.join(t)}" for i, k, w, c, s, t in overlap] or ["- none"]
        review += ["", f"### new NAME right next to a fact span ({len(adjacent)}; check the span edge, e.g. `Dolo 650`)", ""]
        review += [f"- `{i}` tok {k} `{w}` next to {c} `{s}`: {' '.join(t)}" for i, k, w, c, s, t in adjacent] or ["- none"]
        review += ["", f"### new NAME on a common word ({len(common)})", ""]
        review += [f"- `{i}` tok {k} `{w}` ({why}): {' '.join(t)}" for i, k, w, why, t in common] or ["- none"]
        review.append("")
        print(f"{name}: new NAME tokens {n_new}, disputed {n_disp}, fact-overlap {len(overlap)}, fact-adjacent {len(adjacent)}, common-word {len(common)}")
    (LABELS_V7N / "stats.md").write_text("\n".join(stats) + "\n", encoding="utf-8")
    (LABELS_V7N / "REVIEW.md").write_text("\n".join(review) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"]); ap.add_argument("names_dir")
    a = ap.parse_args()
    build(a.names_dir)
