"""Gold v6 subclasses on eval validation, derived by code from the facts' / others' accepted readings (never trained on).

  python -m tagger.experiments.attr_v6.gold_attrs --items outputs/holy/v5_val_base/items.json --out outputs/tagger_v6/gold_attrs.json

Per item: v16 gold labels (gold 14-class moved to v16: score-shaped CARDINAL -> SCORE, as in goal-1 E0; ABBREVIATION stays, the
renderer treats TITLE/SHORT as it) and one attribute per word (None = no gold / default). Rules (F1, docs/components/tags_v6.md):
  ORDINAL.fem   hi-en ORDINAL others: the last word of every Devanagari reading ends in ी/ीं -> fem; all end in ा/ां/ाँ/े/ें/वां -> default;
                mixed -> no gold
  ID.as_number  ID / CARDINAL others whose surface has a letter and a 2+ digit run: every ASCII reading has a number word
                (teen / -ty / hundred / thousand) -> as_number; none has -> default; mixed -> no gold. Fact IDs -> default
  SCORE.by      score-shaped a/b: preferred reading has by / over / बाई -> by; for / out of / बटा / पर -> default
Output: {id: {"labels16": [...], "attrs": [attr|None per word], "gold": {"i:j": "LEAF.value"}}} + a counts table on stdout.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

SCORE_SHAPE = re.compile(r"^\(?\d+(?:\.\d+)?\s*[/:xX×-]\s*\d+(?:\.\d+)?(?:[/-]\d+)*\)?[,.;!?]?$")
NUMWORD = re.compile(r"\b(?:eleven|twelve|\w+teen|\w+ty|hundred|thousand|ten)\b", re.IGNORECASE)
FEM_END, MASC_END = ("ी", "ीं"), ("ा", "ां", "ाँ", "े", "ें", "वां", "वाँ")


def spans(labels):
    """[(i, j, TYPE)] from B-/I- word labels"""
    out = []
    for k, l in enumerate(labels):
        if "-" not in l: continue
        bio, rest = l.split("-", 1); t = rest.split(".")[0]
        if bio == "B" or not out or out[-1][1] != k or out[-1][2] != t: out.append([k, k + 1, t])
        else: out[-1][1] = k + 1
    return [tuple(x) for x in out]


def norm(s):
    return re.sub(r"[^\w@./:-]", "", s.lower())


def locate(words, surface, sp):
    """the gold span (i, j, T) whose words match the surface"""
    want = norm(surface.replace(" ", ""))
    for i, j, t in sp:
        if norm("".join(words[i:j])).strip(".,") == want.strip(".,") or want and want in norm("".join(words[i:j])):
            return i, j, t
    return None


def ordinal_attr(o, pair):
    if not pair.startswith("hi"): return None
    dev = [r.split()[-1] for r in o["readings"] if r and re.search(r"[ऀ-ॿ]", r)]
    if not dev: return None
    f = [w.endswith(FEM_END) for w in dev]; m = [w.endswith(MASC_END) for w in dev]
    if all(f): return "fem"
    if all(m): return "default"
    return None


def id_attr(o):
    s = o["surface"]
    if not (re.search(r"[A-Za-z]", s) and re.search(r"\d{2,}", s)): return None
    asc = [r for r in o["readings"] if r and r.isascii()]
    if not asc: return None
    has = [bool(NUMWORD.search(r)) for r in asc]
    return "as_number" if all(has) else "default" if not any(has) else None


def score_attr(o):
    pr = (o.get("preferred") or "").lower()
    if re.search(r"\bby\b|\bover\b|बाई", pr): return "by"
    if re.search(r"\bfor\b|out of|बटा|पर", pr): return "default"
    return None


def build(items):
    out, cnt = {}, collections.Counter()
    for it in items:
        words, lab = it["words"], list(it["gold_labels"])
        sp = spans(lab)
        for i, j, t in sp:                                         # score-shaped CARDINAL -> SCORE (E0 gold16)
            if t == "CARDINAL" and j - i == 1 and SCORE_SHAPE.match(words[i]) and re.search(r"[/:xX×]|\d-\d", words[i]):
                lab[i] = lab[i].replace("CARDINAL", "SCORE")
        sp = spans(lab); attrs = [None] * len(words); gold = {}
        for o in it["others"] + [dict(f, kind=f["cls"]) for f in it["facts"]]:
            k = o.get("kind")
            if k == "ORDINAL": a, leaf = ordinal_attr(o, it["pair"]), "ORDINAL"
            elif k in ("CARDINAL", "SCORE") and (m := re.search(r"\d+(?:\.\d+)?/\d+(?:\.\d+)?", o["surface"])):
                a, leaf = score_attr(o), "SCORE"; o = dict(o, surface=m.group(0))
            elif k in ("ID", "CARDINAL") and o in it["others"]:
                a, leaf = id_attr(o), "ID"
                if a is None and k == "CARDINAL": continue
            elif k == "ID": a, leaf = "default", "ID"
            else: continue
            if a is None: cnt[(leaf, "no gold")] += 1; continue
            loc = locate(words, o["surface"], sp)
            if loc is None: cnt[(leaf, "not located")] += 1; continue
            i, j, t = loc
            if leaf == "SCORE" and t != "SCORE": cnt[(leaf, "not SCORE-tagged")] += 1; continue
            gold[f"{i}:{j}"] = f"{t if leaf != 'ID' else t}.{a}"  # noqa: RUF034 - both arms equal, left as it was
            cnt[(leaf, a)] += 1
            if a != "default":
                for x in range(i, j): attrs[x] = a
        out[it["id"]] = {"labels16": lab, "attrs": attrs, "gold": gold}
    return out, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="outputs/holy/v5_val_base/items.json"); ap.add_argument("--out", default="outputs/tagger_v6/gold_attrs.json")
    a = ap.parse_args()
    with open(a.items, encoding="utf-8") as _fh1:
        its = json.load(_fh1)["items"]
    out, cnt = build(its)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as _fh:
        json.dump(out, _fh, ensure_ascii=False, sort_keys=True)
    print("| leaf | value | spans |\n|---|---|---|")
    for (leaf, v), n in sorted(cnt.items()): print(f"| {leaf} | {v} | {n} |")


if __name__ == "__main__":
    main()
