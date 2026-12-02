"""R2: do the words the questionnaire compiler learns (its recogniser tables) recover the rulebook's hand cue lists,
and which spellings do they add?

    python -m eval.experiments.questionnaire.rulebook_cues --packs eval/experiments/questionnaire/packs/*.json

A learned word's role comes from its position in a recogniser: after the hour -> clock_word (or am/pm when it carries
ap); before the amount -> currency_head; after the amount -> scale (when it carries a scale) or currency_tail. A hand cue
key covers a word when one of its fragments (any language, as the engine joins them) full-matches it. For uncovered
words: train-corpus frequency of the forms that contain them.
"""
from __future__ import annotations

import argparse
import collections
import json
import re

from shared.paths import OUTPUTS

ROLE_KEY = {"clock_word": "clock_word", "currency_head": "currency_head", "currency_tail": "currency_tail"}


def roles(pack):
    """(family, role, word) for every learned table word, with its answer count."""
    out = collections.Counter()
    for fam, f in pack["families"].items():
        tables = {cid: {e["surface"]: e for e in es} for cid, es in f["tables"].items()}
        for r in f["recognisers"]:
            gs = r["groups"]
            slots = [i for i, g in enumerate(gs) if "slot" in g]
            for i, g in enumerate(gs):
                if "slot" in g or g["kind"] != "word":
                    continue
                pos = "head" if i < slots[0] else ("tail" if i > slots[-1] else "mid")
                for w, e in tables[g["table"]].items():
                    v = e["values"]
                    if fam == "time":
                        role = "ampm" if "ap" in v else ("clock_word" if pos == "tail" else "time_" + pos)
                    else:
                        role = ("scale" if "scale" in v else "currency_tail") if pos == "tail" else (
                            "currency_head" if pos == "head" else "amount_mid")
                    out[(fam, role, w)] = max(out[(fam, role, w)], len(e["answers"]))
    return out


def hand_cues():
    from frontend.common.reading.rulebook.loader import build
    rb = build()
    cues = collections.defaultdict(list)
    for L in rb["languages"]:
        for k, frags in L["cues"].items():
            cues[k] += frags
    return cues


def covered(word, frags):
    return any(re.fullmatch(f, word, re.IGNORECASE) for f in frags)


def corpus_counts(pair, family):
    c = collections.Counter()
    with open(OUTPUTS / "questionnaire" / "corpus_surfaces.jsonl", encoding="utf-8") as _fh:
        for line in _fh:
            r = json.loads(line)
            if (r["pair"], r["family"]) == (pair, family):
                for w in re.findall(r"[^\W\d_][\wऀ-ॿ஀-௿]*", r["surface"].lower()):
                    c[w] += r["count"]
    return c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--packs", nargs="+", required=True)
    a = p.parse_args()
    cues = hand_cues()
    scale_frags = ["lakhs?", "lacs?", "lacks?", "l", "crores?", "cr\\.?", "k", "thousand", "mn", "millions?", "bn",
                   "billions?", "m", "b"]              # the scale words of common/MONEY.star amount.rupees
    for path in a.packs:
        with open(path, encoding="utf-8") as _fh:
            pk = json.load(_fh)
        pair = pk["meta"]["pair"]
        learned = roles(pk)
        print(f"\n## {path.split('/')[-1]}  ({pair})")
        for fam in ("time", "amount"):
            cc = corpus_counts(pair, fam)
            by_role = collections.defaultdict(list)
            for (f, role, w), n in learned.items():
                if f == fam:
                    by_role[role].append((w, n))
            for role, ws in sorted(by_role.items()):
                frags = scale_frags if role == "scale" else cues.get(ROLE_KEY.get(role, ""), [])
                if not frags and role not in ("scale",):
                    print(f"  {fam:6s} {role:14s} (no hand cue key) {sorted(w for w, _ in ws)}")
                    continue
                cov = [w for w, _ in ws if covered(w, frags)]
                new = sorted(((w, n, cc.get(w, 0)) for w, n in ws if not covered(w, frags)), key=lambda x: -x[2])
                print(f"  {fam:6s} {role:14s} learned {len(ws):3d}  already in hand cues {len(cov):3d}  new {len(new):3d}: "
                      + ", ".join(f"{w}({n} ans, {c} corpus)" for w, n, c in new[:14]))


if __name__ == "__main__":
    main()
