"""How the tagger fails on the spans it is unsure about, from its saved output (no model run).

    python modes.py <corpus.jsonl.gz> <tagged_heldout.jsonl>

Per gold span: sure = the lowest word confidence in the span >= 0.98. Outcome of the tagger on the span:
exact / right type, wrong edges / part read as plain words / all read as plain words / one wrong type / mixed types.
Also: is the doubt about the TYPE, or about the label inside the type (reading language, B- or I-)?
"""
import collections
import gzip
import json
import sys

CORPUS, TAGGED = sys.argv[1:3]
TAU = 0.98
typ = lambda l: l[2:].split(".")[0] if l[1:2] == "-" else "PLAIN"
tagged = {}
with open(TAGGED, encoding="utf-8") as _fh1:
    for l in _fh1:
        r = json.loads(l); tagged[r["id"]] = r


def spans(r):
    out, i, T, G = [], 0, r["tags"], r["langs"]
    while i < len(T):
        j = i + 1
        while j < len(T) and T[j] == T[i] and G[j] == G[i]: j += 1
        if T[i] != "PLAIN": out.append((i, j, T[i]))
        i = j
    return out


C = collections.Counter(); conf_pairs = collections.Counter(); doubt = collections.Counter(); by = collections.defaultdict(collections.Counter)
with gzip.open(CORPUS, "rt", encoding="utf-8") as _fh:
    for l in _fh:
        r = json.loads(l)
        if r["id"] not in tagged or not all(r["mask"]) or not 2 <= len(r["tokens"]) <= 120: continue
        tg = tagged[r["id"]]
        if len(tg["labels"]) != len(r["tokens"]): continue
        for a, b, T in spans(r):
            lab = tg["labels"][a:b]; ty = [typ(x) for x in lab]
            nxt = tg["labels"][b] if b < len(lab) + a and b < len(tg["labels"]) else "O"
            prv_same = a > 0 and typ(tg["labels"][a - 1]) == T and lab[0][:2] == "I-"
            sure = min(tg["conf"][a:b]) >= TAU
            if all(x == T for x in ty):
                ok_edges = lab[0][:2] == "B-" and all(x[:2] == "I-" for x in lab[1:]) and not (nxt[:2] == "I-" and typ(nxt) == T)
                mode = "exact" if ok_edges else "right type, wrong edges"
            elif all(x == "PLAIN" for x in ty): mode = "all read as plain words"
            elif set(ty) <= {T, "PLAIN"}: mode = "part read as plain words"
            elif len(set(ty)) == 1: mode = "one wrong type"; conf_pairs[("sure" if sure else "unsure", T, ty[0])] += 1
            else: mode = "mixed types"
            g = "sure" if sure else "unsure"
            C[g, mode] += 1; C[g, "n"] += 1; by[g, "type", T][mode != "exact"] += 1; by[g, "source", r["source"]][mode != "exact"] += 1
            by[g, "words", min(b - a, 4)][mode != "exact"] += 1; by[g, "split", r["split"]][mode != "exact"] += 1
            if not sure:
                # the least sure word: how much of its probability sits on its best TYPE (summed over language and B-/I-)?
                k = min(range(a, b), key=lambda i: tg["conf"][i]); ptype = tg["top"][k][0][1]
                doubt["type is clear (best type >= 0.98), label inside it is not" if ptype >= TAU else
                      "type itself in doubt (best type 0.9-0.98)" if ptype >= 0.9 else "type itself in doubt (best type < 0.9)", mode == "exact"] += 1
for g in ("sure", "unsure"):
    n = C[g, "n"]; print(f"\n{g}: {n} spans")
    for m in ("exact", "right type, wrong edges", "part read as plain words", "all read as plain words", "one wrong type", "mixed types"):
        print(f"  {m:28s} {C[g, m]:6d}  {100 * C[g, m] / n:5.1f}%")
print("\nunsure spans: where the doubt is (spans, of which exact)")
for k in sorted({k for k, _ in doubt}):
    n = doubt[k, True] + doubt[k, False]; print(f"  {k:62s} {n:5d}  exact {100 * doubt[k, True] / n:5.1f}%")
print("\nwrong-type confusions, gold -> tagger")
for (g, T, p), n in conf_pairs.most_common(24): print(f"  {g:6s} {T:13s} -> {p:13s} {n}")
for dim in ("type", "source", "words", "split"):
    print(f"\nunsure spans by {dim}: n, % not exact   (sure spans: n, % not exact)")
    keys = sorted({k[2] for k in by if k[1] == dim}, key=str)
    for k in keys:
        u, s = by["unsure", dim, k], by["sure", dim, k]
        nu, ns = sum(u.values()), sum(s.values())
        print(f"  {k!s:16s} {nu:5d} {100 * u[True] / max(nu, 1):5.1f}%   ({ns:5d} {100 * s[True] / max(ns, 1):5.1f}%)   share unsure {100 * nu / max(nu + ns, 1):4.1f}%")
