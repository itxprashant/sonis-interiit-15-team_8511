"""Tagger problems on validation: every fact the final system reads right with the gold tags (spans@decode) but wrong with
the tagger's tags (spans@e2e), with the tagger's labels next to the gold labels on the fact's words, sorted into kinds.

    python -m eval.experiments.questionnaire.tagger_misses --decode decode.jsonl --e2e e2e.jsonl \
        --labels outputs/questionnaire/hita_gaps/val_mind_labels_tagger.json [--out misses.jsonl]

``decode.jsonl`` / ``e2e.jsonl`` are ``hi_ta_decode --out`` files of the same set and split (``--set devr --split all``:
dev-R, with ``--v7 eval/data/labels_v7/devr.jsonl``) (same rows, facts in the same order).
Also prints, over every validation fact (cost or not), how often the tagger's span on the fact's words differs from the
gold span in each way, so a kind that rarely costs a fact still shows. Two golds: the eval's fact spans (``gold_labels``,
what is scored) and, with ``--v7``, the v7 relabel of the set (``eval/data/labels_v7/{val,devr}.jsonl``, the conventions the
final tagger was trained on). A lost fact where the tagger agrees with the v7 labels is a convention the renderer or the
eval does not share, not a tagger error. Never run on ``test``.

Kinds (a fact can have several; the first in this order is its main kind):
    missed      no tagger span on any word of the fact (all plain)
    short       a tagger span on part of the reference span only (a word of it left plain)
    split       more tagger spans over the fact's words than gold spans (the gold splits a fact where its language
                changes: 08:10PM बजे)
    merged      the tagger span runs on into another fact or a name
    long        the tagger span runs on into other words (plain, or tagged in the eval set without being a fact: the
                रुपए of 2,018 रुपए, the din of 4-5 din, which is often right)
    class       one tagger span over exactly the fact's words, another class
    language    same words and class, another reading language
    attr        same span, with an attribute (fem, by, as_number ...)
    context     the fact's span agrees, a label within two words of it differs
    same        the labels agree (the difference is transliteration or the planner)
"""
from __future__ import annotations

import argparse
import collections
import json

from shared.paths import EVAL_DATA

KINDS = ("missed", "short", "split", "merged", "long", "class", "language", "attr", "context", "same")


def spans(labels):
    """[(i, j, cls, lang)] from B-/I- labels (an I- that does not continue its neighbour starts a span)"""
    out = []
    for k, l in enumerate(labels):
        l = l.split("~")[0]
        if "-" not in l:
            continue
        bio, _, rest = l.partition("-")
        cls, _, lang = rest.partition(".")
        if bio == "I" and out and out[-1][1] == k and out[-1][2:] == (cls, lang):
            out[-1] = (out[-1][0], k + 1, cls, lang)
        else:
            out.append((k, k + 1, cls, lang))
    return out


def fact_words(row, fact):
    """the word numbers of a fact (or name) surface: its first occurrence, as eval.runner.data.gold_labels finds it"""
    from eval.runner.data import _word_spans
    text, words = row["text"], row["text"].split()
    at = text.find(fact["surface"])
    if at < 0:
        return []
    return [i for i, (a, b) in enumerate(_word_spans(text, words)) if a < at + len(fact["surface"]) and b > at]


def owned(row, but):
    """word numbers of the row's facts and names other than ``but``"""
    return {i for x in row["facts"] + row["names"] if x is not but for i in fact_words(row, x)}


def v7_labels(path):
    """id -> labels in the runtime form (B-MONEY.hi, HI) from the v7 relabel (spans + per-word languages)"""
    out = {}
    with open(path, encoding="utf-8") as _fh:
        for l in _fh:
            x = json.loads(l)
            lab = [g.upper() for g in x["langs"]]
            for s in x["spans"]:
                for k in range(s["i"], s["j"]):
                    lab[k] = f"{'B' if k == s['i'] else 'I'}-{s['leaf']}.{x['langs'][s['i']]}"
            out[x["id"]] = lab
    return out


def agrees(ks):
    return ks[0] in ("same", "context", "attr")


def kinds(F, G, M, attrs, others=frozenset()):
    """the kinds of disagreement between gold labels G and tagger labels M on the fact's words F (``others``: the words of
    the row's other facts and names)"""
    if not F:
        return ["same"]
    a, b = F[0], F[-1] + 1
    gs = [s for s in spans(G) if s[0] < b and s[1] > a]
    ms = [s for s in spans(M) if s[0] < b and s[1] > a]
    out = []
    if not ms:
        return ["missed"]
    covered = {k for s in ms for k in range(s[0], s[1])}
    need = {k for s in gs for k in range(s[0], s[1])} or set(F)    # the reference's own span (v7 may leave out raat of raat 10 baje)
    if any(k not in covered for k in need):
        out.append("short")
    if len(ms) > max(1, len(gs)):
        out.append("split")
    g_lo, g_hi = min([s[0] for s in gs] + [a]), max([s[1] for s in gs] + [b])
    extra = {k for s in ms for k in range(s[0], s[1]) if k < g_lo or k >= g_hi}
    if extra & (set(others) - set(F)):
        out.append("merged")
    elif extra:
        out.append("long")
    gcls = {s[2] for s in gs}
    glang = {s[3] for s in gs}
    if any(s[2] not in gcls for s in ms):
        out.append("class")
    if any(s[3] not in glang for s in ms) and not out:
        out.append("language")
    if any(attrs[k] for k in F) and not out:
        out.append("attr")
    if not out:
        lo, hi = max(0, a - 2), min(len(G), b + 2)
        out.append("context" if [x.split("~")[0] for x in M[lo:hi]] != G[lo:hi] else "same")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decode", required=True)
    p.add_argument("--e2e", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--set", default="clean", choices=("clean", "devr"))
    p.add_argument("--split", default="validation", choices=("validation", "tune", "hold", "all"))
    p.add_argument("--out", default=None)
    p.add_argument("--v7", default=None, help="eval/data/labels_v7/val.jsonl: also compare with the tagger's own conventions")
    a = p.parse_args()
    from eval.runner.data import gold_labels
    from frontend.planner import render
    from frontend.renderer.render import detag
    with open(EVAL_DATA / a.set / "final.jsonl", encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh if l.strip()]
    rows = {r["id"]: r for r in rows if a.split == "all" and a.set == "devr" or r["split"] == a.split}
    with open(a.labels, encoding="utf-8") as _fh:
        T = json.load(_fh)
    with open(a.decode, encoding="utf-8") as _fh:
        dec = [json.loads(l) for l in _fh]
    with open(a.e2e, encoding="utf-8") as _fh:
        e2e = [json.loads(l) for l in _fh]
    assert len(dec) == len(e2e) and all(x["id"] == y["id"] and x["surface"] == y["surface"] for x, y in zip(dec, e2e))
    seen = collections.Counter()
    every = collections.defaultdict(collections.Counter)           # (pair, cls) -> kind -> facts (all facts)
    cost = collections.defaultdict(collections.Counter)            # (pair, cls) -> kind -> facts lost
    gained = collections.Counter()
    V = v7_labels(a.v7) if a.v7 else {}
    every7 = collections.defaultdict(collections.Counter)          # (pair, cls) -> kind against the v7 labels
    own = collections.Counter()                                    # (pair, breaks v7?) -> facts lost
    out = []
    for d, e in zip(dec, e2e):
        r = rows[d["id"]]
        k = seen[d["id"]]
        seen[d["id"]] += 1
        f = r["facts"][k]
        G = gold_labels(r)
        L = T["labels"][r["id"]]
        AT = (T.get("attrs") or {}).get(r["id"]) or [None] * len(L)
        M = [f"{l}~{x}" if x and "-" in l else l for l, x in zip(L, AT)]
        F = fact_words(r, f)
        ks = kinds(F, G, M, AT, owned(r, f))
        every[(r["pair"], f["cls"])][ks[0]] += 1
        every[(r["pair"], f["cls"])]["n"] += 1
        k7 = None
        if r["id"] in V and len(V[r["id"]]) == len(M):
            k7 = kinds(F, V[r["id"]], M, AT, owned(r, f))
            every7[(r["pair"], f["cls"])][k7[0]] += 1
            every7[(r["pair"], f["cls"])]["n"] += 1
        if e["ok"] and not d["ok"]:
            gained[r["pair"]] += 1
        if not (d["ok"] and not e["ok"]):
            continue
        cost[(r["pair"], f["cls"])][ks[0]] += 1
        if k7 is not None:
            own[(r["pair"], not agrees(k7))] += 1
        tr = {}
        try:
            detag(render(r["text"], M, r["pair"], trace=tr, attr_p=(T.get("attr_p") or {}).get(r["id"])))
        except Exception:  # noqa: BLE001, S110 - broad catch kept as in the run; error ignored as in the run
            pass
        lo, hi = (F[0], F[-1] + 1) if F else (0, 0)
        said = [{"words": " ".join(r["text"].split()[x["i"]:x["j"]]), "leaf": x["leaf"], "lang": x["lang"], "link": x.get("link"),
                     "text": x.get("text")} for x in tr.get("rendered", []) if x["i"] < hi and x["j"] > lo]
        w0, w1 = max(0, lo - 2), min(len(G), hi + 2)
        words = r["text"].split()
        out.append({"id": r["id"], "pair": r["pair"], "cls": f["cls"], "surface": f["surface"], "kinds": ks, "v7_kinds": k7,
                        "window": [(words[i], G[i], M[i]) + ((V[r["id"]][i],) if k7 else ()) for i in range(w0, w1)],
                        "said": said,
                        "preferred": f.get("preferred"), "readings": f.get("readings", [])[:4], "planned": bool(tr.get("plan"))})
    print("facts lost end to end (right with gold tags, wrong with the tagger's), by main kind:")
    for pair in ("hi-en", "ta-en"):
        tot = collections.Counter()
        for (p_, cls), c in sorted(cost.items()):
            if p_ == pair:
                tot.update(c)
                print(f"  {pair} {cls:9s} {sum(c.values()):3d}  " + "  ".join(f"{k} {c[k]}" for k in KINDS if c[k]))
        print(f"  {pair} ALL       {sum(tot.values()):3d}  " + "  ".join(f"{k} {tot[k]}" for k in KINDS if tot[k])
              + f"   (and {gained[pair]} facts right only with the tagger's tags)")
        if V:
            print(f"  {pair}           of these, the tagger breaks its own v7 labels on {own[(pair, True)]}, "
                  f"follows them on {own[(pair, False)]}")
    print("\nevery fact: the tagger's span on its words against the gold span (main kind), all / lost:")
    for pair in ("hi-en", "ta-en"):
        for (p_, cls), c in sorted(every.items()):
            if p_ != pair:
                continue
            n = c["n"]
            print(f"  {pair} {cls:9s} n={n:4d}  agree {100 * (c['same'] + c['context'] + c['attr']) / n:5.1f}%  " +
                  "  ".join(f"{k} {c[k]}/{cost[(p_, cls)][k]}" for k in KINDS[:7] if c[k]))
    if V:
        print("\nevery fact against the v7 labels (the tagger's own conventions), main kind:")
        for pair in ("hi-en", "ta-en"):
            for (p_, cls), c in sorted(every7.items()):
                if p_ == pair:
                    n = c["n"]
                    print(f"  {pair} {cls:9s} n={n:4d}  agree {100 * (c['same'] + c['context'] + c['attr']) / n:5.1f}%  " +
                          "  ".join(f"{k} {c[k]}" for k in KINDS[:7] if c[k]))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)


if __name__ == "__main__":
    main()
