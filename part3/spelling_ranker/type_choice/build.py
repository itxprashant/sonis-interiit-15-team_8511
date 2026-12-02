"""Type-choice decisions for the ranker: one span, several readings from the rules, the labelled type's reading is the answer.

    python build.py top3  <corpus.jsonl.gz> <tagged.jsonl> <out.jsonl> <table.json>    # held-out rows: the tagger's real doubt
    python build.py table <corpus.jsonl.gz> <table.json>   <out.jsonl> <split> [procs]  # training rows: types drawn from the table

A region is a run of words where the labels or the tagger have a span (names alone are skipped: they go to transliteration).
top3 keeps regions where the tagger is unsure (lowest word confidence < TAU, or its labels differ from the corpus labels).
Candidates: the corpus labels ("gold"), the tagger's labels ("tagger"), and the whole region as one span of each of the
tagger's top 3 types ("as:TYPE"). Readings with a digit left are dropped, equal readings merged, >= 2 must remain.
Row: {id, source, split, pair, tokens, start, end, left, right, cands: [{reading, via}], answer, conf, reach}
(left/right: the spoken reply around the region; reach: the answer is also produced by a candidate available at run time).
"""
import collections
import gzip
import json
import multiprocessing as mp
import random
import re
import sys

from frontend.common.reading.pipeline import detag, render

TAU, DIGIT, SKIP = 0.98, re.compile(r"[0-9]"), {"NAME", "PLAIN"}


def typ(l): return l[2:].split(".")[0] if l[1:2] == "-" else "PLAIN"
def lang(l): return l.split(".")[-1] if l[1:2] == "-" else l.lower()


def gold_labels(tags, langs):
    out = []
    for i, (t, g) in enumerate(zip(tags, langs)):
        if t == "PLAIN": out.append(g.upper()); continue
        out.append(("I" if i and tags[i - 1] == t and langs[i - 1] == g else "B") + f"-{t}.{g}")
    return out


def as_type(G, a, b, T):
    L = list(G)
    for k in range(a, b): L[k] = lang(G[k]).upper() if T == "PLAIN" else f"{'B' if k == a else 'I'}-{T}.{lang(G[k])}"
    return L


def read(text, labels, pair):
    try: return detag(render(text, labels, pair)).split()
    except Exception: return None  # noqa: BLE001 - a failing item is recorded, the run goes on


def decide(r, G, a, b, variants):
    """variants: [(via, labels for the whole reply)], the first is gold -> row or a reason string"""
    text = " ".join(r["tokens"]); outs = []
    for via, L in variants:
        o = read(text, L, r["pair"])
        if o is not None: outs.append((via, o))
    if not outs or outs[0][0] != "gold": return "gold does not render"
    gold = outs[0][1]; others = [o for _, o in outs[1:] if o != gold]
    if not others: return "one reading"
    p = min(next((i for i, (x, y) in enumerate(zip(gold, o)) if x != y), min(len(gold), len(o))) for o in others)
    s = min(next((i for i, (x, y) in enumerate(zip(gold[::-1], o[::-1])) if x != y), min(len(gold), len(o))) for o in others)
    s = min([s, len(gold) - p] + [len(o) - p for o in others])
    cut = lambda o: " ".join(o[p:len(o) - s])
    g = cut(gold)
    if not g or DIGIT.search(g): return "gold reading not clean"
    by = collections.OrderedDict(); by[g] = ["gold"]
    for via, o in outs[1:]:
        c = cut(o)
        if c and not DIGIT.search(c): by.setdefault(c, []).append(via)
    if len(by) < 2: return "one reading"
    return {"id": r["id"], "source": r["source"], "split": r["split"], "pair": r["pair"], "tokens": r["tokens"], "start": a, "end": b,
                "left": gold[:p], "right": gold[len(gold) - s:], "cands": [{"reading": c, "via": v} for c, v in by.items()], "answer": 0,
                "gold_types": sorted({typ(l) for l in G[a:b]} - {"PLAIN"}), "reach": len(by[g]) > 1}


def inside(G, P, i):
    """a span word that is not a name (names are boundaries: they go to transliteration)"""
    return typ(G[i]) not in SKIP or bool(P and typ(P[i]) not in SKIP and typ(G[i]) != "NAME")


def regions(G, P):
    n, i = len(G), 0
    while i < n:
        if inside(G, P, i):
            j = i
            while j < n and inside(G, P, j): j += 1
            yield i, j
            i = j
        else: i += 1


def corpus(path, splits):
    with gzip.open(path, "rt", encoding="utf-8") as _fh2:
        for l in _fh2:
            r = json.loads(l)
            if r["split"] in splits and all(r["mask"]) and 2 <= len(r["tokens"]) <= 120: yield r


def top3(src, tagged, dst, table_path):
    T = {}
    with open(tagged, encoding="utf-8") as _fh1:
        for l in _fh1:
            t = json.loads(l); T[t["id"]] = t
    stats, table = collections.Counter(), collections.defaultdict(collections.Counter)
    with open(dst, "w", encoding="utf-8") as f:
        for r in corpus(src, {"dev", "test_in", "test_b", "test_c"}):
            t = T.get(r["id"])
            if not t or len(t["labels"]) != len(r["tokens"]): continue
            G, P = gold_labels(r["tags"], r["langs"]), t["labels"]
            for a, b in regions(G, P):
                types = {typ(l) for l in G[a:b]} | {typ(l) for l in P[a:b]}
                if types <= SKIP: continue
                stats["regions"] += 1
                conf = min(t["conf"][a:b])
                if conf >= TAU and P[a:b] == G[a:b]: stats["tagger sure and right"] += 1; continue
                mass = collections.Counter()
                for k in range(a, b):
                    for ty, p in t["top"][k]: mass[ty] += p
                tops = [ty for ty, _ in mass.most_common() if ty != "NAME"][:3]
                variants = [("gold", G), ("tagger", G[:a] + P[a:b] + G[b:])] + [("as:" + ty, as_type(G, a, b, ty)) for ty in tops]
                row = decide(r, G, a, b, variants)
                if isinstance(row, str): stats[row] += 1; continue
                row["conf"] = round(conf, 4); row["tagger_right"] = P[a:b] == G[a:b]
                stats["decisions"] += 1; stats["answer reachable at run time"] += row["reach"]
                if len(row["gold_types"]) == 1:
                    for c in row["cands"][1:]:
                        for v in c["via"]:
                            if v.startswith("as:"): table[row["gold_types"][0]][v[3:]] += 1
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with open(table_path, "w") as _fh:
        json.dump({k: dict(v) for k, v in table.items()}, _fh, indent=1, sort_keys=True)
    print(json.dumps(stats, indent=1))


def _table_rows(args):
    rows, table, seed = args
    rng, out, stats = random.Random(seed), [], collections.Counter()
    for r in rows:
        G = gold_labels(r["tags"], r["langs"])
        for a, b in regions(G, None):
            ts = {typ(l) for l in G[a:b]} - {"PLAIN"}
            if ts <= {"NAME"}: continue
            stats["regions"] += 1
            pool = collections.Counter()
            for t in ts: pool.update(table.get(t, {}))
            for t in ts: pool.pop(t, None)
            if not pool: stats["no confusable type"] += 1; continue
            keys = list(pool); picks = set()
            for _ in range(8):
                picks.add(rng.choices(keys, [pool[k] for k in keys])[0])
                if len(picks) == 2: break
            row = decide(r, G, a, b, [("gold", G)] + [("as:" + t, as_type(G, a, b, t)) for t in sorted(picks)])
            if isinstance(row, str): stats[row] += 1; continue
            stats["decisions"] += 1; out.append(json.dumps(row, ensure_ascii=False, sort_keys=True))
    return out, stats


def table(src, table_path, dst, split, procs=4):
    tb = json.load(open(table_path)); stats = collections.Counter()  # noqa: SIM115 - the handle is kept open or the call shares its statement
    def chunks():
        b = []
        for i, r in enumerate(corpus(src, {split})):
            b.append(r)
            if len(b) == 2000: yield b, tb, i; b = []
        if b: yield b, tb, -1
    with mp.Pool(procs) as pool, open(dst, "w", encoding="utf-8") as f:
        for n, (out, st) in enumerate(pool.imap(_table_rows, chunks())):
            stats.update(st)
            f.writelines(l + "\n" for l in out)
            if n % 20 == 0: print(n * 2000, dict(stats), flush=True)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "top3": top3(*sys.argv[2:6])
    else: table(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 4)
