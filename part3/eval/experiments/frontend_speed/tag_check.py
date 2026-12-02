"""Would batching the tagger's span heads change a tag on the GPU? (README.md "Tag check")

``tagger/v7.py`` runs the leaf head and the value head once per span, on that span's row (``span_heads``). Batching the spans of a
family into one call is faster, but a matmul over more rows can round differently (on the CPU it does: up to 5e-7 in a logit). This
tags every reply of the speed sets with the shipped heads and with ``batched_heads`` below (swapped in for ``span_heads``) and
counts the replies whose labels, attrs, attr_p or conf differ; a third, untimed pass runs both on every call's same rows and counts
the raw differences before rounding (leaf, value index, probability bit for bit). ``--bs 1`` tags one reply at a time (what
``fe(raw)`` does); the default 64 is the bench's ``tag`` stage.

    python -m eval.experiments.frontend_speed.tag_check --out OUT [--extra FILE ...] [--limit N] [--bs 64]   # -> OUT/tag_check_bs<bs>.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from eval.experiments.frontend_speed.measure import replies
from shared.rng import rng_for


def batched_heads(net, V, fams, legal):
    """``tagger.v7.span_heads`` with one call per family (leaf head) and per leaf (value head), the argmaxes read in one copy per
    head kind (the candidate; not shipped)"""
    import torch
    import torch.nn.functional as F

    from shared import tags_v7 as T
    from tagger.v7 import NEG
    by_fam = defaultdict(list)
    for s, f in enumerate(fams):
        if f in net.leaf:
            by_fam[f].append(s)
    leaves = [T.FAMILY_LEAVES[f][0] for f in fams]
    if by_fam:
        idx = [s for ss in by_fam.values() for s in ss]
        for s, k in zip(idx, torch.cat([net.leaf[f](V[ss]).argmax(-1) for f, ss in by_fam.items()]).tolist()):
            leaves[s] = T.FAMILY_LEAVES[fams[s]][k]
    by_leaf = defaultdict(list)
    for s, leaf in enumerate(leaves):
        if leaf in T.SUBHEADS:
            by_leaf[leaf].append(s)
    if not by_leaf:
        return leaves, []
    idx, got = [], []
    for leaf, ss in by_leaf.items():
        vals = T.SUBHEADS[leaf][1]
        lg = net.sub[leaf](V[ss]).float()
        mask = torch.tensor([[v in legal(s, leaf) for v in vals] for s in ss], device=lg.device)
        pr = F.softmax(lg.masked_fill(~mask, NEG), -1)
        k = pr.argmax(-1)
        idx += ss; got.append(torch.stack([k.to(pr.dtype), pr.gather(1, k[:, None])[:, 0]], 1))
    picks = dict(zip(idx, torch.cat(got).tolist()))
    return leaves, [(int(picks[s][0]), picks[s][1]) for s in sorted(picks)]


def raw_counter(ship):
    """a ``span_heads`` that runs both versions on the same rows, returns the shipped one and counts raw differences"""
    raw = {"calls": 0, "spans": 0, "leaves_differ": 0, "values": 0, "value_index_differ": 0, "p_bits_differ": 0, "p_max_abs": 0.0}

    def heads(net, V, fams, legal):
        a, b = ship(net, V, fams, legal), batched_heads(net, V, fams, legal)
        raw["calls"] += 1; raw["spans"] += len(fams); raw["values"] += len(a[1])
        raw["leaves_differ"] += sum(x != y for x, y in zip(a[0], b[0]))
        if a[0] == b[0]:
            raw["value_index_differ"] += sum(x[0] != y[0] for x, y in zip(a[1], b[1]))
            raw["p_bits_differ"] += sum(x[1] != y[1] for x, y in zip(a[1], b[1]))
            raw["p_max_abs"] = max([raw["p_max_abs"]] + [abs(x[1] - y[1]) for x, y in zip(a[1], b[1])])
        return a
    return heads, raw


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args(argv)
    import tagger
    from frontend.common.sanitize import sanitize
    from frontend.renderer.pipeline import pair_of
    from tagger import v7
    tg = tagger.load(os.environ["TAGGER_DIR"], encoder=os.environ.get("ENCODER"))
    rows = replies(a.extra)
    rng_for("frontend_speed", "order").shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]
    texts = [sanitize(r["text"]) for r in rows]                       # what the shipped frontend tags
    keep = [i for i, t in enumerate(texts) if t.strip()]
    words = [texts[i].split() for i in keep]
    pairs = [pair_of(texts[i], rows[i]["pair"]) for i in keep]
    ship = v7.span_heads
    res = {}
    for name, heads in (("shipped", ship), ("batched", batched_heads)):
        v7.span_heads = heads
        t0, got = time.time(), []
        for s in range(0, len(words), a.bs):
            got += tg.decode(words[s: s + a.bs], pairs[s: s + a.bs])
        res[name] = (got, time.time() - t0)
        print(f"{name}: {len(got)} replies in {res[name][1]:.1f}s", flush=True)
    v7.span_heads = ship
    heads, raw = raw_counter(ship)
    v7.span_heads = heads
    for s in range(0, len(words), a.bs):
        tg.decode(words[s: s + a.bs], pairs[s: s + a.bs])
    v7.span_heads = ship
    (A, ta), (B, tb) = res["shipped"], res["batched"]
    diff = {k: sum(x[k] != y[k] for x, y in zip(A, B)) for k in ("labels", "attrs", "attr_p", "conf")}
    out = {"replies": len(A), "bs": a.bs, "spans": sum(sum(l.startswith("B-") for l in x["labels"]) for x in A),
           "replies_differ": sum(x != y for x, y in zip(A, B)), "differ_by_field": diff,
           "seconds": {"shipped": round(ta, 2), "batched": round(tb, 2)}, "raw": raw,
           "examples": [{"id": rows[keep[i]]["id"], "shipped": x, "batched": y} for i, (x, y) in enumerate(zip(A, B)) if x != y][:5]}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"tag_check_bs{a.bs}.json").write_text(json.dumps(out, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, ensure_ascii=False, sort_keys=True, indent=1))


if __name__ == "__main__":
    main()
