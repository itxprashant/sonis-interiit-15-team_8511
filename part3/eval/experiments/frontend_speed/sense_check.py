"""Does the shared scorer change a short-form pick on the GPU? (README.md "Sense check")

The short-form ranker used to score through the whole ``[rows, length, vocab]`` logits; it now runs MuRIL's head on the masked rows
only (``frontend/common/mlm_scorer.py``). On fp16 GPUs the two can differ in the last bits. This runs the frontend (no fallback: it
only decides which forms reach the ranker) over every reply of the speed sets and, at every ranker call, scores the same items three
ways: ``ref`` (a copy of the old loop), ``new`` (what ships: masked rows, chunks of 32 in order) and ``budget`` (masked rows,
length-sorted batches: a further speed-up, shipped only if it is identical too). Per call: bitwise-equal scores, the largest
difference, whether the picks differ, and how close the closest margin came to TAU.

    python -m eval.experiments.frontend_speed.sense_check --out OUT [--extra FILE ...] [--limit N]     # -> OUT/sense_check.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from eval.experiments.frontend_speed.measure import replies
from shared.rng import rng_for


def old_score(tok, model, items):
    """SenseRanker.score before 1 Dec 2026 (full logits, chunks of 32)"""
    import torch
    mask = tok.mask_token_id
    seqs, owner = [], []
    for c, (text, cs, ce) in enumerate(items):
        enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=320)
        ids = enc["input_ids"]
        idx = [k for k, (a, b) in enumerate(enc["offset_mapping"]) if b > a and a < ce and b > cs]
        for t, k in enumerate(idx):
            x = list(ids)
            for kk in idx[t:]:
                x[kk] = mask
            seqs.append((x, k, ids[k])); owner.append(c)
    out = [0.0] * len(items)
    seen = set(owner)
    dev = next(model.parameters()).device
    for s in range(0, len(seqs), 32):
        chunk = seqs[s: s + 32]
        n = max(len(x) for x, _, _ in chunk)
        ids = torch.full((len(chunk), n), tok.pad_token_id, device=dev)
        att = torch.zeros((len(chunk), n), dtype=torch.long, device=dev)
        for b, (x, _, _) in enumerate(chunk):
            ids[b, : len(x)] = torch.tensor(x, device=dev); att[b, : len(x)] = 1
        with torch.inference_mode():
            lp = torch.log_softmax(model(input_ids=ids, attention_mask=att).logits.float(), -1)
        for b, (_, k, tgt) in enumerate(chunk):
            out[owner[s + b]] += float(lp[b, k, tgt])
    return [v if c in seen else float("-inf") for c, v in enumerate(out)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    from frontend.planner.sense_mlm import TAU, SenseRanker
    from frontend.renderer.pipeline import build_frontend
    fe = build_frontend(os.environ["TAGGER_DIR"], os.environ.get("XLIT_DIR"), mlm=os.environ.get("MLM"),
                        encoder=os.environ.get("ENCODER"), fallback=False, sense=True)
    rk = fe.sense
    sc = rk.scorer
    ways = {"ref": lambda it: old_score(sc.tok, sc.model, it),
            "new": lambda it: sc.score_spans(it, mode="l2r", max_len=320, chunk=32),
            "budget": lambda it: sc.score_spans(it, mode="l2r", max_len=320)}
    cache: dict = {}
    state = {"way": "ref"}

    def score(items):
        key = tuple(items)
        if key not in cache:
            cache.clear()
            cache[key] = {w: f(items) for w, f in ways.items()}
        return cache[key][state["way"]]

    calls = []

    def pick(words, labels, pair=None, keep=None):
        res = {}
        for w in ways:
            state["way"] = w
            res[w] = SenseRanker.pick(rk, words, labels, pair, keep)
        state["way"] = "ref"
        rk.tau = float("-inf")
        margins = [p["margin"] for p in SenseRanker.pick(rk, words, labels, pair, keep).values()]
        rk.tau = TAU
        s = next(iter(cache.values()), None)
        if s is None:
            return res["ref"]
        rec = {"words": len(words), "items": len(s["ref"]), "closest_to_tau": min((abs(m - TAU) for m in margins), default=None)}
        for w in ("new", "budget"):
            fin = [(x, y) for x, y in zip(s["ref"], s[w]) if x != float("-inf")]
            rec[w] = {"bitwise": sum(x == y for x, y in zip(s["ref"], s[w])), "max_abs": max((abs(x - y) for x, y in fin), default=0.0),
                      "picks_differ": {i: p["word"] for i, p in res[w].items()} != {i: p["word"] for i, p in res["ref"].items()}}
        calls.append(rec)
        cache.clear()
        return res["ref"]

    rk.score = score
    rk.pick = pick
    rows = replies(a.extra)
    rng_for("frontend_speed", "order").shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]
    t0 = time.time()
    errors = []
    for k, r in enumerate(rows):
        try:
            fe(r["text"], r["pair"])
        except Exception as e:  # noqa: BLE001 - a reply the frontend cannot read is counted, not a dead check
            errors.append({"id": r["id"], "error": f"{type(e).__name__}: {e}"})
        if k % 500 == 0:
            print(f"{k}/{len(rows)} replies, {len(calls)} ranker calls, {time.time() - t0:.0f}s", flush=True)
    out = {"replies": len(rows), "calls": len(calls), "items": sum(c["items"] for c in calls), "tau": TAU, "replies_raised": errors}
    for w in ("new", "budget"):
        out[w] = {"items_bitwise": sum(c[w]["bitwise"] for c in calls), "max_abs": max((c[w]["max_abs"] for c in calls), default=0.0),
                  "calls_with_a_difference": sum(c[w]["bitwise"] < c["items"] for c in calls),
                  "calls_picks_differ": sum(c[w]["picks_differ"] for c in calls)}
    close = sorted(c["closest_to_tau"] for c in calls if c["closest_to_tau"] is not None)
    out["closest_margins_to_tau"] = close[:20]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "sense_check.json").write_text(json.dumps(out, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, sort_keys=True, indent=1))


if __name__ == "__main__":
    main()
