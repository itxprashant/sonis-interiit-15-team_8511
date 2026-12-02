"""Sanity of RIME_XLIT=head on real weights (2 Dec): the spelling adapter on a view of the shared MuRIL-large
(frontend/common/spell_head.py) scores its dev sets as its trainer did; loading it beside either tagger kind leaves the
tagger's labels as they were; with the adapter tagger it shares the tagger's base; build_frontend runs in head mode.

    python -m tagger.experiments.final_v7.check_spell_head --head SPELL/spell_rawL --dev spell_hi_dev.jsonl spell_ta_dev.jsonl agent.jsonl
        --items eval/data/clean/final.jsonl --full RUNS/C8L/ckpt_8000.pt --adapter RUNS/tagger_lora_large/ckpt_adapter.pt --xlit-dir XLIT
"""
from __future__ import annotations

import argparse
import json
import time

import torch

import tagger
from frontend.common.spell_head import SpellHead
from shared import encoder_base


def accuracy(head, path, cap=5000):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()][:cap]
    hit = 0
    for at in range(0, len(rows), 64):
        part = rows[at:at + 64]
        for r in part:
            ctx = r["left"] + [r["cands"][0]] + r["right"]
            feat = r.get("feat") or [0.0] * len(r["cands"])
            k = head.pick(ctx, [(len(r["left"]), r["orig"], list(zip(r["cands"], feat)))])[0]
            hit += k == r["answer"]
    return len(rows), round(100 * hit / max(1, len(rows)), 2)


def items(path, n):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("split") == "validation"][:n] or rows[:n]
    return [r["text"] for r in rows], [r["text"].split() for r in rows], [r["pair"] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True); ap.add_argument("--dev", nargs="*", default=[])
    ap.add_argument("--items", required=True); ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--full", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--xlit-dir", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    raws, words, pairs = items(a.items, a.n)

    head = SpellHead.load(a.head, device=dev)                    # no tagger: the base named in config.json / $RIME_SHARED_ENCODER
    for p in a.dev:
        print("dev", p.rsplit("/", 1)[-1], "n, acc =", accuracy(head, p))
    del head; encoder_base.clear(); torch.cuda.empty_cache()

    for kind, ck in (("full", a.full), ("adapter", a.adapter)):
        tg = tagger.load(ck, device=dev)
        before = tg.decode(words, pairs)
        h = SpellHead.load(a.head, device=dev, tagger=tg)
        after = tg.decode(words, pairs)
        diff = sum(x["labels"] != y["labels"] for x, y in zip(before, after))
        shared = encoder_base.shares(tg.net.enc, h.enc)
        print(f"{kind}: tagger label diffs after loading the head = {diff}; head shares the tagger's encoder tensors = {shared}; "
              f"bases in memory = {len(encoder_base.loaded())}")
        assert diff == 0 and shared == (kind == "adapter")
        del tg, h; encoder_base.clear(); torch.cuda.empty_cache()

    from frontend.renderer.pipeline import build_frontend
    outs = {}
    for kind, ck in (("full", a.full), ("adapter", a.adapter)):
        for mode in ("top1", "head"):
            fe = build_frontend(ck, a.xlit_dir, device=dev, xlit=mode, fallback=False, sense="off", spell_dir=a.head)
            t0 = time.time(); outs[kind, mode] = fe.batch(raws, pairs); dt = time.time() - t0
            print(f"build_frontend {kind} xlit={mode}: {len(outs[kind, mode])} replies, {1000 * dt / len(raws):.1f} ms/reply")
            del fe; encoder_base.clear(); torch.cuda.empty_cache()
        ch = [(r, x, y) for r, x, y in zip(raws, outs[kind, "top1"], outs[kind, "head"]) if x != y]
        print(f"{kind}: head changed {len(ch)} of {len(raws)} replies vs IndicXlit top-1")
        for r, x, y in ch[:6]:
            print("  in  :", r); print("  top1:", x); print("  head:", y)
    print("OK")


if __name__ == "__main__":
    main()
