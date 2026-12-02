"""Sanity of the two tagger kinds on real weights (2 Dec): a full fine-tune and an adapter on the shared base load through the same
seam, decode like their sources, batch like one by one, and adapters share one base.

    python -m tagger.experiments.final_v7.check_swap --items eval/data/clean/final.jsonl --full RUNS/C8L/ckpt_8000.pt
        --full-src RUNS/C8L_s5/ckpt_8000.pt --adapter RUNS/tagger_lora_large/ckpt_adapter.pt --adapter-src RUNS/LL8f_lr5e-5/ckpt_24000.pt
"""
from __future__ import annotations

import argparse
import json
import time

import torch

import tagger
from shared import encoder_base


def items(path, n):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("split") == "validation"][:n] or rows[:n]
    return [r["text"].split() for r in rows], [r["pair"] for r in rows]


def same(a, b):
    lab = sum(x["labels"] != y["labels"] for x, y in zip(a, b))
    dc = max((abs(p - q) for x, y in zip(a, b) for p, q in zip(x["conf"] or [], y["conf"] or [])), default=0.0)
    return lab, dc


def timed(tg, words, pairs):
    if torch.cuda.is_available(): torch.cuda.synchronize()
    t0 = time.time(); out = tg.decode(words, pairs)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    return out, 1000 * (time.time() - t0) / len(words)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("items", "full", "full_src", "adapter", "adapter_src"): ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--n", type=int, default=600)
    a = ap.parse_args(argv)
    words, pairs = items(a.items, a.n)
    rep, ok = {}, True
    for name, path, src in (("full", a.full, a.full_src), ("adapter", a.adapter, a.adapter_src)):
        tg = tagger.load(path); ref = tagger.load(src)
        out, ms = timed(tg, words, pairs); out_ref, ms_ref = timed(ref, words, pairs)
        lab, dc = same(out, out_ref)
        one = [tg.decode([w], [p])[0] for w, p in zip(words[:150], pairs[:150])]
        blab, bdc = same(out[:150], one)
        rep[name] = dict(adapter=getattr(tg, "adapter", None), replies=len(words), label_diffs_vs_source=lab, max_conf_diff_vs_source=round(dc, 6),
                         batch_vs_single_label_diffs=blab, batch_vs_single_max_conf_diff=round(bdc, 6), ms_per_reply=round(ms, 2), ms_per_reply_source=round(ms_ref, 2))
        ok &= lab == 0 and blab == 0
        if name == "adapter":
            tg2 = tagger.load(path)
            rep["adapter"]["bases_in_memory"] = encoder_base.loaded(); rep["adapter"]["two_loads_share_base"] = encoder_base.shares(tg.net.enc, tg2.net.enc)
            ok &= rep["adapter"]["two_loads_share_base"] and len(encoder_base.loaded()) == 1
        del tg, ref
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    rep["ok"] = bool(ok)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
