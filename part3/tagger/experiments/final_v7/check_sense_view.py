"""L12 (frontend/planner/sense_pair.py) on a view of the shared base scores exactly like L12 on its own encoder (2 Dec).

    python -m tagger.experiments.final_v7.check_sense_view --sense $SENSE_LORA --replies eval/data/devr/... [--n 300]
"""
from __future__ import annotations

import argparse
import json

import torch

from frontend.planner import sense_pair as SP
from shared import encoder_base


def views_of(path, n):
    out = []
    for l in open(path, encoding="utf-8"):
        if not l.strip(): continue
        w = json.loads(l).get("text", "").split()
        labels = ["B-SHORT.en"] * len(w)                          # every word offered as a short form: _target keeps the family words
        for i in range(len(w)):
            t = SP._target(w, labels, i)
            if t: out.append(SP._view(w, i, t))
        if len(out) >= n: break
    return out[:n]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--sense", required=True); ap.add_argument("--replies", required=True); ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    new = SP.SensePair.load(a.sense, device=dev, kind="lora")
    from transformers import AutoModel
    real_view = encoder_base.view
    encoder_base.view = lambda path, device=None, override=True: AutoModel.from_pretrained(path, add_pooling_layer=False).eval().to(device or "cpu")
    old = SP.SensePair.load(a.sense, device=dev, kind="lora")
    encoder_base.view = real_view
    vs = views_of(a.replies, a.n)
    e_new, e_old = new._each(vs), old._each(vs)
    diff = max(abs(x - y) for pn, po in zip(e_new, e_old) for (sn, _), (so, _) in zip(pn, po) for k in sn for x, y in [(sn[k], so[k])])
    picks = sum(max(sn, key=sn.get) != max(so, key=so.get) for pn, po in zip(e_new, e_old) for (sn, _), (so, _) in zip(pn, po))
    print(json.dumps({"views": len(vs), "max_abs_score_diff": diff, "argmax_changes": picks, "ok": picks == 0 and diff < 1e-3}))


if __name__ == "__main__":
    main()
