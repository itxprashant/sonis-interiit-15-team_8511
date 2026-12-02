"""Fit the `linear` combiner of an ensemble (tagger/ensemble.py) on the dev set, and write both ensemble specs.

    python -m tagger.experiments.final_v7.ensemble_fit --members runs/lora_s4/ckpt_20000.pt,... --dev data/v5dev.jsonl --out runs/lora_ens

Writes OUT/vote.json (majority vote), OUT/linear.json + OUT/combiner.pt (a Linear(M*L -> L) over the members' concatenated CRF
emissions, started at the plain average and trained with cross-entropy on the gold CRF label of each dev word), OUT/fit.json (token
accuracy of each member, the average and the fitted layer). With --holdout F (default 0.5) the layer is fit on 1-F of the dev rows and
every accuracy in fit.json is on the other F, so the linear number is not scored on the words it was fit to.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.rng import rng_for
from tagger.ensemble import EnsembleTagger
from tagger.experiments.final_v7.train import crf_labels, load_rows
from tagger.v7 import MAX_WORDS, label_set


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", required=True, help="comma list of ckpt_<step>.pt (absolute paths)")
    ap.add_argument("--dev", required=True); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=400); ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--holdout", type=float, default=0.5, help="share of dev rows held out from the fit (0 = fit and score on all)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    members = [m for m in a.members.split(",") if m]
    json.dump({"members": members, "mode": "vote"}, open(a.out / "vote.json", "w"), indent=1)
    ens = EnsembleTagger(a.out / "vote.json")
    torch.manual_seed(4)
    labels = label_set(ens.variant); idx = {l: i for i, l in enumerate(labels)}; L, M = len(labels), len(members)
    rows = load_rows(a.dev, rng_for("final_v7_train", "dev"))
    X, Y, H = [], [], []
    held = {i for i in range(len(rows)) if (i * 7919) % 1000 < a.holdout * 1000}     # fixed, row-order based split
    for s0 in range(0, len(rows), 32):
        chunk = rows[s0:s0 + 32]
        words = [r["tokens"][:MAX_WORDS] for r in chunk]
        per = ens.emissions(words)
        nk = [min(x) for x in zip(*[b["nk"] for _, _, b in per])]
        for bi, r in enumerate(chunk):
            gold = crf_labels(r, ens.variant)
            for k in range(nk[bi]):
                X.append(torch.cat([e[bi, k] for _, e, _ in per]).cpu()); Y.append(idx[gold[k]]); H.append(s0 + bi in held)
    X, Y, H = torch.stack(X), torch.tensor(Y), torch.tensor(H)
    if not a.holdout: H = torch.ones_like(H)
    Xf, Yf = (X[~H], Y[~H]) if a.holdout else (X, Y)
    comb = nn.Linear(M * L, L)
    with torch.no_grad():                                        # start: the plain average of the members' emissions
        comb.weight.copy_(torch.cat([torch.eye(L) / M] * M, 1)); comb.bias.zero_()
    acc = lambda logits: float((logits.argmax(-1) == Y[H]).float().mean())          # always on the held-out words
    base = {f"member_{i}": acc(X[H][:, i * L:(i + 1) * L]) for i in range(M)}
    with torch.no_grad(): base["average"] = acc(comb(X[H]))
    opt = torch.optim.Adam(comb.parameters(), lr=a.lr, weight_decay=1e-4)
    for _ in range(a.steps):
        opt.zero_grad(); loss = F.cross_entropy(comb(Xf), Yf); loss.backward(); opt.step()
    with torch.no_grad(): base["linear"] = acc(comb(X[H]))
    base["n_words_fit"] = len(Yf); base["n_words_scored"] = int(H.sum()); base["holdout"] = a.holdout
    torch.save(comb.state_dict(), a.out / "combiner.pt")
    json.dump({"members": members, "mode": "linear", "combiner": "combiner.pt"}, open(a.out / "linear.json", "w"), indent=1)
    json.dump(base, open(a.out / "fit.json", "w"), indent=1)
    print(json.dumps(base, indent=1))


if __name__ == "__main__":
    main()
