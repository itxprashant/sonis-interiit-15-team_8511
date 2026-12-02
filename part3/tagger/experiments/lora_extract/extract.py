"""Rank-r LoRA extracted from C3 by truncated SVD of each wrapped matrix's delta from MuRIL; energy kept and dev macro-F1 (README.md).

    python -m tagger.experiments.lora_extract.extract --ckpt runs/C3/ckpt_8000.pt --encoder muril --dev v5dev.jsonl --out OUT [--save-init 64]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import torch
from transformers import AutoModel

from shared.rng import rng_for
from tagger.experiments.final_v7.train import evaluate, load_rows
from tagger.v7 import Net, add_lora, label_set, load_tokenizer

TARGETS = ("query", "key", "value", "dense")


def wrapped(name: str) -> bool:
    return name.startswith("enc.") and not name.startswith("enc.pooler") and name.endswith(".weight") and name.split(".")[-2] in TARGETS


def factors(dW: torch.Tensor, r: int):
    U, S, Vh = torch.linalg.svd(dW.float(), full_matrices=False)
    return U[:, :r] * S[:r].sqrt(), S[:r].sqrt()[:, None] * Vh[:r], S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--encoder", required=True); ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True, type=Path); ap.add_argument("--ranks", default="16,64,128,256")
    ap.add_argument("--save-init", type=int, default=0, help="also write the rank-R adapter (c3rest arm) as a LoRA checkpoint")
    a = ap.parse_args(argv); a.out.mkdir(parents=True, exist_ok=True)
    dev_ = "cuda" if torch.cuda.is_available() else "cpu"
    c3 = torch.load(a.ckpt, map_location="cpu")
    mu_enc = AutoModel.from_pretrained(a.encoder); mu = {"enc." + k: v for k, v in mu_enc.state_dict().items()}
    tok = load_tokenizer(a.encoder); dev = load_rows(a.dev, rng_for("final_v7_train", "dev"), stats=collections.Counter())
    net = Net(AutoModel.from_pretrained(a.encoder), "B", len(label_set("B"))).to(dev_)
    ranks = [int(x) for x in a.ranks.split(",")]
    report = {"layers": {}, "other_delta": {}, "dev": {}}
    svd = {}
    for k, w in c3.items():
        if wrapped(k):
            dW = (w.float() - mu[k].float()).to(dev_)
            B, A, S = factors(dW, max(ranks + [a.save_init]))
            e = (S ** 2).cumsum(0) / (S ** 2).sum()
            report["layers"][k] = {"rel_delta": round(float(dW.norm() / mu[k].float().norm()), 4), **{f"energy_r{r}": round(float(e[r - 1]), 4) for r in ranks}}
            svd[k] = (B.cpu(), A.cpu())
        elif k.startswith("enc.") and k in mu and mu[k].dtype.is_floating_point:
            report["other_delta"][k] = round(float((c3[k].float() - mu[k].float()).norm() / (mu[k].float().norm() + 1e-8)), 4)
    med = lambda xs: sorted(xs)[len(xs) // 2]
    for r in ranks:
        print(f"rank {r}: median energy kept {med([v[f'energy_r{r}'] for v in report['layers'].values()]):.3f}, "
              f"min {min(v[f'energy_r{r}'] for v in report['layers'].values()):.3f}", flush=True)
    od = sorted(report["other_delta"].items(), key=lambda kv: -kv[1])[:8]
    print("largest non-adapter deltas (relative):", od, flush=True)

    def score(state, name):
        net.load_state_dict(state); net.eval()
        with torch.no_grad(): s = evaluate(net, tok, dev, dev_)
        report["dev"][name] = {k: s[k] for k in ("macro_f1", "micro_f1", "lang_acc_plain", "lang_acc_span") if k in s}
        print(f"{name:14s} dev macro {s['macro_f1']:.4f} micro {s['micro_f1']:.4f} lang plain {s.get('lang_acc_plain')}", flush=True)

    score(c3, "C3")
    for r in ranks:
        for arm in ("c3rest", "lnbias", "pure"):
            st = {}
            for k, v in c3.items():
                if k in svd:
                    B, A = svd[k]; st[k] = (mu[k].float() + B[:, :r] @ A[:r]).to(v.dtype)
                elif arm == "pure" and k.startswith("enc.") and k in mu:
                    st[k] = mu[k]
                elif arm == "lnbias" and "word_embeddings" in k:    # the only big non-adapter tensor stays MuRIL's
                    st[k] = mu[k]
                else:
                    st[k] = v
            score(st, f"{arm}_r{r}")
    if a.save_init:
        r = a.save_init; scale = 2.0                                    # train.py default alpha = 2r -> scale alpha / r = 2
        add_lora(net.enc, r, 2.0 * r); net.to(dev_)
        st = {k: (mu[k] if "word_embeddings" in k else v) for k, v in c3.items() if not wrapped(k)}   # lnbias arm: C3's LayerNorms / biases / position embeddings / heads
        for k in svd:
            base = k[:-len(".weight")]
            B, A = svd[k]
            st[base + ".base.weight"] = mu[k]; st[base + ".base.bias"] = c3[base + ".bias"]
            st[base + ".lora_A"] = A[:r].contiguous(); st[base + ".lora_B"] = (B[:, :r] / scale).contiguous()
            st.pop(base + ".bias", None)
        missing, unexpected = net.load_state_dict(st, strict=False)
        assert not unexpected, unexpected[:5]; assert not missing, missing[:5]
        score(net.state_dict(), f"init_lora_r{r}")
        torch.save(net.state_dict(), a.out / f"init_lora_r{r}.pt")
    json.dump(report, open(a.out / "report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
