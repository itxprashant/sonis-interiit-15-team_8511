"""Idea 5 (README "Added 1 Dec ~16:05"): B's weights folder without its copies. Study code; the runtime still reads the
folder ``chooser.py runtime`` checked.

    python -m frontend.experiments.short_sense_pair.pack pack --weights DIR --out DIR2      # write the packed folder
    python -m frontend.experiments.short_sense_pair.pack check --weights DIR --packed DIR2 --out J   # both, every form's mix

The shipped folder (5.4 GB) holds six full MuRIL saves in fp32. Each holds the same embeddings (frozen in training, 152M of
a part's 237M parameters), the same tokenizer and the same config. The packed folder holds:

* ``config.json`` and the tokenizer files once, ``embeddings.safetensors`` once (fp32);
* per part ``<dir>/encoder.safetensors``: the 12 layers' linear weights and biases in bf16, their LayerNorms in fp32;
  ``heads.pt`` and ``scorer.json`` as they were.

On a GPU the runtime runs the encoder under bf16 autocast, which rounds every linear weight and bias to bf16 (round to
nearest even) before the matmul. Rounding when the folder is written gives the same bf16 values, so the scores should be
bit-identical. The embeddings and LayerNorms run in fp32 and stay fp32. On a CPU the encoder runs in fp32, so there the
packed weights move the scores by the bf16 rounding of the linear weights; ``check`` states by how much.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

TOKENIZER = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")


def _low(name: str) -> bool:
    """a linear layer's weight or bias (stored bf16); LayerNorm stays fp32"""
    return "LayerNorm" not in name


def pack(weights: Path, out: Path):
    import torch
    from safetensors.torch import load_file, save_file
    man = json.loads((weights / "manifest.json").read_text(encoding="utf-8"))
    first = weights / man["parts"][0]["dir"]
    out.mkdir(parents=True, exist_ok=True)
    for f in [f for f in ("config.json",) + TOKENIZER if (first / f).exists()]:
        for p in man["parts"]:                                                # one copy is enough only if every part's is the same
            assert (weights / p["dir"] / f).read_bytes() == (first / f).read_bytes(), f"{p['dir']}/{f} differs from part 0's"
        shutil.copy2(first / f, out / f)
    emb = None
    sizes = {}
    for p in man["parts"]:
        sd = load_file(weights / p["dir"] / "model.safetensors")
        e = {k: v for k, v in sd.items() if k.startswith("embeddings.")}
        if emb is None:
            emb = e
            save_file({k: v.float().contiguous() for k, v in e.items()}, out / "embeddings.safetensors")
        else:
            assert e.keys() == emb.keys() and all(torch.equal(e[k], emb[k]) for k in e), f"{p['dir']}: embeddings differ"
        enc = {k: (v.to(torch.bfloat16) if _low(k) else v.float()).contiguous() for k, v in sd.items() if k.startswith("encoder.")}
        rest = set(sd) - set(e) - set(enc)
        assert not rest, f"{p['dir']}: weights neither embeddings nor encoder: {sorted(rest)[:5]}"
        (out / p["dir"]).mkdir(exist_ok=True)
        save_file(enc, out / p["dir"] / "encoder.safetensors")
        for f in ("heads.pt", "scorer.json"):
            shutil.copy2(weights / p["dir"] / f, out / p["dir"] / f)
        sizes[p["dir"]] = (out / p["dir"] / "encoder.safetensors").stat().st_size
    man["packed"] = dict(format=1, embeddings="embeddings.safetensors", encoder="<dir>/encoder.safetensors",
                         dtype="linear weights and biases bf16, LayerNorm and embeddings fp32", note=__doc__.split("\n\n")[0])
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    old = sum(f.stat().st_size for f in weights.rglob("*") if f.is_file())
    print(json.dumps(dict(old_gb=round(old / 2**30, 2), packed_gb=round(total / 2**30, 2), encoder_mb={k: round(v / 2**20) for k, v in sizes.items()})))


def load(packed: Path, device: str | None = None):
    """a ``SensePair`` from the packed folder (every part's encoder upcast to fp32 in memory, as the runtime holds it)"""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, BertConfig, BertModel

    from frontend.planner.sense_pair import SensePair, _Part
    man = json.loads((packed / "manifest.json").read_text(encoding="utf-8"))
    assert man.get("packed", {}).get("format") == 1, "not a packed folder"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = BertConfig.from_pretrained(packed)
    tok = AutoTokenizer.from_pretrained(packed)
    emb = {k.removeprefix("embeddings."): v for k, v in load_file(packed / "embeddings.safetensors").items()}
    parts, shared = [], None
    for p in man["parts"]:
        bert = BertModel(cfg, add_pooling_layer=False).eval()
        if shared is None:
            bert.embeddings.load_state_dict(emb)
            shared = bert.embeddings
        else:
            bert.embeddings = shared
        enc = {k.removeprefix("encoder."): v.float() for k, v in load_file(packed / p["dir"] / "encoder.safetensors").items()}
        bert.encoder.load_state_dict(enc)                                     # strict: every layer's every tensor
        part = _Part.__new__(_Part)                                           # _Part.__init__ without from_pretrained
        part.torch, part.head, part.mark, part.tok, part.bert = torch, p["head"], bool(p["mark"]), tok, bert
        _heads(part, packed / p["dir"] / "heads.pt")
        parts.append(part)
    return SensePair([part.to(device) for part in parts], float(man["margin"]))


def _heads(part, path: Path):
    """``_Part.__init__``'s head loading"""
    st = part.torch.load(path, map_location="cpu", weights_only=True)
    part.arch = st["arch"]
    if part.arch == "span":
        assert part.head in ("proto", "lin"), part.head
        part.pool, part.mask_form = st["pool"], st["mask_form"]
        part.index = {s: k for k, s in enumerate(st["senses"])}
        part.w = st["proto"].float() if part.head == "proto" else st["lin"]["weight"].float()
        part.b = st["log_scale"].float().exp() if part.head == "proto" else st["lin"]["bias"].float()
    else:
        assert part.arch == "pair" and part.head == "cls", (part.arch, part.head)
        part.w, part.b = st["head"]["weight"].float(), st["head"]["bias"].float()


def check(weights: Path, packed: Path, out: Path):
    """both folders on every dev-R tune + eval validation form (one form per call): mixes, top meanings, first_rf decisions"""
    import torch

    from frontend.planner.sense_pair import SensePair

    from .fast import _decide, _items
    items = _items()
    res, meta = {}, dict(cuda=torch.cuda.is_available(), forms=len(items))
    for name, loader in (("shipped", lambda: SensePair.load(weights)), ("packed", lambda: load(packed))):
        t = time.time()
        sp = loader()
        meta[f"load_s_{name}"] = round(time.time() - t, 1)
        res[name] = {it["id"]: sp.read(it["words"], {it["i"]: it["target"]})[it["i"]][0] for it in items}
        meta["margin"] = sp.margin
        del sp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    a, b = res["shipped"], res["packed"]
    meta.update(max_mixed_diff=max(abs(a[i][s] - b[i][s]) for i in a for s in a[i]),
                top_differs=[i for i in a if max(a[i], key=a[i].get) != max(b[i], key=b[i].get)],
                decision_differs=[it["id"] for it in items if _decide(a[it["id"]], it["rules"], meta["margin"])
                                  != _decide(b[it["id"]], it["rules"], meta["margin"])])
    meta["identical"] = meta["max_mixed_diff"] == 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(meta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("pack", "check"))
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--packed", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.stage == "pack":
        pack(a.weights, a.out)
    else:
        check(a.weights, a.packed, a.out)


if __name__ == "__main__":
    main()
