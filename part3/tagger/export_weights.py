"""Weights-only export of a final_v7 checkpoint, for the code.zip download.

    python -m tagger.export_weights RUN/ckpt_8000.pt OUT_DIR [--name tagger_v7_C3] [--verify MURIL_DIR]

Writes ``OUT_DIR/<name>.pt`` (the state dict, tensors only, no optimiser) and ``OUT_DIR/meta.json`` (variant, encoder id, label
set), and copies the run's tokenizer files when the run saved them (``TOKENIZER_FILES``). ``tagger.v7.V7Tagger`` loads the export
as it loads the checkpoint: ``meta.json`` beside the ``.pt``, and the tokenizer from that folder when it holds
``tokenizer_config.json`` (else from the encoder). The run's own tokenizer matters: the training environment (transformers 4.57)
kept all 197,285 MuRIL ids, while transformers 5 building the tokenizer from ``vocab.txt`` folds the 27 entries that end in a
no-break space into their plain twins (``हो`` reads as id 120368, ``हो\u202f``, not 1162). Nothing of the training box (paths,
optimiser, run settings) is kept. ``--verify`` loads the source and the export with that encoder folder and compares every tensor
and the labels of a few lines. An adapter checkpoint (``tagger/export_adapter.py``: LoRA matrices, heads and the LayerNorms /
biases it trained, on a frozen shared base) keeps its LoRA settings in ``meta.json`` ``args`` (``LORA_ARGS``), which ``V7Tagger``
needs to wrap the base's layers as training did; nothing else of the run's arguments is kept.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from tagger import v7 as R

ENCODER_ID = "google/muril-base-cased"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")
LORA_ARGS = ("lora", "lora_alpha", "lora_train_norms")
SAMPLE = [(["kal", "subah", "9:30", "baje", "₹2,500", "ka", "EMI", "hai"], "hi-en"), (["call", "9876543210", "at", "4:30", "pm,", "3rd", "floor"], "ta-en")]


def load_state(ckpt: Path) -> dict:
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    for key in ("model", "state_dict"):                          # a wrapped checkpoint, should a trainer ever write one
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError(f"{ckpt} is not a plain state dict of tensors")
    return state


def export(ckpt: str | Path, out_dir: str | Path, name: str = "tagger_v7", encoder_id: str = ENCODER_ID) -> Path:
    """-> the written ``<name>.pt``; ``meta.json`` lands beside it"""
    ckpt, out_dir = Path(ckpt), Path(out_dir)
    src = json.loads((ckpt.parent / "meta.json").read_text(encoding="utf-8"))     # what V7Tagger reads beside a checkpoint
    variant = src["variant"]
    state = {k: v.detach().cpu().contiguous().clone() for k, v in load_state(ckpt).items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    pt = out_dir / f"{name}.pt"
    torch.save(state, pt)
    meta = {"variant": variant, "encoder": encoder_id, "labels": R.label_set(variant), "schema": "v7", "max_words": R.MAX_WORDS, "source": ckpt.name}
    lora = {k: (src.get("args") or {}).get(k) for k in LORA_ARGS if (src.get("args") or {}).get(k) is not None}
    if lora.get("lora"):                                             # an adapter: V7Tagger wraps the base with these
        meta["args"] = lora
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    if (ckpt.parent / "tokenizer_config.json").is_file():       # the tokenizer the run trained with (the module docstring)
        for f in TOKENIZER_FILES:
            if (ckpt.parent / f).is_file():
                shutil.copyfile(ckpt.parent / f, out_dir / f)
    return pt


def verify(ckpt: str | Path, exported: str | Path, encoder_dir: str, device: str | None = None) -> None:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")   # an adapter on the fp16 shared base reads on the GPU
    a, b = R.V7Tagger(ckpt, encoder=encoder_dir, device=device), R.V7Tagger(exported, encoder=encoder_dir, device=device)
    assert a.variant == b.variant
    sa, sb = a.net.state_dict(), b.net.state_dict()
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa), "tensors differ"
    words, pairs = [w for w, _ in SAMPLE], [p for _, p in SAMPLE]
    assert a.tag(words, pairs) == b.tag(words, pairs), "labels differ"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt"); ap.add_argument("out_dir")
    ap.add_argument("--name", default="tagger_v7"); ap.add_argument("--encoder-id", default=ENCODER_ID)
    ap.add_argument("--verify", default="", help="encoder folder: load source and export with it and compare")
    a = ap.parse_args(argv)
    pt = export(a.ckpt, a.out_dir, a.name, a.encoder_id)
    tok = [f for f in TOKENIZER_FILES if (pt.parent / f).is_file()]
    print(f"wrote {pt} ({pt.stat().st_size} bytes) and {pt.parent / 'meta.json'}" + (f", the run's {', '.join(tok)}" if tok else ""))
    if a.verify:
        verify(a.ckpt, pt, a.verify)
        print("verify ok: same tensors, same labels")


if __name__ == "__main__":
    main()
