"""Text-only features of every target occurrence for the per-word chooser (GPU job; no audio is read).

    <python> -m eval.experiments.written_form.features --tables arms_e1.jsonl arms_e2.jsonl --out {out}

Per occurrence (reply, target index): the frozen MuRIL (the tagger's encoder) vectors of the word in its reply (mean of
its subwords, last layer) and of the word alone; and what the voice's own text tokenizer (OmniVoice's Qwen3 tokenizer)
does with each form: token count of the Latin word and of its native spelling, characters per form. Written to
``features.npz`` (float16 arrays) with ``index.jsonl`` (one line per row, in order).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", nargs="+", required=True)
    p.add_argument("--muril", default="/path/to/workdir/tagger_heads_a100/muril-base-cased")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    import torch
    from transformers import AutoModel, AutoTokenizer
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    from eval.experiments.written_form.build import native_spelling
    spell = {(s["pair"], s["key"]): s for s in read_jsonl(HERE / "inputs" / "spell.jsonl")}
    replies = {r["id"]: r for r in read_jsonl(HERE / "inputs" / "replies.jsonl")}
    occ = []
    for t in a.tables:
        seen = set()
        for row in read_jsonl(HERE / "inputs" / t):
            if row["reply"] in seen:
                continue
            seen.add(row["reply"])
            r = replies[row["reply"]]
            for i, tg in enumerate(r["targets"]):
                nat = native_spelling(spell, r["pair"], tg["key"], "llm") or native_spelling(spell, r["pair"], tg["key"], "xlit") or tg["core"]
                occ.append({"table": t, "reply": r["id"], "pair": r["pair"], "target": i, "key": tg["key"], "core": tg["core"], "native": nat,
                                "start": tg["start"], "end": tg["end"], "spoken": r["spoken"]})
    tok = AutoTokenizer.from_pretrained(a.muril)
    model = AutoModel.from_pretrained(a.muril).to("cuda").eval()
    qwen = AutoTokenizer.from_pretrained(manifest["models"]["tts"])
    ctx, alone = [], []
    with torch.inference_mode():
        for o in occ:
            enc = tok(o["spoken"], return_offsets_mapping=True, truncation=True, max_length=256, return_tensors="pt")
            offs = enc.pop("offset_mapping")[0].tolist()
            h = model(**{k: v.to("cuda") for k, v in enc.items()}).last_hidden_state[0]
            sel = [j for j, (s, e) in enumerate(offs) if e > s and s < o["end"] and e > o["start"]]
            ctx.append((h[sel].mean(0) if sel else h[0]).float().cpu().numpy())
            e2 = tok(o["core"], return_tensors="pt")
            alone.append(model(**{k: v.to("cuda") for k, v in e2.items()}).last_hidden_state[0, 1:-1].mean(0).float().cpu().numpy())
            o["qwen_latin"] = len(qwen(" " + o["core"], add_special_tokens=False)["input_ids"])
            o["qwen_native"] = len(qwen(" " + o["native"], add_special_tokens=False)["input_ids"])
            o["chars_latin"], o["chars_native"] = len(o["core"]), len(o["native"])
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "features.npz", context=np.stack(ctx).astype(np.float16), alone=np.stack(alone).astype(np.float16))
    with open(a.out / "index.jsonl", "w", encoding="utf-8") as f:
        for o in occ:
            o.pop("spoken")
            f.write(json.dumps(o, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"occurrences": len(occ), "muril": a.muril, "tokenizer": manifest["models"]["tts"]}), flush=True)


if __name__ == "__main__":
    main()
