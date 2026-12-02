"""What the spelling ranker uses: accuracy with parts of the input removed.

    python spell_ablate.py <tagger_dir> <adapter_out_dir> <out.json> <name=decisions.jsonl[:cap]>...
"""
import json
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/train")
import train as T

TAG, AD, OUT = sys.argv[1:4]
torch.set_num_threads(4)
model, coder = T.build(TAG, 16, "cpu", adapter=AD + "/adapter")
head = torch.load(AD + "/head.pt", map_location="cpu"); model.w.load_state_dict(head["w"]); model.a.data = head["a"]; model.eval()
lora = [m for n, m in model.enc.named_modules() if hasattr(m, "lora_A") and "default" in m.lora_A]
scale = [m.scaling["default"] for m in lora]
print("weight on the IndicXlit score (a):", float(model.a), flush=True)


@torch.no_grad()
def acc(rows):
    hit = 0
    for i in range(0, len(rows), 16):
        part = rows[i:i + 16]; table, gold = T.scores(model, coder, part, "cpu", False)
        hit += int((table.argmax(-1) == gold).sum())
    return round(100 * hit / len(rows), 1)


res = {"a": float(model.a)}
for spec in sys.argv[4:]:
    name, path = spec.split("="); cap = 0
    if ":" in path: path, cap = path.split(":"); cap = int(cap)
    rows = T.load_rows([path], cap)
    rows.sort(key=lambda r: len(r["left"]) + len(r["right"]))
    zero = lambda r: dict(r, feat=[0.0] * len(r["cands"]))
    A = {"n": len(rows), "IndicXlit first choice": round(100 * sum(max(range(len(r["feat"])), key=lambda k: r["feat"][k]) == r["answer"] for r in rows) / len(rows), 1)}
    A["full"] = acc(rows)
    A["no IndicXlit score"] = acc([zero(r) for r in rows])
    A["no sentence (word alone)"] = acc([dict(r, left=[], right=[]) for r in rows])
    A["no typed spelling"] = acc([dict(r, orig="") for r in rows])
    A["no sentence, no score"] = acc([zero(dict(r, left=[], right=[])) for r in rows])
    A["2 words each side"] = acc([dict(r, left=r["left"][-2:], right=r["right"][:2]) for r in rows])
    for m in lora: m.scaling["default"] = 0.0
    A["LoRA off"] = acc(rows)
    for m, s in zip(lora, scale): m.scaling["default"] = s
    res[name] = A; print(name, A, flush=True); json.dump(res, open(OUT, "w"), indent=1)  # noqa: SIM115 - the handle is kept open or the call shares its statement
