"""MuRIL vectors for each (item, candidate): zero-shot similarity scores, probe features, the shipped l2r score (README.md).

    python -m frontend.experiments.short_sense_pair.encode --sets devs,devr,val,train   # -> outputs/short_sense_pair/enc_<set>.npz

A view of an item: the reply cut to WINDOW words each side, the form's character span in it, and every candidate reply (the
form replaced by one spelling of one meaning) with the candidate's span. Vectors are means over the span's subwords.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from frontend.planner.sense_mlm import _TOKEN, SenseRanker, _shape, families
from shared.paths import OUTPUTS

OUT = OUTPUTS / "short_sense_pair"
WINDOW = 40
MAXLEN = 512


def view(item: dict) -> dict | None:
    words, i = item["words"], item["i"]
    m = _TOKEN.match(words[i])
    if not m:
        return None
    pre, core, dot, rest = m.groups()
    lo, hi = max(0, i - WINDOW), min(len(words), i + WINDOW + 1)
    head = " ".join(words[lo:i]) + (" " if i > lo else "") + pre
    tail = rest + (" " if i + 1 < hi else "") + " ".join(words[i + 1: hi])
    cands = []
    for sense, spellings in families()[item["key"]].items():
        for sp in spellings:
            w = _shape(sp, core)
            cands.append(dict(sense=sense, word=w, text=head + w + tail, span=(len(head), len(head) + len(w))))
    return dict(text=head + core + dot + tail, span=(len(head), len(head) + len(core) + len(dot)), cands=cands)


class Encoder:
    """MuRIL's encoder (the masked LM's ``bert``): CLS and span means of the last layer and of the last 4 layers"""

    def __init__(self, name: str = "google/muril-base-cased", threads: int | None = None, device: str = "cpu"):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.mlm = AutoModelForMaskedLM.from_pretrained(name).to(device).eval()
        self.bert = self.mlm.bert
        self.ranker = SenseRanker(self.tok, self.mlm)

    def run(self, seqs: list[tuple], batch: int = 32) -> list[dict]:
        """seqs: (text_a, text_b | None, span_a | None, span_b | None) -> per seq dict(cls, a_last, a_l4, b_last, b_l4)"""
        torch = self.torch
        order = sorted(range(len(seqs)), key=lambda k: len(seqs[k][0]) + len(seqs[k][1] or ""))
        out: list[dict] = [None] * len(seqs)
        for s in range(0, len(order), batch):
            idx = order[s: s + batch]
            a = [seqs[k][0] for k in idx]
            b = [seqs[k][1] for k in idx]
            pairs = all(x is not None for x in b)
            enc = self.tok(a, b if pairs else None, return_offsets_mapping=True, truncation=True, max_length=MAXLEN,
                           padding=True, return_tensors="pt")
            offs = enc.pop("offset_mapping")
            inputs = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                hs = self.bert(**inputs, output_hidden_states=True).hidden_states
            last = hs[-1].float().cpu()
            l4 = torch.stack(hs[-4:]).float().mean(0).cpu()
            for r, k in enumerate(idx):
                sid = enc.sequence_ids(r)
                rec = dict(cls=last[r, 0].numpy())
                for seg, span, name in ((0, seqs[k][2], "a"), (1, seqs[k][3], "b")):
                    if span is None:
                        continue
                    pos = [t for t, (x, y) in enumerate(offs[r].tolist()) if sid[t] == seg and y > x and x < span[1] and y > span[0]]
                    if not pos:
                        rec[f"{name}_last"] = rec[f"{name}_l4"] = np.zeros(last.shape[-1], dtype=np.float32)
                        rec[f"{name}_miss"] = True
                        continue
                    rec[f"{name}_last"] = last[r, pos].mean(0).numpy()
                    rec[f"{name}_l4"] = l4[r, pos].mean(0).numpy()
                out[k] = rec
        return out


def _cos(x, y):
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))


def encode_set(enc: Encoder, items: list[dict], name: str, single: bool, l2r: bool, out: Path):
    t0 = time.perf_counter()
    views = [view(it) for it in items]
    keep = [k for k, v in enumerate(views) if v is not None]
    flat = [(k, c) for k in keep for c in views[k]["cands"]]
    pair = enc.run([(views[k]["text"], c["text"], views[k]["span"], c["span"]) for k, c in flat])
    t_pair = time.perf_counter() - t0
    feats = dict(cls=np.stack([p["cls"] for p in pair]).astype(np.float16))
    for lay in ("last", "l4"):
        feats[f"f_{lay}"] = np.stack([p[f"a_{lay}"] for p in pair]).astype(np.float16)
        feats[f"c_{lay}"] = np.stack([p[f"b_{lay}"] for p in pair]).astype(np.float16)
        feats[f"sim_pair_{lay}"] = np.array([_cos(p[f"a_{lay}"], p[f"b_{lay}"]) for p in pair], dtype=np.float32)
    t_single = 0.0
    if single:
        t1 = time.perf_counter()
        alone = enc.run([(views[k]["text"], None, views[k]["span"], None) for k in keep])
        cand = enc.run([(c["text"], None, c["span"], None) for _, c in flat])
        t_single = time.perf_counter() - t1
        pos = {k: n for n, k in enumerate(keep)}
        for lay in ("last", "l4"):
            feats[f"sim_single_{lay}"] = np.array([_cos(alone[pos[k]][f"a_{lay}"], c[f"a_{lay}"]) for (k, _), c in zip(flat, cand)],
                                                  dtype=np.float32)
    t_l2r = 0.0
    if l2r:
        t2 = time.perf_counter()
        feats["l2r"] = np.array(enc.ranker.score([(c["text"], *c["span"]) for _, c in flat]), dtype=np.float32)
        t_l2r = time.perf_counter() - t2
    miss = sum(1 for p in pair if p.get("a_miss") or p.get("b_miss"))
    np.savez_compressed(out / f"enc_{name}.npz", **feats)
    with (out / f"enc_{name}.jsonl").open("w", encoding="utf-8") as fh:
        for k, c in flat:
            it = items[k]
            fh.write(json.dumps(dict(id=it["id"], set=it["set"], split=it["split"], key=it["key"], gold=it["sense"],
                                     sense=c["sense"], word=c["word"], family=it.get("family"), how=it.get("how"),
                                     pair=it.get("pair")), ensure_ascii=False, sort_keys=True) + "\n")
    n = len(keep)
    meta = dict(items=len(items), encoded=n, cands=len(flat), span_missed=miss, device=enc.device,
                ms_per_form=dict(pair=1000 * t_pair / max(1, n), single=1000 * t_single / max(1, n), l2r=1000 * t_l2r / max(1, n)))
    (out / f"enc_{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(name, meta, flush=True)


def items_for(name: str, data_path: Path | None = None) -> list[dict]:
    from . import data, evalsets
    if name == "devs":
        return evalsets.devs()
    if name == "devr":
        return evalsets.devr()
    rows = data.load(name, data_path or OUT / "contraction.jsonl")
    return [dict(id=r["id"], set="contraction", split=r["split"], key=r["key"], sense=r["sense"], words=r["text"].split(),
                 i=r["i"], pair=None) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="devs,devr,val,train")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--data", help="contraction.jsonl (default: OUT's)")
    ap.add_argument("--model", default="google/muril-base-cased")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    enc = Encoder(a.model, threads=a.threads, device=a.device)
    for name in a.sets.split(","):
        items = items_for(name, Path(a.data) if a.data else None)
        if a.limit:
            items = items[: a.limit]
        encode_set(enc, items, name + (f"_lim{a.limit}" if a.limit else ""), single=name != "train",
                   l2r=name in ("devr", "val"), out=out)


if __name__ == "__main__":
    main()
