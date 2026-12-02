"""Cache what the analysis needs, once: for every word of the probe-training and held-out sentences, the tagger's hidden
state at layers 8 and 12 (first piece of the word) and the tagger's own output scores (emissions over its 72 labels).

    python encode.py <tagger_dir> <corpus.jsonl.gz> <cache_dir>

Sentences: every word's Gemma label is confident (mask all 1), 2..120 words. Held-out = dev, test_in, test_b, test_c.
Probe-training = 9,000 train-split sentences (two thirds hold a span), same sampling as ../all_spans.py.
One pass per sentence, 256 pieces at most (as ../../type_choice/tag.py).
"""
import gzip
import json
import random
import sys

import torch

from tagger.muril import MurilTagger

TAG, CORPUS, OUT = sys.argv[1:4]
N_TRAIN, LAYERS = 9000, (8, 12)
torch.set_num_threads(4); torch.manual_seed(0); rng = random.Random(0)
HELD = {"dev", "test_in", "test_b", "test_c"}
held, pool_span, pool_any = [], [], []
with gzip.open(CORPUS, "rt", encoding="utf-8") as _fh:
    for l in _fh:
        r = json.loads(l)
        if not all(r["mask"]) or not 2 <= len(r["tokens"]) <= 120: continue
        if r["split"] in HELD: held.append(r)
        elif r["split"] == "train" and rng.random() < 0.08: (pool_span if any(t != "PLAIN" for t in r["tags"]) else pool_any).append(r)
rng.shuffle(pool_span); rng.shuffle(pool_any)
train = pool_span[:N_TRAIN * 2 // 3] + pool_any[:N_TRAIN // 3]
print("train", len(train), "held", len(held), flush=True)
t = MurilTagger(TAG, device="cpu")


@torch.no_grad()
def encode(rows, name):
    feats, ems, kept, n = {L: [] for L in LAYERS}, [], [], 0
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["tokens"]))
    for a in range(0, len(order), 48):
        part = [rows[i] for i in order[a:a + 48]]
        e = t.tok([r["tokens"] for r in part], is_split_into_words=True, truncation=True, max_length=256, padding=True, return_tensors="pt")
        hs = t.net.enc(input_ids=e["input_ids"], attention_mask=e["attention_mask"], output_hidden_states=True).hidden_states
        for b, r in enumerate(part):
            seen, pos = set(), []
            for p, w in enumerate(e.word_ids(b)):
                if w is not None and w not in seen: seen.add(w); pos.append(p)
            if len(pos) != len(r["tokens"]): continue
            kept.append(dict(r, first=n)); n += len(pos)
            for L in LAYERS: feats[L].append(hs[L][b, pos].half())
            ems.append(t.net.head(hs[12][b, pos].float()))
        if (a // 48) % 40 == 0: print(" ", name, a, len(order), flush=True)
    torch.save(dict(rows=kept, em=torch.cat(ems), **{f"L{L}": torch.cat(v) for L, v in feats.items()}), f"{OUT}/{name}.pt")


encode(train, "train"); encode(held, "held")
torch.save({"labels": t.labels, "trans": t.net.crf.trans.data, "start": t.net.crf.start.data, "end": t.net.crf.end.data}, f"{OUT}/crf.pt")
print("done", flush=True)
