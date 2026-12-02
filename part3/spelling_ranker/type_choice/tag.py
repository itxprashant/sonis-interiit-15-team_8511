"""Run the V2 tagger over corpus rows and keep, per word, its label, that label's confidence and the top types.

    python tag.py <corpus.jsonl.gz> <out.jsonl> <split,split,...> [max_rows]

Per row: {"id", "labels": [...], "conf": [...], "top": [[[type, p], x3], ...]}. A type's p is the CRF marginal summed
over its B-/I- labels and languages; plain words (HI / EN / TA) are the type "PLAIN".
"""
import gzip
import json
import os
import sys
import time

import torch

from tagger.muril import MurilTagger as Tagger

HERE = __file__.rsplit("/", 1)[0]


def type_of(label):
    return label[2:].split(".")[0] if label[1:2] == "-" else "PLAIN"


class TopTagger(Tagger):
    @torch.no_grad()
    def run_top(self, chunks, k=3):
        enc = self.tok(chunks, is_split_into_words=True, truncation=True, max_length=256, padding=True, return_tensors="pt")
        starts, n_kept = [], []
        for b in range(len(chunks)):
            seen, st = set(), []
            for pos, w in enumerate(enc.word_ids(b)):
                if w is not None and w not in seen:
                    seen.add(w); st.append(pos)
            starts.append(st); n_kept.append(len(st))
        W = max(max(n_kept), 1)
        st = torch.tensor([s + [0] * (W - len(s)) for s in starts])
        wmask = torch.tensor([[1] * n + [0] * (W - n) for n in n_kept]).bool()
        h = self.net.enc(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        g = h.float().gather(1, st.unsqueeze(-1).expand(-1, -1, h.size(-1))) * wmask.unsqueeze(-1)
        em = self.net.head(g).float()
        m0 = wmask.clone(); m0[:, 0] = True
        paths = self.net.crf.decode(em, m0)
        marg = self.net.crf.marginals(em, m0)                       # B x W x labels
        tp = torch.zeros(marg.shape[0], W, len(self.types)).index_add_(2, self.type_ix, marg)
        val, idx = tp.topk(k, -1)
        out = []
        for b, n in enumerate(n_kept):
            p = paths[b][:n]
            out.append(([self.labels[x] for x in p], [float(marg[b, i, x]) for i, x in enumerate(p)],
                        [[[self.types[int(idx[b, i, j])], round(float(val[b, i, j]), 4)] for j in range(k)] for i in range(n)]))
        return out


def main():
    src, dst, splits = sys.argv[1], sys.argv[2], set(sys.argv[3].split(","))
    cap = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    rows = []
    with gzip.open(src, "rt", encoding="utf-8") as _fh:
        for l in _fh:
            r = json.loads(l)
            if r["split"] in splits and all(r["mask"]) and 2 <= len(r["tokens"]) <= 120:
                rows.append(r)
                if cap and len(rows) >= cap: break
    t = TopTagger(os.environ.get("TAGGER_DIR") or HERE + "/tagger_V2_s1234", device="cpu")
    t.types = sorted({type_of(l) for l in t.labels}); t.type_ix = torch.tensor([t.types.index(type_of(l)) for l in t.labels])
    torch.set_num_threads(4)
    rows.sort(key=lambda r: len(r["tokens"]))
    t0 = time.time()
    with open(dst, "w", encoding="utf-8") as f:
        for i in range(0, len(rows), 32):
            part = rows[i:i + 32]
            for r, (lab, cf, top) in zip(part, t.run_top([r["tokens"] for r in part])):
                if len(lab) != len(r["tokens"]): continue           # cut by the length limit
                f.write(json.dumps({"id": r["id"], "labels": lab, "conf": [round(c, 4) for c in cf], "top": top}, ensure_ascii=False, sort_keys=True) + "\n")
            if (i // 32) % 50 == 0: print(i, len(rows), round(time.time() - t0), flush=True)
    print("done", len(rows), round(time.time() - t0))


if __name__ == "__main__":
    main()
