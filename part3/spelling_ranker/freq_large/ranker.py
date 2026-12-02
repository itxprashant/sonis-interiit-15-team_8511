"""Final spelling ranker (2 Dec): LoRA r16 (query, value) on the UNTRAINED MuRIL-large + a frequency MLP, picking among IndicXlit's
spellings of a romanised Hindi / Tamil word. Inference wrapper around the exact training code in train/ (abl3.py, abl4.py), so the
scores match training bit for bit.

    rk = FreqRanker.load(run_dir, base_enc, table)          # run_dir has best.pt (LoRA + head); base_enc = MuRIL-large folder
    out = rk.rank(lang, ctx, jobs)                           # one dict per job (see rank)

Per word: IndicXlit's 16 (candidate, score) -> sort by score + w*log(count+.5) (w = .2 hi, .3 ta; count = background + 5 x chat)
-> keep the top 6 -> score each with [CLS] left CANDIDATE right [SEP] typed [SEP] through MuRIL-large+LoRA, mean-pool the candidate,
+ a x IndicXlit score + MLP(8 frequency features) -> softmax over the 6. ``fallback`` marks the words to send to the E4B fallback:
ranker probability < 0.8 OR the pick is not a known word (count 0 in the table) (research: RESULTS.md section 20).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "train"))
import abl3  # noqa: E402
import abl4  # noqa: E402
from keys import eq2  # noqa: E402

W = 24                     # context words on each side (as the training decisions were built)
K = 6                      # options the ranker sees
P_MIN = 0.8                # fallback gate: ranker probability below this -> E4B
TABLE = HERE / "data" / "freq_table.json.gz"


class FreqRanker:
    def __init__(self, net, coder, tables, device):
        self.net, self.coder, self.T, self.device = net, coder, tables, device

    @classmethod
    def load(cls, run_dir: str | os.PathLike, base_enc: str | os.PathLike, table: str | os.PathLike = TABLE,
             device: str | None = None) -> "FreqRanker":
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        os.environ["BASE_ENC"] = str(base_enc)
        abl3.ARMS["lora16_large"] = ("point", "hf:" + str(base_enc), "lora16", 2e-4)
        base, c0, _, _ = abl3.build("lora16_large", None, "cpu")
        net = abl4.Net4(base, 1)
        sd = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=True)
        res = net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
        bad = [k for k in res.missing_keys if "lora_" in k or not k.startswith("enc.")]
        if bad or res.unexpected_keys: raise RuntimeError(f"weights do not fit: missing {bad[:5]} unexpected {res.unexpected_keys[:5]}")
        net.to(device).eval()
        return cls(net, abl4.Coder4(c0.tok, c0.kind, c0.bert), abl4.tables(str(table)), device)

    def count(self, lang: str, word: str) -> int:
        bg, ch = self.T[lang]; k = eq2(lang, word)
        return bg.get(k, 0) + ch.get(k, 0)

    @torch.no_grad()
    def rank(self, lang: str, ctx: list[str], jobs: list[tuple[int, str, list[tuple[str, float]]]], bs: int = 64) -> list[dict]:
        """lang 'hi' | 'ta'. ctx: the reply's words, each romanised hi/ta word already replaced by its function-word table form or
        IndicXlit's first choice, English words as typed (exactly as the training decisions were built). jobs: (position in ctx,
        typed word, IndicXlit's 16 (native, score) in IndicXlit's order). Returns per job: pick (native), index (in the 16),
        prob (softmax over the 6), count (table count of the pick), fallback (bool), options [(native, prob)] best first."""
        rows = []
        for i, typed, cands in jobs:
            r = dict(lang=lang, left=ctx[max(0, i - W):i], right=ctx[i + 1:i + 1 + W], orig=typed,
                     cands=[c for c, _ in cands][:16], feat=[float(s) for _, s in cands][:16])
            abl4.prep(r, self.T, K, True, False); r["a2"] = []
            rows.append(r)
        out = []
        for s in range(0, len(rows), bs):
            part = rows[s:s + bs]
            *xs, _ = self.coder.batch(part, self.device)
            t = self.net(*xs, str(self.device).startswith("cuda")).float()
            for r, v in zip(part, t):
                v = v[:len(r["cands"])]; p = torch.softmax(v, -1); j = int(p.argmax())
                pick = r["cands"][j]; c = self.count(lang, pick); pj = float(p[j])
                out.append(dict(pick=pick, index=r["order"][j], prob=round(pj, 4), count=c, fallback=pj < P_MIN or c == 0,
                                options=sorted(zip(r["cands"], [round(float(x), 4) for x in p]), key=lambda x: -x[1])))
        return out
