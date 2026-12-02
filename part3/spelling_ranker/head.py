"""Spelling ranker on the tagger's own MuRIL: a LoRA adapter + one scoring layer; no second MuRIL.

    rk = HeadRanker(tagger, head_dir)                 # head_dir: adapter/adapter_model.safetensors, head.pt
    rk.pick(ctx, [(i, typed, [(native, xlit_score), ...]), ...])   # -> index of the chosen candidate per decision

Each candidate is scored in place, one row per candidate:   [CLS] left  CANDIDATE  right [SEP] typed [SEP]
score = w . mean(hidden states of the candidate's pieces) + a * xlit_score        (trained by cross-entropy over a
word's candidates; training code and data: this folder, README.md).

The adapter sits on the query and value layers of the tagger's encoder and is switched on only while ranking, so
the tagger's labels are what they were. Not safe to rank and tag at the same moment in two threads.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

W = 24                                                          # context words kept on each side
LEFT, RIGHT, CAND, ORIG = 56, 40, 40, 24                        # piece budgets, as trained


class _Lora(nn.Module):
    """A linear layer plus its low-rank update, added only while ``switch[0]`` is true."""

    def __init__(self, base, a, b, scale, switch):
        super().__init__()
        self.base, self.scale, self.switch = base, scale, switch
        self.register_buffer("a", a, persistent=False); self.register_buffer("b", b, persistent=False)

    def forward(self, x):
        y = self.base(x)
        if not self.switch[0]:
            return y
        return y + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale


class HeadRanker:
    def __init__(self, tagger, head_dir: str | Path, rows: int = 256):
        import json

        from safetensors.torch import load_file
        d = Path(head_dir)
        cfg = json.loads((d / "adapter" / "adapter_config.json").read_text(encoding="utf-8"))
        scale = cfg["lora_alpha"] / cfg["r"]
        sd = load_file(str(d / "adapter" / "adapter_model.safetensors"))
        self.tok, self.enc, self.device, self.rows = tagger.tok, tagger.net.enc, tagger.device, rows
        self.switch = [False]
        n = 0
        for li, layer in enumerate(self.enc.encoder.layer):
            att = layer.attention.self
            for name in cfg["target_modules"]:
                key = f"base_model.model.encoder.layer.{li}.attention.self.{name}.lora_"
                setattr(att, name, _Lora(getattr(att, name), sd[key + "A.weight"], sd[key + "B.weight"], scale, self.switch)
                        .to(self.device))
                n += 2
        assert n == len(sd), (n, len(sd))
        head = torch.load(d / "head.pt", map_location="cpu", weights_only=True)
        self.w = head["w"]["weight"].float().view(-1).to(self.device); self.b = float(head["w"]["bias"])
        self.a = float(head["a"])
        self._wp: dict[str, list[int]] = {}

    def _pieces(self, w):
        if w not in self._wp:
            if len(self._wp) > 200_000: self._wp.clear()
            self._wp[w] = self.tok.convert_tokens_to_ids(self.tok.tokenize(w)) or [self.tok.unk_token_id]
        return self._wp[w]

    def _words(self, ws):
        return [x for w in ws for x in self._pieces(w)]

    @torch.no_grad()
    def scores(self, ctx: list[str], jobs: list[tuple[int, str, list[tuple[str, float]]]]) -> list[list[float]]:
        """Per decision (position in ctx, typed word, candidates with their IndicXlit scores): a score per candidate."""
        t = self.tok
        seqs, feat = [], []
        for i, typed, cands in jobs:
            left = [t.cls_token_id] + self._words(ctx[max(0, i - W):i])[-LEFT:]
            right = self._words(ctx[i + 1:i + 1 + W])[:RIGHT] + [t.sep_token_id]
            orig = self._words(typed.split())[:ORIG] + [t.sep_token_id]
            for cand, s in cands:
                c = self._words(cand.split())[:CAND]
                seqs.append((left + c + right + orig, len(left) + len(c) + len(right), len(left), len(left) + len(c)))
                feat.append(s)
        out = []
        self.switch[0] = True
        try:
            for at in range(0, len(seqs), self.rows):
                part = seqs[at:at + self.rows]
                T = max(len(s[0]) for s in part)
                ids = torch.tensor([s[0] + [t.pad_token_id] * (T - len(s[0])) for s in part], device=self.device)
                pos = torch.arange(T, device=self.device).unsqueeze(0)
                n, first, a, b = (torch.tensor([s[k] if k else len(s[0]) for s in part], device=self.device).unsqueeze(1)
                                  for k in range(4))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device != "cpu"):
                    h = self.enc(input_ids=ids, attention_mask=(pos < n).long(),
                                 token_type_ids=((pos >= first) & (pos < n)).long()).last_hidden_state.float()
                cm = ((pos >= a) & (pos < b)).float()
                pooled = (h * cm.unsqueeze(-1)).sum(1) / cm.sum(1, keepdim=True).clamp(min=1)
                out += (pooled @ self.w + self.b).tolist()
        finally:
            self.switch[0] = False
        res, at = [], 0
        for _, _, cands in jobs:
            res.append([out[at + k] + self.a * feat[at + k] for k in range(len(cands))]); at += len(cands)
        return res

    def pick(self, ctx, jobs) -> list[int]:
        return [max(range(len(s)), key=lambda k: s[k]) for s in self.scores(ctx, jobs)]
