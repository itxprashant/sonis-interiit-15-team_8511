"""IndicXlit's spellings of a romanised word ranked by a spelling adapter (spelling_ranker/: LoRA r16 on query / value + one
scoring layer) on its own view of an encoder (shared/encoder_base.py): ``RIME_XLIT=head`` (2 Dec; a research option, its weights are
not shipped: set ``$SPELL_HEAD`` yourself; the shipped spelling ranker is ``RIME_XLIT=freq``, ``frontend/common/spell_freq.py``).

    head = SpellHead.load()                       # $SPELL_HEAD, else models/spell_head; tagger=tg for an adapter trained on a tagger
    head.pick(ctx_words, [(i, typed, [(native, xlit_score), ...]), ...])    # -> index of the chosen candidate per decision

The folder is what ``spelling_ranker/train/train.py`` saves (adapter/, head.pt, config.json). Its ``tagger_dir`` says which encoder
it was trained on, and the adapter goes on a view of that encoder:
* a public encoder folder (``spell_rawL``: raw MuRIL-large, the shared base) -> a view of the shared base, found as the adapter
  tagger's base, else ``$RIME_SHARED_ENCODER``, else the folder named in config.json. No tagger needed (the bench's xlit stage).
* a final_v7 checkpoint (``spell_C8L``: C8L's encoder) -> a view of the loaded tagger's own encoder; the tagger must be a full
  fine-tune (passing an adapter tagger is an error, not a silent misread).
The view's query / value layers carry the update all the time; the tagger's encoder and every other view are untouched, so
tagging and ranking can run in parallel. Each candidate is one row ``[CLS] left CANDIDATE right [SEP] typed [SEP]``;
score = w . mean(candidate's hidden states) + a * xlit_score, exactly as trained (spelling_ranker/head.py is the older research
copy that switched the tagger's own layers on and off).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

W = 24                                                          # context words kept on each side
LEFT, RIGHT, CAND, ORIG = 56, 40, 40, 24                        # piece budgets, as trained


def default_dir() -> Path:
    """``$SPELL_HEAD``, else ``models/spell_head`` (not shipped: a research option)"""
    from shared.paths import MODELS
    return Path(os.environ.get("SPELL_HEAD") or MODELS / "spell_head")


def check_dir(path: str | Path | None = None) -> Path:
    """the adapter folder, or FileNotFoundError before anything loads"""
    d = Path(path) if path else default_dir()
    if not all((d / f).is_file() for f in ("config.json", "head.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors")):
        raise FileNotFoundError(f"RIME_XLIT=head (a research option: its weights are not shipped) needs a spelling adapter folder ({d}: "
                                f"config.json, head.pt, adapter/): set SPELL_HEAD, or RIME_XLIT=freq (the shipped spelling ranker)")
    return d


class _Lora(nn.Module):
    """a frozen linear plus its low-rank update (always on: this module lives in the ranker's own view)"""

    def __init__(self, base, a, b, scale):
        super().__init__()
        self.base, self.scale = base, scale
        self.register_buffer("a", a, persistent=False); self.register_buffer("b", b, persistent=False)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale


class SpellHead:
    def __init__(self, enc, tok, head_dir: str | Path, device: str, rows: int = 256):
        """``enc``: this ranker's own encoder view (``encoder_base.view`` / ``view_of``); its query / value layers are wrapped here"""
        from safetensors.torch import load_file
        d = Path(head_dir)
        cfg = json.loads((d / "adapter" / "adapter_config.json").read_text(encoding="utf-8"))
        scale = cfg["lora_alpha"] / cfg["r"]
        sd = load_file(str(d / "adapter" / "adapter_model.safetensors"))
        self.tok, self.enc, self.device, self.rows = tok, enc, device, rows
        n = 0
        for li, layer in enumerate(self.enc.encoder.layer):
            att = layer.attention.self
            for name in cfg["target_modules"]:
                key = f"base_model.model.encoder.layer.{li}.attention.self.{name}.lora_"
                setattr(att, name, _Lora(getattr(att, name), sd[key + "A.weight"], sd[key + "B.weight"], scale).to(device))
                n += 2
        assert n == len(sd), (n, len(sd))
        head = torch.load(d / "head.pt", map_location="cpu", weights_only=True)
        self.w = head["w"]["weight"].float().view(-1).to(device); self.b = float(head["w"]["bias"]); self.a = float(head["a"])
        self._wp: dict[str, list[int]] = {}

    @classmethod
    def load(cls, head_dir: str | Path | None = None, device: str | None = None, tagger=None) -> SpellHead:
        """the adapter on a view of the encoder it was trained on (module docstring)"""
        from shared import encoder_base
        d = check_dir(head_dir)
        trained_on = str(json.loads((d / "config.json").read_text(encoding="utf-8")).get("tagger_dir", ""))
        if trained_on.endswith(".pt"):
            if tagger is None or getattr(tagger, "adapter", True) or not hasattr(tagger, "net"):
                raise ValueError(f"spelling head {d} was trained on the tagger {trained_on}: it needs that full fine-tuned tagger "
                                 f"loaded (got {type(tagger).__name__ if tagger is not None else None}); use an adapter trained on the shared base")
            return cls(encoder_base.view_of(tagger.net.enc), tagger.tok, d, tagger.device)
        from tagger.v7 import load_tokenizer
        base = (tagger.base if getattr(tagger, "adapter", False) else None) or os.environ.get("RIME_SHARED_ENCODER") or trained_on
        if not (Path(base) / "config.json").is_file():
            raise FileNotFoundError(f"spelling head {d}: its base encoder {base} is missing; set RIME_SHARED_ENCODER")
        device = device or (tagger.device if tagger is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        return cls(encoder_base.view(base, device), load_tokenizer(str(base)), d, device)

    def _pieces(self, w):
        if w not in self._wp:
            if len(self._wp) > 200_000: self._wp.clear()
            self._wp[w] = self.tok.convert_tokens_to_ids(self.tok.tokenize(w)) or [self.tok.unk_token_id]
        return self._wp[w]

    def _words(self, ws):
        return [x for w in ws for x in self._pieces(w)]

    @torch.no_grad()
    def scores(self, ctx: list[str], jobs: list[tuple[int, str, list[tuple[str, float]]]]) -> list[list[float]]:
        """per decision (position in ctx, typed word, candidates with their IndicXlit scores): a score per candidate"""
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
        for at in range(0, len(seqs), self.rows):
            part = seqs[at:at + self.rows]
            T = max(len(s[0]) for s in part)
            ids = torch.tensor([s[0] + [t.pad_token_id] * (T - len(s[0])) for s in part], device=self.device)
            pos = torch.arange(T, device=self.device).unsqueeze(0)
            n, first, a, b = (torch.tensor([s[k] if k else len(s[0]) for s in part], device=self.device).unsqueeze(1) for k in range(4))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
                h = self.enc(input_ids=ids, attention_mask=(pos < n).long(),
                             token_type_ids=((pos >= first) & (pos < n)).long()).last_hidden_state.float()
            cm = ((pos >= a) & (pos < b)).float()
            pooled = (h * cm.unsqueeze(-1)).sum(1) / cm.sum(1, keepdim=True).clamp(min=1)
            out += (pooled @ self.w + self.b).tolist()
        res, at = [], 0
        for _, _, cands in jobs:
            res.append([out[at + k] + self.a * feat[at + k] for k in range(len(cands))]); at += len(cands)
        return res

    def pick(self, ctx, jobs) -> list[int]:
        return [max(range(len(s)), key=lambda k: s[k]) for s in self.scores(ctx, jobs)]
