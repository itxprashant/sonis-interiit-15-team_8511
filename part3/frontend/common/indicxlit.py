"""AI4Bharat IndicXlit (en -> Indic, v1.0, fairseq transformer, 11M params) in plain PyTorch: no fairseq needed.

    xl = IndicXlit(model_dir)                 # the unzipped indicxlit-en-indic-v1.0 release (corpus-bin/, transformer/)
    xl.nbest(["aapka", "kal"], "hi", k=8)     # -> [[(native, score), ...] best first, ...]

Same inputs and scores as the package's ``custom_interactive.Transliterator`` (beam search, length-normalised log-prob
printed in base 2): the word is lowercased, split into characters and prefixed with ``__<lang>__``. Checked against
the fairseq beam-8 candidates of the MuRIL-rerank study (see ``frontend/common/tests/test_indicxlit.py``).
Weights: https://github.com/AI4Bharat/IndicXlit/releases/download/v1.0/indicxlit-en-indic-v1.0.zip (127 MB).
"""
from __future__ import annotations

import argparse
import math
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# order of the language tokens appended to both dictionaries (the package's models/en2indic/lang_list.txt)
LANG_LIST = ["en", "as", "bn", "brx", "gom", "gu", "hi", "kn", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa",
             "sd", "si", "ta", "te", "ur"]
BOS, PAD, EOS, UNK = 0, 1, 2, 3


def _dictionary(path: Path) -> list[str]:
    syms = ["<s>", "<pad>", "</s>", "<unk>"]
    syms += [line.rsplit(" ", 1)[0] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return syms + [f"__{lang}__" for lang in LANG_LIST]


def _sinusoidal(n_pos: int, dim: int) -> torch.Tensor:
    """fairseq SinusoidalPositionalEmbedding table (row = position, padding row 1 is zero)."""
    half = dim // 2
    freq = torch.exp(torch.arange(half, dtype=torch.float) * -(math.log(10000) / (half - 1)))
    ang = torch.arange(n_pos, dtype=torch.float).unsqueeze(1) * freq.unsqueeze(0)
    emb = torch.cat([torch.sin(ang), torch.cos(ang)], 1)
    emb[PAD] = 0
    return emb


def _positions(tokens: torch.Tensor) -> torch.Tensor:
    mask = tokens.ne(PAD).long()
    return torch.cumsum(mask, 1) * mask + PAD


class _Attn(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.d, self.h, self.dh = d, heads, d // heads
        self.scale = self.dh ** -0.5
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(d, d) for _ in range(4))
        self._qkv_w: torch.Tensor | None = None
        self._qkv_b: torch.Tensor | None = None

    def fuse_qkv(self):
        self._qkv_w = torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], 0).contiguous()
        self._qkv_b = torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias], 0).contiguous()

    def forward(self, x, mem, key_pad=None, causal=False):
        B, T, D = x.shape
        S = mem.shape[1]
        q = (self.q_proj(x) * self.scale).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.k_proj(mem).view(B, S, self.h, self.dh).transpose(1, 2)
        v = self.v_proj(mem).view(B, S, self.h, self.dh).transpose(1, 2)
        att = q @ k.transpose(-1, -2)
        if key_pad is not None:
            att = att.masked_fill(key_pad[:, None, None, :], float("-inf"))
        if causal:
            att = att.masked_fill(torch.ones(T, S, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
        out = torch.softmax(att.float(), -1).to(v.dtype) @ v
        return self.out_proj(out.transpose(1, 2).reshape(B, T, D))

    def project_kv(self, mem):
        B, S, _ = mem.shape
        k_t = self.k_proj(mem).view(B, S, self.h, self.dh).permute(0, 2, 3, 1).contiguous()
        v = self.v_proj(mem).view(B, S, self.h, self.dh).transpose(1, 2).contiguous()
        return k_t, v

    def self_step(self, x, k_cache, v_cache, step: int):
        N, _, D = x.shape
        if self._qkv_w is not None:
            qkv = F.linear(x, self._qkv_w, self._qkv_b)
            q, k, v = qkv.split(D, dim=-1)
            q = (q * self.scale).view(N, 1, self.h, self.dh).transpose(1, 2)
            k = k.view(N, 1, self.h, self.dh).transpose(1, 2)
            v = v.view(N, 1, self.h, self.dh).transpose(1, 2)
        else:
            q = (self.q_proj(x) * self.scale).view(N, 1, self.h, self.dh).transpose(1, 2)
            k = self.k_proj(x).view(N, 1, self.h, self.dh).transpose(1, 2)
            v = self.v_proj(x).view(N, 1, self.h, self.dh).transpose(1, 2)
        end = step + 1
        k_cache[:, :, step:end, :] = k
        v_cache[:, :, step:end, :] = v
        att = q @ k_cache[:, :, :end, :].transpose(-1, -2)
        out = torch.softmax(att.float(), -1).to(v.dtype) @ v_cache[:, :, :end, :]
        return self.out_proj(out.transpose(1, 2).reshape(N, 1, D))

    def cross_step(self, x, enc_k_t, enc_v, key_pad_4d=None):
        N, _, D = x.shape
        q = (self.q_proj(x) * self.scale).view(N, 1, self.h, self.dh).transpose(1, 2)
        att = q @ enc_k_t
        if key_pad_4d is not None:
            att = att.masked_fill(key_pad_4d, float("-inf"))
        out = torch.softmax(att.float(), -1).to(enc_v.dtype) @ enc_v
        return self.out_proj(out.transpose(1, 2).reshape(N, 1, D))


class _Layer(nn.Module):
    def __init__(self, d, heads, ff, cross):
        super().__init__()
        self.self_attn, self.self_attn_layer_norm = _Attn(d, heads), nn.LayerNorm(d)
        if cross:
            self.encoder_attn, self.encoder_attn_layer_norm = _Attn(d, heads), nn.LayerNorm(d)
        self.fc1, self.fc2, self.final_layer_norm = nn.Linear(d, ff), nn.Linear(ff, d), nn.LayerNorm(d)

    def forward(self, x, pad=None, mem=None, mem_pad=None, causal=False):
        h = self.self_attn_layer_norm(x)
        x = x + self.self_attn(h, h, pad, causal)
        if mem is not None:
            x = x + self.encoder_attn(self.encoder_attn_layer_norm(x), mem, mem_pad)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))

    def step(self, x, k_cache, v_cache, step: int, enc_k_t, enc_v, mem_pad_4d=None):
        h = self.self_attn_layer_norm(x)
        x = x + self.self_attn.self_step(h, k_cache, v_cache, step)
        x = x + self.encoder_attn.cross_step(self.encoder_attn_layer_norm(x), enc_k_t, enc_v, mem_pad_4d)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class _Stack(nn.Module):
    def __init__(self, n_vocab, d, heads, ff, layers, cross):
        super().__init__()
        self.embed_tokens = nn.Embedding(n_vocab, d, padding_idx=PAD)
        self.layernorm_embedding = nn.LayerNorm(d)
        self.layers = nn.ModuleList(_Layer(d, heads, ff, cross) for _ in range(layers))
        self.layer_norm = nn.LayerNorm(d)
        if cross:
            self.output_projection = nn.Linear(d, n_vocab, bias=False)
        self.register_buffer("pos", _sinusoidal(1026, d), persistent=False)
        self.scale = math.sqrt(d)

    def embed(self, tokens, positions):
        return self.layernorm_embedding(self.embed_tokens(tokens) * self.scale + self.pos[positions])

    def embed_step(self, tokens, pos_idx: int):
        return self.layernorm_embedding(self.embed_tokens(tokens) * self.scale + self.pos[pos_idx])


class IndicXlit:
    def __init__(self, model_dir: str | Path, device: str | None = None):
        model_dir = Path(model_dir)
        root = next((p.parent for p in model_dir.rglob("corpus-bin")), model_dir)
        torch.serialization.add_safe_globals([argparse.Namespace])          # the checkpoint stores its args
        ck = torch.load(root / "transformer" / "indicxlit.pt", map_location="cpu", weights_only=True)
        a = ck["cfg"]["model"]
        self.src = _dictionary(root / "corpus-bin" / "dict.en.txt")
        self.tgt = _dictionary(root / "corpus-bin" / "dict.hi.txt")           # one shared Indic target dictionary
        self.src_i = {s: i for i, s in enumerate(self.src)}
        d, heads = a.encoder_embed_dim, a.encoder_attention_heads
        self.enc = _Stack(len(self.src), d, heads, a.encoder_ffn_embed_dim, a.encoder_layers, cross=False)
        self.dec = _Stack(len(self.tgt), a.decoder_embed_dim, a.decoder_attention_heads, a.decoder_ffn_embed_dim,
                          a.decoder_layers, cross=True)
        sd = {k: v for k, v in ck["model"].items() if not k.endswith(("version", "_float_tensor"))}
        missing = self.enc.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=False)
        assert not missing.unexpected_keys and set(missing.missing_keys) <= {"pos"}, missing
        missing = self.dec.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("decoder.")}, strict=False)
        assert not missing.unexpected_keys and set(missing.missing_keys) <= {"pos"}, missing
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.enc.to(self.device).eval(); self.dec.to(self.device).eval()
        for layer in self.dec.layers:
            layer.self_attn.fuse_qkv()

    # ------------------------------------------------------------------ model
    def _encode(self, src):
        pad = src.eq(PAD)
        x = self.enc.embed(src, _positions(src))
        x = x.masked_fill(pad.unsqueeze(-1), 0)
        for layer in self.enc.layers:
            x = layer(x, pad)
        return self.enc.layer_norm(x), pad

    def _decode_last(self, prev, mem, mem_pad):
        """log-probs of the next token after `prev` [N, t] (no incremental cache: words are short)."""
        x = self.dec.embed(prev, _positions(prev))
        for layer in self.dec.layers:
            x = layer(x, None, mem, mem_pad, causal=True)
        x = self.dec.layer_norm(x[:, -1])
        return torch.log_softmax(self.dec.output_projection(x).float(), -1)

    # ------------------------------------------------------------------ search
    def _src_ids(self, word, lang):
        ids = [self.src_i[f"__{lang}__"]] + [self.src_i.get(c, UNK) for c in word.lower()]
        return ids[:200] + [EOS]

    @torch.inference_mode()
    def _beam(self, words, lang, k, max_len=60):
        n = len(words)
        rows = [self._src_ids(w, lang) for w in words]
        S = max(map(len, rows))
        src = torch.tensor([[PAD] * (S - len(r)) + r for r in rows], device=self.device)       # left-padded
        mem, mem_pad = self._encode(src)
        has_pad = bool(mem_pad.any())
        enc_kv_base = [layer.encoder_attn.project_kv(mem) for layer in self.dec.layers]
        enc_kv = [(kt.repeat_interleave(k, 0), v.repeat_interleave(k, 0)) for kt, v in enc_kv_base]
        mem_pad_4d = mem_pad.repeat_interleave(k, 0)[:, None, None, :] if has_pad else None

        n_layers = len(self.dec.layers)
        attn0 = self.dec.layers[0].self_attn
        kv = torch.empty((2 * n_layers, n * k, attn0.h, max_len + 1, attn0.dh), device=self.device, dtype=mem.dtype)

        cur_tok = torch.full((n * k, 1), EOS, dtype=torch.long, device=self.device)
        scores = torch.zeros(n, k, device=self.device)
        scores[:, 1:] = float("-inf")                                    # step 0: only one live beam per word
        seqs: list[list[int]] = [[] for _ in range(n * k)]
        done = [[] for _ in range(n)]
        live = [True] * n
        V = len(self.tgt)
        neg_inf = float("-inf")

        for step in range(max_len + 1):
            # Step 0 has only 1 live beam per word (beam 0); run on [n, 1] then expand to [n*k]
            if step == 0:
                x = self.dec.embed_step(cur_tok[::k], 2)
                mp0 = mem_pad[:, None, None, :] if has_pad else None
                for li, layer in enumerate(self.dec.layers):
                    kc0 = kv[2 * li, ::k]
                    vc0 = kv[2 * li + 1, ::k]
                    ek, ev = enc_kv_base[li]
                    x = layer.step(x, kc0, vc0, 0, ek, ev, mp0)
                # Copy step-0 K/V into all k beam slots
                kv[:, :, :, 0:1, :] = kv[:, ::k, :, 0:1, :].repeat_interleave(k, 1)
                x = self.dec.layer_norm(x[:, 0])
                lp0 = torch.log_softmax(self.dec.output_projection(x).float(), -1)
                lp0[:, PAD] = neg_inf; lp0[:, BOS] = neg_inf; lp0[:, EOS] = neg_inf
                top, idx = lp0.topk(min(2 * k, V), 1)
            else:
                x = self.dec.embed_step(cur_tok, step + 2)
                for li, layer in enumerate(self.dec.layers):
                    ek, ev = enc_kv[li]
                    x = layer.step(x, kv[2 * li], kv[2 * li + 1], step, ek, ev, mem_pad_4d)
                x = self.dec.layer_norm(x[:, 0])
                lp = torch.log_softmax(self.dec.output_projection(x).float(), -1)
                lp[:, PAD] = neg_inf; lp[:, BOS] = neg_inf
                if step == max_len:
                    keep = lp[:, EOS].clone(); lp.fill_(neg_inf); lp[:, EOS] = keep
                cand = (scores.view(-1, 1) + lp).view(n, k * V)
                top, idx = cand.topk(2 * k, 1)

            top_l, idx_l = top.tolist(), idx.tolist()
            ns_list: list[float] = []
            nr_list: list[int] = []
            nt_list: list[int] = []
            new_seqs: list[list[int]] = []
            any_live = False

            for b in range(n):
                base_row = b * k
                if not live[b]:
                    ns_list.extend([neg_inf] * k)
                    nr_list.extend([base_row] * k)
                    nt_list.extend([EOS] * k)
                    new_seqs.extend([[]] * k)
                    continue
                slot = 0
                for rank, (s, ix) in enumerate(zip(top_l[b], idx_l[b])):
                    if s == neg_inf:
                        break
                    bm, t = (0, ix) if step == 0 else divmod(ix, V)
                    if t == EOS:                                         # fairseq: EOS counts only in the top k
                        if rank < k and len(done[b]) < k:
                            done[b].append((s / (step + 1), seqs[base_row + bm]))
                        continue
                    if slot < k:
                        ns_list.append(s)
                        nr_list.append(base_row + bm)
                        nt_list.append(t)
                        new_seqs.append(seqs[base_row + bm] + [t])
                        slot += 1
                while slot < k:
                    ns_list.append(neg_inf)
                    nr_list.append(base_row)
                    nt_list.append(EOS)
                    new_seqs.append([])
                    slot += 1
                if len(done[b]) >= k:
                    live[b] = False
                    for j in range(len(ns_list) - k, len(ns_list)):
                        ns_list[j] = neg_inf
                else:
                    any_live = True

            if not any_live:
                break
            seqs = new_seqs
            scores = torch.tensor(ns_list, dtype=torch.float32, device=self.device).view(n, k)
            cur_tok = torch.tensor(nt_list, dtype=torch.long, device=self.device).view(n * k, 1)
            if step > 0:
                rows_flat = torch.tensor(nr_list, dtype=torch.long, device=self.device)
                kv[:, :, :, :step + 1, :] = kv[:, rows_flat, :, :step + 1, :]

        out = []
        for b in range(n):
            hyps = sorted(done[b], key=lambda x: -x[0])
            res, seen = [], set()
            for s, seq in hyps:
                text = "".join(self.tgt[t] for t in seq if t > UNK and not self.tgt[t].startswith("__"))
                if text and text not in seen:
                    seen.add(text); res.append((text, s / math.log(2)))
            out.append(res)
        return out

    def nbest(self, words: list[str], lang: str, k: int = 8, batch: int = 128) -> list[list[tuple[str, float]]]:
        """Top-k (native, base-2 length-normalised log-prob) per word, best first, duplicates removed."""
        assert lang in LANG_LIST and lang != "en", lang
        uniq = sorted({w.lower() for w in words})
        step = min(batch, max(16, 512 // max(k, 1)))
        got = {}
        for i in range(0, len(uniq), step):
            chunk = uniq[i:i + step]
            for w, res in zip(chunk, self._beam(chunk, lang, k)):
                got[w] = res
        return [got[w.lower()] or [(w, 0.0)] for w in words]


@lru_cache(maxsize=2)
def load(model_dir: str, device: str | None = None) -> IndicXlit:
    return IndicXlit(model_dir, device)
