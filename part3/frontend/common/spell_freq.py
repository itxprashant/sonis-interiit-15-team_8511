"""Fast shared-base spelling ranker with frequency MLP (``RIME_XLIT=freq``): LoRA r16 (query, value) on a view of the
shared frozen MuRIL-large encoder (``shared/encoder_base.py``) + 8-feature frequency MLP + E4B fallback gate.

    rk = FreqSpellHead.load()                      # $SPELL_FREQ (best.pt or adapter/+head.pt), $SPELL_FREQ_TABLE
    out = rk.rank("hi", ctx, [(i, typed, cands16), ...])

Exact numerical parity with ``spelling_ranker/freq_large/train/abl4.py`` (``lora16_large``):
1. IndicXlit top-16 candidates sorted by ``xlit_score + w * log(bg + 5 * ch + 0.5)`` (w = 0.2 hi, 0.3 ta); keep top K = 6.
2. Each kept candidate scored as ``[CLS] left CANDIDATE right [SEP] typed [SEP]`` through the shared MuRIL-large view with
   pre-transposed BF16 LoRA adapters (zero PEFT overhead), mean-pooled candidate hidden states:
   ``score = w(pooled) + a * xlit_score + mlp(xf8)``.
3. Softmax over the top 6 -> ``pick``, ``prob``, ``count = bg + ch``, ``fallback = (prob < P_MIN) or (count == 0)``.

Zero extra MuRIL-large weights in VRAM: shares the single frozen MuRIL-large base with ``V7Tagger`` and ``SensePair``.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from shared.paths import MODELS, ROOT

W = 24                                                          # context words kept on each side
LEFT, RIGHT, CAND, ORIG = 56, 40, 40, 24                        # piece budgets, as trained
K = 6                                                           # options scored by the encoder
P_MIN = 0.8                                                     # fallback gate: ranker prob < P_MIN or count == 0
WS = {"hi": 0.2, "ta": 0.3}                                     # frequency sort weight per language

DEFAULT_TABLE = ROOT / "spelling_ranker" / "freq_large" / "data" / "freq_table.json.gz"

# ------------------------------------------------------------------ fast sound-equivalence keys (keys.py eq1 / eq2)
_ZW = dict.fromkeys(map(ord, "\u200c\u200d\u200b\ufeff"))
_RE_YE = re.compile(r"(?<=[\u0900-\u097f])(?<!्)ये(?=ं?$)")
_RE_YI = re.compile(r"(?<=[\u0900-\u097f])(?<!्)यी(?=ं?$)")
_RE_NASALS = tuple(
    (nasal, re.compile(nasal + "्(?=[" + cls + "])"))
    for nasal, cls in (
        ("ङ", "कखगघ"), ("ञ", "चछजझ"), ("ण", "टठडढ"), ("न", "तथदधस"), ("म", "पफबभ"),
    )
)
_RE_IYE = re.compile(r"(?<=[िी])ये")
_RE_IYO = re.compile(r"(?<=[िी])यो")
_EQ2_CACHE: dict[tuple[str, str], str] = {}


def eq1(lang: str, s: str) -> str:
    s = unicodedata.normalize("NFC", s).translate(_ZW)
    if lang == "hi":
        if "ँ" in s:
            s = s.replace("ँ", "ं")
        if "य" in s:
            s = _RE_YE.sub("ए", s)
            s = _RE_YI.sub("ई", s)
    return s


def eq2(lang: str, s: str) -> str:
    """Sound-equivalence key matching ``spelling_ranker/freq_large/train/keys.py::eq2`` exactly."""
    key = (lang, s)
    hit = _EQ2_CACHE.get(key)
    if hit is not None:
        return hit
    out = eq1(lang, s)
    if lang == "hi":
        if "्" in out:
            for nasal, pat in _RE_NASALS:
                if nasal in out:
                    out = pat.sub("ं", out)
        if "य" in out:
            out = _RE_IYE.sub("ए", out)
            out = _RE_IYO.sub("ओ", out)
        if out.endswith("्"):
            out = out[:-1]
    if len(_EQ2_CACHE) > 600_000:
        _EQ2_CACHE.clear()
    _EQ2_CACHE[key] = out
    return out


# ------------------------------------------------------------------ cached frequency table
@lru_cache(maxsize=2)
def load_freq_table(path: str | None = None) -> dict[str, tuple[dict[str, int], dict[str, int]]]:
    """Load and fold ``freq_table.json.gz`` into ``{lang: (bg_dict, ch_dict)}`` keyed by ``eq2``.

    Caches the pre-folded dict in ``$TMPDIR`` keyed by ``(path, size, mtime_ns)`` so subsequent process starts
    load in ~0.2s instead of ~20s.
    """
    import hashlib
    import pickle

    p = Path(path or os.environ.get("SPELL_FREQ_TABLE") or DEFAULT_TABLE)
    if not p.is_file():
        raise FileNotFoundError(f"RIME_XLIT=freq needs the frequency table ({p}): set SPELL_FREQ_TABLE")

    st = p.stat()
    sig = hashlib.sha1(f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}:eq2_v1".encode()).hexdigest()[:16]
    cache_dir = Path(os.environ.get("RIME_CACHE_DIR") or os.environ.get("TMPDIR") or "/tmp")
    cache_file = cache_dir / f"rime_freq_table_{sig}.pkl"
    if cache_file.is_file():
        try:
            with open(cache_file, "rb") as fh:
                return pickle.load(fh)
        except Exception:
            pass

    with gzip.open(p, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    out: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
    for lang in ("hi", "ta"):
        bg: dict[str, int] = {}
        ch: dict[str, int] = {}
        for src, counts in raw[lang].items():
            dst = ch if src == "chat" else bg
            for w, n in counts.items():
                k = eq2(lang, w)
                dst[k] = dst.get(k, 0) + n
        out[lang] = (bg, ch)

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_f = cache_file.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp_f, "wb") as fh:
            pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_f.replace(cache_file)
    except Exception:
        pass
    return out


def default_dir() -> Path:
    """``$SPELL_FREQ``, else the shipped ``weights/spell_freq`` when it is there, else ``models/spell_freq``"""
    if os.environ.get("SPELL_FREQ"):
        return Path(os.environ["SPELL_FREQ"])
    shipped = MODELS.parent / "weights" / "spell_freq"
    return shipped if (shipped / "head.pt").is_file() else MODELS / "spell_freq"


def default_table() -> Path:
    """``$SPELL_FREQ_TABLE``, else ``spelling_ranker/freq_large/data/freq_table.json.gz``"""
    return Path(os.environ.get("SPELL_FREQ_TABLE") or DEFAULT_TABLE)


def check_dir(path: str | Path | None = None, table: str | Path | None = None) -> tuple[Path, Path]:
    """Validate checkpoint folder (``best.pt`` OR ``adapter/`` + ``head.pt``) and frequency table before loading models."""
    d = Path(path) if path else default_dir()
    has_best = (d / "best.pt").is_file()
    has_adapter = all((d / f).is_file() for f in ("head.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"))
    if not (has_best or has_adapter):
        raise FileNotFoundError(
            f"RIME_XLIT=freq needs a spelling ranker folder ({d}: best.pt or adapter/+head.pt): set SPELL_FREQ, or RIME_XLIT=rerank"
        )
    t = Path(table) if table else default_table()
    if not t.is_file():
        raise FileNotFoundError(f"RIME_XLIT=freq needs the frequency table ({t}): set SPELL_FREQ_TABLE")
    return d, t


# ------------------------------------------------------------------ zero-PEFT pre-transposed LoRA linear
class _FastLora(nn.Module):
    """Frozen base linear + pre-scaled, pre-transposed BF16/FP32 LoRA delta (always on in this encoder view)."""

    def __init__(self, base: nn.Module, a: torch.Tensor, b: torch.Tensor, scale: float, fast_dtype: torch.dtype):
        super().__init__()
        self.base = base
        self.register_buffer("a_t", a.float().t().contiguous().to(fast_dtype), persistent=False)
        self.register_buffer("b_t", (b.float() * scale).t().contiguous().to(fast_dtype), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a_t = self.a_t if x.dtype == self.a_t.dtype else self.a_t.to(x.dtype)
        b_t = self.b_t if x.dtype == self.b_t.dtype else self.b_t.to(x.dtype)
        return self.base(x) + (x @ a_t) @ b_t


def _load_weights(d: Path) -> tuple[dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]], float, dict[str, torch.Tensor]]:
    """Read LoRA (A, B) pairs, scale, and head tensors from either ``adapter/`` + ``head.pt`` or ``best.pt``."""
    adapter_cfg = d / "adapter" / "adapter_config.json"
    adapter_st = d / "adapter" / "adapter_model.safetensors"
    head_pt = d / "head.pt"
    if adapter_cfg.is_file() and adapter_st.is_file() and head_pt.is_file():
        from safetensors.torch import load_file
        cfg = json.loads(adapter_cfg.read_text(encoding="utf-8"))
        scale = float(cfg["lora_alpha"]) / float(cfg["r"])
        sd = load_file(str(adapter_st))
        lora: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        pat = re.compile(r"encoder\.layer\.(\d+)\.attention\.self\.(\w+)\.lora_(A|B)\.(?:default\.)?weight$")
        raw_pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        for k, v in sd.items():
            m = pat.search(k)
            if m:
                raw_pairs.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = v
        for key, ab in raw_pairs.items():
            lora[key] = (ab["A"], ab["B"])
        head = torch.load(head_pt, map_location="cpu", weights_only=True)
        return lora, scale, head

    sd = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
    scale = 2.0                                                 # abl3.py: lora_alpha = 2 * r for every LoRA arm
    if adapter_cfg.is_file():
        cfg = json.loads(adapter_cfg.read_text(encoding="utf-8"))
        scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    pat = re.compile(r"encoder\.layer\.(\d+)\.attention\.self\.(\w+)\.lora_(A|B)\.(?:default\.)?weight$")
    raw_pairs = {}
    head: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        m = pat.search(k)
        if m:
            raw_pairs.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = v
        elif not k.startswith("enc."):
            head[k] = v
    lora = {key: (ab["A"], ab["B"]) for key, ab in raw_pairs.items()}
    return lora, scale, head


def _resolve_base(d: Path, base_enc: str | Path | None, tagger=None) -> str:
    if base_enc:
        return str(base_enc)
    if tagger is not None and getattr(tagger, "adapter", False) and getattr(tagger, "base", None):
        return str(tagger.base)
    env_shared = os.environ.get("RIME_SHARED_ENCODER") or os.environ.get("ENCODER")
    if env_shared:
        return env_shared
    for fname in ("config.json", "log.json"):
        p = d / fname
        if p.is_file():
            meta = json.loads(p.read_text(encoding="utf-8"))
            for key in ("base_enc", "encoder", "tagger_dir"):
                val = str(meta.get(key) or "")
                if val and not val.endswith(".pt") and (Path(val) / "config.json").is_file():
                    return val
    raise FileNotFoundError(f"spelling ranker {d}: cannot locate base MuRIL-large encoder; set RIME_SHARED_ENCODER or ENCODER")


class FreqSpellHead:
    """Shared-base MuRIL-large LoRA r16 + 8-feature frequency MLP spelling ranker."""

    def __init__(self, enc, tok, head_dir: str | Path, tables: dict, device: str, *,
                 rows: int = 256, k: int = K, p_min: float = P_MIN):
        d = Path(head_dir)
        lora, scale, head = _load_weights(d)
        self.tok, self.enc, self.T, self.device = tok, enc, tables, str(device)
        self.rows, self.k, self.p_min = rows, k, p_min
        self._is_cuda = self.device.startswith("cuda")
        self._amp_dtype = (
            torch.bfloat16 if (self._is_cuda and torch.cuda.is_bf16_supported())
            else (torch.float16 if self._is_cuda else torch.float32)
        )
        fast_dtype = self._amp_dtype

        applied = 0
        for li, layer in enumerate(self.enc.encoder.layer):
            att = layer.attention.self
            for name in ("query", "key", "value", "dense"):
                pair = lora.get((li, name))
                if pair is not None:
                    a_w, b_w = pair
                    setattr(att, name, _FastLora(getattr(att, name), a_w, b_w, scale, fast_dtype).to(self.device))
                    applied += 1
        if applied != len(lora) or applied == 0:
            raise RuntimeError(f"LoRA weights mismatch in {d}: applied {applied}, found {len(lora)}")

        # Head parameters (kept in float32, matching abl4.Net4)
        self.a = float(head["a"].item() if torch.is_tensor(head["a"]) else head["a"])
        w_w = head["w.weight"] if "w.weight" in head else head["w"]["weight"]
        w_b = head["w.bias"] if "w.bias" in head else head["w"]["bias"]
        self.w = w_w.float().view(-1).to(self.device)
        self.b = float(w_b.float().item())
        self.mlp = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))
        self.mlp[0].weight.data.copy_(head["mlp.0.weight"].float())
        self.mlp[0].bias.data.copy_(head["mlp.0.bias"].float())
        self.mlp[2].weight.data.copy_(head["mlp.2.weight"].float())
        self.mlp[2].bias.data.copy_(head["mlp.2.bias"].float())
        self.mlp.to(self.device).eval()

        self._cls = int(tok.cls_token_id)
        self._sep = int(tok.sep_token_id)
        self._pad = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
        self._unk = int(tok.unk_token_id if tok.unk_token_id is not None else 0)
        self._wp: dict[str, list[int]] = {}

    @classmethod
    def load(cls, head_dir: str | Path | None = None, *, base_enc: str | Path | None = None,
             table: str | Path | None = None, device: str | None = None, tagger=None,
             k: int = K, p_min: float | None = None) -> "FreqSpellHead":
        """Load the LoRA adapter on a view of the shared MuRIL-large base (zero duplicate encoder weights)."""
        from shared import encoder_base
        from tagger.v7 import load_tokenizer

        d, t_path = check_dir(head_dir, table)
        base = _resolve_base(d, base_enc, tagger)
        if not (Path(base) / "config.json").is_file():
            raise FileNotFoundError(f"spelling ranker {d}: base encoder {base} is missing; set RIME_SHARED_ENCODER")
        dev = device or (tagger.device if tagger is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        enc = encoder_base.view(base, dev)
        tok = tagger.tok if (tagger is not None and getattr(tagger, "adapter", False) and hasattr(tagger, "tok")) else load_tokenizer(str(base))
        tables = load_freq_table(str(t_path))
        eff_p_min = float(os.environ.get("SPELL_FREQ_PMIN", str(P_MIN))) if p_min is None else float(p_min)
        return cls(enc, tok, d, tables, dev, k=k, p_min=eff_p_min)

    def _pieces(self, w: str) -> list[int]:
        hit = self._wp.get(w)
        if hit is not None:
            return hit
        if len(self._wp) > 400_000:
            self._wp.clear()
        ids = self.tok.convert_tokens_to_ids(self.tok.tokenize(w)) or [self._unk]
        self._wp[w] = ids
        return ids

    def _words_pieces(self, ws: list[str]) -> list[int]:
        out: list[int] = []
        for w in ws:
            out.extend(self._pieces(w))
        return out

    def count(self, lang: str, word: str) -> int:
        if lang not in self.T:
            return 0
        bg, ch = self.T[lang]
        k = eq2(lang, word)
        return bg.get(k, 0) + ch.get(k, 0)

    def _prep_job(self, lang: str, cands: list[tuple[str, float]]):
        """Frequency-sort top-16 candidates -> top-K + 8-dim frequency features (exact abl4.prep math)."""
        bg, ch = self.T.get(lang, ({}, {}))
        w_lang = WS.get(lang, 0.2)
        top16 = cands[:16]
        if not top16:
            return [], [], [], [], []
        cs = [c for c, _ in top16]
        f = [float(s) for _, s in top16]
        ks = [eq2(lang, x) for x in cs]
        b = [bg.get(k, 0) for k in ks]
        c = [ch.get(k, 0) for k in ks]
        lb = [math.log(x + 0.5) for x in b]
        lc = [math.log(x + 0.5) for x in c]
        sc = [f[i] + w_lang * math.log(b[i] + 5 * c[i] + 0.5) for i in range(len(cs))]
        order = sorted(range(len(cs)), key=lambda i: -sc[i])[:self.k]
        mb, mc, f0 = max(lb), max(lc), f[0]
        kept_c = [cs[i] for i in order]
        kept_f = [f[i] for i in order]
        kept_xf = [
            [f[i] - f0, lb[i], lb[i] - mb, lc[i], lc[i] - mc, float(b[i] == 0), float(c[i] == 0), i / 15.0]
            for i in order
        ]
        kept_cnt = [b[i] + c[i] for i in order]
        return kept_c, kept_f, kept_xf, order, kept_cnt

    @torch.inference_mode()
    def rank(self, lang: str, ctx: list[str], jobs: list[tuple[int, str, list[tuple[str, float]]]], bs: int = 64) -> list[dict]:
        """Score each ``(pos_in_ctx, typed_word, indicxlit_top16)`` job in batched shared-MuRIL forward passes.

        Returns per job: ``dict(pick, index, prob, count, fallback, options)``.
        """
        if not jobs:
            return []
        ctx_p = [self._pieces(w) for w in ctx]
        cls_id, sep_id, pad_id = self._cls, self._sep, self._pad

        # Prepare all jobs and flattened candidate sequences once
        prepped = []
        seqs: list[tuple[list[int], int, int, int]] = []
        feats: list[float] = []
        xfs: list[list[float]] = []

        for i, typed, cands in jobs:
            kept_c, kept_f, kept_xf, order, kept_cnt = self._prep_job(lang, cands)
            left_flat = [x for p in ctx_p[max(0, i - W):i] for x in p][-LEFT:]
            right_flat = [x for p in ctx_p[i + 1:i + 1 + W] for x in p][:RIGHT]
            orig_flat = self._words_pieces(typed.split())[:ORIG]
            a_seq = [cls_id] + left_flat
            a_len = len(a_seq)
            r_sep = right_flat + [sep_id]
            o_sep = orig_flat + [sep_id]
            start_idx = len(seqs)
            for cand, sc_val, xf_val in zip(kept_c, kept_f, kept_xf):
                c_flat = self._words_pieces(cand.split())[:CAND]
                c_end = a_len + len(c_flat)
                b_seq = a_seq + c_flat + r_sep
                seqs.append((b_seq + o_sep, len(b_seq), a_len, c_end))
                feats.append(sc_val)
                xfs.append(xf_val)
            prepped.append((kept_c, order, kept_cnt, start_idx, len(kept_c)))

        # Batched MuRIL-large forward + head scoring (chunked by sequence budget ``self.rows``)
        total_seqs = len(seqs)
        chunk_rows = min(self.rows, max(1, bs * self.k))
        all_scores: list[float] = []
        dev = self.device
        is_cuda = self._is_cuda
        nb = is_cuda

        for at in range(0, total_seqs, chunk_rows):
            part = seqs[at:at + chunk_rows]
            B = len(part)
            T = (max(len(s[0]) for s in part) + 7) // 8 * 8
            ids = torch.tensor([s[0] + [pad_id] * (T - len(s[0])) for s in part], dtype=torch.long, device=dev)
            meta = torch.tensor([[len(s[0]), s[1], s[2], s[3]] for s in part], dtype=torch.long, device=dev)
            feat_d = torch.tensor(feats[at:at + B], dtype=torch.float32, device=dev)
            xf_d = torch.tensor(xfs[at:at + B], dtype=torch.float32, device=dev)

            pos = torch.arange(T, device=dev).unsqueeze(0)
            n_len, tt0, sp_s, sp_e = meta[:, 0:1], meta[:, 1:2], meta[:, 2:3], meta[:, 3:4]
            att = (pos < n_len).long()
            tt = ((pos >= tt0) & (pos < n_len)).long()

            with torch.autocast("cuda", dtype=self._amp_dtype, enabled=is_cuda):
                h = self.enc(input_ids=ids, attention_mask=att, token_type_ids=tt).last_hidden_state
            h = h.float()
            cm = ((pos >= sp_s) & (pos < sp_e)).float()
            pooled = (h * cm.unsqueeze(-1)).sum(1) / (sp_e - sp_s).clamp(min=1).float()
            sc = (pooled @ self.w + self.b) + self.a * feat_d + self.mlp(xf_d).squeeze(-1)
            all_scores.extend(sc.tolist())

        out: list[dict] = []
        for kept_c, order, kept_cnt, start_idx, m in prepped:
            if m == 0:
                out.append(dict(pick="", index=0, prob=0.0, count=0, fallback=True, options=[]))
                continue
            raw = all_scores[start_idx:start_idx + m]
            mx = max(raw)
            exps = [math.exp(v - mx) for v in raw]
            z = sum(exps)
            probs = [e / z for e in exps]
            j = max(range(m), key=probs.__getitem__)
            pick = kept_c[j]
            cnt = kept_cnt[j]
            pj = probs[j]
            pick_k = eq2(lang, pick)
            eq2_p = sum(p for c, p in zip(kept_c, probs) if eq2(lang, c) == pick_k)
            out.append(dict(
                pick=pick,
                index=order[j],
                prob=round(pj, 4),
                eq2_prob=round(eq2_p, 4),
                count=cnt,
                fallback=(eq2_p < self.p_min) or (cnt == 0),
                options=sorted(zip(kept_c, [round(p, 4) for p in probs]), key=lambda x: -x[1]),
            ))
        return out

    def pick(self, lang: str, ctx: list[str], jobs: list[tuple[int, str, list[tuple[str, float]]]]) -> list[int]:
        return [r["index"] for r in self.rank(lang, ctx, jobs)]
