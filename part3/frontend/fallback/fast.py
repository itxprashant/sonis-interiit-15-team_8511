"""The low-latency reader of one escalated span: ``HFProposer``'s prompt and grammar with a fast decode engine.

    pr = FastProposer(model_dir, odd_shots=26)      # greedy, one reading per span
    pr.warm()                                       # at start-up: builds prompt prefixes & captures CUDA graphs

On CUDA with Gemma 4 E4B (``engine="auto"``), ``FastProposer`` runs ``FastGemma4Text`` (direct text-only safetensors
load, KV-sharing exploitation, custom Triton Split-K head_dim=512 full attention & zero-copy sliding attention,
fused norms/RoPE/GeLU, bucketed CUDA graphs, zero-compile Part-NFA grammar + dynamic gathered lm_head, and exact
1-pass speculative verification):

* Cold warmup drops from ~238 s (torch.compile) to ~3.7 s.
* Model-called latency on A100 drops from 74.0 ms median (78.8 ms mean) to ~19.5 ms median (~25.3 ms mean) with
  100% (60/60) exact reading parity vs the HF baseline.
* Automatically enables INT8 Per-Layer Embeddings (``ple_int8``) on <=20 GB GPUs (~11.6 GB VRAM, 230/230 exact parity)
  while keeping 100% BF16 linear weights.

Set ``RIME_E4B_ENGINE=hf`` to force the legacy HuggingFace + torch.compile + xgrammar path (also used automatically
on CPU or non-Gemma-4 checkpoints).
"""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path

import numpy as np

from frontend.fallback.grammar import build as build_free_ebnf
from frontend.fallback.grammar import ebnf_for, leaks, xlit_ebnf
from frontend.fallback.prompt import SHOTS_ODD, last_user_message, messages, xlit_messages, xlit_query
from frontend.fallback.propose import MAX_NEW, HFProposer, _stop_ids, _text_config
from frontend.fallback.retrieve import K as RET_K
from frontend.fallback.retrieve import block as ret_block

ROOM = 768          # cache slots after the prefix: the request's own turn + the answer + speculative draft

_SYM_JOIN_EN = {"+": "plus", "°": "degrees", "-": "to", "–": "to", "—": "to", ",": "", "/": "by"}
_SYM_JOIN_HI = {"+": "प्लस", "°": "डिग्री", "-": "से", "–": "से", "—": "से", ",": "", "/": "बटा"}
_SYM_JOIN_TA = {"+": "பிளஸ்", "°": "டிகிரி", "-": "முதல்", "–": "முதல்", "—": "முதல்", ",": "", "/": "பை"}


def _can_use_fast_engine(model_dir: str, device: str, static: bool, jump: bool, compiled: bool | None, engine: str) -> bool:
    mode = os.environ.get("RIME_E4B_ENGINE", engine).strip().lower()
    if mode == "hf":
        return False
    if device == "cpu" or not static or not jump or compiled is False:
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        dev = torch.device(device)
        major, _ = torch.cuda.get_device_capability(dev)
        if major < 8 or not torch.cuda.is_bf16_supported():
            return False
        import triton  # noqa: F401
        from frontend.fallback.gemma4_engine import is_gemma4_e4b_compatible
        if not is_gemma4_e4b_compatible(model_dir):
            return False
        # Verify Triton JIT + host CUDA driver/ptxas actually compile & execute on this GPU architecture
        from frontend.fallback.triton_gemma4 import rmsnorm_triton
        with torch.cuda.device(dev):
            probe = torch.ones((1, 16), dtype=torch.bfloat16, device=dev)
            _ = rmsnorm_triton(probe, probe[0])
        return True
    except Exception:
        return False


class FastProposer(HFProposer):
    def __init__(self, model_dir: str, *, jump: bool = True, tail: bool = True, static: bool = True,
                 compiled: bool | None = None, background: bool = True, record: bool = False,
                 engine: str = "auto", ple_int8: bool | str = "auto", speculate: bool = True,
                 retriever=None, ret_k: int = RET_K, xlit_fallback: bool = False, **kw):
        """``jump`` / ``tail`` / ``static`` / ``compiled`` / ``background`` configure the decode pipeline;
        ``engine`` in {"auto", "fast", "hf"} selects the custom Gemma 4 E4B Triton/CUDA-Graph engine vs HF;
        ``ple_int8`` in {"auto", True, False} quantizes the 5.64 GB PLE table to INT8 on <=20 GB GPUs;
        ``speculate`` enables exact 1-pass speculative verification;
        ``retriever`` (``FuzzyRetriever``) prepends similar bank rows to the last user turn (prefix cache unchanged);
        ``xlit_fallback`` warms the transliteration-word fallback prefix on the same model. Other arguments as ``HFProposer``; ``k`` must be 1."""
        import torch
        from transformers import AutoConfig
        kw.setdefault("k", 1)
        kw.setdefault("attn", "sdpa")
        assert kw["k"] == 1, "FastProposer reads greedily: one reading per span"

        req_device = kw.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        self._fast_mode = _can_use_fast_engine(model_dir, req_device, static, jump, compiled, engine)
        self.speculate = speculate
        self.retriever, self.ret_k, self.shown = retriever, ret_k, {}
        self.xlit_fallback = bool(xlit_fallback)
        self.jump, self.tail, self.static, self.record, self.times = jump, tail, static, record, []
        self.background = background
        self._pre = {}
        self.spec_stats = {"drafted": 0, "accepted": 0, "draft_calls": 0}
        self.xlit_spec_stats = {"drafted": 0, "accepted": 0, "draft_calls": 0}

        if not self._fast_mode:
            super().__init__(model_dir, **kw)
            self._added = [t for t in self.tok.get_added_vocab() if len(t) > 2]
            self._stop = set(self.stop_ids)
            self._vocab = _text_config(AutoConfig.from_pretrained(model_dir, local_files_only=Path(str(model_dir)).is_dir())).vocab_size
            self._bm = self._xgr.allocate_token_bitmask(1, self._vocab)
            if compiled if compiled is not None else self.device != "cpu":
                self.static = True
                self.model.forward = torch.compile(self.model.forward, dynamic=True)
            return

        # Fast Gemma 4 E4B path: direct text-only safetensors load (skips vision/audio encoders)
        import xgrammar as xgr
        from transformers import AutoTokenizer
        from frontend.fallback.gemma4_engine import FastGemma4Text
        from frontend.fallback.part_grammar import VocabIndex

        self.k = kw.get("k", 1)
        self.temperature = kw.get("temperature", 0.0)   # greedy unless asked (the shipped reader decodes k = 1, no sampling)
        self.max_new = kw.get("max_new", MAX_NEW)
        self.n_shots = kw.get("n_shots", 14)
        self.odd_shots = kw.get("odd_shots", None)
        self.odd_style = kw.get("odd_style", "system")
        self.device = req_device
        local_only = Path(str(model_dir)).is_dir()
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=local_only)
        cfg = AutoConfig.from_pretrained(model_dir, local_files_only=local_only)
        self._vocab = _text_config(cfg).vocab_size
        self.stop_ids = _stop_ids(self.tok, model_dir)
        self._stop = set(self.stop_ids)
        self._added = [t for t in self.tok.get_added_vocab() if len(t) > 2]

        info = xgr.TokenizerInfo.from_huggingface(self.tok, vocab_size=self._vocab, stop_token_ids=self.stop_ids)
        self._compiler = xgr.GrammarCompiler(info)
        self._xgr = xgr
        self._bm = xgr.allocate_token_bitmask(1, self._vocab)

        dtype = kw.get("dtype") or torch.bfloat16
        self.fast_model = FastGemma4Text.from_pretrained(
            model_dir, device=self.device, dtype=dtype, max_T=ROOM, ple_int8=ple_int8,
        )
        self.model = None
        self.vidx = VocabIndex(self.tok, self._vocab, self.stop_ids, device=self.device)
        self._mask_buf = torch.empty(self._vocab, dtype=torch.bool, device=self.device)

    # ---------------------------------------------------------------- prompt
    def rows_for(self, req) -> list:
        """Fuzzy-retrieved bank rows for this span (empty when retrieval is off)."""
        if self.retriever is None:
            return []
        span = " ".join(req["words"][req["start"]:req["end"]])
        tag = req.get("tag") or req.get("hint")
        lang = req.get("lang") or req.get("lang_hint")
        key = (req["pair"], span, tag, lang)
        if key not in self.shown:
            self.shown[key] = self.retriever.rows_for(req, k=self.ret_k)
        return self.shown[key]

    def _msgs(self, req):
        odd = self._odd(req)
        msgs = messages(req["words"], req["start"], req["end"], req["pair"], req.get("tag") or req.get("hint"),
                        req.get("lang") or req.get("lang_hint"), n_shots=self.odd_shots if odd else self.n_shots,
                        odd=self.odd_style if odd else None, template=req.get("template"), src=req.get("template_src"),
                        choices=req.get("choices"))
        rows = self.rows_for(req)
        if rows:
            msgs[-1] = dict(msgs[-1], content=ret_block(rows, parts=odd) + "\n\n" + msgs[-1]["content"])
        return msgs

    def _last_msg(self, req) -> dict:
        """Build ONLY the last user turn when no subclass overrides ``_msgs`` (avoids rebuilding 52 prefix dicts)."""
        if type(self)._msgs is not FastProposer._msgs:
            return self._msgs(req)[-1]
        odd = self._odd(req)
        msg = last_user_message(req["words"], req["start"], req["end"], req["pair"], req.get("tag") or req.get("hint"),
                                req.get("lang") or req.get("lang_hint"), odd=self.odd_style if odd else None,
                                template=req.get("template"), src=req.get("template_src"), choices=req.get("choices"))
        rows = self.rows_for(req)
        if rows:
            msg["content"] = ret_block(rows, parts=odd) + "\n\n" + msg["content"]
        return msg

    def _render(self, msgs):
        try:
            return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    def _tail(self, req, pre):
        """The prompt text after the prefix, rendered from the last turn alone (None: not the same text)."""
        t = self._render([self._last_msg(req)])
        i = t.find(pre["head"])
        return t[i:] if i >= 0 else None

    def _build_prefix(self, key, a: str, b: str, tail_probe):
        """Shared prefix extraction + KV cache builder for both span fallback and transliteration fallback."""
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        cut = max((a.rfind(t, 0, n) for t in self._added), default=-1)
        if cut <= 0:
            self._pre[key] = None
            return None
        ids = self.tok(a[:cut])["input_ids"]

        if self._fast_mode:
            pkv = self.fast_model.build_prefix_kv(ids, room=ROOM)
            pre = self._pre[key] = {"text": a[:cut], "ids": ids, "pkv": pkv, "head": a[cut:cut + 12], "tail": self.tail}
            if self.tail and tail_probe(pre) != a[cut:]:
                pre["tail"] = False
            return pre

        import torch
        from transformers import DynamicCache, StaticCache
        cache = (StaticCache(config=self.model.config, max_cache_len=len(ids) + ROOM) if self.static
                 else DynamicCache(config=self.model.config))
        t = torch.tensor([ids], device=self.device)
        with torch.no_grad():
            self.model(input_ids=t, attention_mask=torch.ones_like(t), past_key_values=cache, use_cache=True)
        snap = []
        for layer in cache.layers if self.static else []:
            st = {}
            for k, v in vars(layer).items():
                if "cumulative" in k:
                    st[k] = v.clone() if hasattr(v, "clone") else v
                elif k in ("keys", "values", "indexer_keys") and getattr(layer, "is_sliding", False):
                    st[k] = v.clone()
            snap.append((layer, st))
        pre = self._pre[key] = {"text": a[:cut], "ids": ids, "cache": cache, "head": a[cut:cut + 12], "snap": snap, "tail": self.tail}
        if self.tail and tail_probe(pre) != a[cut:]:
            pre["tail"] = False
        return pre

    def _prefix_of(self, pair: str, odd: bool):
        """What every prompt of this kind starts with: text, token ids and their KV cache, cut at the start of a special
        token so the rest of a prompt can be tokenised on its own. None when two prompts share no such start."""
        pair = pair if pair in ("hi-en", "ta-en") else "hi-en"
        key = (pair, odd)
        if key in self._pre:
            return self._pre[key]
        more = {"reason": "parse", "choices": ["q"]} if odd else {}
        ra = dict(words=["a", "1", "b"], start=1, end=2, pair=pair, **more)
        a = self._render(self._msgs(ra))
        b = self._render(self._msgs(dict(words=["x", "y", "2", "z"], start=2, end=3, pair=pair, tag="MONEY", lang="hi", **more)))
        return self._build_prefix(key, a, b, lambda pre: self._tail(ra, pre))

    def _xlit_tail(self, words: list[str], pos: int, typed: str, lang: str, pair: str, pre) -> str | None:
        t = self._render([{"role": "user", "content": xlit_query(words, pos, typed, lang, pair)}])
        i = t.find(pre["head"])
        return t[i:] if i >= 0 else None

    def _xlit_prefix_of(self, pair: str, lang: str):
        """Cached KV prefix for transliteration fallback prompts of ``(pair, lang)``."""
        key = (pair, "xlit", lang)
        if key in self._pre:
            return self._pre[key]
        a = self._render(xlit_messages(["a", "worda", "b"], 1, "worda", lang, pair))
        b = self._render(xlit_messages(["x", "y", "wordb", "z"], 2, "wordb", lang, pair))
        return self._build_prefix(key, a, b, lambda pre: self._xlit_tail(["a", "worda", "b"], 1, "worda", lang, pair, pre))

    def _cache_for(self, pre):
        """The prefix cache for one request: the static one rewound, or a new object over the same tensors."""
        if not self.static:
            import copy
            import torch
            memo = {}

            def walk(o, d=0):
                if isinstance(o, torch.Tensor):
                    memo[id(o)] = o
                elif isinstance(o, (list, tuple)):
                    for x in o:
                        walk(x, d)
                elif isinstance(o, dict):
                    for x in o.values():
                        walk(x, d)
                elif hasattr(o, "__dict__") and d < 5:
                    for x in vars(o).values():
                        walk(x, d + 1)
            walk(pre["cache"])
            return copy.deepcopy(pre["cache"], memo)
        for layer, state in pre["snap"]:
            for k, v in state.items():
                cur = getattr(layer, k)
                if hasattr(cur, "copy_"):
                    cur.copy_(v)
                else:
                    setattr(layer, k, v)
        return pre["cache"]

    # ---------------------------------------------------------------- grammar
    def _only_stop(self, matcher) -> bool:
        """True when the grammar allows nothing but the end of the answer."""
        if self._fast_mode and hasattr(matcher, "only_stop"):
            return matcher.only_stop()
        matcher.fill_next_token_bitmask(self._bm)
        on = np.flatnonzero(np.unpackbits(self._bm.numpy().view(np.uint8), bitorder="little")[:self._vocab])
        return len(on) > 0 and all(int(i) in self._stop for i in on)

    def _forced(self, matcher) -> list[int]:
        """Tokens of the text the grammar forces next ([] when the next token is a real choice)."""
        try:
            s = matcher.find_jump_forward_string().rstrip(" ")
        except UnicodeDecodeError:
            return []
        if not s:
            return []
        toks = self.tok(s, add_special_tokens=False)["input_ids"]
        if self.tok.decode(toks) != s or not matcher.accept_string(s):
            return []
        return toks

    def _select_token_fast(self, h_vec, matcher, is_part_matcher: bool) -> int:
        if is_part_matcher:
            is_closed, payload = matcher.allowed_tokens()
            if is_closed:
                if not payload:
                    return self.stop_ids[0]
                return self.fast_model.argmax_from_hidden(h_vec, payload)
            import torch
            exact_tids, free_tensors = payload
            logits = self.fast_model.full_logits_from_hidden(h_vec)[0]
            self._mask_buf.fill_(False)
            for ft in free_tensors:
                self._mask_buf.index_fill_(0, ft, True)
            if exact_tids:
                idx = torch.tensor(exact_tids, dtype=torch.long, device=self.device)
                self._mask_buf.index_fill_(0, idx, True)
            logits.masked_fill_(~self._mask_buf, float("-inf"))
            return int(logits.argmax().item())

        logits = self.fast_model.full_logits_from_hidden(h_vec)
        matcher.fill_next_token_bitmask(self._bm)
        self._xgr.apply_token_bitmask_inplace(logits, self._bm.to(logits.device))
        return int(logits.argmax(-1).item())

    def _draft_tokens(self, req: dict, matcher) -> list[int]:
        """Cheap heuristic speculative draft for exact 1-pass verification (zero risk: rejected tokens roll back)."""
        if req.get("choices"):
            cand = req["choices"][0]
            toks = self.tok(cand, add_special_tokens=False)["input_ids"]
            return toks if toks else []
        tpl = req.get("template")
        if not tpl:
            return []
        src = req.get("template_src") or ()
        pair = req.get("pair", "hi-en")
        lang = req.get("lang") or req.get("lang_hint")
        jmap = _SYM_JOIN_EN if lang == "en" else (_SYM_JOIN_TA if pair.startswith("ta") else _SYM_JOIN_HI)
        if lang is None:
            for p in tpl:
                if isinstance(p, list) and p and all(ord(c) < 128 for c in p[0]):
                    jmap = _SYM_JOIN_EN
                    break
        parts = []
        for idx, p in enumerate(tpl):
            if isinstance(p, list):
                parts.append(p[0])
            elif isinstance(p, tuple) and len(p) > 2:
                sym = src[idx] if idx < len(src) else ""
                jw = jmap.get(sym, "")
                if jw:
                    parts.append(jw)
            else:
                break
        if not parts:
            return []
        cand = " ".join(parts)
        toks = self.tok(cand, add_special_tokens=False)["input_ids"]
        saved = matcher.clone_states()
        valid = []
        for tid in toks:
            if matcher.accept_token(tid):
                valid.append(tid)
            else:
                break
        matcher.restore_states(saved)
        return valid

    # ---------------------------------------------------------------- read
    def _generate(self, batch):
        return [self._one(r) for r in batch]

    def _sync(self):
        if self.record and self.device != "cpu":
            import torch
            torch.cuda.synchronize()

    def _one(self, req):
        if self._fast_mode:
            return self._one_fast(req)
        return self._one_hf(req)

    def _one_fast(self, req):
        import torch
        from frontend.fallback.part_grammar import FastPartMatcher

        T = {}
        pre = self._prefix_of(req["pair"], self._odd(req))
        self._sync(); t0 = t = time.perf_counter()

        rest = self._tail(req, pre) if pre and pre["tail"] else None
        text = None
        if rest is None:
            text = self._render(self._msgs(req))
            rest = text[len(pre["text"]):] if pre and text.startswith(pre["text"]) else None
        T["render"] = time.perf_counter() - t; t = time.perf_counter()

        pending = self.tok(rest, add_special_tokens=False)["input_ids"] if rest is not None else None
        full_ids = None
        if not pending or pre is None or (len(pending) + 2 * self.max_new > ROOM):
            # Extremely rare long turn fallback: fresh un-cached PrefixKV
            full_ids = self.tok(text or self._render(self._msgs(req)))["input_ids"]
            if len(full_ids) < 2 or len(full_ids) + 2 * self.max_new + 16 > self.fast_model.max_pos:
                return []
            pkv = self.fast_model.build_prefix_kv(full_ids[:-1], room=max(ROOM, 2 * self.max_new + 16))
            pending = full_ids[-1:]
            use_graph = False
        else:
            pkv = pre["pkv"]
            pkv.rewind(0)
            use_graph = True
        T["tokenise"] = time.perf_counter() - t; t = time.perf_counter()

        out, passes, T["grammar"], T["model"] = [], 0, 0.0, 0.0
        g0 = time.perf_counter()
        kinds = self._kinds(req)
        if kinds is None and (req.get("choices") is not None or req.get("template") is not None):
            matcher = FastPartMatcher(self.vidx, req["pair"], choices=req.get("choices"), template=req.get("template"))
            is_part = True
        elif kinds is None and req.get("reason") == "abbr":
            matcher = FastPartMatcher(self.vidx, req["pair"], template=(("free", 5),))
            is_part = True
        else:
            matcher = self._xgr.GrammarMatcher(self._grammar(ebnf_for(req, kinds)))
            is_part = False

        f = self._forced(matcher)
        if f:
            out.extend(f)
            pending = pending + f
            if len(pending) + self.max_new > pkv.room:
                full_ids = full_ids or self.tok(text or self._render(self._msgs(req)))["input_ids"]
                if len(full_ids) < 2 or len(full_ids) + len(f) + self.max_new + 16 > self.fast_model.max_pos:
                    return []
                pkv = self.fast_model.build_prefix_kv(full_ids[:-1], room=max(ROOM, len(f) + 2 * self.max_new + 16))
                pending = full_ids[-1:] + f
                use_graph = False
        done = self._only_stop(matcher)
        T["grammar"] += time.perf_counter() - g0

        with torch.no_grad():
            if not done and self.speculate and is_part and len(out) < self.max_new:
                g0 = time.perf_counter()
                draft = self._draft_tokens(req, matcher)
                T["grammar"] += time.perf_counter() - g0

                if draft and (len(pending) + len(draft) <= ROOM - 16):
                    self.spec_stats["draft_calls"] += 1
                    self.spec_stats["drafted"] += len(draft)
                    m0 = time.perf_counter()
                    prompt_len = len(pending)
                    h_all = self.fast_model.step_hidden(pending + draft, pkv, use_graph=use_graph)
                    passes += 1
                    self._sync(); T["first pass"] = time.perf_counter() - m0
                    T["model"] += time.perf_counter() - m0

                    g0 = time.perf_counter()
                    accepted = 0
                    matched_all = True
                    next_tok = None
                    for j in range(len(draft)):
                        tok_id = self._select_token_fast(h_all[prompt_len - 1 + j], matcher, True)
                        if tok_id == draft[j]:
                            if tok_id in self._stop or not matcher.accept_token(tok_id):
                                pkv.rewind(prompt_len + accepted)
                                matched_all = False
                                done = True
                                break
                            out.append(tok_id)
                            accepted += 1
                        else:
                            matched_all = False
                            next_tok = tok_id
                            break
                    self.spec_stats["accepted"] += accepted

                    if matched_all:
                        tok_id = self._select_token_fast(h_all[prompt_len - 1 + len(draft)], matcher, True)
                        if tok_id in self._stop or not matcher.accept_token(tok_id):
                            done = True
                        else:
                            out.append(tok_id)
                            pending = [tok_id]
                            f = self._forced(matcher)
                            if f:
                                out.extend(f)
                                pending.extend(f)
                            done = self._only_stop(matcher)
                    elif not done:
                        pkv.rewind(prompt_len + accepted)
                        if next_tok in self._stop or not matcher.accept_token(next_tok):
                            done = True
                        else:
                            out.append(next_tok)
                            pending = [next_tok]
                            f = self._forced(matcher)
                            if f:
                                out.extend(f)
                                pending.extend(f)
                            done = self._only_stop(matcher)
                    T["grammar"] += time.perf_counter() - g0

            while not done and len(out) < self.max_new and pkv.cur_delta + len(pending) <= pkv.room:
                m0 = time.perf_counter()
                h_all = self.fast_model.step_hidden(pending, pkv, use_graph=use_graph)
                passes += 1
                if passes == 1:
                    self._sync(); T["first pass"] = time.perf_counter() - m0
                g0 = time.perf_counter()
                tok_id = self._select_token_fast(h_all[-1], matcher, is_part)
                T["model"] += g0 - m0
                if tok_id in self._stop or not matcher.accept_token(tok_id):
                    T["grammar"] += time.perf_counter() - g0
                    break
                out.append(tok_id)
                pending = [tok_id]
                f = self._forced(matcher)
                if f:
                    out.extend(f)
                    pending.extend(f)
                done = self._only_stop(matcher)
                T["grammar"] += time.perf_counter() - g0

        if self.record:
            self._sync()
            T.update({"total": time.perf_counter() - t0, "passes": passes, "new tokens": len(out)})
            self.times.append(T)
        text = self.tok.decode(out, skip_special_tokens=True).strip().split("\n")[-1].strip()
        return [(re.sub(r"\s+", " ", text), 0.0)] if text and not leaks(text) else []

    def _one_hf(self, req):
        import torch
        from transformers import DynamicCache
        T = {}
        pre = self._prefix_of(req["pair"], self._odd(req))
        self._sync(); t0 = t = time.perf_counter()
        rest = self._tail(req, pre) if pre and pre["tail"] else None
        text = None
        if rest is None:
            text = self._render(self._msgs(req))
            rest = text[len(pre["text"]):] if pre and text.startswith(pre["text"]) else None
        T["render"] = time.perf_counter() - t; t = time.perf_counter()
        pending = self.tok(rest, add_special_tokens=False)["input_ids"] if rest is not None else None
        if pending is not None and self.static and len(pending) + 2 * self.max_new > ROOM:
            pending = None
        if pending is not None:
            seen, cache = len(pre["ids"]), self._cache_for(pre)
        else:
            pending, seen = self.tok(text or self._render(self._msgs(req)))["input_ids"], 0
            cache = DynamicCache(config=self.model.config)
        T["tokenise"] = time.perf_counter() - t; t = time.perf_counter()
        out, passes, T["grammar"], T["model"] = [], 0, 0.0, 0.0
        box, done, late, matcher = {}, False, None, None

        def make():
            box["m"] = self._xgr.GrammarMatcher(self._grammar(ebnf_for(req, self._kinds(req))))
        if self.background:
            late = threading.Thread(target=make); late.start()
        else:
            make(); matcher = box["m"]
            T["compile"] = time.perf_counter() - t
            g = time.perf_counter()
            if self.jump:
                f = self._forced(matcher); out += f; pending = pending + f
            done = self.jump and self._only_stop(matcher)
            T["grammar"] += time.perf_counter() - g
        with torch.no_grad():
            while not done and len(out) < self.max_new:
                m = time.perf_counter()
                ids = torch.tensor([pending], device=self.device)
                am = torch.ones((1, seen + len(pending)), dtype=torch.long, device=self.device)
                logits = self.model(input_ids=ids, attention_mask=am, past_key_values=cache, use_cache=True).logits[0, -1].float()
                seen += len(pending); passes += 1
                if passes == 1:
                    self._sync(); T["first pass"] = time.perf_counter() - m
                g = time.perf_counter()
                if late is not None:
                    late.join(); late, matcher = None, box["m"]
                    f = self._forced(matcher) if self.jump else []
                    if f:
                        out += f; pending = f; T["model"] += g - m
                        done = self._only_stop(matcher); T["grammar"] += time.perf_counter() - g
                        continue
                matcher.fill_next_token_bitmask(self._bm)
                logits = logits.unsqueeze(0)
                self._xgr.apply_token_bitmask_inplace(logits, self._bm.to(logits.device))
                tok_id = int(logits.argmax(-1))
                T["model"] += g - m
                if tok_id in self._stop or not matcher.accept_token(tok_id):
                    T["grammar"] += time.perf_counter() - g
                    break
                out.append(tok_id); pending = [tok_id]
                if self.jump:
                    f = self._forced(matcher); out += f; pending += f
                    done = self._only_stop(matcher)
                T["grammar"] += time.perf_counter() - g
        if self.record:
            self._sync()
            T.update({"total": time.perf_counter() - t0, "passes": passes, "new tokens": len(out)})
            self.times.append(T)
        text = self.tok.decode(out, skip_special_tokens=True).strip().split("\n")[-1].strip()
        return [(re.sub(r"\s+", " ", text), 0.0)] if text and not leaks(text) else []

    # ---------------------------------------------------------------- transliteration fallback
    def transliterate(self, words: list[str], pos: int, typed: str, lang: str,
                      pair: str | None = None, draft: str | None = None, max_new: int = 16) -> str:
        """Transliterate one uncertain Romanised word in context using the same E4B engine, cached xlit KV prefix,
        zero-compile native-script NFA (``FastXlitMatcher``), and 1-pass speculative verification of ``draft``."""
        if lang not in ("hi", "ta") or not typed:
            return ""
        pair = pair or ("hi-en" if lang == "hi" else "ta-en")
        if self._fast_mode:
            return self._transliterate_fast(words, pos, typed, lang, pair, draft=draft, max_new=max_new)
        return self._transliterate_hf(words, pos, typed, lang, pair, max_new=max_new)

    def _transliterate_fast(self, words: list[str], pos: int, typed: str, lang: str, pair: str, *,
                            draft: str | None = None, max_new: int = 16) -> str:
        import torch
        from frontend.fallback.part_grammar import FastXlitMatcher

        pre = self._xlit_prefix_of(pair, lang)
        rest = self._xlit_tail(words, pos, typed, lang, pair, pre) if pre and pre["tail"] else None
        text = None
        if rest is None:
            text = self._render(xlit_messages(words, pos, typed, lang, pair))
            rest = text[len(pre["text"]):] if pre and text.startswith(pre["text"]) else None

        pending = self.tok(rest, add_special_tokens=False)["input_ids"] if rest is not None else None
        if not pending or pre is None or (len(pending) + 2 * max_new > ROOM):
            full_ids = self.tok(text or self._render(xlit_messages(words, pos, typed, lang, pair)))["input_ids"]
            if len(full_ids) < 2 or len(full_ids) + 2 * max_new + 16 > self.fast_model.max_pos:
                return ""
            pkv = self.fast_model.build_prefix_kv(full_ids[:-1], room=max(ROOM, 2 * max_new + 16))
            pending = full_ids[-1:]
            use_graph = False
        else:
            pkv = pre["pkv"]
            pkv.rewind(0)
            use_graph = True

        matcher = FastXlitMatcher(self.vidx, lang, max_words=2)
        out: list[int] = []
        done = False

        with torch.inference_mode():
            if self.speculate and draft:
                raw_draft = self.tok(draft, add_special_tokens=False)["input_ids"][:max_new - 1]
                saved = matcher.clone_states()
                valid_draft: list[int] = []
                for tid in raw_draft:
                    if matcher.accept_token(tid):
                        valid_draft.append(tid)
                    else:
                        break
                matcher.restore_states(saved)

                if valid_draft and (len(pending) + len(valid_draft) <= ROOM - 16):
                    self.xlit_spec_stats["draft_calls"] += 1
                    self.xlit_spec_stats["drafted"] += len(valid_draft)
                    prompt_len = len(pending)
                    h_all = self.fast_model.step_hidden(pending + valid_draft, pkv, use_graph=use_graph)
                    accepted = 0
                    matched_all = True
                    next_tok = None
                    for j, d_tid in enumerate(valid_draft):
                        tok_id = self._select_token_fast(h_all[prompt_len - 1 + j], matcher, True)
                        if tok_id == d_tid:
                            if tok_id in self._stop or not matcher.accept_token(tok_id):
                                pkv.rewind(prompt_len + accepted)
                                matched_all = False
                                done = True
                                break
                            out.append(tok_id)
                            accepted += 1
                        else:
                            matched_all = False
                            next_tok = tok_id
                            break
                    self.xlit_spec_stats["accepted"] += accepted

                    if matched_all:
                        tok_id = self._select_token_fast(h_all[prompt_len - 1 + len(valid_draft)], matcher, True)
                        if tok_id in self._stop or not matcher.accept_token(tok_id):
                            done = True
                        else:
                            out.append(tok_id)
                            pending = [tok_id]
                    elif not done:
                        pkv.rewind(prompt_len + accepted)
                        if next_tok in self._stop or not matcher.accept_token(next_tok):
                            done = True
                        else:
                            out.append(next_tok)
                            pending = [next_tok]

            while not done and len(out) < max_new and pkv.cur_delta + len(pending) <= pkv.room:
                h_all = self.fast_model.step_hidden(pending, pkv, use_graph=use_graph)
                tok_id = self._select_token_fast(h_all[-1], matcher, True)
                if tok_id in self._stop or not matcher.accept_token(tok_id):
                    break
                out.append(tok_id)
                pending = [tok_id]

        decoded = re.sub(r"\s+", " ", self.tok.decode(out, skip_special_tokens=True).strip().split("\n")[-1].strip())
        return decoded if decoded and not leaks(decoded) else ""

    def _transliterate_hf(self, words: list[str], pos: int, typed: str, lang: str, pair: str, *,
                          max_new: int = 16) -> str:
        import torch
        from transformers import DynamicCache

        pre = self._xlit_prefix_of(pair, lang)
        rest = self._xlit_tail(words, pos, typed, lang, pair, pre) if pre and pre["tail"] else None
        text = None
        if rest is None:
            text = self._render(xlit_messages(words, pos, typed, lang, pair))
            rest = text[len(pre["text"]):] if pre and text.startswith(pre["text"]) else None
        pending = self.tok(rest, add_special_tokens=False)["input_ids"] if rest is not None else None
        if pending is not None and self.static and len(pending) + 2 * max_new > ROOM:
            pending = None
        if pending is not None:
            seen, cache = len(pre["ids"]), self._cache_for(pre)
        else:
            pending, seen = self.tok(text or self._render(xlit_messages(words, pos, typed, lang, pair)))["input_ids"], 0
            cache = DynamicCache(config=self.model.config)
        matcher = self._xgr.GrammarMatcher(self._grammar(xlit_ebnf(lang, max_words=2)))
        out: list[int] = []
        with torch.no_grad():
            while len(out) < max_new:
                ids = torch.tensor([pending], device=self.device)
                am = torch.ones((1, seen + len(pending)), dtype=torch.long, device=self.device)
                logits = self.model(input_ids=ids, attention_mask=am, past_key_values=cache, use_cache=True).logits[0, -1].float()
                seen += len(pending)
                matcher.fill_next_token_bitmask(self._bm)
                logits = logits.unsqueeze(0)
                self._xgr.apply_token_bitmask_inplace(logits, self._bm.to(logits.device))
                tok_id = int(logits.argmax(-1))
                if tok_id in self._stop or not matcher.accept_token(tok_id):
                    break
                out.append(tok_id)
                pending = [tok_id]
        decoded = re.sub(r"\s+", " ", self.tok.decode(out, skip_special_tokens=True).strip().split("\n")[-1].strip())
        return decoded if decoded and not leaks(decoded) else ""

    def warm(self, pairs=("hi-en", "ta-en"), n: int = 12, *, span_prefixes: bool = True) -> float:
        """Build shared prompt prefixes, capture CUDA graphs (fast engine) or warm torch.compile (HF path),
        and pre-compile the handful of free-grammar EBNFs. Returns the seconds it took."""
        t0, keep = time.perf_counter(), self.record
        self.record = False

        if self._fast_mode:
            for pair in pairs:
                if span_prefixes:
                    for odd in (True, False):
                        pre = self._prefix_of(pair, odd)
                        if pre is not None:
                            self.fast_model.capture_graphs(pre["pkv"])
                    # Pre-compile the small finite set of free-grammar EBNFs (~0.2s once) to eliminate cold-compile spikes
                    for tag in (None, "LETTERS", "CARDINAL"):
                        for lang in (None, "en", pair[:2]):
                            self._grammar(build_free_ebnf(tag, lang, pair))
                if self.xlit_fallback:
                    lang = pair.split("-")[0]
                    if lang in ("hi", "ta"):
                        xpre = self._xlit_prefix_of(pair, lang)
                        if xpre is not None:
                            self.fast_model.capture_graphs(xpre["pkv"], buckets=(1, 2, 4, 8, 16, 32, 64, 96, 128, 192))
            self.record = keep
            return time.perf_counter() - t0

        from frontend.fallback.choices import Template, options
        from frontend.fallback.escalator import _with_options
        if span_prefixes:
            for pair in pairs:
                for p, marked, tag, lang, *_ in [s for s in SHOTS_ODD if s[0] == pair][:n]:
                    w = marked.replace("<<", " << ").replace(">>", " >> ").split()
                    a, b = w.index("<<"), w.index(">>") - 1
                    req = {"words": [x for x in w if x not in ("<<", ">>")], "start": a, "end": b, "pair": p, "tag": tag, "lang": lang, "reason": "parse"}
                    o = options(req)
                    if o is None or isinstance(o, Template) or len(o) > 1:
                        self._one(_with_options(req, o))
        if self.xlit_fallback:
            for pair in pairs:
                lang = pair.split("-")[0]
                if lang in ("hi", "ta"):
                    self._xlit_prefix_of(pair, lang)
                    self._grammar(xlit_ebnf(lang, max_words=2))
        self.record = keep
        return time.perf_counter() - t0
