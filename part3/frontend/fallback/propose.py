"""Candidate readings for an escalated span from a small instruction LLM under an xgrammar grammar.

    pr = FastProposer(model_dir, odd_shots=26)  # fast.py: one greedy reading per span at low latency (the one that ships)
    pr = HFProposer(model_dir, k=1)             # transformers + xgrammar LogitsProcessor: the base of FastProposer
    cands = pr.propose(requests)                # [[(reading, mean token logprob), ...] per request]

A request: dict(words, start, end, pair, tag, lang, reason) (``escalator.Escalator.decide``); the prompt is
``prompt.messages`` and the grammar ``grammar.build(tag, lang, pair)``. ``FakeProposer`` (no model) returns digits and words
as plain English so the whole path runs on a CPU without weights. vLLM cannot load Gemma 4 E4B; HF in process is the path.
"""
from __future__ import annotations

import functools
import os
import re

from frontend.fallback.grammar import ebnf_for, leaks
from frontend.fallback.prompt import KINDS, messages

MAX_NEW = 32


class Proposer:
    k, temperature = 5, 0.7    # research proposer defaults (k > 1 samples); the shipped reader (reader.py SHIPPED) decodes k = 1 greedily

    def propose(self, reqs: list[dict]) -> list[list[tuple[str, float]]]:
        raise NotImplementedError

    def transliterate(self, words: list[str], pos: int, typed: str, lang: str,
                      pair: str | None = None, draft: str | None = None) -> str:
        return ""


class FakeProposer(Proposer):
    """Stand-in without a model: digits as English numbers (digit by digit past four), symbols dropped, words kept.
    One candidate, so the pipeline and the eval harness run on a CPU; its readings are not App. B."""
    def __init__(self):
        from frontend.common.reading import namespace
        L = namespace()
        self._int, self._ones = L["en_int"], L["EN_ONES"]

    def _num(self, m):
        d = m.group(0)
        return self._int(int(d)) if len(d) <= 4 and d[0] != "0" else " ".join(self._ones[int(c)] for c in d)

    def reading(self, text):
        t = re.sub(r"\d+", self._num, text)
        t = re.sub(r"[^\w\s]|_", " ", t)
        return re.sub(r"\s+", " ", t).strip()

    def propose(self, reqs):
        return [[(self.reading(" ".join(r["words"][r["start"]:r["end"]])), 0.0)] for r in reqs]


def _text_config(cfg):
    return getattr(cfg, "text_config", None) or cfg




class HFProposer(Proposer):
    def __init__(self, model_dir: str, device: str | None = None, k: int = 5, temperature: float = 0.7,
                 dtype=None, max_new: int = MAX_NEW, device_map: str | None = None,
                 n_shots: int = 14, odd_shots: int | None = None, odd_style: str = "system", attn: str = "eager"):
        """``device_map="auto"`` shards the model over every GPU (Gemma 4 E4B in bf16 needs two Kaggle T4s).
        The model is prompted as it is: no adapter (a trained one must not ship)."""
        import torch
        import xgrammar as xgr
        from transformers import AutoConfig, AutoTokenizer
        self.k, self.temperature, self.max_new, self.n_shots = k, temperature, max_new, n_shots
        self.odd_shots = odd_shots               # None: unparsed spans use the ordinary prompt; a number: ODD_RULES with that many examples
        self.odd_style = odd_style               # where the rules and examples go (prompt.STYLES), "+kind": a kind line first
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        cfg = AutoConfig.from_pretrained(model_dir)
        dtype = dtype or (torch.bfloat16 if self.device == "cuda" else torch.float32)
        self.model = _load_causal(model_dir, dtype, self.device, device_map, attn)
        self.model.eval()
        if device_map:
            self.device = self.model.device
        # Stop tokens: xgrammar's default is the tokenizer's <eos> alone, but a chat model ends its answer with its
        # turn-end token (Gemma 4: <turn|> id 106). Masking that token lets the model never stop, so it fills the whole
        # word budget with the rest of the sentence. Take every eos id the generation config lists.
        self.stop_ids = _stop_ids(self.tok, model_dir)
        info = xgr.TokenizerInfo.from_huggingface(self.tok, vocab_size=_text_config(cfg).vocab_size,
                                                  stop_token_ids=self.stop_ids)
        self._compiler = xgr.GrammarCompiler(info)
        self._xgr = xgr

    @functools.lru_cache(maxsize=256)  # noqa: B019 - one cached grammar per proposer, kept for its lifetime
    def _grammar(self, ebnf: str):
        return self._compiler.compile_grammar(ebnf)

    def _odd(self, req) -> bool:
        """A span the rules could not parse, cut into parts by code: it gets the ODD_RULES prompt."""
        return self.odd_shots is not None and req.get("reason") == "parse" and bool(req.get("template") or req.get("choices"))

    def _kinds(self, req):
        return KINDS if self._odd(req) and self.odd_style.endswith("+kind") else None

    def _prompt(self, req):
        """The prompt sees the tagger's type/lang even when the grammar does not trust them (``hint``/``lang_hint`` on
        a conf escalation): the first Kaggle run showed the generic prompt loses ~20 points without them."""
        odd = self._odd(req)
        msgs = messages(req["words"], req["start"], req["end"], req["pair"], req.get("tag") or req.get("hint"),
                        req.get("lang") or req.get("lang_hint"), n_shots=self.odd_shots if odd else self.n_shots,
                        odd=self.odd_style if odd else None, template=req.get("template"), src=req.get("template_src"),
                        choices=req.get("choices"))
        try:
            return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    # ---------------------------------------------------------------- prompt prefix cache
    # Every span of a pair shares the system message and the few-shot turns (~1.6k tokens); only the last user turn
    # differs. The prefix is run once per pair and its KV cache reused: each batch row is [prefix][pads][query], with
    # the pads masked out (positions come from the attention mask, so the query continues the prefix's positions).
    @functools.lru_cache(maxsize=4)  # noqa: B019 - one cached prefix per proposer, kept for its lifetime
    def _prefix(self, pair: str, odd: bool = False):
        """(prefix token ids, DynamicCache of batch 1) for ``pair``: the longest common token prefix of two dummy
        prompts, run through the model once. None when caching is disabled (ESC_PREFIX_CACHE=0)."""
        if os.environ.get("ESC_PREFIX_CACHE", "1") == "0":
            return None
        import torch
        from transformers import DynamicCache
        more = {"reason": "parse", "choices": ["q"]} if odd else {}
        a = self.tok(self._prompt(dict(words=["a", "1", "b"], start=1, end=2, pair=pair, **more)))["input_ids"]
        b = self.tok(self._prompt(dict(words=["x", "y", "2", "z"], start=2, end=3, pair=pair, tag="MONEY", lang="hi", **more)))["input_ids"]
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        ids = torch.tensor([a[:n]], device=self.device)
        cache = DynamicCache(config=self.model.config)
        with torch.no_grad():
            self.model(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=cache, use_cache=True)
        return a[:n], cache

    def _inputs(self, batch):
        """(input_ids, attention_mask, past_key_values or None) for a batch of requests, each row repeated k times."""
        import copy

        import torch
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        ids = [self.tok(self._prompt(r))["input_ids"] for r in batch]
        pre = self._prefix(batch[0]["pair"], self._odd(batch[0])) if len({(r["pair"], self._odd(r)) for r in batch}) == 1 else None
        if pre is not None and not all(x[:len(pre[0])] == pre[0] for x in ids):
            pre = None                                        # tokenisation moved the boundary: run without the cache
        if pre is None:
            self.tok.padding_side = "left"
            enc = self.tok.pad({"input_ids": ids}, return_tensors="pt")
            ii, am, cache = enc["input_ids"], enc["attention_mask"], None
        else:
            p, n = pre[0], len(pre[0])
            L = max(len(x) - n for x in ids)
            ii = torch.tensor([p + [pad] * (L - (len(x) - n)) + x[n:] for x in ids])
            am = torch.tensor([[1] * n + [0] * (L - (len(x) - n)) + [1] * (len(x) - n) for x in ids])
            cache = copy.deepcopy(pre[1])
            cache.batch_repeat_interleave(len(batch) * self.k)
        rep = lambda t: t.repeat_interleave(self.k, dim=0).to(self.device)
        return rep(ii), rep(am), cache

    def propose(self, reqs):
        """Spans in batches of ``ESC_BATCH`` (default 8): one grammar per batch row (each span's grammar repeated k
        times), prompts sharing the per-pair prefix cache. One span per generate() call measured 21 s/span on a T4
        (1.6k-token prompt, k=5); batching amortises the decode steps and the cache removes the prefix prefill."""
        out = []
        bs = max(1, int(os.environ.get("ESC_BATCH", "8")))
        for b in range(0, len(reqs), bs):
            out += self._propose_batch(reqs[b:b + bs])
        return out

    def _propose_batch(self, batch):
        """One generate() call; on CUDA OOM the batch is split in half and retried (long replies x k samples x the
        vocab-sized score tensors can exceed the card; a batch of one that still fails returns no candidates)."""
        import torch
        try:
            return self._generate(batch)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                print("!! OOM on a single span, skipped:", " ".join(batch[0]["words"][batch[0]["start"]:batch[0]["end"]]), flush=True)
                return [[]]
            h = len(batch) // 2
            return self._propose_batch(batch[:h]) + self._propose_batch(batch[h:])

    def _generate(self, batch):
        import torch
        out = []
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        cgs = [self._grammar(ebnf_for(r, self._kinds(r))) for r in batch]
        ii, am, cache = self._inputs(batch)
        proc = self._xgr.contrib.hf.LogitsProcessor([cg for cg in cgs for _ in range(self.k)])
        kw = {"past_key_values": cache} if cache is not None else {}
        with torch.no_grad():
            gen = self.model.generate(input_ids=ii, attention_mask=am, max_new_tokens=self.max_new,
                                      do_sample=self.k > 1 and self.temperature > 0,
                                      temperature=self.temperature if self.k > 1 else None, top_p=0.95 if self.k > 1 else None,
                                      top_k=64 if self.k > 1 else None, num_return_sequences=1,
                                      logits_processor=[proc], output_scores=True, return_dict_in_generate=True,
                                      eos_token_id=self.stop_ids, pad_token_id=pad, **kw)
        n_in = ii.shape[1]
        seqs = gen.sequences[:, n_in:]
        tr = self.model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True)
        for i in range(len(batch)):
            cands = []
            for row, sc in zip(seqs[i * self.k:(i + 1) * self.k], tr[i * self.k:(i + 1) * self.k]):
                text = self.tok.decode(row, skip_special_tokens=True).strip().split("\n")[-1].strip()   # a kind line goes first
                n = max(int((row != pad).sum()), 1)
                lp = float(sc[:n].nan_to_num(0.0).sum()) / n
                if text and not leaks(text):
                    cands.append((re.sub(r"\s+", " ", text), lp))
            out.append(cands)
        return out


def _stop_ids(tok, model_dir) -> list[int]:
    """Every end-of-answer id: the tokenizer's eos plus whatever generation_config.json lists (Gemma 4: [1, 106, 50])."""
    ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    try:
        from transformers import GenerationConfig
        e = GenerationConfig.from_pretrained(model_dir).eos_token_id
        ids |= set(e if isinstance(e, (list, tuple)) else [e]) if e is not None else set()
    except OSError:                                      # no (or unreadable) generation_config.json: the tokenizer's ids only
        pass
    for t in ("<turn|>", "<end_of_turn>", "<|im_end|>", "<|eot_id|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id and i >= 0:
            ids.add(i)
    return sorted(ids)


def _load_causal(model_dir, dtype, device, device_map=None, attn="eager"):
    """Gemma 4 ships as a multimodal checkpoint; load the text tower only when transformers offers it (the vision and
    audio encoders are dead weight here). Eager attention: with sdpa on GPU in bf16, Gemma 3 1B corrupted the first
    word of every row when a padded batch was 1 mod 32 tokens long (769, 801); see LOGBOOK 2026-11-09. ``FastProposer``
    never pads (one span at a time) and loads with sdpa."""
    from transformers import AutoModelForCausalLM
    kw = {"dtype": dtype, "attn_implementation": attn}
    if device_map:
        kw["device_map"] = device_map
    try:
        m = AutoModelForCausalLM.from_pretrained(model_dir, **kw)
    except (ValueError, KeyError, OSError):
        from transformers import AutoModelForMultimodalLM
        m = AutoModelForMultimodalLM.from_pretrained(model_dir, **kw)
    return m if device_map else m.to(device)
