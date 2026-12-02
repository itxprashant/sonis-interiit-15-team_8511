"""MuRIL masked-LM pseudo-log-likelihood (PLL): the one scorer behind the transliteration rerank (``xlit_rerank``), the short-form
meanings (``frontend.planner.sense_mlm``) and the spelling ranker's baseline (``spelling_ranker/train``).

    sc = MaskedLMScorer.load("google/muril-base-cased")          # or MaskedLMScorer(tok, model): a model already loaded
    sc.score_pieces([(left_ids, cand_ids, right_ids), ...], mode="bidirectional")    # word-piece ids (``sc.pieces(word)``)
    sc.score_spans([(sentence, char_start, char_end), ...], mode="l2r", chunk=32)    # the sentence tokenized whole
    sc.pll(left_words, right_words, ["candidate", ...])          # score_pieces over words

PLL of a candidate = the sum over its subwords q of log p(subword q | the sentence with q masked). ``mode="bidirectional"``: only q
is masked, the candidate's other subwords stay (Salazar et al. 2020; the transliteration rerank). ``mode="l2r"``: q and every later
subword of the candidate are masked (PLL-word-l2r, Kauf & Ivanova 2023; the short-form meanings). One row per subword; a row's
log-probability is read at its masked position only: the hidden state there goes through MuRIL's ``cls`` head (768 -> 197,285),
never the whole ``[rows, length, vocab]`` block.

Batches: ``budget`` (default) sorts the rows by length and fills each batch up to that many tokens; ``chunk=N`` takes the rows in
order, N at a time (what the short-form ranker always did; its scores stay bit-identical). Both keep each candidate's sum in
the order its rows were run, so a caller that moved here from its own loop gets the same floats.
"""
from __future__ import annotations

import torch

MODES = ("bidirectional", "l2r")
MURIL = "google/muril-base-cased"


class MaskedLMScorer:
    def __init__(self, tok, model, device=None):
        """``tok``, ``model``: a Hugging Face tokenizer and ``AutoModelForMaskedLM`` (BERT-like: ``.bert`` + ``.cls``), already
        on its device and in eval mode. ``device``: where the inputs go (default: the model's parameters' device)."""
        self.tok, self.model, self._device = tok, model, device
        self._wp: dict[str, list[int]] = {}

    @classmethod
    def load(cls, name: str | None = MURIL, device: str | None = None) -> MaskedLMScorer:
        """MuRIL (or ``name``) on ``device`` (default cuda when there is one), half precision on cuda."""
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(name or MURIL)
        model = AutoModelForMaskedLM.from_pretrained(name or MURIL).to(device).eval()
        if device == "cuda":
            model.half()
        return cls(tok, model)

    @property
    def device(self):
        return self._device or next(self.model.parameters()).device

    def pieces(self, word: str) -> list[int]:
        """the word-piece ids of one word (cached)"""
        got = self._wp.get(word)
        if got is None:
            got = self._wp[word] = self.tok.convert_tokens_to_ids(self.tok.tokenize(word)) or [self.tok.unk_token_id]
        return got

    # ------------------------------------------------------------------------------------------------------------ rows
    @staticmethod
    def _masked(seq: list[int], idx: list[int], t: int, mode: str, mask_id: int) -> list[int]:
        x = list(seq)
        for k in (idx[t:] if mode == "l2r" else idx[t:t + 1]):
            x[k] = mask_id
        return x

    def score_pieces(self, items: list[tuple[list[int], list[int], list[int]]], *, mode: str = "bidirectional",
                     max_len: int = 256, budget: int = 24000, chunk: int | None = None) -> list[float]:
        """PLL of each ``(left_ids, cand_ids, right_ids)``: ``[CLS] left cand right [SEP]``, cut to ``max_len`` tokens"""
        _check(mode)
        tok = self.tok
        rows, owner = [], []
        for n, (left, cand, right) in enumerate(items):
            base = [tok.cls_token_id] + list(left)
            seq = base + list(cand) + list(right) + [tok.sep_token_id]
            idx = list(range(len(base), len(base) + len(cand)))
            for t, k in enumerate(idx):
                rows.append((self._masked(seq, idx, t, mode, tok.mask_token_id)[:max_len], min(k, max_len - 1), cand[t]))
                owner.append(n)
        return self._run(rows, owner, len(items), budget=budget, chunk=chunk, empty=0.0)

    def score_spans(self, items: list[tuple[str, int, int]], *, mode: str = "l2r", max_len: int = 320, budget: int = 24000,
                    chunk: int | None = None) -> list[float]:
        """PLL of the characters ``start:end`` of each sentence (the subwords whose offsets overlap them), the sentence tokenized
        whole and cut to ``max_len`` tokens; a span with no subword left scores -inf"""
        _check(mode)
        rows, owner = [], []
        for n, (text, cs, ce) in enumerate(items):
            enc = self.tok(text, return_offsets_mapping=True, truncation=True, max_length=max_len)
            ids = enc["input_ids"]
            idx = [k for k, (a, b) in enumerate(enc["offset_mapping"]) if b > a and a < ce and b > cs]
            for t, k in enumerate(idx):
                rows.append((self._masked(ids, idx, t, mode, self.tok.mask_token_id), k, ids[k]))
                owner.append(n)
        return self._run(rows, owner, len(items), budget=budget, chunk=chunk, empty=float("-inf"))

    def pll(self, left: list[str], right: list[str], cands: list[str], *, mode: str = "bidirectional", budget: int = 24000) -> list[float]:
        """PLL of each candidate string (one or more words) between the words ``left`` and ``right``"""
        L = [x for w in left for x in self.pieces(w)]
        R = [x for w in right for x in self.pieces(w)]
        return self.score_pieces([(L, [x for w in c.split() for x in self.pieces(w)], R) for c in cands], mode=mode, budget=budget)

    # ---------------------------------------------------------------------------------------------------------- engine
    @torch.inference_mode()
    def _run(self, rows: list[tuple[list[int], int, int]], owner: list[int], n: int, *, budget: int, chunk: int | None,
             empty: float) -> list[float]:
        """rows (ids, masked position, target id) -> per owner, the sum of log p(target at the position); owners with no row: ``empty``"""
        out = [0.0] * n
        if chunk:
            batches = [list(range(s, min(s + chunk, len(rows)))) for s in range(0, len(rows), chunk)]
        else:
            batches, b = [], []
            for i in sorted(range(len(rows)), key=lambda i: len(rows[i][0])):
                if b and (len(b) + 1) * len(rows[i][0]) > budget:
                    batches.append(b); b = []
                b.append(i)
            if b:
                batches.append(b)
        for ix in batches:
            for i, v in zip(ix, self._logp([rows[i] for i in ix])):
                out[owner[i]] += v
        seen = set(owner)
        return [v if c in seen else empty for c, v in enumerate(out)]

    def _logp(self, rows) -> list[float]:
        dev, tok = self.device, self.tok
        T = max(len(x) for x, _, _ in rows)
        ids = torch.full((len(rows), T), tok.pad_token_id)
        att = torch.zeros((len(rows), T), dtype=torch.long)
        for r, (x, _, _) in enumerate(rows):
            ids[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1
        h = self.model.bert(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state
        h = h[torch.arange(len(rows), device=dev), torch.tensor([k for _, k, _ in rows], device=dev)]
        lp = torch.log_softmax(self.model.cls(h).float(), -1)
        return lp[torch.arange(len(rows), device=dev), torch.tensor([t for _, _, t in rows], device=dev)].tolist()


def _check(mode: str):
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: use one of {', '.join(MODES)}")
