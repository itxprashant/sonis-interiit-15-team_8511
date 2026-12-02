"""Zero-compile exact Part-NFA grammar engine for fallback `choices` and `Template` spans.

Replaces per-span xgrammar EBNF compilation (13-75 ms/span) with:
- One-time startup VocabIndex (~0.5s once): decodes the 262k vocab, builds prefix-pruning sets
  and precomputed GPU tensors for legal FREE-word token transitions.
- Per-span FastPartMatcher (~0.02 ms setup, ~0.15 ms total/span): exact character-level NFA
  matching `grammar.choice_grammar` and `grammar.template_grammar` 100% identically.
- Returns small exact token-ID lists on closed states (enabling 35x faster gathered `lm_head`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from frontend.fallback.grammar import GLUED, JOINERS, scripts_for

W_NEED_WORD = 0
W_LOWER = 1
W_CAP1 = 2
W_CAPN = 3
W_DEVA = 4
W_TAMIL = 5
W_NEED_SPACE = 6
W_CAN_STOP = (W_LOWER, W_CAP1, W_CAPN, W_DEVA, W_TAMIL)


def _is_lower(c: str) -> bool:
    return "a" <= c <= "z"


def _is_upper(c: str) -> bool:
    return "A" <= c <= "Z"


def _is_deva(c: str) -> bool:
    o = ord(c)
    return (0x0900 <= o <= 0x0963) or (0x0970 <= o <= 0x097F)


def _is_tamil(c: str) -> bool:
    o = ord(c)
    return (0x0B80 <= o <= 0x0BE5) or (0x0BF0 <= o <= 0x0BFF)


def _step_word_char(mode: int, c: str, allow_deva: bool, allow_tamil: bool) -> tuple[int, int] | None:
    if mode == W_NEED_SPACE:
        return (W_NEED_WORD, 0) if c == " " else None
    if c == " ":
        return (W_NEED_WORD, 0) if mode in W_CAN_STOP else None
    if mode == W_NEED_WORD:
        if _is_lower(c):
            return (W_LOWER, 1)
        if _is_upper(c):
            return (W_CAP1, 1)
        if allow_deva and _is_deva(c):
            return (W_DEVA, 1)
        if allow_tamil and _is_tamil(c):
            return (W_TAMIL, 1)
        return None
    if mode in (W_LOWER, W_CAP1, W_CAPN):
        if _is_lower(c):
            return (W_CAPN if mode == W_CAP1 else mode, 0)
        return None
    if mode == W_DEVA:
        return (W_DEVA, 0) if (allow_deva and _is_deva(c)) else None
    if mode == W_TAMIL:
        return (W_TAMIL, 0) if (allow_tamil and _is_tamil(c)) else None
    return None


def _step_word_str(mode: int, s: str, allow_deva: bool, allow_tamil: bool) -> tuple[int, int] | None:
    m, added = mode, 0
    for c in s:
        res = _step_word_char(m, c, allow_deva, allow_tamil)
        if res is None:
            return None
        m, dw = res
        added += dw
    return (m, added)


def _step_native_char(mode: int, c: str, allow_deva: bool, allow_tamil: bool) -> tuple[int, int] | None:
    """Native-script-only word automaton (no Latin letters, no digits, no punctuation) for transliteration fallback."""
    if c == " ":
        return (W_NEED_WORD, 0) if mode in (W_DEVA, W_TAMIL) else None
    if mode == W_NEED_WORD:
        if allow_deva and _is_deva(c):
            return (W_DEVA, 1)
        if allow_tamil and _is_tamil(c):
            return (W_TAMIL, 1)
        return None
    if mode == W_DEVA:
        return (W_DEVA, 0) if (allow_deva and _is_deva(c)) else None
    if mode == W_TAMIL:
        return (W_TAMIL, 0) if (allow_tamil and _is_tamil(c)) else None
    return None


def _step_native_str(mode: int, s: str, allow_deva: bool, allow_tamil: bool) -> tuple[int, int] | None:
    m, added = mode, 0
    for c in s:
        res = _step_native_char(m, c, allow_deva, allow_tamil)
        if res is None:
            return None
        m, dw = res
        added += dw
    return (m, added)


class VocabIndex:
    """One-time startup vocabulary index for O(1) prefix lookups and FREE-word token sets."""

    def __init__(self, tok, vocab_size: int, stop_ids: list[int], device: str = "cpu"):
        import torch

        self.tok = tok
        self.vocab_size = vocab_size
        self.stop_ids = list(stop_ids)
        self.stop_set = set(stop_ids)
        self.device = device

        special = set(getattr(tok, "all_special_ids", []) or []) | self.stop_set
        self.tid_to_str: list[str] = [""] * vocab_size
        self.str_to_tids: dict[str, list[int]] = {}
        vocab_prefixes: set[str] = set()
        max_len = 0

        decoded = tok.batch_decode([[i] for i in range(vocab_size)], skip_special_tokens=False)
        for tid, s in enumerate(decoded):
            if tid in special or not s or "\ufffd" in s:
                continue
            self.tid_to_str[tid] = s
            self.str_to_tids.setdefault(s, []).append(tid)
            if len(s) <= 48:
                for k in range(1, len(s) + 1):
                    vocab_prefixes.add(s[:k])
            if len(s) > max_len:
                max_len = len(s)
        self.vocab_prefixes = vocab_prefixes
        self.max_tok_len = min(max_len, 48)

        self.free_tensors: dict[tuple[str, int, int], "torch.Tensor"] = {}
        MAX_REM = 8
        for pair in ("hi-en", "ta-en", "en-en"):
            allow_deva = (pair == "hi-en")
            allow_tamil = (pair == "ta-en")
            modes = [W_NEED_WORD, W_LOWER, W_CAP1, W_CAPN, W_NEED_SPACE]
            if allow_deva:
                modes.append(W_DEVA)
            if allow_tamil:
                modes.append(W_TAMIL)
            buckets: dict[tuple[int, int], list[int]] = {}
            char_re = re.compile(
                r"^[ A-Za-z\u0900-\u0963\u0970-\u097F]+$" if allow_deva
                else (r"^[ A-Za-z\u0B80-\u0BE5\u0BF0-\u0BFF]+$" if allow_tamil else r"^[ A-Za-z]+$")
            )
            for s, tids in self.str_to_tids.items():
                if not char_re.match(s) or "  " in s:
                    continue
                for m in modes:
                    res = _step_word_str(m, s, allow_deva, allow_tamil)
                    if res is None:
                        continue
                    end_m, added = res
                    min_rem = added + (1 if end_m == W_NEED_WORD else 0)
                    if min_rem <= MAX_REM:
                        buckets.setdefault((m, min_rem), []).extend(tids)

            for m in modes:
                acc: list[int] = []
                for rem in range(0, MAX_REM + 1):
                    if (m, rem) in buckets:
                        acc.extend(buckets[(m, rem)])
                    uniq = sorted(set(acc))
                    self.free_tensors[(pair, m, rem)] = torch.tensor(uniq, dtype=torch.long, device=device)

        # Native-script-only token sets for zero-compile transliteration fallback (no Latin, no digits)
        self.xlit_tensors: dict[tuple[str, int, int], "torch.Tensor"] = {}
        MAX_XLIT_REM = 3
        for lang in ("hi", "ta"):
            allow_deva = (lang == "hi")
            allow_tamil = (lang == "ta")
            w_mode = W_DEVA if allow_deva else W_TAMIL
            modes = (W_NEED_WORD, w_mode)
            buckets: dict[tuple[int, int], list[int]] = {}
            native_re = re.compile(
                r"^[ \u0900-\u0963\u0970-\u097F]+$" if allow_deva else r"^[ \u0B80-\u0BE5\u0BF0-\u0BFF]+$"
            )
            for s, tids in self.str_to_tids.items():
                if not native_re.match(s) or "  " in s:
                    continue
                for m in modes:
                    res = _step_native_str(m, s, allow_deva, allow_tamil)
                    if res is None:
                        continue
                    end_m, added = res
                    min_rem = added + (1 if end_m == W_NEED_WORD else 0)
                    if min_rem <= MAX_XLIT_REM:
                        buckets.setdefault((m, min_rem), []).extend(tids)
            for m in modes:
                acc = []
                for rem in range(0, MAX_XLIT_REM + 1):
                    if (m, rem) in buckets:
                        acc.extend(buckets[(m, rem)])
                    uniq = sorted(set(acc))
                    self.xlit_tensors[(lang, m, rem)] = torch.tensor(uniq, dtype=torch.long, device=device)


class _TrieNode:
    __slots__ = ("children", "end")

    def __init__(self):
        self.children: dict[str, _TrieNode] = {}
        self.end: bool = False


def _build_trie(strings: list[str]) -> _TrieNode:
    root = _TrieNode()
    for s in strings:
        node = root
        for c in s:
            nxt = node.children.get(c)
            if nxt is None:
                nxt = _TrieNode()
                node.children[c] = nxt
            node = nxt
        node.end = True
    return root


@dataclass(frozen=True)
class _Segment:
    kind: str  # "trie" | "free"
    trie: _TrieNode | None = None
    max_words: int = 0
    optional: bool = False
    prefix_space: bool = False
    alt_glued: _TrieNode | None = None
    suffix_space: bool = False


class FastPartMatcher:
    """Exact character-level NFA matching `grammar.choice_grammar` and `grammar.template_grammar`."""

    def __init__(self, vidx: VocabIndex, pair: str, *, choices: list[str] | None = None,
                 template: tuple | None = None):
        self.vidx = vidx
        self.pair = "ta-en" if pair == "ta-en" else ("en-en" if pair == "en-en" else "hi-en")
        self.allow_deva = (self.pair == "hi-en")
        self.allow_tamil = (self.pair == "ta-en")
        self.segments: list[_Segment] = []

        if choices is not None:
            self.segments.append(_Segment(kind="trie", trie=_build_trie(list(choices))))
        else:
            assert template is not None
            scripts = scripts_for(None, pair)
            join_opts = [j for x in scripts for j in JOINERS[x]]
            glued_opts = [g for x in scripts for g in GLUED.get(x, [])]
            join_trie = _build_trie(join_opts)
            glued_trie = _build_trie(glued_opts) if glued_opts else None

            first = True
            for i, part in enumerate(template):
                if isinstance(part, tuple) and len(part) > 2:
                    if first:
                        self.segments.append(_Segment(kind="trie", trie=join_trie, optional=True, suffix_space=True))
                    else:
                        self.segments.append(_Segment(kind="trie", trie=join_trie, optional=True,
                                                      prefix_space=True, alt_glued=glued_trie))
                    continue
                if isinstance(part, tuple):
                    use_glued = glued_trie if (glued_trie and i > 0 and isinstance(template[i - 1], list)) else None
                    self.segments.append(_Segment(kind="free", max_words=part[1],
                                                  prefix_space=(not first), alt_glued=use_glued))
                else:
                    self.segments.append(_Segment(kind="trie", trie=_build_trie(list(part)),
                                                  prefix_space=(not first)))
                first = False

        self.states: set = self._epsilon_closure(self._enter_seg(0))

    def clone_states(self) -> set:
        return set(self.states)

    def restore_states(self, saved: set):
        self.states = set(saved)

    def _enter_seg(self, idx: int) -> set:
        if idx >= len(self.segments):
            return {("DONE",)}
        seg = self.segments[idx]
        out = set()
        if seg.optional:
            out.add(("ENTER", idx + 1))
        if seg.alt_glued is not None:
            out.add(("T", idx, seg.alt_glued, False))
        if seg.prefix_space:
            out.add(("S", idx))
        elif seg.kind == "trie":
            out.add(("T", idx, seg.trie, seg.suffix_space))
        else:
            out.add(("F", idx, W_NEED_WORD, 0))
        return out

    def _epsilon_closure(self, raw: set) -> set:
        out = set()
        stack = list(raw)
        seen = set()
        while stack:
            st = stack.pop()
            if st in seen:
                continue
            seen.add(st)
            tag = st[0]
            if tag == "ENTER":
                stack.extend(self._enter_seg(st[1]))
            elif tag == "T":
                _, idx, node, need_suf = st
                if node.end and not need_suf:
                    stack.append(("ENTER", idx + 1))
                out.add(st)
            elif tag == "F":
                _, idx, mode, used = st
                if mode in W_CAN_STOP and used >= 1:
                    stack.append(("ENTER", idx + 1))
                out.add(st)
            else:
                out.add(st)
        return out

    def _step_char(self, states: set, c: str) -> set:
        nxt = set()
        for st in states:
            tag = st[0]
            if tag == "DONE":
                continue
            if tag == "S":
                if c == " ":
                    idx = st[1]
                    seg = self.segments[idx]
                    if seg.kind == "trie":
                        nxt.add(("T", idx, seg.trie, seg.suffix_space))
                    else:
                        nxt.add(("F", idx, W_NEED_WORD, 0))
            elif tag == "T":
                _, idx, node, need_suf = st
                child = node.children.get(c)
                if child is not None:
                    nxt.add(("T", idx, child, need_suf))
                if node.end and need_suf and c == " ":
                    nxt.add(("ENTER", idx + 1))
            elif tag == "F":
                _, idx, mode, used = st
                seg = self.segments[idx]
                res = _step_word_char(mode, c, self.allow_deva, self.allow_tamil)
                if res is not None:
                    nm, dw = res
                    nu = used + dw
                    if nu <= seg.max_words and not (nm == W_NEED_WORD and nu >= seg.max_words):
                        nxt.add(("F", idx, nm, nu))
        return self._epsilon_closure(nxt) if nxt else set()

    def accept_string(self, s: str) -> bool:
        st = self.states
        for c in s:
            st = self._step_char(st, c)
            if not st:
                return False
        self.states = st
        return True

    def accept_token(self, tid: int) -> bool:
        if tid in self.vidx.stop_set:
            return ("DONE",) in self.states
        s = self.vidx.tid_to_str[tid]
        return self.accept_string(s) if s else False

    def can_stop(self) -> bool:
        return ("DONE",) in self.states

    def only_stop(self) -> bool:
        if ("DONE",) not in self.states:
            return False
        for st in self.states:
            tag = st[0]
            if tag == "DONE":
                continue
            if tag in ("S", "F"):
                return False
            if tag == "T":
                _, _, node, need_suf = st
                if node.children or (node.end and need_suf):
                    return False
        return True

    def find_jump_forward_string(self) -> str:
        st = self.states
        chars = []
        while True:
            if ("DONE",) in st or any(x[0] == "F" for x in st):
                break
            next_chars = set()
            for x in st:
                tag = x[0]
                if tag == "S":
                    next_chars.add(" ")
                elif tag == "T":
                    _, _, node, need_suf = x
                    next_chars.update(node.children.keys())
                    if node.end and need_suf:
                        next_chars.add(" ")
            if len(next_chars) != 1:
                break
            c = next(iter(next_chars))
            chars.append(c)
            st = self._step_char(st, c)
            if not st:
                break
        return "".join(chars)

    def allowed_tokens(self):
        vidx = self.vidx
        exact_tids: list[int] = list(vidx.stop_ids) if ("DONE",) in self.states else []
        free_tensors = []
        closed_states = set()
        for st in self.states:
            if st[0] == "F":
                _, idx, mode, used = st
                rem = min(self.segments[idx].max_words - used, 8)
                free_tensors.append(vidx.free_tensors[(self.pair, mode, rem)])
            elif st[0] == "S" and self.segments[st[1]].kind == "free":
                closed_states.add(st)
                rem = min(self.segments[st[1]].max_words, 8)
                free_tensors.append(vidx.free_tensors[(self.pair, W_NEED_SPACE, rem)])
            elif st[0] != "DONE":
                closed_states.add(st)

        if closed_states:
            str_to_tids = vidx.str_to_tids
            vocab_prefixes = vidx.vocab_prefixes
            max_len = vidx.max_tok_len
            stack = [(closed_states, "")]
            while stack:
                cur, pref = stack.pop()
                if len(pref) >= max_len:
                    continue
                chars = set()
                for st in cur:
                    tag = st[0]
                    if tag == "S":
                        chars.add(" ")
                    elif tag == "T":
                        _, _, node, need_suf = st
                        chars.update(node.children.keys())
                        if node.end and need_suf:
                            chars.add(" ")
                for c in chars:
                    npref = pref + c
                    if npref not in vocab_prefixes:
                        continue
                    nst = self._step_char(cur, c)
                    if not nst:
                        continue
                    tids = str_to_tids.get(npref)
                    if tids:
                        exact_tids.extend(tids)
                    c_nst = {x for x in nst if x[0] in ("T", "S")}
                    if c_nst:
                        stack.append((c_nst, npref))

        if not free_tensors:
            return True, list(dict.fromkeys(exact_tids))
        return False, (list(dict.fromkeys(exact_tids)), free_tensors)


class FastXlitMatcher:
    """Zero-compile NFA for transliteration fallback: 1 to ``max_words`` words strictly in the target native script
    (Devanagari for ``hi``, Tamil script for ``ta``), with zero digits, Latin letters, or punctuation."""

    def __init__(self, vidx: VocabIndex, lang: str, *, max_words: int = 2):
        assert lang in ("hi", "ta"), lang
        self.vidx = vidx
        self.lang = lang
        self.allow_deva = (lang == "hi")
        self.allow_tamil = (lang == "ta")
        self.max_words = max(1, min(max_words, 3))
        self.mode = W_NEED_WORD
        self.used = 0

    def clone_states(self) -> tuple[int, int]:
        return (self.mode, self.used)

    def restore_states(self, saved: tuple[int, int]):
        self.mode, self.used = saved

    def accept_string(self, s: str) -> bool:
        m, u = self.mode, self.used
        for c in s:
            res = _step_native_char(m, c, self.allow_deva, self.allow_tamil)
            if res is None:
                return False
            nm, dw = res
            nu = u + dw
            if nu > self.max_words or (nm == W_NEED_WORD and nu >= self.max_words):
                return False
            m, u = nm, nu
        self.mode, self.used = m, u
        return True

    def accept_token(self, tid: int) -> bool:
        if tid in self.vidx.stop_set:
            return self.can_stop()
        s = self.vidx.tid_to_str[tid]
        return self.accept_string(s) if s else False

    def can_stop(self) -> bool:
        return self.mode in (W_DEVA, W_TAMIL) and self.used >= 1

    def only_stop(self) -> bool:
        return False

    def find_jump_forward_string(self) -> str:
        return ""

    def allowed_tokens(self):
        rem = self.max_words - self.used
        exact_tids = list(self.vidx.stop_ids) if self.can_stop() else []
        t = self.vidx.xlit_tensors[(self.lang, self.mode, rem)]
        return False, (exact_tids, [t])

