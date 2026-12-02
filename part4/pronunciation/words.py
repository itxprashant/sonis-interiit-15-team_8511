"""Find the minimal-pair word in the intended text and build the two texts to compare.

For a minimal-pair item the manifest gives `text` (what the clip was meant to say), `target_word`
and `contrast`. The scorer compares log P(text with target | audio) against
log P(text with contrast | audio). This module builds those two texts from text a team wrote by
hand, so it must not depend on exact spelling. It tries these steps in order and stops at the
first one that finds the word:

  1. exact       the target word (or several words) appears in the text as whole tokens
  2. exact_c     the contrast word appears instead (the team wrote the other word into the text)
  3. prefix      a token starts with the target (an inflected form: पल -> पलों, Tamil suffixes)
  4. prefix_c    a token starts with the contrast
  5. loose_*     steps 1-4 again with spelling variants merged (nukta dropped, chandrabindu = anusvara,
                 ZWJ / ZWNJ removed)
  6. fuzzy       the token nearest in edit distance to the target or contrast, if it is close
                 (distance at most a third of the word length, and at least 1)

If nothing matches, the caller falls back to the target word. Words are swapped in place, so the
rest of the sentence is unchanged and only the pair word differs between the two texts.

`intended` says which word the text itself contains ("target" or "contrast"). That word is also
the fallback answer when the two texts cannot be told apart.
"""
import re
import unicodedata

from .gop_core import base_text

ZW_RE = re.compile("[​‌‍﻿]")
NUKTA = "़"


def norm(s):
    """The scorer's own normalisation (NFC, punctuation -> space), plus zero-width characters removed."""
    return base_text(ZW_RE.sub("", unicodedata.normalize("NFC", s or "")))


def loose(tok):
    """Spelling-variant key: nukta dropped, chandrabindu written as anusvara."""
    t = unicodedata.normalize("NFD", tok).replace(NUKTA, "")
    return unicodedata.normalize("NFC", t).replace("ँ", "ं")


def _edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def _find_seq(tokens, seq, key):
    """Start indices where the token list `seq` occurs as whole tokens (compared through `key`)."""
    k_tok, k_seq, n = [key(t) for t in tokens], [key(t) for t in seq], len(seq)
    return [i for i in range(len(tokens) - n + 1) if k_tok[i:i + n] == k_seq]


def _swap(tokens, starts, n, new):
    out, i, starts = [], 0, set(starts)
    while i < len(tokens):
        if i in starts:
            out += new
            i += n
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def _prefix_len(token, prefix, key):
    """Length of the part of `token` that matched `prefix` under `key` (key(token[:k]) == key(prefix)), in the token's
    own code points. Differs from len(prefix) when the key drops characters (nukta): "ज़मीनों" matched as "जमीन" is 5,
    so the kept ending is "ों". The longest such k, so a nukta that belongs to the last matched letter is not left on
    the ending."""
    want, best = key(prefix), None
    for k in range(1, len(token) + 1):
        if key(token[:k]) == want:
            best = k
        elif best is not None:
            break
    return len(prefix) if best is None else best


def _prefix_hits(tokens, word, key):
    """Tokens that start with `word` (compared through `key`). A match that ends inside a letter does not count: the
    exact key would see "सड" as the start of "सड़कें", but ड़ is not ड (the loose key, which drops nukta, does match)."""
    kw = key(word)
    return [i for i, w in enumerate(tokens)
            if key(w).startswith(kw) and not w[_prefix_len(w, word, key):].startswith(NUKTA)]


def _swap_prefix(tokens, hits, old, new, key):
    """Each hit token with its prefix (the word `old`, compared through `key`) replaced by `new`, its ending kept."""
    out = list(tokens)
    for i in hits:
        out[i] = new + tokens[i][_prefix_len(tokens[i], old, key):]
    return " ".join(out)


def pair_texts(text, target, contrast):
    """-> (text_with_target, text_with_contrast, intended, method), or (None, None, "target",
    "not_found") if the word cannot be located."""
    toks, t, c = norm(text).split(), norm(target).split(), norm(contrast).split()
    if not toks or not t or not c:
        return None, None, "target", "not_found"
    same = lambda x: x
    for key, tag in ((same, ""), (loose, "loose_")):
        hits = _find_seq(toks, t, key)
        if hits:
            return " ".join(toks), _swap(toks, hits, len(t), c), "target", tag + "exact"
        hits = _find_seq(toks, c, key)
        if hits:
            return _swap(toks, hits, len(c), t), " ".join(toks), "contrast", tag + "exact_c"
        if len(t) == 1 and len(c) == 1:
            kt, kc = key(t[0]), key(c[0])
            hits = _prefix_hits(toks, t[0], key)
            if hits:
                return " ".join(toks), _swap_prefix(toks, hits, t[0], c[0], key), "target", tag + "prefix"
            hits = _prefix_hits(toks, c[0], key)
            if hits:
                return _swap_prefix(toks, hits, c[0], t[0], key), " ".join(toks), "contrast", tag + "prefix_c"
    if len(t) == 1 and len(c) == 1:
        best = None
        for i, w in enumerate(toks):
            for word, which in ((t[0], "target"), (c[0], "contrast")):
                d = _edit(w, word)
                if d <= max(1, len(word) // 3) and (best is None or d < best[0]):
                    best = (d, i, which)
        if best:
            _, i, which = best
            with_t = toks[:i] + [t[0]] + toks[i + 1:]
            with_c = toks[:i] + [c[0]] + toks[i + 1:]
            return " ".join(with_t), " ".join(with_c), which, "fuzzy"
    return None, None, "target", "not_found"
