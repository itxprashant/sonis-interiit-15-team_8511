"""Packed variant of prompt.py: several replies per request, so the long shared prompt is paid once per pack.

Same system prompt and tag rules; the user turn lists replies under `### reply r (pair, n tokens)` headers and the
answer repeats each header followed by the usual `<index> <TAG> <lang>` lines.
"""
import re

import prompt as P

PACK_FORMAT = ("Several replies follow. Tag each one independently, using its own pair. Answer every reply in order: "
               "write its header line `### reply r` exactly, then one line per token `<index> <TAG> <lang>`. Nothing else.")


def reply_block(r, item):
    lines = "\n".join(f"{i}{'*' if P.is_caps(t) else ''} {P.show(t)}" for i, t in enumerate(item["tokens"], 1))
    return f"### reply {r} ({item['pair']}, {len(item['tokens'])} tokens)\n{lines}"


def user_text(items):
    return "\n\n".join(reply_block(r, it) for r, it in enumerate(items, 1)) + "\n\n" + PACK_FORMAT


def answer_text(items):
    return "\n".join(f"### reply {r}\n" + P.answer_text(it) for r, it in enumerate(items, 1))


def build_messages(items):
    """one worked example turn holding both example replies, then the pack"""
    return [{"role": "system", "content": P.SYSTEM},
            {"role": "user", "content": user_text(P.EXAMPLES)}, {"role": "assistant", "content": answer_text(P.EXAMPLES)},
            {"role": "user", "content": user_text(items)}]


HEAD = re.compile(r"^\s*#+\s*reply\s+(\d+)", re.IGNORECASE | re.MULTILINE)


def parse(text, sizes):
    """-> list of (tags, langs, status) per reply, plus char offsets of each reply's answer (for logprobs)"""
    heads = [(int(m.group(1)), m.start(), m.end()) for m in HEAD.finditer(text)]
    out = []
    for r, n in enumerate(sizes, 1):
        h = [x for x in heads if x[0] == r]
        if not h: out.append(([None] * n, [None] * n, "missing", 0)); continue
        start = h[0][2]; nxt = [x[1] for x in heads if x[1] > start]; end = nxt[0] if nxt else len(text)
        tags, langs, st = P.parse(text[start:end], n)
        out.append((tags, langs, st, start))
    return out
