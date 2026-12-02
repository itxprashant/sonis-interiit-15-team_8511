"""Spelling decisions for the ranker, built the way the frontend sees a reply.

    python prep_spell.py <lang> <cands.jsonl> <out_prefix> <max_train> <sents.jsonl>...
    python prep_spell.py agent <cands_hi.jsonl> <out.jsonl> <agent.json>          # the 288 agent replies (test only)

Each sentence's words get their typed spelling; a word in the function-word table takes its table form, every other
typed word IndicXlit's first choice (what the shipped ranker puts around the word it is deciding). A decision = one
typed word whose written form is in its top 8: {left, right, orig, cands, feat (IndicXlit scores), answer, lang, hard}.
hard = IndicXlit's first choice is wrong. Sentences whose id hash ends in 0 go to <out_prefix>_dev.jsonl (capped),
the rest to <out_prefix>_train.jsonl: every hard decision and enough easy ones to reach max_train.
"""
import hashlib
import json
import random
import sys
import unicodedata

from frontend.common.xlit_rerank import function_words

nfc = lambda s: unicodedata.normalize("NFC", s)
W = 24                                                          # context words kept on each side


def load_cands(path):
    C = {}
    with open(path, encoding="utf-8") as _fh4:
        for l in _fh4:
            o = json.loads(l); C[o["r"]] = o["c"]
    return C


def decisions(tokens, targets, lang, C, lut):
    """targets: [(position, written form or None, typed spelling)] -> decisions for the words not in the table"""
    ctx, todo = list(tokens), []
    for i, gold, r in targets:
        fixed = lut.get(r.lower()); cl = C.get(r.lower())
        if fixed: ctx[i] = fixed
        elif cl: ctx[i] = cl[0][0]; todo.append((i, gold, r, cl))
        else: ctx[i] = r
    for i, gold, r, cl in todo:
        names = [c for c, _ in cl]
        if gold is not None and nfc(gold) not in names: continue
        yield {"left": ctx[max(0, i - W):i], "right": ctx[i + 1:i + 1 + W], "orig": r, "cands": names, "feat": [s for _, s in cl],
                   "answer": names.index(nfc(gold)) if gold is not None else -1, "lang": lang, "hard": gold is not None and names[0] != nfc(gold)}


def main():
    if sys.argv[1] == "agent":
        C, lut = load_cands(sys.argv[2]), function_words().get("hi", {})
        with open(sys.argv[3], "w", encoding="utf-8") as f, open(sys.argv[4], encoding="utf-8") as _fh3:
            for r in json.load(_fh3):
                import re
                tg = []
                for i, (w, n, g) in enumerate(zip(r["words"], r["need"], r["gold"])):
                    core = re.sub(r"^\W+|\W+$", "", w)
                    if n == "hi" and core.isascii() and core.isalpha(): tg.append((i, g, core))
                for d in decisions(r["words"], tg, "hi", C, lut):
                    d["reply"] = r["id"]; f.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n")
        return
    lang, C, prefix, cap = sys.argv[1], load_cands(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    lut, rng = function_words().get(lang, {}), random.Random(0)
    hard, easy, dev, n = [], [], [], 0
    for path in sys.argv[5:]:
        with open(path, encoding="utf-8") as _fh2:
            for l in _fh2:
                r = json.loads(l); n += 1
                is_dev = hashlib.md5(r["id"].encode()).hexdigest()[-1] == "0"
                for d in decisions(r["tokens"], [(i, g, s) for i, g, s in r["targets"]], lang, C, lut):
                    d["source"] = r["source"]; s = json.dumps(d, ensure_ascii=False, sort_keys=True)
                    if is_dev:
                        if len(dev) < 20000 and rng.random() < 0.05: dev.append(s)
                    elif d["hard"]: hard.append(s)
                    elif rng.random() < 0.12: easy.append(s)
    rng.shuffle(hard); rng.shuffle(easy)
    keep = hard[:int(cap * 0.7)]; keep += easy[:cap - len(keep)]; rng.shuffle(keep)
    with open(prefix + "_train.jsonl", "w", encoding="utf-8") as _fh1:
        _fh1.write("\n".join(keep) + "\n")
    with open(prefix + "_dev.jsonl", "w", encoding="utf-8") as _fh:
        _fh.write("\n".join(dev) + "\n")
    print(lang, "sentences", n, "hard", len(hard), "easy sampled", len(easy), "train", len(keep), "of which hard", min(len(hard), int(cap * 0.7)), "dev", len(dev))


if __name__ == "__main__":
    main()
