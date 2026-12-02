"""Agent-style Hinglish replies (eval_all.jsonl markup) -> agent.json [{id, words:[..], need:[..], gold:[..]}]:
words = the raw reply as the frontend sees it; need[i] = 'hi' for romanised Hindi words; gold[i] = their Devanagari."""
import json
import re
import sys
import unicodedata

nfc = lambda s: unicodedata.normalize("NFC", s)
TOK = re.compile(r"<([^|>]+)\|([^>]+)>|\{([^|}]+)\|[^}]*\}|\[([^\]]+)\]|([^\s<\[{]+)")
out, bad = [], 0
with open(sys.argv[1], encoding="utf8") as _fh1:
    for n, l in enumerate(_fh1):
        r = json.loads(l)
        if r["pair"] != "hi-en": continue
        words, need = [], []
        for name, _, fact, eng, bare in TOK.findall(r["markup"]):
            if bare:
                words.append(bare); need.append("hi" if re.search("[A-Za-z]", bare) else None)
            else:
                for w in (name or fact or eng).split(): words.append(w); need.append(None)
        gold, it = [None] * len(words), iter(r.get("hi", []))
        k = sum(x == "hi" for x in need)
        if k != len(r.get("hi", [])): bad += 1; continue
        for i, x in enumerate(need):
            if x: gold[i] = nfc(next(it))
        out.append({"id": n, "words": words, "need": need, "gold": gold})
with open("agent.json", "w") as _fh:
    json.dump(out, _fh, ensure_ascii=False)
print("replies", len(out), "skipped (count mismatch)", bad, "hindi words", sum(sum(x == "hi" for x in o["need"]) for o in out),
      "unique", len({w.lower() for o in out for w, x in zip(o["words"], o["need"]) if x}))
print(out[0])
