"""Stream a small sample of real code-mixed rows from public HF datasets (via the datasets-server rows API).
Output: real_candidates.jsonl with {src, pair, script, text}. Only text is kept."""
import json
import random
import re
import time
import urllib.parse
import urllib.request

API = "https://datasets-server.huggingface.co/rows"
random.seed(7)

def rows(ds, split, offset, length=100, config="default"):
    q = urllib.parse.urlencode({"dataset": ds, "config": config, "split": split, "offset": offset, "length": length})
    for _ in range(3):
        try:
            with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r: return [x["row"] for x in json.load(r)["rows"]]
        except Exception as e: err = e; time.sleep(2)  # noqa: BLE001 - kept and printed after the last attempt
    print("failed", ds, offset, err); return []

def sample(ds, split, total, n_pages, get, length=100):
    out = []
    for off in random.sample(range(max(total - length, 1)), n_pages):
        for r in rows(ds, split, off, length):
            t = get(r)
            if t: out.append(re.sub(r"\s+", " ", t).strip())
    return out

C = []
for t in sample("WillHeld/hinglish_top", "train", 2900, 6, lambda r: r["cs_query"]):
    C.append({"src": "hinglish_top", "pair": "hi-en", "script": "latin", "text": t})
def dog(r):
    tr = r["translation"]; tr = tr if isinstance(tr, dict) else eval(tr)
    return tr.get("hi_en")
for t in sample("festvox/cmu_hinglish_dog", "train", 8000, 6, dog):
    C.append({"src": "cmu_hinglish_dog", "pair": "hi-en", "script": "latin", "text": t})
for t in sample("vishnu-n/Tanglish-Corpus-185k", "train", 185000, 6, lambda r: r["text"]):
    C.append({"src": "tanglish_reddit", "pair": "ta-en", "script": "latin", "text": t})
for t in sample("community-datasets/tamilmixsentiment", "train", 11000, 2, lambda r: r["text"]):
    C.append({"src": "tamilmixsentiment", "pair": "ta-en", "script": "latin", "text": t})
for art in sample("livinNector/tamil_news_dataset", "train", 2000000, 4, lambda r: r["news_article"]):
    for s in re.split(r"(?<=[.!?])\s+", art):
        if re.search(r"\d", s) and 4 <= len(s.split()) <= 60:
            C.append({"src": "tamil_news", "pair": "ta-en", "script": "tamil", "text": s})
seen, uniq = set(), []
for c in C:
    if c["text"] not in seen: seen.add(c["text"]); uniq.append(c)
with open("real_candidates.json", "w", encoding="utf-8") as handle:
    json.dump(uniq, handle, ensure_ascii=False)
import collections

print(collections.Counter(c["src"] for c in uniq))
