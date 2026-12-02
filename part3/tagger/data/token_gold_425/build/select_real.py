import collections
import contextlib
import io
import json
import random
import re

random.seed(11)
with contextlib.redirect_stdout(io.StringIO()):
    from frontend.common.reading.tokens import pretokenize
with open("real_candidates.json", encoding="utf-8") as handle:
    C = json.load(handle)
by = collections.defaultdict(list)
for c in C:
    toks = [t["text"] for t in pretokenize(c["text"])]
    if not 3 <= len(toks) <= 120: continue
    c["tokens"] = toks; c["has_digit"] = bool(re.search(r"\d", c["text"])); by[c["src"]].append(c)
def pick(src, n, digit_frac, long_n=0, long_min=40):
    pool = by[src][:]; random.shuffle(pool); out = []
    longs = [c for c in pool if len(c["tokens"]) >= long_min][:long_n]; out += longs
    rest = [c for c in pool if c not in out]
    d = [c for c in rest if c["has_digit"]]; nd = [c for c in rest if not c["has_digit"]]
    k = min(len(d), round((n - len(out)) * digit_frac)); out += d[:k]; out += nd[:n - len(out)]
    return out[:n]
S = pick("hinglish_top", 30, 0.6) + pick("cmu_hinglish_dog", 24, 0.4, long_n=4, long_min=25) + \
    pick("tanglish_reddit", 26, 0.5, long_n=8, long_min=45) + pick("tamilmixsentiment", 6, 0.3) + \
    pick("tamil_news", 34, 1.0, long_n=8, long_min=30)
random.shuffle(S)
for i, c in enumerate(S): c["id"] = f"real-{i:03d}"; c.pop("has_digit")
with open("real_selected.json", "w", encoding="utf-8") as handle:
    json.dump(S, handle, ensure_ascii=False, indent=0)
print(len(S), collections.Counter(c["src"] for c in S))
L = [len(c["tokens"]) for c in S]; print("tokens min/median/max", min(L), sorted(L)[len(L)//2], max(L), "| >=40:", sum(l>=40 for l in L))
for c in S[:6]: print(c["src"], "|", c["text"][:150])
