"""More ranker sentences from other domains, same recipe as build_sents.py (native sentence, sampled real spelling per word).
sources: opus100 (film subtitles, software text), samanantar (mixed), indic-instruct (assistant answers, Hindi only),
IndicSentiment (product reviews). Dakshina test sentences removed. out: sents_{lang}_more.jsonl, romans_{lang}_more.txt"""
import collections
import csv
import glob
import json
import os
import random
import re
import sys
import unicodedata

import lex as lexlib
import pyarrow.parquet as pq

ROOT = os.environ["RANK_HEAD_WS"]; X = sys.argv[1]; random.seed(13)
nfc = lambda s: unicodedata.normalize("NFC", s)
WORD = {"hi": re.compile(r"^[\"'(\[{“‘«]*([ऀ-ॣॲ-ॿ]+)[.,!?;:।॥\"')\]}”’»…]*$"), "ta": re.compile(r"^[\"'(\[{“‘«]*([஀-௿]+)[.,!?;:\"')\]}”’»…]*$")}
key = lambda s: re.sub(r"[\W_]+", "", s)
with open(f"{X}/data/google-dakshina.csv", encoding="utf-8") as _fh1:
    block = {key(nfc(r["indic"])) for r in csv.DictReader(_fh1) if len(r["indic"].split()) >= 4}
split = lambda text: re.split(r"(?<=[.!?।])\s+|\n+", text or "")
def col(path, c):
    f = pq.ParquetFile(path)
    for g in range(f.num_row_groups): yield from f.read_row_group(g, columns=[c]).column(0).to_pylist()
def texts(lang):
    code = {"hi": "hi", "ta": "ta"}[lang]
    yield "opus100", 100000, (t[lang] for t in col(f"raw/opus-100/en-{code}/train-00000-of-00001.parquet", "translation"))
    sam = glob.glob(f"raw/samanantar/{code}/*.parquet")[0]
    yield "samanantar", (100000 if lang == "hi" else 450000), col(sam, "tgt")
    if lang == "hi":
        for name, n in (("anudesh", 30000), ("oasst1", 40000), ("lm_sys", 40000)):
            yield f"instruct_{name}", n, (s for msgs in col(f"raw/indic-instruct-data-v0.1/{name}/hi-00000-of-00001.parquet", "messages") for m in msgs for s in split(m["content"]))
    rev = [json.loads(l).get("INDIC REVIEW") for sp in ("test", "validation") for l in open(f"raw/IndicSentiment/data/{sp}/{code}.json", encoding="utf-8") if l.strip()]  # noqa: SIM115 - the handle is kept open or the call shares its statement
    yield "indic_sentiment", 10000, (s for r in rev for s in split(r))
for lang, code in (("hi", "hin"), ("ta", "tam")):
    sents = []; stats = collections.Counter()
    for name, cap, it in texts(lang):
        pool = []; seen = set()
        for s in it:
            t = (s or "").split()
            if not 4 <= len(t) <= 30: continue
            k = key(nfc(s))
            if k in block or k in seen: continue
            tg = [(i, nfc(m.group(1))) for i, w in enumerate(t) if (m := WORD[lang].match(w))]
            if len(tg) >= max(3, 0.6 * len(t)): seen.add(k); pool.append((name, t, tg))
        random.shuffle(pool); sents += pool[:int(1.1 * cap)]; stats[name + " available"] = len(pool)
    vocab = {w for _, _, tg in sents for _, w in tg}
    lex = lexlib.load(lang, vocab)
    romans = set(); kept = collections.Counter(); nt = 0
    with open(f"sents_{lang}_more.jsonl", "w", encoding="utf-8") as out:
        for k, (name, t, tg) in enumerate(sents):
            tr = [[i, w, random.choices(list(lex[w]), weights=list(lex[w].values()))[0]] for i, w in tg if w in lex]
            if len(tr) < 3: continue
            romans.update(r for _, _, r in tr); nt += len(tr); kept[name] += 1
            out.write(json.dumps({"id": f"{name}_{lang}:{k}", "source": name, "split": "dev" if k % 100 == 0 else "train", "tokens": t, "targets": tr}, ensure_ascii=False) + "\n")
    with open(f"romans_{lang}_more.txt", "w") as _fh:
        _fh.write("\n".join(sorted(romans)))
    print(lang, "kept", dict(kept), "word decisions", nt, "spellings", len(romans), "|", dict(stats), file=sys.stderr)
