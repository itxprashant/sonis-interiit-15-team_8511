"""More ranker sentences from Sangraha verified web text (shard 0), same recipe as build_sents.py. Dakshina sentences
(the test set) are removed. out: sents_{lang}_web.jsonl, romans_{lang}_web.txt. usage: build_web.py N_PER_LANG"""
import csv
import json
import os
import random
import re
import sys
import unicodedata

import lex as lexlib
import pyarrow.parquet as pq

ROOT = os.environ["RANK_HEAD_WS"]; X = sys.argv[2]; N = int(sys.argv[1]); random.seed(11)
nfc = lambda s: unicodedata.normalize("NFC", s)
WORD = {"hi": re.compile(r"^[\"'(\[{“‘«]*([ऀ-ॣॲ-ॿ]+)[.,!?;:।॥\"')\]}”’»…]*$"), "ta": re.compile(r"^[\"'(\[{“‘«]*([஀-௿]+)[.,!?;:\"')\]}”’»…]*$")}
key = lambda s: re.sub(r"[\W_]+", "", s)
with open(f"{X}/data/google-dakshina.csv", encoding="utf-8") as _fh1:
    block = {key(nfc(r["indic"])) for r in csv.DictReader(_fh1) if len(r["indic"].split()) >= 4}
for lang, code in (("hi", "hin"), ("ta", "tam")):
    f = pq.ParquetFile(f"{X}/data/verified/{code}/data-0.parquet"); sents = []; skipped = 0
    for g in range(f.num_row_groups):
        for doc in f.read_row_group(g, columns=["text"]).column(0).to_pylist():
            for s in re.split(r"(?<=[.!?।])\s+|\n+", doc or ""):
                t = s.split()
                if not 5 <= len(t) <= 30: continue
                if key(nfc(s)) in block: skipped += 1; continue
                tg = [(i, nfc(m.group(1))) for i, w in enumerate(t) if (m := WORD[lang].match(w))]
                if len(tg) >= 0.6 * len(t) and random.random() < 0.12: sents.append((t, tg))
        if len(sents) >= 6 * N: break
    random.shuffle(sents); sents = sents[:int(1.15 * N * (2 if lang == "ta" else 1))]; vocab = {w for _, tg in sents for _, w in tg}
    lex = lexlib.load(lang, vocab)
    romans = set(); k = nt = 0
    with open(f"sents_{lang}_web.jsonl", "w", encoding="utf-8") as out:
        for t, tg in sents:
            tr = [[i, w, random.choices(list(lex[w]), weights=list(lex[w].values()))[0]] for i, w in tg if w in lex]
            if len(tr) < 3 or k >= N * (2 if lang == "ta" else 1): continue
            romans.update(r for _, _, r in tr); nt += len(tr); k += 1
            out.write(json.dumps({"id": f"sangraha_web_{lang}:{k}", "source": "sangraha_web", "split": "dev" if k % 100 == 0 else "train", "tokens": t, "targets": tr}, ensure_ascii=False) + "\n")
    with open(f"romans_{lang}_web.txt", "w") as _fh:
        _fh.write("\n".join(sorted(romans)))
    print(lang, "sentences", k, "word decisions", nt, "unique spellings", len(romans), "test-set sentences removed", skipped, file=sys.stderr)
