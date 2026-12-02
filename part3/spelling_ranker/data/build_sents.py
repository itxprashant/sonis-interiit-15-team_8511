"""Ranker training sentences, no LLM: native-script replies from the tagged pool; every Hindi / Tamil word that has a human or
mined romanisation (Dakshina lexicon, Aksharantar) gets one sampled spelling. The GPU job then makes IndicXlit top-8 for each
spelling and trains the ranker to pick the written word in its sentence.
out: sents_{lang}.jsonl {id, source, split, tokens, targets: [[position, native core, roman]]}, romans_{lang}.txt"""
import collections
import gzip
import json
import os
import random
import re
import sys
import unicodedata

import lex as lexlib

ROOT = os.environ["RANK_HEAD_WS"]; random.seed(7)
nfc = lambda s: unicodedata.normalize("NFC", s)
SRC = {"hi": {"cucom_agent", "cucom_user", "massive_hi", "comi", "naamapadam_hi", "phinc"},
       "ta": {"sangraha_ta", "massive_ta", "civicdex", "naamapadam_ta"}}          # no claude_synth_*, no comi_lid_test
WORD = {"hi": re.compile(r"^[\"'(\[{“‘«]*([ऀ-ॣॲ-ॿ]+)[.,!?;:।॥\"')\]}”’»…]*$"), "ta": re.compile(r"^[\"'(\[{“‘«]*([஀-௿]+)[.,!?;:\"')\]}”’»…]*$")}
rows = {"hi": [], "ta": []}; vocab = {"hi": set(), "ta": set()}
with gzip.open(f"{ROOT}/dataset/tagged_preview/train_copy/gemma_v1.jsonl.gz", "rt", encoding="utf-8") as _fh1:
    for l in _fh1:
        o = json.loads(l)
        for lang in ("hi", "ta"):
            if o["source"] not in SRC[lang] or not 3 <= len(o["tokens"]) <= 60: continue
            tg = [(i, nfc(m.group(1))) for i, t in enumerate(o["tokens"]) if (m := WORD[lang].match(t))]
            if len(tg) >= 2:
                rows[lang].append((o, tg)); vocab[lang].update(w for _, w in tg)
for lang, code in (("hi", "hin"), ("ta", "tam")):
    lex = lexlib.load(lang, vocab[lang])
    romans = set(); nt = nw = 0; srcs = collections.Counter()
    with open(f"sents_{lang}.jsonl", "w", encoding="utf-8") as f:
        for o, tg in rows[lang]:
            nw += len(tg); out = []
            for i, w in tg:
                if w in lex:
                    r = random.choices(list(lex[w]), weights=list(lex[w].values()))[0]; out.append([i, w, r]); romans.add(r)
            if len(out) < 2: continue
            nt += len(out); srcs[(o["source"], o["split"])] += 1
            f.write(json.dumps({"id": o["id"], "source": o["source"], "split": o["split"], "tokens": o["tokens"], "targets": out}, ensure_ascii=False) + "\n")
    with open(f"romans_{lang}.txt", "w") as _fh:
        _fh.write("\n".join(sorted(romans)))
    print(lang, "sentences", sum(srcs.values()), "native words", nw, "with a romanisation", nt, f"({100*nt/nw:.1f}%)", "unique spellings", len(romans), "word types with spellings", len(lex), file=sys.stderr)
    print("  ", dict(sorted(srcs.items())), file=sys.stderr)
