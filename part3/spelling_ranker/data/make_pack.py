"""The training pack the GPU job reads (spell_pack/): all of build_sents.py's sentences + 15% of build_web.py's + 15% of
build_more.py's, and the list of every typed spelling IndicXlit must give candidates for (the agent test replies included).

    python make_pack.py <agent.json>          # run in the folder holding sents_*.jsonl (agent.json: agent_prep.py)

out: spell_pack/sents_{hi,ta}.jsonl.gz, spell_pack/romans_{hi,ta}.txt.  Run 2026-11-10: hi 543,586 sentences -> 132,133
kept, 48,990 spellings; ta 859,464 -> 171,105 kept, 208,881 spellings. (Was an inline step; saved here unchanged.)
"""
import gzip
import json
import os
import random
import re
import sys

agent = sys.argv[1]
rng = random.Random(0)
os.makedirs("spell_pack", exist_ok=True)
for lang in ("hi", "ta"):
    romans, n, kept = set(), 0, 0
    with gzip.open(f"spell_pack/sents_{lang}.jsonl.gz", "wt", encoding="utf-8") as f:
        for name, share in ((f"sents_{lang}.jsonl", 1.0), (f"sents_{lang}_web.jsonl", 0.15), (f"sents_{lang}_more.jsonl", 0.15)):
            with open(name, encoding="utf-8") as _fh2:
                for l in _fh2:
                    n += 1
                    if rng.random() > share: continue
                    r = json.loads(l); kept += 1; f.write(l)
                    romans.update(t[2].lower() for t in r["targets"])
    if lang == "hi":
        with open(agent, encoding="utf-8") as _fh1:
            for r in json.load(_fh1):
                for w, nd in zip(r["words"], r["need"]):
                    c = re.sub(r"^\W+|\W+$", "", w)
                    if nd == "hi" and c.isascii() and c.isalpha(): romans.add(c.lower())
    with open(f"spell_pack/romans_{lang}.txt", "w") as _fh:
        _fh.write("\n".join(sorted(romans)) + "\n")
    print(lang, "sentences", n, "kept", kept, "spellings", len(romans))
