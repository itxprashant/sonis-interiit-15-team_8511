"""IndicXlit top-8 for every typed spelling in the ranker data.   python cands.py <xlit_dir> <out_dir> <lang> <romans.txt>...
-> <out_dir>/cands_<lang>.jsonl, one {"r": spelling, "c": [[native, score], ...]} per line. Resumes."""
import json
import os
import sys
import time
import unicodedata

from frontend.common.indicxlit import load

xlit_dir, out_dir, lang, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
words = sorted({w for f in files for w in open(f, encoding="utf-8").read().split()})  # noqa: SIM115 - the handle is kept open or the call shares its statement
dst = f"{out_dir}/cands_{lang}.jsonl"
done = {json.loads(l)["r"] for l in open(dst, encoding="utf-8")} if os.path.exists(dst) else set()  # noqa: SIM115 - opened only when the condition holds
words = [w for w in words if w not in done]
m, t0 = load(xlit_dir), time.time()
with open(dst, "a", encoding="utf-8") as f:
    for i in range(0, len(words), 4096):
        part = words[i:i + 4096]
        f.writelines(json.dumps({"r": w, "c": [[unicodedata.normalize("NFC", n), round(s, 4)] for n, s in c]}, ensure_ascii=False) + "\n" for w, c in zip(part, m.nbest(part, lang, k=8, batch=512)))
        print(lang, i + len(part), len(words), round(time.time() - t0), flush=True)
