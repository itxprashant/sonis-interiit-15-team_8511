"""Stop the job before TTS if the baseline's replies show the input was damaged: Tamil replies must come back with Tamil, and no reply may lose its spaces or fail.
v1-v5 lost this silently (4 of 250 Tamil replies had Tamil).    python eval/jobs/check_baseline.py OUT_DIR"""
import json
import re
import sys
from pathlib import Path

with open(Path(sys.argv[1]) / "trace_baseline@e2e.jsonl", encoding="utf-8") as handle:
    rows = [json.loads(l) for l in handle]
tamil = lambda s: bool(re.search("[஀-௿]", s or ""))
ta = [r for r in rows if r["pair"] == "ta-en" and tamil(r["input"])]
kept = sum(tamil(r["output"]) for r in ta)
empty = sum(not (r["output"] or "").strip() for r in rows)
joined = sum(len(r["input"].split()) > 5 and len(r["output"].split()) < 3 for r in rows)
print(f"baseline check: {len(rows)} replies, Tamil kept {kept}/{len(ta)}, empty {empty}, lost spaces {joined}")
for r in ta[:3] + [r for r in rows if r["pair"] == "hi-en"][:3]: print("  IN ", r["input"][:110], "\n  OUT", r["output"][:110])
# Sarvam-m answers about 1 Tamil reply in 7 without Tamil (v7_rules 206/238 kept, the hand-written 100 42-45/50): the share rule needs
# 20+ Tamil replies to tell that from damage (a 6-reply smoke kept 4/6 by chance). check_tokenizer.py tests the server's input directly.
sys.exit(not rows or (len(ta) >= 20 and kept < 0.7 * len(ta)) or empty > 0.02 * len(rows) or joined > 0.02 * len(rows))
