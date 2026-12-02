"""The final system (sanitizer, final_v7 tagger, IndicXlit + MuRIL, P1 planner, span renderer) on the normaliser bug
report of 30 Nov (between 10 AM and 2 PM, 2 से 5 बजे के बीच, 10 mins., Nov, डॉ., Rao's, seat B3, Ms., English replies),
each with the tagger's labels, so a fault can be put on the tagger or the renderer (GPU).

    python -m eval.experiments.normaliser_check.e2e --tagger CKPT --out OUT      # RESEARCH_MANIFEST: models + caches
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

CASES = [  # (id, pair hint or None for the script guess, reply)
    ("1-hi", "hi-en", "Aapki appointment between 10 AM and 2 PM hai."),
    ("1-en", None, "Your appointment is between 10 AM and 2 PM."),
    ("2", "hi-en", "डिलीवरी 2 से 5 बजे के बीच होगी।"),
    ("3-en", None, "Your OTP is valid for 10 mins. Never share it with anyone."),
    ("3-hi", "hi-en", "Aapka OTP 10 mins. ke liye valid hai. Kisi ko share na karein."),
    ("4-nov", "hi-en", "Yeh offer sirf Nov ke liye hai, aur plan Nov 2026 tak valid hai."),
    ("4-nov-en", None, "The offer for Nov is live."),
    ("4-mins", "hi-en", "Agent 10 mins mein call karega, delivery 25 min mein hogi."),
    ("4-dr", "hi-en", "डॉ. सिंह से मिलिए, और Dr. Mehta se bhi."),
    ("5", "hi-en", "Dr. Anjali Rao's clinic mein aapki appointment hai."),
    ("6", "hi-en", "Aapki seat B3 coach mein hai aur train 12 baje chalegi."),
    ("7", "hi-en", "Ms. Fernandes, aapka order ready hai."),
    ("E-call", None, "Please call 1800 123 4567 for help."),
    ("E-name", None, "Mr. Sharma, your order ships on Tue."),
    ("E-plain", None, "Your booking is confirmed. Thank you."),
    ("ta-1", "ta-en", "உங்க appointment between 10 AM and 2 PM இருக்கு."),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tagger", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(os.environ["RESEARCH_MANIFEST"]) as _fh:
        m = json.load(_fh)["models"]
    from eval.experiments.input_robustness.job import seed_rulebook
    seed_rulebook()
    from frontend.renderer.pipeline import build_frontend, pair_of
    fe = build_frontend(a.tagger, m["xlit"], mlm=m["muril"], encoder=m["muril"], device="cuda")
    rows = []
    for cid, hint, raw in CASES:
        clean = fe._clean(raw)
        pair = pair_of(clean, hint)
        t = fe._tag([clean.split()], [pair])[0]
        out = fe(raw, hint)
        rows.append({"id": cid, "pair": pair, "input": raw, "sanitized": clean, "labels": t["labels"],
                         "attrs": t.get("attrs"), "output": out})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "e2e.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
