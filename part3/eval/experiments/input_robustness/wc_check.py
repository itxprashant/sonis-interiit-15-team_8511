"""The final system on a few replies, sanitizer on and off (GPU): the wrong cases WC-R1..R4 of docs/wrong_cases.md.

    python -m eval.experiments.input_robustness.wc_check --tagger CKPT --out OUT
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

CASES = {
    "WC-R1": "Aapka refund **₹1,20,000** kal tak aa jayega.",
    "WC-R2": "Aapka bill **₹2,500** hai.",
    "WC-R3": "Flat ID A-२०४ hai.",
    "WC-R4": "YOUR BOOKING IS CONFIRMED, AAPKA PNR 4521367890 HAI.",
    "chat": "✅ **Refund update:**\n- Amount: **₹2,500**\n- Date: 5 March 😊",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tagger", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(os.environ["RESEARCH_MANIFEST"]) as _fh:
        m = json.load(_fh)["models"]
    from eval.experiments.input_robustness.job import seed_rulebook
    seed_rulebook()
    from frontend.renderer.pipeline import build_frontend
    on = build_frontend(a.tagger, m["xlit"], mlm=m["muril"], encoder=m["muril"], device="cuda")
    off = build_frontend(a.tagger, m["xlit"], mlm=m["muril"], encoder=m["muril"], device="cuda", sanitize=False)
    rows = [{"id": k, "input": v, "sanitized": on(v, "hi-en"), "raw": off(v, "hi-en"), "default_flag": on.sanitize} for k, v in CASES.items()]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "wc_check.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
