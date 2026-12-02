"""Prepare teacher requests from eligible inputs; never add invented target readings."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

LANG = {"hi": "Hindi (Devanagari)", "ta": "Tamil (Tamil script)", "en": "Indian English"}
POLICY = """You prepare exact spoken readings for an Indian bilingual voice agent.
Read ONLY the selected span, not its neighboring words. Preserve every fact, value, scale, currency, unit, sign, code character, range endpoint and grammatical ending. Never translate an ordinary word or add a currency absent from the source. Expand abbreviations when their meaning is clear. Use context to distinguish years, dates, times, fractions and IDs. Indian lakh/crore readings, colloquial fractional amounts and digit-by-digit codes are acceptable. Keep leading zeros in codes. Do not spell a punctuation mark as a word except separators inside email/Internet handles. A borrowed English word may remain English. Use words instead of digits. Do not add explanations.
The proposed tag is only a hint. If the span is cut incorrectly, ambiguous without a defensible reading, or cannot be read faithfully, set usable=false and reading="". Otherwise return one concise reading in the requested language.
Return exactly a JSON object with keys usable (boolean), reading (string)."""


def make_request(row):
    payload = {"sentence": " ".join(row["words"]), "span": row["orig"], "proposed_tag": row["tag"],
                   "reading_language": LANG[row["lang"]]}
    return {"id": row["id"], "messages": [{"role": "system", "content": POLICY},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)}]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["bank", "train", "validation"])
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = []
    for split in a.splits:
        rows.extend(json.loads(line) for line in (a.inputs / f"{split}.jsonl").read_text(encoding="utf-8").splitlines())
    if any(r["provenance"].get("closed_model_review") for r in rows):
        raise SystemExit("closed-model supervision is not eligible")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(make_request(r), ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"requests": len(rows), "sha256": hashlib.sha256(a.output.read_bytes()).hexdigest(),
                          "prompt_sha256": hashlib.sha256(POLICY.encode()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
