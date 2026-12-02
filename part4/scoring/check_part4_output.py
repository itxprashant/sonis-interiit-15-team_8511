"""Check a combined Part 4 score CSV against its input manifest.

    python -m scoring.check_part4_output --manifest path/to/manifest.csv --scores outputs/part4/part4_scores.csv

Checks: exact header clip_id,criterion,score,predicted_word; every manifest clip has exactly one row for each of
naturalness, pronunciation, speaker_similarity; no unknown or duplicate clip rows; scores are finite numbers;
predicted_word is empty on non-pronunciation rows and, on pronunciation rows, is empty when the clip has no
target_word/contrast pair and otherwise is target_word, contrast or 'unclear'. 'unclear' is allowed by the
checker but reported as a warning: the system emits it only for non-speech, silent or too-short audio.
Exit code 0 = PASS, 1 = FAIL.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

CRITERIA = ("naturalness", "pronunciation", "speaker_similarity")
COLS = ["clip_id", "criterion", "score", "predicted_word"]


def check(manifest_rows: list[dict], score_rows: list[dict], header: list[str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if header != COLS:
        errors.append(f"header is {header}, expected {COLS}")
    meta = {(r.get("clip_id") or "").strip(): r for r in manifest_rows}
    seen: dict[tuple[str, str], int] = {}
    for n, r in enumerate(score_rows, 2):
        cid, crit = r.get("clip_id", ""), r.get("criterion", "")
        where = f"line {n} ({cid}, {crit})"
        if cid not in meta:
            errors.append(f"{where}: clip_id not in the manifest")
            continue
        if crit not in CRITERIA:
            errors.append(f"{where}: criterion must be one of {', '.join(CRITERIA)}")
            continue
        seen[(cid, crit)] = seen.get((cid, crit), 0) + 1
        s = (r.get("score") or "").strip()
        try:
            v = float(s)
        except ValueError:
            v = float("nan")
        if not math.isfinite(v):
            errors.append(f"{where}: score {s!r} is not a finite number")
        pw = (r.get("predicted_word") or "").strip()
        tw = (meta[cid].get("target_word") or "").strip()
        ct = (meta[cid].get("contrast") or "").strip()
        if crit != "pronunciation":
            if pw:
                errors.append(f"{where}: predicted_word must be empty for {crit}")
        elif not tw and not ct:
            if pw:
                errors.append(f"{where}: predicted_word {pw!r} on a clip without a minimal pair (must be empty)")
        else:
            allowed = {tw, ct, "unclear"} - {""}
            if pw not in allowed:
                errors.append(f"{where}: predicted_word {pw!r} is not target_word, contrast or unclear")
            elif pw == "unclear":
                warnings.append(f"{where}: predicted_word is 'unclear' "
                                "(the system emits it only for non-speech, silent or too-short audio)")
    for cid in meta:
        for crit in CRITERIA:
            c = seen.get((cid, crit), 0)
            if c == 0:
                errors.append(f"{cid}: missing row for {crit}")
            elif c > 1:
                errors.append(f"{cid}: {c} rows for {crit} (expected exactly 1)")
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    a = ap.parse_args(argv)
    with open(a.manifest, encoding="utf-8-sig", newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    with open(a.scores, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        score_rows = list(reader)
    errors, warnings = check(manifest_rows, score_rows, header)
    print(f"Part 4 output check: {a.scores.name} against {a.manifest.name}")
    print(f"  clips in manifest: {len(manifest_rows)}; rows in scores: {len(score_rows)} "
          f"(expected {len(manifest_rows) * len(CRITERIA)})")
    for w in warnings[:20]:
        print(f"  WARNING {w}")
    for e in errors[:50]:
        print(f"  ERROR   {e}")
    if len(errors) > 50:
        print(f"  ... {len(errors) - 50} more errors")
    print("RESULT: " + ("PASS" if not errors else f"FAIL ({len(errors)} errors)"))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
