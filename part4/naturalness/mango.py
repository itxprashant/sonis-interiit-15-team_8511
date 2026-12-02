"""Turn MANGO's MUSHRA ratings into one naturalness label per clip.

MANGO (ai4bharat/MANGO, CC-BY-4.0): per language, 100 sentences rendered by
several TTS systems plus the real recording (REF) and an anchor (ANC). Every
rater scores every version of a sentence on a 0-100 MUSHRA scale.

Labels per clip:
  mos         mean score in the standard MUSHRA test (main label)
  mos_nmr     mean score in the MUSHRA-NMR test (different raters, used as a
              second, independent check)
  mos_a/mos_b means of two fixed, disjoint halves of the MUSHRA raters. They play
              the role of Part 4's "two listeners": the human reference
              correlation and the "strict preference from both" pair filter.

Folds: 5 folds by sentence, fixed by SHA-256 of the sentence id. A clip is only
ever scored by a model that never saw its sentence, in any system.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from naturalness.common import sha_int

LANGUAGES = {"Hindi": "hi", "Tamil": "ta"}


N_FOLDS = 5


def _fold(lang: str, sentence_id: str) -> int:
    return sha_int(f"mango_fold|{lang}|{sentence_id}") % N_FOLDS


def _read_ratings(csv_path: Path) -> dict[str, list[tuple[str, float]]]:
    """audio path -> [(rater_id, score), ...]"""
    ratings: dict[str, list[tuple[str, float]]] = defaultdict(list)
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            for column, value in row.items():
                if column.endswith("_Score") and value not in ("", None):
                    system = column[: -len("_Score")]
                    ratings[row[f"{system}_Audio"]].append((row["Rater_ID"], float(value)))
    return ratings


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def build_table(root: Path = Path("data/mango")) -> list[dict]:
    rows: list[dict] = []
    for language, code in LANGUAGES.items():
        main = _read_ratings(root / "csvs" / f"{language.lower()}_mushra.csv")
        nmr = _read_ratings(root / "csvs" / f"{language.lower()}_mushra_nmr.csv")
        for audio, scores in sorted(main.items()):
            _, _, system, filename = audio.split("/")
            sentence_id = filename.rsplit(".", 1)[0]
            half_a = [s for rater, s in scores if sha_int(f"mango_rater|{rater}") % 2 == 0]
            half_b = [s for rater, s in scores if sha_int(f"mango_rater|{rater}") % 2 == 1]
            rows.append({
                "clip_id": f"{code}/{system}/{sentence_id}",
                "audio_path": str(root / audio),
                "language": code,
                "system": system,
                "sentence_id": sentence_id,
                "fold": _fold(code, sentence_id),
                "n_ratings": len(scores),
                "mos": _mean(s for _, s in scores),
                "mos_nmr": _mean(s for _, s in nmr.get(audio, [])),
                "mos_a": _mean(half_a),
                "mos_b": _mean(half_b),
            })
    return rows


if __name__ == "__main__":
    table = build_table()
    from collections import Counter
    print(len(table), "clips")
    print(sorted(Counter((r["language"], r["fold"]) for r in table).items()))
