"""Deterministic CREMA-D same-speaker and same-text sprint manifest."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path("<ROOT>/t1_bench")
TEXT = {
    "DFA": "Don't forget a jacket.", "IEO": "It's eleven o'clock.", "IOM": "I'm on my way to the meeting.",
    "ITH": "I think I have a doctor's appointment.", "ITS": "I think I've seen this before.",
    "IWL": "I would like a new alarm clock.", "IWW": "I wonder what this is about.", "MTI": "Maybe tomorrow it will be cold.",
    "TAI": "The airplane is almost full.", "TIE": "That is exactly what happened.", "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}
EMOTIONS = ("happy", "angry")


def seed_for(name):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


def manifest(out):
    real = defaultdict(lambda: defaultdict(dict))
    for pack in ("crema", "crema_af"):
        data = json.loads((ROOT / "runs/emo_cr" / pack / "manifest.json").read_text())
        for row in data:
            if row["role"] != "real" or row["ver"] != "orig" or row["sent"] not in TEXT:
                continue
            emotion = row["emo"]
            if emotion not in ("neutral", *EMOTIONS) or (emotion != "neutral" and not row.get("confirmed", False)):
                continue
            if Path(row["path"]).is_file():
                real[row["spk"]][row["sent"]].setdefault(emotion, {})[row["id"]] = row

    def pick(group):
        return sorted(group.values(), key=lambda r: (r.get("level") not in ("HI", "MD"), r["id"]))[0]["path"]

    paired = defaultdict(dict)
    for speaker, sentences in sorted(real.items()):
        for sent, labels in sorted(sentences.items()):
            if "neutral" not in labels:
                continue
            refs = sorted(k for k, v in sentences.items() if k != sent and "neutral" in v)
            if not refs:
                continue
            for emotion in EMOTIONS:
                if emotion not in labels:
                    continue
                name = f"{speaker}_{sent}_{emotion}"
                rs = refs[seed_for(name) % len(refs)]
                row = dict(id=name, spk=speaker, text=TEXT[sent], ref_text=TEXT[rs], emotion=emotion,
                           neutral=pick(labels["neutral"]), emotional=pick(labels[emotion]),
                           ref=pick(sentences[rs]["neutral"]), seed=seed_for(name), lang="en")
                paired[speaker].setdefault(emotion, []).append(row)
    old = {"crema_1005", "crema_1038", "crema_1076", "crema_1079", "crema_1056"}
    eligible = sorted(s for s, by in paired.items() if s not in old and all(e in by for e in EMOTIONS))
    rng = random.Random(20261124)
    rng.shuffle(eligible)
    if len(eligible) < 24:
        raise ValueError(f"Only {len(eligible)} eligible speakers. Need at least 24.")
    splits = {"dev": eligible[:8], "lock": eligible[8:16], "train": eligible[16:]}
    for split, speakers in splits.items():
        rows = []
        for speaker in speakers:
            for emotion in EMOTIONS:
                options = paired[speaker][emotion][:]
                rng.shuffle(options)
                rows.extend(options[:4 if split == "train" else 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{split}.json").write_text(json.dumps(rows, indent=2))
        print(f"{split}: {len(rows)} rows, {len(speakers)} speakers")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    manifest(p.parse_args().out)
