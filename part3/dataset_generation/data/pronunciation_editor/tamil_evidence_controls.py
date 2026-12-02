"""Frozen same-value positive and no-license controls for the source evidence gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_generation.data.retrieval_research.build import digest
from dataset_generation.data.retrieval_research.supervision import read, write
from shared.rng import rng_for

from .role_constructions import sha

FRAMES = {
    "neutral_en": ("Please check what appears here: {n}.", "The screen currently shows {n}.",
                   "In the message I can see {n}.", "I have copied {n} below."),
    "neutral_ta": ("திரையில் {n} என்று தெரிகிறது.", "செய்தியில் {n} என எழுதப்பட்டுள்ளது.",
                   "இங்கே {n} என்று காட்டுகிறது.", "இப்போது பார்த்தால் {n} எனத் தெரிகிறது."),
    "ID": ("இன்று கிடைத்த பதிவு எண் {n}.", "கோப்புக்குரிய குறியீடு {n} என வந்தது.",
           "{n} என்பது ரசீது இலக்கம்.", "என்னிடம் உள்ள அடையாளம் {n}."),
    "Q": ("இப்போது வந்த மொத்தம் {n} ஆகும்.", "பட்டியலில் உள்ள எண்ணிக்கை {n} ஆனது.",
          "{n} என்பது சரக்கின் அளவு.", "இன்றைய எண்ணிக்கை {n} என உயர்ந்தது."),
}


def generate(prior, stress, out):
    if out.exists():
        raise ValueError("new control directory required")
    source_hashes = {"train": "650ad9c7fdf9b080e59fc6523fe0380f1785f00cdde7af49060e1714acf62fcd",
                     "development": "080c7ed70681ec796ce35e667198e8b466eb9ea716606d72ff10e1fda80b6695"}
    used = set()
    for k, h in source_hashes.items():
        f = prior / (k + ".jsonl")
        if sha(f) != h:
            raise ValueError("prior source changed")
        used.update(int(t["digits"]) for r in read(f) for t in r["targets"] if "digits" in t)
    if sha(stress) != "8fde3b47982c5a7f5b636a8d8f6a463716edc7937cb96a957d835a59a3f96c9e":
        raise ValueError("prior stress pack changed")
    used.update(int(r["digits"]) for r in read(stress))
    rng, rows = rng_for("tamil_context_evidence_matched_v1"), []
    for i in range(24):
        while (v := rng.randrange(111, 9999)) in used:
            pass
        used.add(v)
        digits = str(v).zfill(5) if i % 2 == 0 else str(v)
        for role, templates in FRAMES.items():
            pre, post = templates[i % len(templates)].split("{n}")
            s = pre + digits + post
            rows.append({"id": digest(s), "text": s, "family": role, "digits": digits, "span": [len(pre),len(pre)+len(digits)],
                             "want": "abstain" if role.startswith("neutral") else role})
    if len({r["id"] for r in rows}) != 96:
        raise ValueError("duplicate control")
    out.mkdir(parents=True)
    write(out / "controls.jsonl", rows)
    manifest = {"n": len(rows), "stems": 24, "source_sha": sha(out / "controls.jsonl"), "prior": source_hashes}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior", "stress", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    print(generate(a.prior, a.stress, a.out))
