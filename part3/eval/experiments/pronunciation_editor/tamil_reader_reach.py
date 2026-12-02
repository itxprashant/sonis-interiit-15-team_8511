"""Count source-only Tamil role commitments on the two already-exposed partitions."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.anchor_boundary_baseline import HASHES
from frontend.experiments.pronunciation_editor.tamil_full_frontend import fingerprint
from frontend.experiments.pronunciation_editor.tamil_reader_union import (
    classify,
    proposals,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_reader_report import FROZEN_MODEL

ARMS = ("fixed", "word", "subword", "head_only", "supported")
MONTH = (r"(?:ஜனவரி(?:யில்)?|பிப்ரவரி(?:யில்)?|பெப்ரவரி(?:யில்)?|மார்ச்(?:சில்)?|ஏப்ர(?:ல்|லில்)|மே|"
         r"ஜூன்|ஜூலை(?:யில்)?|ஆகஸ்ட்|ஆகஸ்டில்|செப்டம்பர்|செப்டம்பரில்|அக்டோபர்|அக்டோபரில்|"
         r"நவம்பர்|நவம்பரில்|டிசம்பர்|டிசம்பரில்|January|February|March|April|May|June|July|August|"
         r"September|October|November|December)")
DAY = r"(?:0?[1-9]|[12][0-9]|3[01])"
EDGE = r"[\s,./\-]+"
BEFORE = re.compile(r"(?<![A-Za-z\u0B80-\u0BFF])" + MONTH + r"(?:" + EDGE + DAY + r")?" + EDGE + r"$", re.IGNORECASE)
AFTER = re.compile(r"^" + EDGE + r"(?:" + DAY + EDGE + r")?" + MONTH + r"(?![A-Za-z\u0B80-\u0BFF])", re.IGNORECASE)
YEAR = re.compile(r"^\s*(?:[-–]?\s*(?:ஆம்|ம்|ஆவது)\s*)?(?:ஆண்டு|ஆண்டில்|ஆண்டின்|ஆண்டுக்கு|ஆண்டிற்கான|வருடம்|வருடத்தில்)(?![\u0B80-\u0BFF])")


def calendar(s, a, b):
    if not re.fullmatch(r"(?:19|20)[0-9][0-9]", s[a:b]):
        return False
    return bool(BEFORE.search(s[:a]) or AFTER.search(s[b:]) or YEAR.search(s[b:]))


def run(root, models, support, out):
    if out.exists() or sha(models) != FROZEN_MODEL:
        raise ValueError("new results and frozen model required")
    mm = json.loads(models.read_text())
    mm["support"] = json.loads(support.read_text())
    from frontend.experiments.pronunciation_editor.tamil_reader_support import (
        fit_support,
    )
    from shared.paths import ROOT
    if mm["support"] != fit_support(ROOT / "dataset_generation/data/pronunciation_editor/out/tamil_reader_roles_v1/train.jsonl", mm["phrases"]):
        raise ValueError("support index changed")
    sites, runs = [], {}
    for split in ("train", "validation"):
        path = root / (split + ".jsonl")
        if sha(path) != HASHES[split]:
            raise ValueError("only earlier exposed files allowed")
        texts = {}
        for row in read(path):
            if row["pair"] == "ta-en":
                raw, i = " ".join(row["words"]), row["raw_text_sha256"]
                if fingerprint(raw) != i:
                    raise ValueError("raw reply changed")
                texts[i] = raw
        c = Counter(unique_replies=len(texts))
        arms = {k: Counter() for k in ARMS}
        for i, raw in sorted(texts.items()):
            offered = [p for p in proposals(raw) if p["type"] == "integer"]
            active = set()
            c["replies_with_proposal"] += bool(offered)
            for p in offered:
                y = calendar(raw, p["a"], p["b"])
                c["integer_proposals"] += 1
                c["explicit_year_proposals"] += y
                selected = {}
                for k in ARMS:
                    role, _ = classify(raw, p, k, mm)
                    value = role or "abstained"
                    selected[k] = value
                    arms[k][value] += 1
                    if y:
                        arms[k]["year:" + value] += 1
                    if role:
                        active.add(k)
                sites.append({"id": i, "split": split, "bounds": [p["a"],p["b"]], "calendar": y, "choices": selected})
            for k in active:
                arms[k]["replies_with_commitment"] += 1
        runs[split] = {"totals": dict(c), "arms": {k:dict(v) for k,v in arms.items()}}
    out.mkdir(parents=True)
    write(out / "sites.jsonl", sites)
    result = {"source_sha": HASHES, "model_sha": FROZEN_MODEL, "support_sha": sha(support), "partitions": runs,
                  "decisions_sha": sha(out / "sites.jsonl"), "spoken_scores": False, "natural_holdout_opened": False}
    write_json(out / "report.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "models", "support", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.root, a.models, a.support, a.out)["partitions"], indent=2))
