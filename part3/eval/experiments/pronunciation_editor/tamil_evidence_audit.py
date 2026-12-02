"""Ablate the empty-context prior while retaining every frozen Tamil feature weight."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.pronunciation_editor.anchor_boundary_baseline import HASHES
from frontend.experiments.pronunciation_editor.tamil_reader_union import (
    EVIDENCE,
    classify,
    proposals,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_reader_reach import calendar
from .tamil_reader_report import FROZEN_MODEL, TARGETS

ARMS = ("subword",) + EVIDENCE + ("head_only",)
FRESH = "cf69722b75f0a6bf10e7f00f30e0f62048360304846898d3383afa1213873e61"
STRESS = "8fde3b47982c5a7f5b636a8d8f6a463716edc7937cb96a957d835a59a3f96c9e"


def run(a):
    if (a.out.exists() or sha(a.model) != FROZEN_MODEL or sha(a.control) != FRESH
            or sha(a.stress) != STRESS or sha(a.dev) != TARGETS["development"]):
        raise ValueError("new results and frozen inputs required")
    m = json.loads(a.model.read_text())
    m["support"] = json.loads(a.support.read_text())
    from frontend.experiments.pronunciation_editor.tamil_reader_support import (
        fit_support,
    )
    if m["support"] != fit_support(a.dev.parent / "train.jsonl", m["phrases"]):
        raise ValueError("support model changed")
    counts = defaultdict(lambda: defaultdict(Counter))
    sites = []
    def score(row, raw, p, want, bags):
        got = {k:(classify(raw, p, k, m)[0] if p else None) for k in ARMS}
        if got["evidence_agreement"] is not None and got["subword"] != got["evidence_agreement"]:
            raise ValueError("agreement introduced a commitment")
        for bag in bags:
            for k, v in got.items():
                c = counts[bag][k]
                c["n"] += 1
                c[v or "abstained"] += 1
                if want == "abstain":
                    c["unlicensed"] += v is not None
                elif want in ("ID", "Q"):
                    c["correct"] += v == want
                    c["wrong"] += v is not None and v != want
        sites.append({"id": row, "bounds": [p["a"],p["b"]] if p else None, "want": want, "groups": bags, "choices": got})
    for cohort, file in (("new", a.control), ("stress", a.stress), ("development", a.dev)):
        for r in read(file):
            raw = r["text"]
            ps = {(p["a"],p["b"]):p for p in proposals(raw) if p["type"] == "integer"}
            if cohort == "development":
                for t in r["targets"]:
                    if t["role"] in ("ID","Q"):
                        score(r["id"], raw, ps.get(tuple(t["bounds"])), t["role"], [cohort,cohort+":"+r["stratum"]])
            else:
                want = r["want"]
                groups = [cohort+":"+("neutral" if want == "abstain" else "positive"), cohort+":"+r["family"]]
                score(r["id"], raw, ps.get(tuple(r["span"])), want, groups)
    for split in ("train", "validation"):
        f = a.natural / (split + ".jsonl")
        if sha(f) != HASHES[split]:
            raise ValueError("only exposed natural material allowed")
        texts = {r["raw_text_sha256"]: " ".join(r["words"]) for r in read(f) if r["pair"] == "ta-en"}
        for i, raw in sorted(texts.items()):
            for p in proposals(raw):
                if p["type"] == "integer":
                    key = "natural:" + split
                    score(i, raw, p, None, [key] + ([key+":year"] if calendar(raw,p["a"],p["b"]) else []))
    # Prove we compare to the original natural arms, not a shifted classifier.
    reach = json.loads(a.reach.read_text())
    for split in ("train", "validation"):
        for arm in ("subword", "head_only"):
            reference = reach["partitions"][split]["arms"][arm]
            for k in ("ID", "Q", "abstained"):
                if counts["natural:"+split][arm][k] != reference.get(k,0):
                    raise ValueError("original source-only decisions shifted")
    a.out.mkdir(parents=True)
    write(a.out / "sites.jsonl", sites)
    result = {"model_sha": FROZEN_MODEL, "control_sha": FRESH, "stress_sha": STRESS, "support_sha": sha(a.support),
                  "decisions_sha": sha(a.out / "sites.jsonl"), "counts": {k:{a:dict(c) for a,c in v.items()} for k,v in counts.items()},
                  "intervention": "frozen logit vs feature-only vs both vs noun-head support", "reran_gpu": False, "spoken_quality_measured": False}
    write_json(a.out / "report.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("control","stress","dev","natural","model","support","reach","out"):
        p.add_argument("--"+k, type=Path, required=True)
    r = run(p.parse_args())
    for k in ("new:neutral","new:positive","stress:neutral","stress:positive","development",
              "natural:validation","natural:validation:year"):
        print(k,r["counts"][k])
