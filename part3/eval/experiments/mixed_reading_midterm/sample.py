"""Pick the replies and build the blind clip list for the mid-term mixed-language listening test.

    python -m eval.experiments.mixed_reading_midterm.sample [RUN_DIR]

RUN_DIR (default outputs/holy_v7_rules) is the scored bench run; only its items.json and traces are read.
Candidates: genuine language switching (mixing.py), then the Appendix A order, then the manual review in review.json.
Writes key.json (clip code -> item, pair, system, wav; the unblinding key, never shown to listeners) and wav_list.txt."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from eval.runner.audio import clip_key
from shared.paths import OUTPUTS

from .appendix_a import select
from .mixing import features, genuine

SEED = 4                                   # project seed; stands in for the organizers' seed
M = 25                                     # PS: part3_replies_<pair>, m = 25
SYSTEMS = {"current": "regex@e2e", "baseline": "baseline@e2e"}
HERE = Path(__file__).parent


def code(item_id, system):
    return hashlib.sha256(f"{SEED}|blind|{item_id}|{system}".encode()).hexdigest()[:6]


def candidates(pair, items, run):
    """Prefilter: gold labels AND tagger labels both show genuine switching (mixing.genuine), at most 40 words (PS)."""
    tag = json.loads((run / "labels_tagger.json").read_text(encoding="utf-8"))["labels"]
    return [it["id"] for it in items if it["pair"] == pair and it["id"] in tag and len(it["words"]) <= 40
            and genuine(features(it["gold_labels"])) and genuine(features(tag[it["id"]]))]


def reviewed(pair, items, run):
    """Walk the Appendix A hash order of the candidates; keep the first M that review.json accepts (it must cover them)."""
    rev = {r["item"]: r for r in json.loads((HERE / "review.json").read_text(encoding="utf-8"))["reviews"][pair]}
    keep = []
    for i in select(SEED, f"part3_replies_{pair}", candidates(pair, items, run), 10**9):
        if len(keep) == M: break
        assert i in rev, f"not reviewed yet: {i}"
        if rev[i]["accept"]: keep.append(i)
    assert len(keep) == M, (pair, len(keep))
    return keep


def main(run=OUTPUTS / "holy_v7_rules"):
    run = Path(run)
    items = json.loads((run / "items.json").read_text(encoding="utf-8"))["items"]
    out = {s: {json.loads(l)["id"]: json.loads(l) for l in open(run / f"trace_{t}.jsonl", encoding="utf-8")}  # noqa: SIM115 - handle kept open or lazy (frozen study)
           for s, t in SYSTEMS.items()}
    clips = []
    for pair in ("hi-en", "ta-en"):
        by = {it["id"]: it for it in items}
        for i in reviewed(pair, items, run):
            assert all(i in out[s] for s in SYSTEMS), i
            for s in SYSTEMS:
                text = (out[s][i]["output"] or "").strip()
                clips.append({"code": code(i, s), "item": i, "pair": pair, "system": s, "input": by[i]["text"],
                                  "spoken": text, "wav": f"{clip_key(pair, text)}.wav"})
    # listening order: Appendix A hash over the blind codes, per pair (ours and baseline mixed together)
    order = {p: select(SEED, f"listening_order_{p}", [c["code"] for c in clips if c["pair"] == p], 10**9)
             for p in ("hi-en", "ta-en")}
    assert len({c["code"] for c in clips}) == len(clips)
    (HERE / "key.json").write_text(json.dumps({"seed": SEED, "run": run.name, "systems": SYSTEMS, "order": order, "clips": clips},
                                              ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    (HERE / "wav_list.txt").write_text("".join(f"{c['wav']} {c['code']}\n" for c in clips))
    print(f"{len(clips)} clips ({len({c['item'] for c in clips})} replies); same text for both systems:",
          sum(1 for i in {c['item'] for c in clips} if len({c['wav'] for c in clips if c['item'] == i}) == 1))


if __name__ == "__main__":
    main(*sys.argv[1:])
