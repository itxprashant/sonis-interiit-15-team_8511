"""Agreement of strict (`text_ok`) and judge v1 (`llm_ok`) with my hand read, on the calibration sample.

    python -m eval.experiments.judge_v2.agree [V2_JUDGE_JSON]   reads sample.jsonl + hand_read.jsonl, prints raw and weighted tables;
        with the judge_gemma.json of a v2 run on the same validation run, the `judge` column is v2 (llm_ok(v2)) instead of v1
Weighted = each span counted `weight` times (cell size / drawn), so the numbers estimate the whole regex@e2e validation run.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent


def main(v2_path=None):
    with open(HERE / "sample.jsonl", encoding="utf-8") as _fh:
        S = {r["key"]: r for r in map(json.loads, _fh)}
    with open(HERE / "hand_read.jsonl", encoding="utf-8") as _fh:
        H = {r["key"]: r for r in map(json.loads, _fh)}
    if v2_path:                                              # swap in the v2 judge verdict for the same spans
        from eval.scoring.llm_judge import llm_ok
        J = json.loads(Path(v2_path).read_text(encoding="utf-8"))
        assert J["settings"].get("version") == "v2", "not a v2 judge file"
        for k, s in S.items():
            sp, rp = J["spans"].get(k), J["replies"].get(k.rsplit("|", 2)[0])
            s["judge"] = bool(sp and rp and llm_ok(sp["verdict"], rp["verdict"], "v2")); s["judge_verdict"] = sp and sp["verdict"]
    acc = defaultdict(lambda: defaultdict(float))
    for k, h in H.items():
        s = S[k]
        for name, tag in (("raw", 1.0), ("weighted", s["weight"])):
            for cut in ("all", s["group"], s["cls"]):
                a = acc[(name, cut)]
                a["n"] += tag; a["strict_agree"] += tag * (s["strict"] == h["hand_ok"]); a["judge_agree"] += tag * (s["judge"] == h["hand_ok"])
                a["hand_ok"] += tag * h["hand_ok"]; a["strict_ok"] += tag * s["strict"]; a["judge_ok"] += tag * s["judge"]
    for name in ("raw", "weighted"):
        print(f"\n{name}: cut | n | hand ok % | strict ok % | judge ok % | strict=hand % | judge=hand %")
        for cut in sorted({c for n, c in acc if n == name}, key=lambda c: (c != "all", c not in ("fact", "other"), c)):
            a = acc[(name, cut)]; n = a["n"]
            print(f"{cut:13} {n:7.0f} {100*a['hand_ok']/n:6.1f} {100*a['strict_ok']/n:6.1f} {100*a['judge_ok']/n:6.1f} {100*a['strict_agree']/n:6.1f} {100*a['judge_agree']/n:6.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
