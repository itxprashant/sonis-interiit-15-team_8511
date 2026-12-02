"""Source-side seam measures on CPU (W1d): the pitch and loudness jumps of a source clip at the places where an edit arm
cut it, for runs whose measure stage computed source seams only for a `rule` arm (``fixword_job.stage_measure``: W1d has
no `rule` arm). Same functions as the job (``fixword_job.jumps``: R03's pitch tracker, 80 ms of voiced pitch, 40 ms of
level). Writes ``out/src_seams.jsonl``: {source id, arm, seams: [{t, pitch, loud}, {t, pitch, loud}]}.

    python -m eval.experiments.ps_optional.seams_local --runs w1d_member_k w1d_bn w1d_gu --arm learned_slot
"""
from __future__ import annotations

import argparse
import json

import soundfile as sf

from eval.experiments.prosody_research import pitch as PT
from eval.experiments.ps_optional.fixword_job import jumps
from eval.experiments.ps_optional.score import RUNS


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--arm", required=True)
    a = p.parse_args(argv)
    for run in a.runs:
        out = RUNS / run / "out"
        with open(out / "tts.jsonl", encoding="utf-8") as _fh:
            tts = {json.loads(l)["id"]: json.loads(l) for l in _fh}
        rows = []
        with open(out / "edit.jsonl", encoding="utf-8") as _fh:
            for line in _fh:
                e = json.loads(line)
                if e["arm"] != a.arm:
                    continue
                y, sr = sf.read(str(out / "raw" / f"{e['source']}.flac"), dtype="float32")
                hop, rate = tts[e["source"]]["hop"], tts[e["source"]]["rate"]
                places = [e["bounds"]["a"] * hop / rate, e["bounds"]["b_src"] * hop / rate]
                f0 = PT.track(y, sr)
                rows.append({"id": e["source"], "arm": a.arm, "seams": [dict(t=round(t, 4), **jumps(y, sr, t, f0)) for t in places]})
        (out / "src_seams.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(run, len(rows))


if __name__ == "__main__":
    main()
