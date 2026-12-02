"""Which finished clips lost a fact, and which frames hold the phrase it was in (sixth stage, step 5: README).

    python -m eval.experiments.prosody_research.repair_plan outputs/prosody_research/runs/prosody_ta_grid_01/out \\
        outputs/prosody_research/runs/prosody_hi_grid_01/out --write eval/experiments/prosody_research/repairs_v1.json

No audio is made here. For every clip of arm A (the current handoff) in the Part 2 speaker's voice whose transcript
misses a fact (the benchmark judge on the job's own recogniser): the phrase of the carried plan that holds each missed
fact, and the frames of the finished grid between the nearest confidently aligned word before that phrase and the
nearest one after it, by the clip's forced alignment (where words were dropped the words next to them are often not
placed, so the span may take in a few words of the neighbouring phrases; they are then spoken again with it). Those
frames are what a repair empties. The third number of a span is what the words in it would get as a call of their
own, when that is more: the room a repair may give them.

The trigger is an oracle: the recogniser that will judge the repair also says which clip needs one. A voice system's
own verify step would decide that with another recogniser; this asks what a repair can do when the trigger is right.
A clip is left out, and counted, when its waveform before post-processing cannot be matched to the returned clip
(frames and seconds then do not line up), or when a span comes out too short to be a phrase.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import soundfile as sf
from frontend.handoff import backend as B

from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import grid_check as K
from eval.experiments.prosody_research import secondary as S
from eval.experiments.prosody_research.measure import LOW_CONFIDENCE, Run

FRAME_RATE = 25.0
MIN_SPAN = 5                    # frames: a span shorter than this is not a phrase


def phrase_of(judge, fact: dict, words: list[str], segs: list[dict]) -> int | None:
    """The phrase whose words say ``fact`` (the benchmark's own text check), or None."""
    for k, seg in enumerate(segs):
        if judge.strict(fact, " ".join(words[seg["words"][0]:seg["words"][1] + 1]))[0]:
            return k
    return None


def plan(out, arm: str = "A") -> tuple[list[dict], dict]:
    """(repairs, counts) for one run. A repair: the clip, the facts it missed, the phrases that hold them, and for
    each phrase [first frame, end, frames a call of its own would give it when that is more]."""
    from eval.runner.score import Judge
    judge, run = Judge(), Run(out)
    voice = next(v for v in run.bind["voices"] if v in D.PART2_VOICE.values())
    info = run.bind["voices"][voice]
    repairs, counts = [], {"clips": 0, "missing": 0, "unmatched": 0, "short": 0, "unplaced": 0, "widened": 0}
    for row in S.asr_rows(run):
        if row["arm"] != arm or row["voice"] != voice or row["duplicate"] or not row["facts"]:
            continue
        counts["clips"] += 1
        if not row["facts_missed"]:
            continue
        counts["missing"] += 1
        rid, req = row["id"], run.requests[row["id"]]
        case = run.cases[req["case"]]
        lang = case["pair"][:2]
        segs = D.carried_plan(C.handoff(next(c for c in C.load(req["cases"]) if c["id"] == req["case"])), lang)
        facts = {f["surface"]: f for f in S.facts_of(run, req["case"])}
        ks = sorted({phrase_of(judge, facts[s], case["words"], segs) for s in row["facts_missed"]})
        if None in ks:
            counts["unplaced"] += 1
            continue
        tts, al = run.tts[rid], run.align[rid]
        times, conf = al["dual"]["times"], al["dual"]["confidence"]
        raw, sr = sf.read(run.out / "raw" / f"{rid}.flac", dtype="float32")
        final, sr2 = sf.read(run.out / "wav" / f"{rid}.wav", dtype="float32")
        to_raw = K.time_map(raw, final, sr, back=True) if sr == sr2 and not any(t is None for t in times) else None
        if to_raw is None:
            counts["unmatched"] += 1
            continue
        sure = [c is not None and c >= LOW_CONFIDENCE for c in conf]
        spans, covered, wide = [], [], False
        for k in ks:
            a, b = segs[k]["words"]
            before = max((i for i in range(a) if sure[i]), default=-1)             # the nearest placed word before the phrase
            after = min((i for i in range(b + 1, len(times)) if sure[i]), default=len(times))
            wide = wide or before != a - 1 or after != b + 1
            first = 0 if before < 0 else math.ceil(to_raw(times[before][1]) * FRAME_RATE)
            end = tts["frames"] if after == len(times) else math.floor(to_raw(times[after][0]) * FRAME_RATE)
            first, end = max(0, first), min(tts["frames"], end)
            own = B.estimate_frames(" ".join(case["words"][before + 1:after]), info["ref_text"], info["ref_frames"])
            spans.append([first, end, max(end - first, own)])
            covered.append([before + 1, after - 1])
        merged = []
        for sp, cv in sorted(zip(spans, covered)):                                    # two phrases whose spans meet are one span
            if merged and sp[0] <= merged[-1][0][1]:
                last, words = merged[-1]
                words[1] = max(words[1], cv[1])
                last[1] = max(last[1], sp[1])
                last[2] = max(last[1] - last[0], B.estimate_frames(" ".join(case["words"][words[0]:words[1] + 1]), info["ref_text"], info["ref_frames"]))
            else:
                merged.append((list(sp), list(cv)))
        spans, covered = [m[0] for m in merged], [m[1] for m in merged]
        if any(e - s < MIN_SPAN for s, e, _ in spans):
            counts["short"] += 1
            continue
        counts["widened"] += wide
        repairs.append({"run": Path(out).parent.name, "clip": rid, "cases": req["cases"], "case": req["case"], "kind": case["kind"], "voice": voice, "lang": lang, "rep": req["rep"],
                            "missed": row["facts_missed"], "phrases": ks, "spans": spans, "words": covered, "frames": tts["frames"], "facts": row["facts"]})
    return repairs, counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--arms", nargs="+", default=["A"], help="the arms whose clips are looked at")
    p.add_argument("--write", type=Path)
    a = p.parse_args()
    made, lines = [], []
    for out, arm in ((out, arm) for arm in a.arms for out in a.outs):
        repairs, counts = plan(out, arm)
        made += [dict(r, arm=arm) for r in repairs]
        lines.append(f"{out.parent.name}, arm {arm}: {counts['clips']} clips with facts, {counts['missing']} miss one; repairable {len(repairs)} "
                     f"({counts['widened']} with a span widened to the nearest placed words; left out: waveforms not matched {counts['unmatched']}, "
                     f"span too short {counts['short']}, fact not found in a phrase {counts['unplaced']})")
        for r in repairs:
            lines.append(f"   {r['clip']}: missed {r['missed']} in phrase {r['phrases']}; span(s) {r['spans']} of {r['frames']} frames, words {r['words']}")
    if a.write:
        a.write.write_text(json.dumps(made, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
