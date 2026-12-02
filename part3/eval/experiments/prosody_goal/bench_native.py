"""E1 clean-clip records for ``bench_build``: the native stratum from a pulled ``p_align`` bench folder, the tts stratum from study runs.

    python -m eval.experiments.prosody_goal.bench_native native <pulled p_align/bench folder> clips.jsonl [--min-agree 0.0]
    python -m eval.experiments.prosody_goal.bench_native tts <study run out dir> [<more>...] clips_tts.jsonl [--arms HtW331,StW331pk] [--voices a,b]

Local CPU. ``native``: the folder is ``$W/prosody_goal/p_align/bench`` (``MODE=bench`` of ``cluster_p_align.sh``): ``<set>/shard_*.utterances.jsonl``,
``<set>/shard_*.boundaries.jsonl`` and ``wav/<safe id>.wav``. Word times are aligner A's (``times_a``); marks and number / code groups come from
the boundary rows (``bench_build.from_natural``). Utterances with an error, no exported wav or an unaligned word are dropped.
``tts``: the study's best-arm clips (default arms ``HtW331`` for slow voices and ``StW331pk``; every voice of the run unless ``--voices``,
which is how the Part 2 speaker's voice is picked when the run holds it) through ``bench_build.from_study_run``. Then
``python -m eval.experiments.prosody_goal.bench_build build clips.jsonl OUT`` (concatenate the two files for one bench).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.experiments.prosody_goal import bench_build as BB
from eval.experiments.prosody_goal import p_align as P

STUDY_ARMS = ("HtW331", "StW331pk")


def load_folder(folder):
    """(utterance rows, boundary rows, {id: wav path}) of a pulled bench folder."""
    folder = Path(folder)
    utts = [r for f in sorted(folder.glob("*/shard_*.utterances.jsonl")) for r in P.load_jsonl(f)]
    bounds = [r for f in sorted(folder.glob("*/shard_*.boundaries.jsonl")) for r in P.load_jsonl(f)]
    wavs = {u["id"]: folder / "wav" / f"{P.safe_id(u['id'])}.wav" for u in utts}
    return utts, bounds, {k: v for k, v in wavs.items() if v.exists()}


def native_clips(folder, min_agree=0.0) -> list[dict]:
    utts, bounds, wavs = load_folder(folder)
    utts = [u for u in utts if (u.get("agree_share") or 0.0) >= min_agree]
    return sorted(BB.from_natural(utts, bounds, wavs, stratum="native"), key=lambda c: c["clip_id"])


def tts_clips(run_dirs, arms=STUDY_ARMS, voices=None) -> list[dict]:
    out = []
    for d in run_dirs:
        out += BB.from_study_run(d, list(arms), voices)
    return sorted(out, key=lambda c: c["clip_id"])


def write(path, clips) -> None:
    Path(path).write_text("".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n" for c in clips), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("native")
    n.add_argument("folder")
    n.add_argument("clips")
    n.add_argument("--min-agree", type=float, default=0.0, help="drop utterances where the two aligners agree on fewer boundaries")
    t = sub.add_parser("tts")
    t.add_argument("paths", nargs="+", help="one or more study run out dirs, then the output clips file")
    t.add_argument("--arms", default=",".join(STUDY_ARMS))
    t.add_argument("--voices")
    a = ap.parse_args()
    if a.cmd == "native":
        clips = native_clips(a.folder, a.min_agree)
        write(a.clips, clips)
    else:
        clips = tts_clips(a.paths[:-1], a.arms.split(","), a.voices.split(",") if a.voices else None)
        write(a.paths[-1], clips)
    by = {}
    for c in clips:
        by[c["lang"]] = by.get(c["lang"], 0) + 1
    print(json.dumps({"clips": len(clips), "by_lang": by, "speakers": len({c["speaker"] for c in clips})}))


if __name__ == "__main__":
    main()
