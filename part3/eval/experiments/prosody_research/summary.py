"""One table per question from the measures of a run (what the findings note quotes).

    python -m eval.experiments.prosody_research.summary outputs/prosody_research/runs/<run>/out [--arms A B C ...]

Reads ``measures/clips.csv``, ``boundaries.csv`` and ``asr.csv`` (written by ``measure``). Every figure is over all
repeats of the replies named, identical clips counted once per request (an arm equal to A repeats A's audio).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from eval.experiments.prosody_research.measure import LOST, MARKED, UNMARKED

LENGTHS = (("single", ("fact", "control")), ("medium", ("medium",)), ("over-length", ("long",)))


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(out):
    out = Path(out)
    clips = read(out / "measures" / "clips.csv")
    asr = {r["id"]: r for r in read(out / "measures" / "asr.csv")} if (out / "measures" / "asr.csv").exists() else {}
    bounds = read(out / "measures" / "boundaries.csv")
    bind = json.loads((out / "bind.json").read_text(encoding="utf-8"))
    for c in clips:
        for k in ("seconds", "frame_seconds", "articulation_rate", "raw_lead_silence", "raw_trail_silence", "generation_seconds", "first_audio_seconds"):
            c[k] = float(c[k]) if c.get(k) not in (None, "") else None
        c["syllables"], c["rep"], c["aligned"] = int(c["syllables"]), int(c["rep"]), c["aligned"] == "True"
    for b in bounds:
        b["pause"], b["sure"], b["join"], b["gap"] = b["pause"] == "True", b["sure"] == "True", b["join"] == "True", float(b["gap"])
    return clips, asr, bounds, bind


def cell(hit, total):
    return f"{hit}/{total} = {hit / total:.2f}" if total else "–"


def arm_row(clips, asr, bounds, voice, arm, kinds):
    cs = [c for c in clips if c["voice"] == voice and c["arm"] == arm and c["kind"] in kinds and c["aligned"]]
    if not cs:
        return None
    ids = {c["id"] for c in cs}
    bs = [b for b in bounds if b["id"] in ids and b["sure"]]
    count = lambda classes: (sum(b["pause"] for b in bs if b["cls"] in classes), sum(1 for b in bs if b["cls"] in classes))
    rows = [asr[c["id"]] for c in cs if c["id"] in asr]
    total = lambda k: sum(int(r[k]) for r in rows)
    gaps = sorted(b["gap"] for b in bs if b["cls"] in MARKED)
    return {
        "n": len(cs), "seconds": statistics.fmean(c["seconds"] for c in cs),
        "budget": sum(c["syllables"] for c in cs) / sum(c["frame_seconds"] for c in cs),
        "articulation": statistics.fmean(c["articulation_rate"] for c in cs),
        "edge": statistics.fmean((c["raw_lead_silence"] or 0) + (c["raw_trail_silence"] or 0) for c in cs),
        "minor": count(("minor",)), "major": count(("major",)), "marked": count(MARKED), "lost": count(LOST), "unmarked": count(UNMARKED),
        "group_edge": count(("group_edge",)), "inside": count(("inside_group",)), "marked_gap_ms": round(1000 * gaps[len(gaps) // 2]) if gaps else None,
        "facts": (total("facts_heard"), total("facts")) if rows else None, "codes": (total("codes_exact"), total("codes")) if rows else None,
        "codes_split": (total("codes_split"), total("codes")) if rows and "codes_split" in rows[0] else None,
        "code_distance": total("code_distance") if rows else None, "dropped": total("dropped_phrases") if rows else None,
        "repeated": total("repeated_words") if rows else None,
        "endings": (total("endings_fused"), total("endings_separate"), total("endings_absent")) if rows else None,
        "latency": statistics.fmean(c["generation_seconds"] for c in cs),
        "first": statistics.fmean(c["first_audio_seconds"] if c.get("first_audio_seconds") is not None else c["generation_seconds"] for c in cs)}


def table(clips, asr, bounds, voice, arms, kinds, label):
    lines = [f"**{voice}, {label} replies, all repeats**", "",
             ("| arm | clips | seconds | syllables/s (articulation) | marks with a pause | median gap at a mark (ms) | lost marks with a pause | "
             "unmarked pauses per reply | of them at a fact edge | pauses inside a fact | facts heard (ASR) | spelled codes exact (edit distance) | "
             "dropped phrases | endings on the stem / apart / not found | generation (s) | first audio ready (s) |"),
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        r = arm_row(clips, asr, bounds, voice, arm, kinds)
        if not r:
            continue
        lines.append(
            f"| {arm} | {r['n']} | {r['seconds']:.1f} | {r['articulation']:.2f} | {cell(*r['marked'])} | {r['marked_gap_ms']} | {cell(*r['lost'])} | "
            f"{r['unmarked'][0] / r['n']:.2f} | {r['group_edge'][0]}/{r['unmarked'][0]} | {r['inside'][0]}/{r['inside'][1]} | "
            f"{cell(*r['facts']) if r['facts'] else '–'} | "
            f"{cell(*r['codes']) if r['codes'] else '–'} ({r['code_distance']}) | {r['dropped']} | "
            f"{' / '.join(map(str, r['endings'])) if r['endings'] else '–'} | {r['latency']:.2f} | {r['first']:.2f} |")
    return "\n".join(lines) + "\n"


def voices_table(clips, asr, bounds, bind):
    lines = [("| voice | prompt after the generator's own trimming (s) | seconds per unit of weight | frames given, as syllables/s (fact / control replies) | "
             "measured articulation (syllables/s) | edge silence inside the frames (s) | commas etc. with a pause | sentence marks with a pause | "
             "unmarked pauses per reply | facts heard (ASR) |"), "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for voice in sorted({c["voice"] for c in clips}):
        both = arm_row(clips, asr, bounds, voice, "A", ("fact", "control"))
        if not both:
            continue
        fact, control = arm_row(clips, asr, bounds, voice, "A", ("fact",)), arm_row(clips, asr, bounds, voice, "A", ("control",))
        v = bind["voices"][voice]
        lines.append(f"| {voice} | {v['ref_seconds']:.1f} | {v['seconds_per_weight']:.4f} | {fact['budget']:.2f} / {control['budget']:.2f} | "
                     f"{both['articulation']:.2f} | {both['edge']:.2f} | {cell(*both['minor'])} | {cell(*both['major'])} | "
                     f"{both['unmarked'][0] / both['n']:.2f} | {cell(*both['facts']) if both['facts'] else '–'} |")
    return "\n".join(lines) + "\n"


def seeds_table(asr, voice, arms):
    """Per arm: in how many of its seeds was every fact of a reply heard? A reply that fails in every seed is not
    rescued by generating it again."""
    lines = [f"**{voice}: replies by the number of seeds in which every fact was heard (ASR)**", "",
             "| arm | length | replies | all seeds | some seeds | no seed | replies that failed in every seed |", "|---|---|---:|---:|---:|---:|---|"]
    for arm in arms:
        for label, kinds in (("single", ("fact",)), ("15 s and more", ("medium", "long"))):
            by = {}
            for r in asr.values():
                if r["voice"] == voice and r["arm"] == arm and r["kind"] in kinds and int(r["facts"]):
                    by.setdefault(r["case"], []).append(int(r["facts_heard"]) == int(r["facts"]))
            if not by:
                continue
            full = sum(all(v) for v in by.values())
            none = sorted(c for c, v in by.items() if not any(v))
            lines.append(f"| {arm} | {label} | {len(by)} | {full} | {len(by) - full - len(none)} | {len(none)} | {' '.join(none)} |")
    return "\n".join(lines) + "\n"


STEP_FIELDS = (("unmarked_pauses", "unmarked pauses per reply"), ("inside_group_pauses", "pauses inside a fact, per reply"),
               ("group_edge_pauses", "pauses at a fact edge, per reply"), ("marked_pause_share", "share of marks with a pause"),
               ("articulation_rate", "articulation (syllables/s)"), ("seconds", "seconds"))


def steps_table(pooled, voice):
    """Paired differences with the repeats averaged within each reply, single replies (``measure.pooled_contrasts``)."""
    def cell(c):
        return f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] n={c['n']}" if c and c.get("n") else "–"
    lines = [f"**{voice}: paired differences, single replies, repeats averaged within a reply (mean [95% interval over replies])**", "",
             "| contrast | " + " | ".join(label for _, label in STEP_FIELDS) + " |", "|---|" + "---|" * len(STEP_FIELDS)]
    for name, c in pooled.get(voice, {}).items():
        lines.append(f"| {name} | " + " | ".join(cell(c.get(key)) for key, _ in STEP_FIELDS) + " |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--arms", nargs="*")
    a = p.parse_args()
    clips, asr, bounds, bind = load(a.out)
    arms = a.arms or sorted({c["arm"] for c in clips})
    pooled_path = a.out / "measures" / "pooled.json"
    pooled = json.loads(pooled_path.read_text(encoding="utf-8")) if pooled_path.exists() else {}
    text = [f"# {bind.get('design')} ({bind.get('job_id')}, {bind.get('git_sha', '')[:7]}): summary", "", "## Arm A by voice (single replies)", "",
            voices_table(clips, asr, bounds, bind)]
    for voice in sorted({c["voice"] for c in clips}):
        for label, kinds in LENGTHS:
            made = table(clips, asr, bounds, voice, arms, kinds, label)
            if made.count("\n") > 4:
                text += [made]
        if asr:
            text += [seeds_table(asr, voice, [x for x in arms if any(c["voice"] == voice and c["arm"] == x for c in clips)])]
        if pooled.get(voice):
            text += [steps_table(pooled, voice)]
    out = "\n".join(text)
    (a.out / "measures" / "summary.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
