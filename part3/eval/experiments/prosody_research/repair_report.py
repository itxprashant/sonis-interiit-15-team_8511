"""Apply the repair step's written rule (sixth stage, step 5: README).

    python -m eval.experiments.prosody_research.repair_report <repair out> --sources <grid_ta out> <grid_hi out>

Run ``measure`` on the repair run first. For every mended clip (``repairs_v1.json``): the facts its transcript missed,
and after each way of trying again, with two seeds: are all facts heard, did the missed ones come back, was a fact
that had been heard lost. R1: the frames of the phrase emptied and filled again; R2: the same with room; N: the whole
reply once more in one call. Beside them, from the pilot run: the plan's clip of the same reply and seed.

Primary (README): the share of tries in which every fact is heard, R2 minus N, on current-handoff clips whose span is
part of the reply; tries averaged within a clip, clips within a reply, bootstrap over replies, both languages together.
The trigger is an oracle: the recogniser that judges the result also chose the clips.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import secondary as S
from eval.experiments.prosody_research.measure import Run, bootstrap

ARMS = ("R1", "R2", "N")


def load(out, sources) -> list[dict]:
    """One row per mended clip: what it missed, and what each try heard. A try is judged against the facts the pilot
    run knows for its reply: a message of 15-25 s takes its facts from the single replies it is made of, and those
    replies are in the pilot's case table, not in the repair run's."""
    from eval.runner.score import Judge
    judge, run = Judge(), Run(out)
    pilot = {}
    for src in sources:
        r = Run(src)
        pilot[Path(src).parent.name] = (r, {x["id"]: x for x in S.asr_rows(r)})
    rows = []
    for rep in json.loads((D.HERE / "repairs_v1.json").read_text(encoding="utf-8")):
        src_run, src_asr = pilot[rep["run"]]
        whole = len(rep["spans"]) == 1 and rep["spans"][0][0] == 0 and rep["spans"][0][1] == rep["frames"]
        plan = src_asr.get(f"{rep['case']}.{D.CARRIED[rep['lang']]}.{rep['voice']}.r{rep['rep']}")
        row = dict(rep, whole=whole, tries={}, plan_all=None if plan is None else plan["facts_heard"] == plan["facts"],
                   source_seconds=src_run.tts[rep["clip"]]["seconds"], source_generation=src_run.tts[rep["clip"]]["generation_seconds"])
        for arm in ARMS:
            name = arm if rep["arm"] == "A" else f"{arm}h"
            for n in range(D.REPAIR_SEEDS):
                rid = f"{rep['case']}.{name}.{rep['voice']}.r{10 * (rep['rep'] + 1) + n}"
                if rid not in run.requests or run.source(rid) not in run.asr:
                    continue
                heard = run.asr[run.source(rid)]["text"]
                missed = [f["surface"] for f in S.facts_of(src_run, rep["case"]) if not (judge.heard(f, heard) or judge.value(f, heard, digits=True))]
                still = [s for s in rep["missed"] if s in missed]
                new = [s for s in missed if s not in rep["missed"]]
                tts = run.tts[run.source(rid)]
                row["tries"].setdefault(arm, []).append({"id": rid, "all": not missed, "back": len(rep["missed"]) - len(still), "new": len(new),
                                                             "seconds": tts["seconds"], "generation": tts["generation_seconds"], "transcript": heard})
        rows.append(row)
    return rows


def share(rows, arm, key="all") -> tuple[int, int]:
    tries = [t for r in rows for t in r["tries"].get(arm, [])]
    return sum(bool(t[key]) for t in tries), len(tries)


def paired(rows, arm, base, name) -> dict:
    """``arm`` minus ``base`` in the share of tries with every fact heard: within a clip, then within a reply."""
    per = {}
    for r in rows:
        a, b = r["tries"].get(arm), r["tries"].get(base)
        if a and b:
            per.setdefault((r["lang"], r["case"]), []).append(statistics.fmean(t["all"] for t in a) - statistics.fmean(t["all"] for t in b))
    return bootstrap([statistics.fmean(v) for _, v in sorted(per.items())], f"repair|{arm}|{base}|{name}")


def interval(c) -> str:
    return f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] over {c['n']} replies" if c.get("n") else "–"


def table(rows, title) -> list[str]:
    lines = [(f"**{title}**: {len(rows)} clips of {len({(r['lang'], r['case']) for r in rows})} replies, "
             f"{sum(len(r['missed']) for r in rows)} facts missed"), "",
             ("| try | tries | every fact heard | missed facts back | a fact that had been heard is lost | seconds of the reply (before: "
             f"{statistics.fmean(r['source_seconds'] for r in rows):.1f}) | seconds to generate |"), "|---|---:|---:|---:|---:|---:|---:|"] if rows else []
    for arm in ARMS:
        tries = [t for r in rows for t in r["tries"].get(arm, [])]
        if not tries:
            continue
        missed = sum(len(r["missed"]) * len(r["tries"].get(arm, [])) for r in rows)
        hit, n = share(rows, arm)
        lines.append(f"| {arm} | {n} | {hit}/{n} = {hit / n:.2f} | {sum(t['back'] for t in tries)}/{missed} | {sum(t['new'] for t in tries)} | "
                     f"{statistics.fmean(t['seconds'] for t in tries):.1f} | {statistics.fmean(t['generation'] for t in tries):.2f} |")
    if rows:
        known = [r for r in rows if r["plan_all"] is not None]
        lines += ["", f"The plan's clip of the same reply and seed hears every fact in {sum(r['plan_all'] for r in known)} of {len(known)}.", ""]
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--sources", nargs="+", type=Path, required=True)
    a = p.parse_args()
    rows = load(a.out, a.sources)
    handoff = [r for r in rows if r["arm"] == "A"]
    part = [r for r in handoff if not r["whole"]]
    text = ["# Repair: one phrase generated again inside a finished reply", "",
            f"{len(rows)} mended clips; the trigger is an oracle (the judging recogniser chose them).", ""]
    text += table(part, "Current-handoff clips, the span is part of the reply (primary)")
    r2, r1 = paired(part, "R2", "N", "part"), paired(part, "R1", "N", "part")
    text += [(f"Share of tries with every fact heard, R2 − N: {interval(r2)}: **{'holds' if r2.get('n') and r2['lo'] > 0 else 'does not hold'}** "
             f"(lower end above 0). R1 − N: {interval(r1)}. R2 − R1: {interval(paired(part, 'R2', 'R1', 'part'))}."), ""]
    for lang in sorted({r["lang"] for r in part}):
        text += table([r for r in part if r["lang"] == lang], f"The same, {lang}")
    text += table([r for r in handoff if r["whole"]], "Current-handoff clips whose span is the whole reply (a repair there is a new call)")
    text += table([r for r in rows if r["arm"] != "A"], "Held-silence clips (H3) mended: reported, no rule")
    text += ["**Clip by clip**", "", "| clip | missed | span(s) [first frame, end, frames given by R2] | every fact heard: R1 | R2 | N | plan |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        cell = lambda arm, r=r: " ".join("yes" if t["all"] else "no" for t in r["tries"].get(arm, [])) or "–"
        text.append(f"| `{r['clip']}` | {', '.join(r['missed'])} | {r['spans']} | {cell('R1')} | {cell('R2')} | {cell('N')} | "
                    f"{'–' if r['plan_all'] is None else 'yes' if r['plan_all'] else 'no'} |")
    print("\n".join(text))


if __name__ == "__main__":
    main()
