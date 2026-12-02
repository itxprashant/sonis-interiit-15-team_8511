"""The L2 rule (README "L2 breaks in long unmarked runs"), applied mechanically to a measured ``l2_hi_v1`` run.

    python -m eval.experiments.prosody_goal.l2_rule <run out> [--speaker <speaker.jsonl>]

``R2`` (the rule plan + one extra minor cut at P's highest-probability boundary in each run of >= 12 unmarked words) against ``R`` (the plan
without the break), replies ``cases_hi_v18``, the same voices as P6, paired over replies, seeds averaged, bootstrap as ``p6_rule``.
Pass per voice: facts heard share paired lower bound > 0 (superiority) AND unplanned pauses per reply paired upper bound <= +0.15 (a pause at an
unmarked boundary that is no planned cut of the arm's own plan: the extra cut is planned, so it is not counted). L2 passes when the Part 2
speaker and at least two of three held-out slow voices pass (Common protocol); else it is dropped. Replies where R2 and R are one clip (no
long run had a boundary to cut) are left out as in ``measure.contrast``. Marks with a pause, cost and F3 are reported, not gated. With 20 replies the
facts criterion is weak: the replies a +0.05 gain would need at this run's SD are printed (informational, not a gate).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.experiments.prosody_goal import p6_rule as R
from eval.experiments.prosody_research import measure as M


def verdicts(t: dict, voices: list[str]) -> tuple[dict, dict]:
    res, status = {}, {}
    for v in voices:
        c = {name: R.summary(R.paired(t, "R2", "R", v, metric), f"l2|{v}|{name}", margin)
             for name, metric, margin in (("facts", "facts", 0.05), ("unplanned", "unplanned", R.MARGIN["unplanned"]), ("marks", "marks", R.MARGIN["marks"]))}
        for name, s in c.items():
            s["holds"] = None if not s["n"] else (s["lo"] > 0 if name == "facts" else s["hi"] <= R.MARGIN["unplanned"] if name == "unplanned" else None)
        gated = [c["facts"]["holds"], c["unplanned"]["holds"]]
        status[v] = "FAIL" if any(g is not True for g in gated) else "PASS"
        res[v] = {"criteria": c, "status": status[v]}
    return res, status


def report(run: R.Run, speaker_rows: list[dict] | None = None) -> tuple[str, dict]:
    t = R.tables(run)
    voices = sorted({v for a, v in t}, key=lambda v: (not v.startswith(R.PART2), v))
    res, status = verdicts(t, voices)
    f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
    lines = ["# L2: R2 against R, replies hi_v18, paired over replies (seeds averaged), 95% bootstrap over replies\n",
             "| voice | criterion | R2 - R | SD | replies for +0.05 (info) | status |\n|---|---|---|---|---|---|"]
    for v in voices:
        for name, s in res[v]["criteria"].items():
            gate = {"facts": "needs lower bound > 0", "unplanned": "needs upper bound <= +0.15", "marks": "reported"}[name]
            tag = "reported" if s["holds"] is None else ("holds" if s["holds"] else "FAILS")
            lines.append(f"| {v} | {name} ({gate}) | {R.fmt(s)} | {f(s.get('sd'), 3)} | {s.get('n_needed') if name == 'facts' else '-'} | {tag} |")
    lines.append("\n| voice | arm | facts share | unplanned / reply | marks with a pause | planned cuts / reply | generation s | first audio s |\n|---|---|---|---|---|---|---|---|")
    for v in voices:
        for a in ("R", "R2"):
            if (a, v) in t:
                lines.append(f"| {v} | {a} | {f(R.arm_means(t, a, v, 'facts'), 3)} | {f(R.arm_means(t, a, v, 'unplanned'), 3)} | {f(R.arm_means(t, a, v, 'marks'), 3)} "
                             f"| {f(R.mean_cuts(run, a, v))} | {f(R.arm_means(t, a, v, 'gen_s'), 2)} | {f(R.arm_means(t, a, v, 'first_s'), 2)} |")
    lines.append("\nReplies left out because R2 and R are one clip: " + "; ".join(f"{v} {len(R.identical(t, 'R2', 'R', v))}" for v in voices))
    lines.append("Cost, R2 - R (reported): " + "; ".join(f"{v} generation {R.fmt(R.summary(R.paired(t, 'R2', 'R', v, 'gen_s'), f'l2|{v}|gen'))}" for v in voices))
    if speaker_rows is not None:
        lines.append("F3 (voice kept, R2 - R; reported): " + "; ".join(
            f"{v} " + ("no rows" if (s := R.f3(speaker_rows, run, 'R2', 'R', v)) is None else f"{R.fmt(s)} lowest {s['min_clip']} {'holds' if s['holds'] else 'FAILS'}") for v in voices))
    fast = [v for v in voices if v.startswith(R.PART2)]
    slow = [v for v in voices if not v.startswith(R.PART2)]
    ok = bool(fast) and all(status[v] == "PASS" for v in fast) and sum(status[v] == "PASS" for v in slow) >= 2
    lines.append("")
    lines += [f"L2 hi voice {v}: {status[v]}" for v in voices]
    lines.append(f"L2 hi: {'PASS' if ok else 'FAIL (dropped)'} (Part 2 speaker passes and >= 2 of 3 held-out slow voices pass). Tamil: not run (P5 failed). "
                 f"Gates run: {2 * len(voices)} criteria over {len(voices)} voices, no multiplicity correction.")
    return "\n".join(lines) + "\n", {"voices": res, "status": status, "verdict": "PASS" if ok else "FAIL"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--speaker", type=Path)
    a = p.parse_args(argv)
    text, data = report(R.Run(a.out), M.read_jsonl(a.speaker) if a.speaker else None)
    (a.out / "measures" / "l2_rule.md").write_text(text, encoding="utf-8")
    (a.out / "measures" / "l2_rule.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
