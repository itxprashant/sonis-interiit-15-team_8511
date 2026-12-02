"""A3 (research-only under D3): the escalation ladder simulated from stored runs, no audio.

    python -m eval.experiments.prosody_goal.a3_sim <run out> --plan R [--out a3.md]

One call (arm A) -> the recogniser's fact check (stored ASR, the benchmark judge's facts_heard) -> on any miss, the phrase
plan for that reply only (the plan arm's stored clip of the same case, voice and seed). Reported per voice, against
"always one call" and "always plan": share escalated, facts heard, mean generation seconds (escalated = A + plan), mean
first audio (escalated = A's whole generation + the plan's first audio). No gate (README A3).
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def load(out: Path):
    asr = {r["id"]: r for r in csv.DictReader(open(out / "measures" / "asr.csv", encoding="utf-8"))}  # noqa: SIM115 - handle lifetime kept as written
    tts = {r["id"]: r for r in csv.DictReader(open(out / "measures" / "clips.csv", encoding="utf-8"))}   # generation and first audio  # noqa: SIM115 - handle lifetime kept as written
    return asr, tts


def gen(t):
    g = t.get("generation_seconds") or 0.0
    f = t.get("first_audio_seconds") or g
    return float(g or 0.0), float(f or 0.0)


def simulate(out: Path, plan: str):
    asr, tts = load(out)
    by = defaultdict(dict)
    for r in asr.values():
        if r.get("duplicate") == "True" or int(r.get("facts") or 0) == 0:
            continue
        by[(r["voice"], r["case"], r["rep"])][r["arm"]] = r
    rows = defaultdict(list)
    for (voice, case, rep), arms in by.items():
        if "A" not in arms or plan not in arms:
            continue
        a, p = arms["A"], arms[plan]
        ta, tp = tts.get(a["clip"]) or tts.get(a["id"]), tts.get(p["clip"]) or tts.get(p["id"])
        if not ta or not tp:
            continue
        ga, fa = gen(ta)
        gp, fp = gen(tp)
        facts = int(a["facts"])
        ha, hp = int(a["facts_heard"]), int(p["facts_heard"])
        esc = ha < facts
        rows[voice].append({"facts": facts, "a": ha, "p": hp, "ladder": hp if esc else ha, "esc": esc,
                                "g_a": ga, "g_p": gp, "g_l": ga + gp if esc else ga, "f_a": fa, "f_p": fp, "f_l": ga + fp if esc else fa})
    return rows


def table(rows, plan):
    out = ["| voice | replies | escalated | facts heard: one call / ladder / always plan | generation s: one call / ladder / plan | first audio s: one call / ladder / plan |",
           "|---|---:|---:|---|---|---|"]
    for voice, rs in sorted(rows.items()):
        n, F = len(rs), sum(r["facts"] for r in rs)
        m = lambda k, rs=rs, n=n: sum(r[k] for r in rs) / n
        out.append(f"| {voice} | {n} | {sum(r['esc'] for r in rs) / n:.2f} | {sum(r['a'] for r in rs)} / {sum(r['ladder'] for r in rs)} / "
                   f"{sum(r['p'] for r in rs)} of {F} | {m('g_a'):.2f} / {m('g_l'):.2f} / {m('g_p'):.2f} | {m('f_a'):.2f} / {m('f_l'):.2f} / {m('f_p'):.2f} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--plan", default="R")
    ap.add_argument("--out", dest="md", type=Path)
    a = ap.parse_args()
    text = f"# A3 escalation ladder, simulated: {a.out.parent.name} (A -> {a.plan} on a fact miss; research-only, D3)\n\n" + table(simulate(a.out, a.plan), a.plan) + "\n"
    print(text)
    if a.md:
        a.md.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
