"""The L1 rule (README "L1 length model"), applied mechanically to a measured ``l1_<lang>_v1`` run.

    python -m eval.experiments.prosody_goal.l1_rule <run out> [--whisper <whisper.jsonl> ...] [--base F] [--speaker <speaker.jsonl>]

``<run out>`` is the run's ``out`` folder after ``prosody_research.measure`` (reads ``requests.jsonl``, ``tts.jsonl``, ``cases.json`` and
``measures/{clips,boundaries,asr}.csv``). ``--whisper`` is ``second_asr transcribe --all``'s ``whisper.jsonl`` (keys ``<run>/<clip id>``): the second recogniser.

Per voice, L against F (same plan, only the length source changed), paired over replies, the three seeds averaged within a reply, 95% bootstrap over replies
(``measure.bootstrap``: 10,000 resamples, seed 4):
  facts heard          benchmark judge on Indic-Transcribe-core: paired lower bound >= 0
  facts heard, second  the same judge on Whisper large-v3's transcript of the same clips: non-inferior, lower bound >= -0.02
  gain                 codes exact per reply (``codes_exact / codes``, paired, lower bound > 0) OR unplanned pauses per reply (pauses >= 150 ms at an unmarked boundary
                       that is no planned cut, paired, upper bound < 0)
A voice PASSES when all three hold, FAILS when a facts criterion is not met or neither gain holds, "NOT RUN" when a piece is missing (no second transcripts: the
second-recogniser criterion is then missing, not passed). L1 passes in a language when the Part 2 speaker and >= 2 of the 3 held-out slow voices pass. A tie is a
tie, not promoted. Reported, never gated: total frames per reply (L - F), generation seconds, first audio, A as a reference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from eval.experiments.prosody_goal import p6_rule as P6
from eval.experiments.prosody_research import measure as M

MARGIN = {"facts": 0.0, "second": 0.02}
PART2 = P6.PART2


def second_facts(out: Path, run, whisper_rows: list[dict]) -> dict[str, float]:
    """{clip id: share of the reply's facts the benchmark judge hears in the second recogniser's transcript}."""
    from eval.experiments.prosody_research import secondary as S
    from eval.runner.score import Judge
    judge = Judge()
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    shim = SimpleNamespace(cases=cases)
    name = out.resolve().parent.name
    text = {r["id"]: r["text"] for r in whisper_rows if r.get("run") == name}
    share = {}
    for rid, req in run.requests.items():
        if rid not in text:
            continue
        facts = S.facts_of(shim, req["case"])
        if facts:
            share[rid] = sum(bool(judge.heard(f, text[rid]) or judge.value(f, text[rid], digits=True)) for f in facts) / len(facts)
    return share


def tables(run: P6.Run, second: dict[str, float] | None = None) -> dict:
    t = P6.tables(run)
    for r in run.asr:
        k = (r["arm"], r["voice"])
        if int(r["codes"]):
            t[k]["codes"][r["case"]][int(r["rep"])] = int(r["codes_exact"]) / int(r["codes"])
        if second is not None and r["id"] in second:
            t[k]["second"][r["case"]][int(r["rep"])] = second[r["id"]]
    for c in run.clips:
        if c.get("frames") not in (None, ""):
            t[(c["arm"], c["voice"])]["frames"][c["case"]][int(c["rep"])] = float(c["frames"])
    return t


def criteria(t: dict, voice: str, arm: str = "L", base: str = "F", have_second: bool = True) -> dict:
    out = {}
    s = P6.summary(P6.paired(t, arm, base, voice, "facts"), f"l1|{arm}|{base}|{voice}|facts")
    s["holds"] = bool(s["n"] and s["lo"] >= MARGIN["facts"])
    out["facts"] = s
    s = P6.summary(P6.paired(t, arm, base, voice, "second"), f"l1|{arm}|{base}|{voice}|second") if have_second else {"n": 0}
    s["holds"] = bool(s["n"] and s["lo"] >= -MARGIN["second"]) if s["n"] else None
    out["second"] = s
    codes = P6.summary(P6.paired(t, arm, base, voice, "codes"), f"l1|{arm}|{base}|{voice}|codes")
    unplanned = P6.summary(P6.paired(t, arm, base, voice, "unplanned"), f"l1|{arm}|{base}|{voice}|unplanned")
    codes["holds"] = bool(codes["n"] and codes["lo"] > 0)
    unplanned["holds"] = bool(unplanned["n"] and unplanned["hi"] < 0)
    out["codes"], out["unplanned"] = codes, unplanned
    out["gain"] = {"holds": codes["holds"] or unplanned["holds"], "by": [k for k, v in (("codes exact", codes), ("unplanned pauses", unplanned)) if v["holds"]]}
    return out


def voice_status(c: dict) -> str:
    if c["facts"]["n"] == 0:
        return "NOT RUN"
    if c["second"]["holds"] is None:
        return "FAIL" if not c["facts"]["holds"] else "NOT RUN"          # the second recogniser's transcripts are missing: not passed
    return "PASS" if c["facts"]["holds"] and c["second"]["holds"] and c["gain"]["holds"] else "FAIL"


def report(run: P6.Run, second: dict[str, float] | None = None, arm: str = "L", base: str = "F", speaker_rows: list[dict] | None = None,
           lang: str = "") -> tuple[str, dict]:
    t = tables(run, second)
    voices = sorted({v for a, v in t}, key=lambda v: (not v.startswith(PART2), v))
    f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
    lines = [f"# L1: {arm} against {base}, paired over replies (seeds averaged), 95% bootstrap over replies, 10,000 resamples\n",
             ("Facts heard (Indic-Transcribe): lower bound >= 0. Facts heard (Whisper, second recogniser): lower bound >= -0.02. Gain: codes exact lower bound > 0, or "
             "unplanned pauses per reply upper bound < 0.\n"),
             "| voice | criterion | L - F | holds |\n|---|---|---|---|"]
    res, status = {}, {}
    for v in voices:
        c = criteria(t, v, arm, base, have_second=second is not None)
        status[v] = voice_status(c)
        res[v] = {"criteria": c, "status": status[v]}
        for name in ("facts", "second", "codes", "unplanned"):
            s = c[name]
            lines.append(f"| {v} | {name} | {P6.fmt(s)} | {'-' if s.get('holds') is None else ('yes' if s['holds'] else 'no')} |")
        lines.append(f"| {v} | gain | {', '.join(c['gain']['by']) or 'none'} | {'yes' if c['gain']['holds'] else 'no'} |")
    lines += ["", "| voice | arm | facts | facts (Whisper) | codes exact | unplanned / reply | frames / reply | generation s |", "|---|---|---|---|---|---|---|---|"]
    for v in voices:
        for a in ("A", base, arm):
            if (a, v) in t:
                lines.append(f"| {v} | {a} | {f(P6.arm_means(t, a, v, 'facts'), 3)} | {f(P6.arm_means(t, a, v, 'second'), 3)} | {f(P6.arm_means(t, a, v, 'codes'), 3)} | "
                             f"{f(P6.arm_means(t, a, v, 'unplanned'), 3)} | {f(P6.arm_means(t, a, v, 'frames'), 0)} | {f(P6.arm_means(t, a, v, 'gen_s'), 2)} |")
    lines += ["", f"Total frames, {arm} - {base} (reported, not gated) and cost:", "", "| voice | frames | generation s | first audio s | facts, L - A |", "|---|---|---|---|---|"]
    for v in voices:
        fr, gs, fa = (P6.summary(P6.paired(t, arm, base, v, m), f"l1|{arm}|{base}|{v}|{m}") for m in ("frames", "gen_s", "first_s"))
        va = P6.summary(P6.paired(t, arm, "A", v, "facts"), f"l1|{arm}|A|{v}|facts") if ("A", v) in t else {"n": 0}
        res[v].update(frames=fr, generation_seconds=gs, first_audio_seconds=fa, facts_vs_A=va)
        lines.append(f"| {v} | {P6.fmt(fr)} | {P6.fmt(gs)} | {P6.fmt(fa)} | {P6.fmt(va)} |")
    if speaker_rows is not None:
        lines.append(f"\nF3 (voice kept, {arm} - {base}; reported beside the criteria):")
        for v in voices:
            s = P6.f3(speaker_rows, run, arm, base, v)
            res[v]["f3"] = s
            lines.append(f"- {v}: " + ("no speaker rows" if s is None else f"{P6.fmt(s)}, lowest clip {s['min_clip']}: {'holds' if s['holds'] else 'FAILS'}"))
    fast = [v for v in voices if v.startswith(PART2)]
    slow = [v for v in voices if not v.startswith(PART2)]
    ok = lambda vs, st: sum(status[v] == st for v in vs)
    if fast and ok(fast, "PASS") == len(fast) and ok(slow, "PASS") >= 2:
        verdict = "PASS"
    elif (fast and ok(fast, "FAIL")) or ok(slow, "PASS") + ok(slow, "NOT RUN") < 2:
        verdict = "FAIL"
    else:
        verdict = "NOT DECIDED"
    lines.append("")
    lines += [f"L1 {lang} voice {v}: {status[v]}" for v in voices]
    lines.append(f"L1 {lang}: {verdict} (Part 2 speaker passes and >= 2 of 3 held-out slow voices pass). Gates run: 4 criteria over {len(voices)} voices, no multiplicity correction.")
    return "\n".join(lines) + "\n", {"voices": res, "status": status, "verdict": verdict}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--whisper", type=Path, nargs="*", default=[], help="second_asr transcribe --all output(s)")
    p.add_argument("--base", default="F", help="the comparison arm (F; Fj in Tamil for the study's fixed floor)")
    p.add_argument("--speaker", type=Path)
    a = p.parse_args(argv)
    run = P6.Run(a.out)
    rows = [r for path in a.whisper for r in M.read_jsonl(path)]
    second = second_facts(a.out, run, rows) if rows else None
    speaker = M.read_jsonl(a.speaker) if a.speaker else None
    lang = next(iter(run.requests.values()))["language"] if run.requests else ""
    text, data = report(run, second, "L", a.base, speaker, lang)
    tag = "" if a.base == "F" else f"_vs_{a.base}"
    (a.out / "measures" / f"l1_rule{tag}.md").write_text(text, encoding="utf-8")
    (a.out / "measures" / f"l1_rule{tag}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
