"""A1 report: what each never-varied control does to pauses, facts heard and speed. Exploratory: no gate, no verdict.

    python -m eval.experiments.prosody_research.measure <run out>                  # the study's measure first (CPU)
    python -m eval.experiments.prosody_goal.a1_report <run out> [--speaker speaker.jsonl --run NAME] [--out a1_ta.md]

Per (voice, arm), from the run's ``measures/`` (``clips.csv``, ``boundaries.csv``, ``asr.csv``) and ``requests.jsonl``:
marks with a pause (share of the handoff's marks, boundaries the aligner is sure of), unmarked pauses per reply, facts heard,
articulation rate, F3 (ECAPA similarity to the voice's enrollment, only when ``--speaker`` is given), each beside its paired
difference against the as-is arm ``M_comma`` (reply as the unit, 10,000-resample bootstrap of ``measure.bootstrap``; a reply
whose two arms are one identical clip is left out). For E_ta also how the recogniser wrote the English words: in Latin letters,
in the Tamil spelling the arm asked for (exactly, or within 0.8 similarity), or otherwise / not at all.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import statistics
from pathlib import Path

from eval.experiments.prosody_research import measure as M

BASE = "M_comma"
SAME_AS_BASE = ("L_ta", "L_hi")
BOOL = {"True": True, "False": False}


def typed(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if v in BOOL:
            out[k] = BOOL[v]
        elif v == "":
            out[k] = None
        else:
            try:
                out[k] = int(v) if re.fullmatch(r"-?\d+", v) and k in ("rep", "facts", "facts_heard", "index") else float(v)
            except (TypeError, ValueError):
                out[k] = v
    return out


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return [typed(r) for r in csv.DictReader(f)]


def fmt(c) -> str:
    return M.fmt(c) if c and c.get("n") else "–"


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def num(x, nd=3) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


# ------------------------------------------------------------------------------------------------------ per arm
def marks_paused(bounds, arm, voice) -> tuple[int, int]:
    b = [x for x in bounds if (x["arm"], x["voice"], x["rep"]) == (arm, voice, 0) and x["cls"] in M.MARKED and x["sure"]]
    return sum(int(x["pause"]) for x in b), len(b)


def unmarked_per_reply(bounds, arm, voice) -> float | None:
    per = M.per_reply(bounds, arm, voice, 0, M.UNMARKED)
    return mean(hit for hit, _ in per.values())


def facts_heard(asr, arm, voice) -> tuple[int, int]:
    rows = [r for r in asr if (r["arm"], r["voice"], r["rep"]) == (arm, voice, 0)]
    return sum(r["facts_heard"] for r in rows), sum(r["facts"] for r in rows)


def facts_contrast(asr, arm, base, voice) -> dict:
    a = {r["case"]: r for r in asr if (r["arm"], r["voice"], r["rep"]) == (arm, voice, 0)}
    b = {r["case"]: r for r in asr if (r["arm"], r["voice"], r["rep"]) == (base, voice, 0)}
    cases = [c for c in sorted(set(a) & set(b)) if a[c]["facts"] and a[c]["clip"] != b[c]["clip"]]
    return M.bootstrap([a[c]["facts_heard"] - b[c]["facts_heard"] for c in cases], f"a1|facts|{voice}|{arm}|{base}")


def similarity(speaker, run, voice, arm) -> float | None:
    return mean(r["similarity"] for r in speaker or [] if r["voice"] == voice and r["arm"] == arm and r.get("rep", 0) == 0
                and (run is None or r.get("run") == run) and "similarity" in r)


def similarity_contrast(speaker, run, voice, arm, base) -> dict:
    by = {}
    for r in speaker or []:
        if r["voice"] == voice and r.get("rep", 0) == 0 and (run is None or r.get("run") == run) and "similarity" in r:
            by.setdefault(r["arm"], {})[r["case"]] = r["similarity"]
    cases = sorted(set(by.get(arm, {})) & set(by.get(base, {})))
    return M.bootstrap([by[arm][c] - by[base][c] for c in cases], f"a1|F3|{voice}|{arm}|{base}")


def arm_rows(clips, bounds, asr, speaker=None, run=None) -> dict:
    """{voice: [one row per arm]}: the arm's own numbers and its paired differences against ``M_comma``."""
    out = {}
    for voice in sorted({c["voice"] for c in clips}):
        arms = sorted({c["arm"] for c in clips if c["voice"] == voice}, key=lambda a: (a != BASE, a))
        rows = []
        for arm in arms:
            mine = [c for c in clips if (c["arm"], c["voice"], c["rep"]) == (arm, voice, 0)]
            hit, n = marks_paused(bounds, arm, voice)
            heard, facts = facts_heard(asr, arm, voice)
            row = {"arm": arm, "replies": len(mine), "generated": sum(1 for c in mine if not c["duplicate"]), "marks": n,
                       "marks_paused": hit / n if n else None, "unmarked_per_reply": unmarked_per_reply(bounds, arm, voice),
                       "facts_heard": heard, "facts": facts, "articulation_rate": mean(c["articulation_rate"] for c in mine),
                       "seconds": mean(c["seconds"] for c in mine), "f3": similarity(speaker, run, voice, arm)}
            if arm != BASE:
                row["same_as_base"] = arm in SAME_AS_BASE
                row["paired"] = {
                    "marks_paused": M.contrast(bounds, clips, arm, BASE, voice, 0, M.MARKED, share=True),
                    "unmarked_per_reply": M.contrast(bounds, clips, arm, BASE, voice, 0, M.UNMARKED),
                    "facts_heard": facts_contrast(asr, arm, BASE, voice),
                    "articulation_rate": M.clip_contrast(clips, arm, BASE, voice, 0, "articulation_rate"),
                    "f3": similarity_contrast(speaker, run, voice, arm, BASE) if speaker else {}}
            rows.append(row)
        out[voice] = rows
    return out


# ------------------------------------------------------------------------------------------------------- E_ta
def words_of(text: str) -> list[str]:
    return [w for w in (re.sub(r"[^\w஀-௿]+", "", t).lower() for t in text.split()) if w]


def english_reading(requests, asr, voices=None) -> dict:
    """{voice: {arm: counts}} for the English words E_ta rewrote: how the recogniser wrote each one, in the as-is arm and in E_ta."""
    etl = {(r["case"], r["voice"]): r["etl"] for r in requests if r["arm"] == "E_ta" and r.get("etl")}
    out = {}
    for (case, voice), words in sorted(etl.items()):
        for arm in (BASE, "E_ta"):
            row = next((r for r in asr if (r["case"], r["voice"], r["arm"], r["rep"]) == (case, voice, arm, 0)), None)
            if row is None:
                continue
            heard = words_of(row["transcript"] or "")
            c = out.setdefault(voice, {}).setdefault(arm, {"words": 0, "latin": 0, "tamil_exact": 0, "tamil_near": 0, "other": 0, "replies": 0})
            c["replies"] += 1
            for en, ta in words.items():
                c["words"] += 1
                ta = words_of(ta)[0] if words_of(ta) else ta
                if en.lower() in heard:
                    c["latin"] += 1
                elif ta in heard:
                    c["tamil_exact"] += 1
                elif any(difflib.SequenceMatcher(None, ta, h).ratio() >= 0.8 for h in heard):
                    c["tamil_near"] += 1
                else:
                    c["other"] += 1
    return out


# ---------------------------------------------------------------------------------------------------- markdown
def markdown(title, rows, reading, speaker=False) -> str:
    L = [f"# {title}", "", ("Exploratory probe, one seed, no gate. Differences are arm minus `M_comma` (the as-is handoff), paired per reply, "
         "mean [95% bootstrap interval]. `L_ta` / `L_hi` is the as-is request (the study always passed the voice's language) and is not generated twice."), ""]
    for voice, arms in rows.items():
        L += [f"## {voice}", "",
              "| arm | replies (generated) | marks with a pause | unmarked pauses / reply | facts heard | articulation (syll/s) | seconds |" + (" F3 |" if speaker else ""),
              "|---|---:|---:|---:|---:|---:|---:|" + ("---:|" if speaker else "")]
        for r in arms:
            L.append(f"| {r['arm']} | {r['replies']} ({r['generated']}) | {num(r['marks_paused'])} of {r['marks']} | {num(r['unmarked_per_reply'])} | "
                     f"{r['facts_heard']}/{r['facts']} | {num(r['articulation_rate'], 2)} | {num(r['seconds'], 1)} |" + (f" {num(r['f3'])} |" if speaker else ""))
        L += ["", f"### {voice}: paired against `{BASE}`", "",
              "| arm | marks with a pause | unmarked pauses / reply | facts heard (of facts) | articulation (syll/s) |" + (" F3 |" if speaker else ""),
              "|---|---|---|---|---|" + ("---|" if speaker else "")]
        for r in arms:
            if r["arm"] == BASE:
                continue
            if r.get("same_as_base"):
                L.append(f"| {r['arm']} | = `{BASE}` (same request) | | | |" + (" |" if speaker else ""))
                continue
            p = r["paired"]
            L.append(f"| {r['arm']} | {fmt(p['marks_paused'])} | {fmt(p['unmarked_per_reply'])} | {fmt(p['facts_heard'])} | {fmt(p['articulation_rate'])} |"
                     + (f" {fmt(p['f3'])} |" if speaker else ""))
        L.append("")
    if reading:
        L += ["## E_ta: how the recogniser wrote the English words", "",
              ("Words are the plain English words of each reply (the ones E_ta rewrote), counted per reply and voice. 'Tamil spelling' is the spelling "
              "E_ta asked for (IndicXlit top-1); exact, or within 0.8 similarity of a transcript word."), "",
              "| voice | arm | replies | English words | Latin letters | Tamil spelling, exact | Tamil spelling, near | other / not heard |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for voice, by in reading.items():
            for arm, c in by.items():
                L.append(f"| {voice} | {arm} | {c['replies']} | {c['words']} | {c['latin']} | {c['tamil_exact']} | {c['tamil_near']} | {c['other']} |")
        L.append("")
    return "\n".join(L) + "\n"


def report(out: Path, speaker=None, run=None) -> str:
    m = out / "measures"
    clips, bounds, asr = read_csv(m / "clips.csv"), read_csv(m / "boundaries.csv"), read_csv(m / "asr.csv")
    if not clips:
        raise SystemExit(f"{m}/clips.csv: run prosody_research.measure on {out} first")
    requests = [json.loads(l) for l in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    design = json.loads((out / "design.json").read_text(encoding="utf-8"))["design"]
    rows = arm_rows(clips, bounds, asr, speaker, run)
    return markdown(f"A1 {design}: never-varied controls", rows, english_reading(requests, asr), speaker=bool(speaker))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path, help="a pulled run's out/ folder, after the study's measure.py")
    p.add_argument("--speaker", type=Path, help="Part 2's speaker measure (speaker_check embed) of the run: adds F3")
    p.add_argument("--run", help="the run's name in that file (its `run` column)")
    p.add_argument("--out", type=Path, dest="dest", help="markdown file (default: <run out>/measures/a1_report.md)")
    a = p.parse_args()
    speaker = [json.loads(l) for l in a.speaker.read_text(encoding="utf-8").splitlines() if l.strip()] if a.speaker else None
    text = report(a.out, speaker, a.run)
    dest = a.dest or a.out / "measures" / "a1_report.md"
    dest.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
