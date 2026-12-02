"""Where a grid arm's unmarked pauses sit, and the room its grid gives the words (sixth stage: README, test B).

    python -m eval.experiments.prosody_research.grid_pauses <grid_confirm_ta out> <grid_confirm_hi out> [--arm H3] [--control]

Run ``measure`` on each run first. No audio is made here; exploratory, no rule. For the single replies in the Part 2
speaker's voice (``--control``: in the run's other voice), one grid arm against the current handoff (A) and the plan
the language carries:

  length    seconds of a reply, the silence at a mark and the speaking rate, arm against arm (the run's own contrasts)
  pauses    every unmarked pause (a confidently aligned word boundary with no written mark and a silence of 150 ms or
            more): its class, and where it is among the plan's phrases: how many words into its phrase, how long that
            phrase is, and whether a mark (in the grid arm: a held silence) stands before the phrase
  room      reply by reply: the frames the grid gives its phrases, holds left out, against the frames the current
            handoff's one call got for the same reply, beside the unmarked pauses of both
"""
from __future__ import annotations

import argparse
import statistics
from collections import Counter
from pathlib import Path

from eval.experiments.prosody_research import confirm as F
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import summary as S
from eval.experiments.prosody_research.measure import Run, join_boundaries

SHORT = 4                       # words: a phrase this short is one the length rule gives its allowance for a short text
CLASSES = (("switch", "at a language switch"), ("group_edge", "at the edge of a fact"), ("inside_group", "inside a fact"))


def position(ends: list[int], words: int, i: int) -> tuple[int, int, int]:
    """(phrase, words into that phrase, words of that phrase) for the boundary after word ``i``. ``ends``: the index
    of the last word of every phrase but the last."""
    starts = [0] + [e + 1 for e in ends]
    k = max(j for j, s in enumerate(starts) if s <= i)
    last = ends[k] if k < len(ends) else words - 1
    return k, i - starts[k] + 1, last - starts[k] + 1


def load(out, arm: str, control: bool = False) -> dict:
    out = Path(out)
    run = Run(out)
    clips, _asr, bounds, bind = S.load(out)
    voice = next(v for v in bind["voices"] if v in D.PART2_VOICE.values())
    lang = next(k for k, v in D.PART2_VOICE.items() if v == voice)
    if control:
        voice = next(v for v in sorted(bind["voices"]) if v != voice and any(c["voice"] == v and c["arm"] == arm for c in clips))
    plan = D.CARRIED[lang]
    mine = {c["id"]: c for c in clips if c["voice"] == voice and c["kind"] in F.SINGLE and c["aligned"] and c["arm"] in ("A", plan, arm)}
    ends = {}                                                           # the plan's phrases, from the grid arm's own pieces
    for c in mine.values():
        if c["arm"] == arm and c["case"] not in ends:
            ends[c["case"]] = join_boundaries(run.cases[c["case"]]["words"], run.tts[run.source(c["id"])]["pieces"])
    pauses = []
    for b in bounds:
        c = mine.get(b["id"])
        if c is None or not (b["sure"] and b["pause"] and b["cls"] in S.UNMARKED) or c["case"] not in ends:
            continue
        words = run.cases[c["case"]]["words"]
        k, into, size = position(ends[c["case"]], len(words), int(b["index"]))
        pauses.append({"id": b["id"], "arm": c["arm"], "case": c["case"], "cls": b["cls"], "gap": b["gap"], "phrase": k, "into": into, "size": size,
                           "between": (words[int(b["index"])], words[int(b["index"]) + 1])})
    room = {}
    for c in mine.values():
        tts = run.tts[run.source(c["id"])]
        held = sum(h[1] - h[0] for h in (tts.get("grid") or {}).get("holds") or [] if h is not None)
        room.setdefault(c["case"], {}).setdefault(c["arm"], []).append({"frames": tts["frames"] - held, "seconds": c["seconds"], "phrases": len(ends.get(c["case"], [])) + 1})
    pooled = F.load([out])[voice]["pooled"]
    return {"out": out, "lang": lang, "voice": voice, "plan": plan, "arm": arm, "bind": bind, "pauses": pauses, "room": room, "pooled": pooled,
                "clips": {a: sum(1 for c in mine.values() if c["arm"] == a) for a in ("A", plan, arm)}}


def after_mark(p: dict) -> bool:
    """One word into a phrase that has a mark before it."""
    return p["phrase"] > 0 and p["into"] == 1


def report(d: dict) -> list[str]:
    arm, plan = d["arm"], d["plan"]
    text = [f"**{d['lang']}, {d['voice']}, run {d['out'].parent.name} ({d['bind'].get('job_id')}), single replies**", "",
            "| contrast | seconds of a reply | silence at a mark (s) | syllables/s |", "|---|---|---|---|"]
    for a, b in ((arm, "A"), (arm, plan), (plan, "A")):
        c = d["pooled"].get(f"{a} - {b}") or {}
        text.append(f"| {a} − {b} | {F.interval(c.get('seconds'))} | {F.interval(c.get('marked_gap'))} | {F.interval(c.get('articulation_rate'))} |")
    text += ["", "| arm | clips | unmarked pauses | " + " | ".join(label for _, label in CLASSES) + " | elsewhere | "
             "after the first word of a phrase that follows a mark | of those at a language switch | "
             f"in a phrase of {SHORT} words or fewer | silence, median (ms) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("A", plan, arm):
        ps = [p for p in d["pauses"] if p["arm"] == a]
        by = Counter(p["cls"] for p in ps)
        first = [p for p in ps if after_mark(p)]
        text.append(f"| {a} | {d['clips'][a]} | {len(ps)} | " + " | ".join(str(by[k]) for k, _ in CLASSES) + f" | {len(ps) - sum(by[k] for k, _ in CLASSES)} | "
                    f"{len(first)} | {sum(p['cls'] == 'switch' for p in first)} | {sum(p['size'] <= SHORT for p in ps)} | "
                    f"{round(1000 * statistics.median(p['gap'] for p in ps)) if ps else '–'} |")
    first = Counter(f"`{p['between'][0]}` \\| `{p['between'][1]}`" for p in d["pauses"] if p["arm"] == arm and after_mark(p))
    text += ["", f"{arm}, after the first word of a phrase that follows a held silence: " + ("; ".join(f"{k} ×{n}" for k, n in first.most_common()) or "none") + ".", "",
             f"| reply | phrases | frames of the one call (A) | speech frames of {arm}'s grid | more | unmarked pauses: A | {arm} | seconds: A | {arm} |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    count = lambda case, a: sum(1 for p in d["pauses"] if p["case"] == case and p["arm"] == a)
    rows = []
    for case, by in sorted(d["room"].items()):
        if "A" not in by or arm not in by:
            continue
        fa, fg = statistics.fmean(r["frames"] for r in by["A"]), statistics.fmean(r["frames"] for r in by[arm])
        rows.append({"case": case, "phrases": by[arm][0]["phrases"], "a": fa, "g": fg, "more": fg / fa - 1, "ua": count(case, "A"), "ug": count(case, arm),
                         "sa": statistics.fmean(r["seconds"] for r in by["A"]), "sg": statistics.fmean(r["seconds"] for r in by[arm])})
    for r in rows:
        text.append(f"| `{r['case']}` | {r['phrases']} | {r['a']:.0f} | {r['g']:.0f} | {r['more']:+.0%} | {r['ua']} | {r['ug']} | {r['sa']:.1f} | {r['sg']:.1f} |")
    if rows:
        ordered = sorted(rows, key=lambda r: r["more"])
        low, high = ordered[:len(ordered) // 2], ordered[len(ordered) // 2:]
        extra = lambda rs: sum(r["ug"] - r["ua"] for r in rs)
        text += ["", (f"Over all {len(rows)} replies the grid gives its phrases {sum(r['g'] for r in rows) / sum(r['a'] for r in rows) - 1:+.1%} frames against the one call. "
                 f"The half of the replies given the most ({high[0]['more']:+.0%} and more): {extra(high):+d} unmarked pauses against A; "
                 f"the other half: {extra(low):+d}."), ""]
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--arm", default="H3")
    p.add_argument("--control", action="store_true", help="the run's other voice, not the Part 2 speaker's")
    a = p.parse_args()
    text = [f"# Where {a.arm}'s unmarked pauses sit, and the room its grid gives the words", "",
            "Exploratory, no rule. Unmarked pauses are counted as the run's tables count them (confidently aligned boundaries).", ""]
    for out in a.outs:
        text += report(load(out, a.arm, a.control))
    print("\n".join(text))


if __name__ == "__main__":
    main()
