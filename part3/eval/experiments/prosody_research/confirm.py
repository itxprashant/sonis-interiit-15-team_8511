"""Apply the confirmation's written criteria to measured runs (README: Confirmation, and its ceiling addition).

    python -m eval.experiments.prosody_research.confirm --arm Pj --lang ta <run out> [<run out> ...]

Reads ``measures/{pooled.json,asr.csv,clips.csv}`` of each run (written by ``measure``) and prints, voice by voice, each
criterion with the figures it rests on and whether it holds. Nothing is chosen here: ``--arm`` is the arm the pilots
carried, fixed in the README before the confirmation's audio existed. The second table judges the ceiling arm ``Bj`` on
the slow voices as a first test.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

SINGLE, LONGER = ("fact", "control"), ("medium", "long")
CODES = {"declared": "codes_exact", "split": "codes_split"}     # the reading every rule was written with; and the one that also reads
CODE_KEY = CODES["declared"]                                  # letter names written together (README, fifth stage). ``--codes`` picks one
NATIVE_RANGE = {"ta": (4.48, 6.29), "hi": (4.63, 6.20)}        # 10th to 90th percentile of native articulation rate, as for generated clips
PART2 = "member_k_pvcmix"


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(outs):
    """voice -> dict(pooled, asr rows, clip rows, run) over all runs (a voice lives in one run)."""
    voices = {}
    for out in map(Path, outs):
        pooled = json.loads((out / "measures" / "pooled.json").read_text(encoding="utf-8"))
        asr, clips = read(out / "measures" / "asr.csv"), read(out / "measures" / "clips.csv")
        bind = json.loads((out / "bind.json").read_text(encoding="utf-8"))
        for voice in pooled:
            if voice in voices:
                raise SystemExit(f"{voice} is in two runs")
            voices[voice] = {"pooled": pooled[voice], "asr": [r for r in asr if r["voice"] == voice], "clips": [c for c in clips if c["voice"] == voice],
                                 "run": out.parent.name, "job": bind.get("job_id"), "seconds_per_weight": bind["voices"][voice]["seconds_per_weight"]}
    return voices


def total(rows, arm, kinds, key):
    return sum(int(r[key]) for r in rows if r["arm"] == arm and r["kind"] in kinds)


def facts(rows, arm, kinds):
    return total(rows, arm, kinds, "facts_heard"), total(rows, arm, kinds, "facts")


def by_message(rows, arm, base, kinds):
    """(messages where ``arm`` heard more facts than ``base``, the same, fewer), seeds averaged within a message."""
    def mean(a):
        per = {}
        for r in rows:
            if r["arm"] == a and r["kind"] in kinds and int(r["facts"]):
                per.setdefault(r["case"], []).append(int(r["facts_heard"]) / int(r["facts"]))
        return {c: statistics.fmean(v) for c, v in per.items()}
    x, y = mean(arm), mean(base)
    both = sorted(set(x) & set(y))
    return (sum(x[c] > y[c] + 1e-9 for c in both), sum(abs(x[c] - y[c]) <= 1e-9 for c in both), sum(x[c] < y[c] - 1e-9 for c in both))


def interval(c):
    return f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]" if c and c.get("n") else "–"


def upper(c):
    return c["hi"] if c and c.get("n") else None


def yes(flag):
    return "holds" if flag else "**fails**"


def rate(clips, arm, kinds=SINGLE):
    vals = [float(c["articulation_rate"]) for c in clips if c["arm"] == arm and c["kind"] in kinds and c["aligned"] == "True"]
    return statistics.fmean(vals) if vals else float("nan")


def endings(rows, arm):
    return tuple(total(rows, arm, SINGLE, k) for k in ("endings_fused", "endings_separate", "endings_absent"))


def judge(v, arm):
    """The six written criteria for one voice: {name: (holds or None when only reported, text)}."""
    c = v["pooled"].get(f"{arm} - A", {})
    xa, n = facts(v["asr"], arm, SINGLE)
    aa, _ = facts(v["asr"], "A", SINGLE)
    xl, nl = facts(v["asr"], arm, LONGER)
    al, _ = facts(v["asr"], "A", LONGER)
    u, g = upper(c.get("unmarked_pauses")), upper(c.get("inside_group_pauses"))
    same = v["pooled"].get(f"{arm} - Mj", {})
    drop = lambda a: total(v["asr"], a, LONGER, "dropped_phrases")
    rep = lambda a: total(v["asr"], a, LONGER, "repeated_words")
    return {
        "1 facts heard, single": (xa >= aa - 2, f"{xa} against {aa} of {n}"),
        "2 unmarked pauses": (u is not None and u <= 0.15, interval(c.get("unmarked_pauses"))),
        "3 pauses inside a fact": (g is None or g <= 0.10, interval(c.get("inside_group_pauses"))),
        "4 marks with a pause": (None, (f"against A {interval(c.get('marked_pause_share'))}; against the same seconds in one call "
                                       f"{interval(same.get('marked_pause_share'))}")),
        "5 facts heard, 15 s and more": (xl >= al, (f"{xl} against {al} of {nl}; messages better / equal / worse {'/'.join(map(str, by_message(v['asr'], arm, 'A', LONGER)))}; "
                                                   f"dropped phrases {drop(arm)} against {drop('A')}; repeated words {rep(arm)} against {rep('A')}")),
        "6 endings on the stem": (None, "{} against {} of {}".format(endings(v["asr"], arm)[0], endings(v["asr"], "A")[0], sum(endings(v["asr"], "A")))),
    }


def judge_ceiling(v, lang):
    """The ceiling's first test for one voice (README: addition to the confirmation)."""
    c, same = v["pooled"].get("Bj - A", {}), v["pooled"].get("Bj - Nj", {})
    xa, n = facts(v["asr"], "Bj", SINGLE)
    aa, _ = facts(v["asr"], "A", SINGLE)
    xl, nl = facts(v["asr"], "Bj", LONGER)
    al, _ = facts(v["asr"], "A", LONGER)
    u = upper(c.get("unmarked_pauses"))
    r, (lo, hi) = rate(v["clips"], "Bj"), NATIVE_RANGE[lang]
    return {
        "1 unmarked pauses": (u is not None and u <= 0.15, interval(c.get("unmarked_pauses"))),
        "2 pauses at the edge of a fact": (None, interval(c.get("group_edge_pauses"))),
        "3 facts heard": (xa >= aa - 2 and xl >= al, f"single {xa} against {aa} of {n}; 15 s and more {xl} against {al} of {nl}"),
        "4 articulation rate": (lo <= r <= hi, f"{r:.2f} syllables/s (A {rate(v['clips'], 'A'):.2f}; native range {lo}–{hi})"),
        "5 against the same seconds in one call": (None, f"unmarked {interval(same.get('unmarked_pauses'))}; marks {interval(same.get('marked_pause_share'))}"),
    }


def order(voices):
    return sorted(voices, key=lambda v: (not v.startswith(PART2), v))


def overview(outs, arms):
    """One row per voice and arm, from the same code as the summary tables (``summary.arm_row``: confidently aligned
    boundaries only; single replies unless a length is named)."""
    from eval.experiments.prosody_research import summary as S
    lines = [("| voice | arm | syllables/s | marks with a pause | unmarked pauses per reply | of them at a fact edge | pauses inside a fact | "
             "facts heard: single | 15–25 s | over 30 s | dropped phrases, all lengths | spelled codes exact, all lengths | endings on the stem | "
             "generation, 15–25 s (s) | first audio ready, 15–25 s (s) |"), "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows = {}
    for out in map(Path, outs):
        clips, asr, bounds, _ = S.load(out)
        for voice in sorted({c["voice"] for c in clips}):
            for arm in arms:
                one = S.arm_row(clips, asr, bounds, voice, arm, SINGLE)
                if not one:
                    continue
                mid, long_ = S.arm_row(clips, asr, bounds, voice, arm, ("medium",)), S.arm_row(clips, asr, bounds, voice, arm, ("long",))
                parts = [x for x in (one, mid, long_) if x]
                cell = lambda x: "{}/{}".format(*x["facts"]) if x and x["facts"] else "–"
                count = "codes_split" if CODE_KEY == CODES["split"] and one.get("codes_split") else "codes"
                codes = (sum(x[count][0] for x in parts), sum(x[count][1] for x in parts))
                rows[(voice, arms.index(arm))] = (
                    f"| {voice} | {arm} | {one['articulation']:.2f} | {S.cell(*one['marked'])} | {one['unmarked'][0] / one['n']:.2f} | "
                    f"{one['group_edge'][0]}/{one['unmarked'][0]} | {one['inside'][0]}/{one['inside'][1]} | {cell(one)} | {cell(mid)} | {cell(long_)} | "
                    f"{sum(x['dropped'] for x in parts)} | {codes[0]}/{codes[1]} | {one['endings'][0]}/{sum(one['endings'])} | "
                    f"{mid['latency'] if mid else float('nan'):.2f} | {mid['first'] if mid else float('nan'):.2f} |")
    for key in sorted(rows, key=lambda k: (not k[0].startswith(PART2), k[0], k[1])):
        lines.append(rows[key])
    return "\n".join(lines) + "\n"


def table(title, rows_by_voice, voices):
    names = list(next(iter(rows_by_voice.values())))
    lines = [f"**{title}**", "", "| criterion | " + " | ".join(order(voices)) + " |", "|---|" + "---|" * len(voices)]
    for name in names:
        cells = []
        for voice in order(voices):
            flag, text = rows_by_voice[voice][name]
            cells.append(text if flag is None else f"{text}: {yes(flag)}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--arm", required=True, help="the arm the pilots carried")
    p.add_argument("--lang", required=True, choices=sorted(NATIVE_RANGE))
    p.add_argument("--arms", nargs="*", default=["A", "J", "Pj", "Fj", "Gj", "Mj", "Bj", "Nj"], help="arms of the overview table")
    a = p.parse_args()
    voices = load(a.outs)
    judged = {voice: judge(v, a.arm) for voice, v in voices.items()}
    part2 = [v for v in voices if v.startswith(PART2)]
    others = [v for v in voices if not v.startswith(PART2)]
    core = lambda voice: all(judged[voice][k][0] for k in list(judged[voice])[:3])
    longer = all(judged[voice]["5 facts heard, 15 s and more"][0] for voice in voices)
    confirmed = bool(part2) and all(core(v) for v in part2) and sum(core(v) for v in others) >= min(2, len(others)) and longer
    text = [f"# Confirmation, {a.lang}: arm {a.arm} against the current handoff", "",
            "Runs: " + ", ".join(f"{v['run']} ({v['job']})" for v in {x['run']: x for x in voices.values()}.values()), "",
            "| voice | seconds per unit of text weight | articulation of A / " + a.arm + " (syllables/s) |", "|---|---:|---:|"]
    for voice in order(voices):
        v = voices[voice]
        text.append(f"| {voice} | {v['seconds_per_weight']:.4f} | {rate(v['clips'], 'A'):.2f} / {rate(v['clips'], a.arm):.2f} |")
    text += ["", table(f"Arm {a.arm} against A, voice by voice (single replies unless stated)", judged, voices),
             (f"1 to 3 hold for the Part 2 speaker: {all(core(v) for v in part2)}; for {sum(core(v) for v in others)} of {len(others)} other voices; "
             f"5 holds in every voice: {longer}. **{'Confirmed' if confirmed else 'Not confirmed'}** by the rule in the README."), ""]
    if others and all("Bj - A" in voices[v]["pooled"] for v in others):
        ceiling = {voice: judge_ceiling(voices[voice], a.lang) for voice in voices}
        ok = sum(ceiling[v]["1 unmarked pauses"][0] and ceiling[v]["3 facts heard"][0] for v in others)
        text += [table("The ceiling arm Bj against A: a first test, not a confirmation", ceiling, voices),
                 f"1 and 3 hold in {ok} of {len(others)} slow voices: **{'supported on first test' if ok >= min(2, len(others)) else 'not supported'}**.", ""]
    text += ["**Every arm, voice by voice**", "", overview(a.outs, a.arms)]
    out = "\n".join(text)
    print(out)
    return out


if __name__ == "__main__":
    main()
