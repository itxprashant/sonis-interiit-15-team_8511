"""Apply the fifth stage's written rules (README: "Fifth stage", step 3) to the code test.

    python -m eval.experiments.prosody_research.code_test <codes_ta out> <codes_hi out>

The keep rule (Kj: the carried plan, with no cut that leaves a doubled code in a phrase of its own) against the carried
plan, voice by voice and over the voices of a language; then, for the slow voices, the two candidates under the prompt
with its pauses cut short (Kt: the keep rule; St: the plan's phrases, with the served prompt's seconds for a phrase
that holds a code) against the current handoff. Codes are read with names written together counted (``split``).
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from eval.experiments.prosody_research import code_time as C
from eval.experiments.prosody_research import confirm as F
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import prompt_pilot as PP
from eval.experiments.prosody_research import summary as S
from eval.experiments.prosody_research.measure import Run, bootstrap

CODE_MARGIN = 0.05            # criterion 1 of a slow voice: the share of codes exact no more than this below the current handoff


def kinds_of(run) -> dict:
    """Each reply's place in the test: 'alone' (the keep rule changes its plan), 'twin', 'inside', or 'medium'."""
    plan_of, keep_of = {}, {}
    for r in run.requests.values():
        n = len(r["segments"]) if r.get("segments") else 1
        if r["arm"] == "Kj":
            keep_of[r["case"]] = n
        elif r["arm"] in D.CARRIED.values():
            plan_of[r["case"]] = n
    out = {}
    for cid, case in run.cases.items():
        if case["kind"] != "fact":
            out[cid] = "medium"
        elif keep_of[cid] < plan_of[cid]:
            out[cid] = "alone"
        else:
            out[cid] = "twin" if cid.endswith("n") else "inside"
    return out


def load(out) -> dict:
    run = Run(out)
    clips, asr, bounds, _ = S.load(out)
    voices = F.load([out])
    return {"run": run, "kind": kinds_of(run), "codes": C.rows_of(run, Path(out).parent.name), "voices": voices, "clips": clips, "asr": asr, "bounds": bounds,
                "lang": next(iter(run.cases.values()))["pair"][:2]}


def exact(codes, voice, arm, kind, cases=None) -> tuple[int, int]:
    rs = [r for r in codes if r["voice"] == voice and r["arm"] == arm and cases[r["case"]] == kind]
    return sum(r["split"] for r in rs), len(rs)


def paired_share(codes, cases, arm, base, kind="alone") -> dict:
    """Per reply of ``kind``: share of its codes exact under ``arm`` minus under ``base``, over every voice and seed
    that has both; then a bootstrap over replies."""
    by = {}
    for r in codes:
        if cases[r["case"]] == kind and r["arm"] in (arm, base):
            by.setdefault(r["case"], {}).setdefault((r["voice"], r["rep"], r["chars"]), {})[r["arm"]] = r["split"]
    diffs = []
    for case in sorted(by):
        pairs = [v for v in by[case].values() if arm in v and base in v]
        if pairs:
            diffs.append(statistics.fmean(v[arm] for v in pairs) - statistics.fmean(v[base] for v in pairs))
    return bootstrap(diffs, f"codes|{arm}|{base}|{kind}")


def with_shared(run, codes) -> list[dict]:
    """A request that is another request's clip (the keep rule changing nothing) takes that clip's reading."""
    by = {(r["id"], r["chars"]): r for r in codes}
    out = list(codes)
    for rid, req in run.requests.items():
        src = req.get("same_as")
        if not src:
            continue
        for (i, chars), r in list(by.items()):
            if i == src:
                out.append(dict(r, id=rid, arm=req["arm"]))
    return out


def keep_rule(d) -> tuple[bool, list[str]]:
    """Rule K for one language: (holds, lines of the report)."""
    lang, plan, cases, codes, voices = d["lang"], D.CARRIED[d["lang"]], d["kind"], d["codes"], d["voices"]
    k1 = paired_share(codes, cases, "Kj", plan)
    lines = [f"**{lang}: the keep rule (Kj) against the carried plan ({plan}), prompt as served**", "",
             (f"K1. Share of the codes that would stand alone spelled exactly, Kj − {plan}, over replies: {F.interval(k1)}: "
             f"{F.yes(bool(k1.get('n')) and k1['lo'] > 0)}"), "",
             (f"| voice | codes that would stand alone: {plan} → Kj | their twins with nothing doubled | doubled inside a long phrase | in the 15–25 s messages | "
             f"K2 facts heard, single / 15–25 s: Kj against {plan} | unmarked pauses per reply, Kj − {plan} (reported) | marks with a pause: {plan} → Kj (reported) |"),
             "|---|---|---|---|---|---|---|---|"]
    ok = bool(k1.get("n")) and k1["lo"] > 0
    for voice in sorted(voices, key=lambda v: (PP.is_control(v), v)):
        v = voices[voice]
        cell = lambda kind, voice=voice: "{}/{} → {}/{}".format(*exact(codes, voice, plan, kind, cases), *exact(codes, voice, "Kj", kind, cases))
        xs, n = F.facts(v["asr"], "Kj", F.SINGLE)
        bs, _ = F.facts(v["asr"], plan, F.SINGLE)
        xm, nm = F.facts(v["asr"], "Kj", ("medium",))
        bm, _ = F.facts(v["asr"], plan, ("medium",))
        c = v["pooled"].get(f"Kj - {plan}", {})
        unmarked = c.get("unmarked_pauses") or {}
        k2 = xs >= bs - 2 and xm >= bm - 1
        ok = ok and k2
        a, b = (S.arm_row(d["clips"], d["asr"], d["bounds"], voice, arm, F.SINGLE) for arm in (plan, "Kj"))
        lines.append(f"| {voice} | {cell('alone')} | {cell('twin')} | {cell('inside')} | {cell('medium')} | {xs} / {bs} of {n}; {xm} / {bm} of {nm}: {F.yes(k2)} | "
                     f"{F.interval(unmarked)} | {S.cell(*a['marked'])} → {S.cell(*b['marked'])} |")
    lines += ["", f"**Keep rule, {lang}: {'holds' if ok else 'does not hold'}**", ""]
    return ok, lines


def slow_voice(v, rows, codes, cases, voice, arm) -> dict:
    """The fourth pilot's three criteria for one slow voice and one arm against the current handoff, with the code
    clause in proportion (no more than ``CODE_MARGIN`` of the codes fewer than A)."""
    c = v["pooled"].get(f"{arm} - A", {})
    xs, n = F.facts(v["asr"], arm, F.SINGLE)
    as_, _ = F.facts(v["asr"], "A", F.SINGLE)
    xm, nm = F.facts(v["asr"], arm, ("medium",))
    am, _ = F.facts(v["asr"], "A", ("medium",))
    mine = [r["split"] for r in codes if r["voice"] == voice and r["arm"] == arm]
    base = [r["split"] for r in codes if r["voice"] == voice and r["arm"] == "A"]
    unmarked, inside = c.get("unmarked_pauses") or {}, c.get("inside_group_pauses") or {}
    a, b = rows[arm]["inside"], rows["A"]["inside"]
    return {"1 facts and codes": (xs >= as_ - 2 and xm >= am - 1 and sum(mine) >= sum(base) - CODE_MARGIN * len(base),
                                  f"single {xs} against {as_} of {n}; 15–25 s {xm} against {am} of {nm}; codes {sum(mine)} against {sum(base)} of {len(base)}"),
            "2 unmarked pauses": (bool(unmarked.get("n")) and unmarked["hi"] < 0, F.interval(unmarked)),
            "3 pauses inside a fact": (PP.share(a) <= PP.share(b) + 1e-12, f"{a[0]}/{a[1]} against {b[0]}/{b[1]} places; per reply {F.interval(inside)}"),
            "fall": unmarked.get("mean")}


def slow_prompts(d) -> tuple[dict, list[str]]:
    lang, cases, codes, voices = d["lang"], d["kind"], d["codes"], d["voices"]
    lines = [f"**{lang}: slow voices, prompt with its pauses cut short, against the current handoff**", "",
             "| voice | arm | 1 facts and codes | 2 unmarked pauses per reply, arm − A | 3 pauses inside a fact |", "|---|---|---|---|---|"]
    held = {}
    for voice in sorted(v for v in voices if not PP.is_control(v)):
        rows = {arm: S.arm_row(d["clips"], d["asr"], d["bounds"], voice, arm, F.SINGLE) for arm in ("A", "Kt", "St", D.CARRIED[lang][0] + "t")}
        for arm in (D.CARRIED[lang][0] + "t", "Kt", "St"):
            j = slow_voice(voices[voice], rows, codes, cases, voice, arm)
            held.setdefault(arm, []).append((PP.holds(j), j["fall"]))
            lines.append(f"| {voice} | {arm} | " + " | ".join(f"{j[k][1]}: {F.yes(j[k][0])}" for k in j if k != "fall") + " |")
    verdict = {arm: sum(ok for ok, _ in v) for arm, v in held.items()}
    lines += ["", "Slow voices where 1–3 hold: " + ", ".join(f"{arm} {n} of {len(held[arm])}" for arm, n in verdict.items()), ""]
    return verdict, lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    a = p.parse_args()
    text, kept, slow = ["# The code test", ""], {}, {}
    for out in a.outs:
        d = load(out)
        d["codes"] = with_shared(d["run"], d["codes"])
        text.append(f"Run {out.parent.name} ({d['run'].bind.get('job_id')}): {sum(k == 'alone' for k in d['kind'].values())} replies whose doubled code would "
                    f"stand alone, {sum(k == 'twin' for k in d['kind'].values())} twins, {sum(k == 'inside' for k in d['kind'].values())} with the code inside "
                    f"a long phrase, {sum(k == 'medium' for k in d['kind'].values())} messages of 15–25 s.")
        text.append("")
        kept[d["lang"]], lines = keep_rule(d)
        text += lines
        slow[d["lang"]], lines = slow_prompts(d)
        text += lines
        arms = ["A", D.CARRIED[d["lang"]], "Kj", D.CARRIED[d["lang"]][0] + "t", "Kt", "St"]
        text += [f"**{d['lang']}: every arm, voice by voice**", "", F.overview([out], arms)]
    text += ["**Verdicts**", "", "Keep rule: " + ", ".join(f"{lang} {'holds' if ok else 'does not hold'}" for lang, ok in kept.items()) + ".",
             "Slow prompts (two of three voices in each language): " + ", ".join(
                 f"{arm} {'holds' if all(v.get(arm, 0) >= 2 for v in slow.values()) else 'does not hold'}" for arm in ("Kt", "St")) + "."]
    print("\n".join(text))


if __name__ == "__main__":
    main()
