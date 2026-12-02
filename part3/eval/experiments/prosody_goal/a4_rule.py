"""The A4 router rule (README "A4. Router"), applied mechanically to measured ``a4_<lang>_v1`` runs and ``a4_features.json``.

    python -m eval.experiments.prosody_goal.a4_rule --run hi=<out> --run ta=<out> --features a4_features.json [--out a4_result.json] [--md a4_report.md]

``<out>`` is a run's ``out`` folder after ``prosody_research.measure`` (``requests.jsonl``, ``measures/{clips,boundaries,asr}.csv``); arms F (the fast path:
the study's carried phrase plan) and S (the slow path: the study's HtW331).

Label of a voice (README): per reply the score of a path is (share of the reply's facts heard) - (unplanned pauses of the reply) / 10; a reply with no
fact scores the second term only (the first cancels in the pair). Slow - fast, paired over replies (one seed), 95% bootstrap over replies (``measure.bootstrap``,
10,000 resamples, seed 4). Label "slow" when the lower bound > 0, "fast" when the upper bound < 0, else "either" (not scored anywhere below).
Unplanned pause = ``p6_rule``'s: >= 150 ms at an unmarked, confidently aligned boundary that is no planned cut of the arm's own plan.

Threshold, per language, on the development voices (Part 2 speaker, the study's development slow voice, the FLEURS control): the feature and threshold that
make the most development voices correct (a voice labelled "slow" is correct when the router says slow, "fast" likewise; "either" is not scored). A feature
is "slow" on its slow side (``delivery.ROUTER_FEATURES``: seconds per unit of weight and pause share high, articulation rate low); the threshold is
a midpoint between two development values, or, for a constant router, one step beyond the extreme value. Ties: the simpler feature (seconds per unit
of weight, then pause share, then articulation rate), then the threshold with the widest gap to its nearest development value, then the lower one.

Test, per language, on the held-out voices (the study's three held-out slow voices + the router pool): the router is right on all but at most one labelled
voice AND on more voices than the better constant router (always fast / always slow). Fewer than 3 slow-labelled held-out voices: "not testable".
Passing languages are the ones the router may be wired in for (``delivery.ROUTER_RULE``, off by default).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from frontend.handoff.delivery import ROUTER_FEATURES

from eval.experiments.prosody_goal import p6_rule as R
from eval.experiments.prosody_research import measure as M

FEATURES = tuple(ROUTER_FEATURES)                       # in order of simplicity
MIN_SLOW_HELD_OUT = 3
MAX_WRONG = 1
FAST, SLOW, EITHER = "fast", "slow", "either"
UNPLANNED_WEIGHT = 0.1


# ------------------------------------------------------------------------------------------------------------- labels
def reply_diffs(t: dict, voice: str, slow_arm: str = "S", fast_arm: str = "F") -> dict[str, float]:
    """{case: slow - fast score} (seeds averaged within a reply; replies whose two arms are one clip left out)."""
    unplanned = R.paired(t, slow_arm, fast_arm, voice, "unplanned")
    facts = R.paired(t, slow_arm, fast_arm, voice, "facts")
    return {c: facts.get(c, 0.0) - UNPLANNED_WEIGHT * unplanned.get(c, 0.0) for c in sorted(set(unplanned) | set(facts))}


def label_of(summary: dict) -> str:
    if not summary.get("n"):
        return EITHER
    return SLOW if summary["lo"] > 0 else FAST if summary["hi"] < 0 else EITHER


def labels(run: R.Run, lang: str, voices: list[str] | None = None) -> dict[str, dict]:
    """{voice: {label, summary (bootstrap of slow - fast), facts / unplanned means per arm}} for every voice that has both arms in the run."""
    t = R.tables(run)
    have = sorted({v for a, v in t if a == "S"} & {v for a, v in t if a == "F"})
    out = {}
    for v in have if voices is None else [x for x in voices if x in have]:
        s = M.bootstrap(list(reply_diffs(t, v).values()), f"a4|{lang}|{v}")
        arms = {a: {"facts": R.arm_means(t, a, v, "facts"), "unplanned": R.arm_means(t, a, v, "unplanned"), "gen_s": R.arm_means(t, a, v, "gen_s")} for a in ("F", "S")}
        out[v] = {"label": label_of(s), "summary": s, "arms": arms}
    return out


# ----------------------------------------------------------------------------------------------------------- threshold
def says_slow(value: float, feature: str, threshold: float) -> bool:
    return ROUTER_FEATURES[feature] * (value - threshold) >= 0


def says(features: dict, feature: str, threshold: float) -> str:
    return SLOW if says_slow(features[feature], feature, threshold) else FAST


def candidates(values: list[float], feature: str) -> list[tuple[float, float]]:
    """[(threshold, gap to the nearest development value)]: midpoints, and one step beyond each end for the constant routers."""
    vs = sorted(set(values))
    if not vs:
        return []
    pad = max((vs[-1] - vs[0]) * 0.1, abs(vs[0]) * 0.01, 1e-6)
    out = [((a + b) / 2, (b - a) / 2) for a, b in itertools.pairwise(vs)]
    # beyond the low end: slow side up (sign +1) -> everything slow; slow side down (sign -1) -> everything fast; the high end is the other constant
    out += [(vs[0] - pad, pad), (vs[-1] + pad, pad)]
    return out


def choose(dev: dict[str, dict]) -> dict | None:
    """``dev`` {voice: {"features": {...}, "label": ...}}; the feature and threshold with the most correct labelled development voices, or None when
    no development voice is labelled. Returns {feature, threshold, correct, labelled, constant}."""
    scored = {v: d for v, d in dev.items() if d["label"] in (SLOW, FAST)}
    if not scored:
        return None
    best = None
    for rank, feature in enumerate(FEATURES):
        for threshold, gap in candidates([d["features"][feature] for d in scored.values()], feature):
            correct = sum(says(d["features"], feature, threshold) == d["label"] for d in scored.values())
            key = (-correct, rank, -gap, threshold)
            if best is None or key < best[0]:
                best = (key, {"feature": feature, "threshold": round(threshold, 6), "correct": correct, "labelled": len(scored)})
    rule = best[1]
    sides = {says(d["features"], rule["feature"], rule["threshold"]) for d in scored.values()}
    rule["constant"] = len(sides) == 1
    return rule


# --------------------------------------------------------------------------------------------------------------- test
def evaluate(rule: dict, held: dict[str, dict]) -> dict:
    """The held-out test of one language: {slow_labelled, fast_labelled, either, correct, wrong, constants, verdict, reason, per_voice}."""
    lab = {v: d for v, d in held.items() if d["label"] in (SLOW, FAST)}
    n_slow = sum(d["label"] == SLOW for d in lab.values())
    n_fast = len(lab) - n_slow
    per_voice = {v: {"label": d["label"], "router": says(d["features"], rule["feature"], rule["threshold"])} for v, d in lab.items()}
    correct = sum(p["label"] == p["router"] for p in per_voice.values())
    wrong = len(lab) - correct
    constant = {"always_fast": n_fast, "always_slow": n_slow}
    better = max(constant.values())
    res = {"slow_labelled": n_slow, "fast_labelled": n_fast, "either": sum(d["label"] == EITHER for d in held.values()), "labelled": len(lab),
               "correct": correct, "wrong": wrong, "constants": constant, "better_constant": better, "per_voice": per_voice}
    if n_slow < MIN_SLOW_HELD_OUT:
        res.update(verdict="NOT TESTABLE", reason=f"{n_slow} slow-labelled held-out voices (< {MIN_SLOW_HELD_OUT})")
    elif wrong <= MAX_WRONG and correct > better:
        res.update(verdict="PASS", reason=f"right on {correct} of {len(lab)} labelled voices (wrong {wrong} <= {MAX_WRONG}); better constant {better}")
    else:
        why = []
        if wrong > MAX_WRONG:
            why.append(f"wrong on {wrong} labelled voices (> {MAX_WRONG})")
        if correct <= better:
            why.append(f"right on {correct}, not more than the better constant router ({better})")
        res.update(verdict="FAIL", reason="; ".join(why))
    return res


def decide(lang: str, lab: dict[str, dict], feats: dict[str, dict]) -> dict:
    """One language: labels + features -> threshold on development voices -> held-out verdict."""
    rows = {v: {"label": lab[v]["label"], "features": feats[v], "set": feats[v]["set"]} for v in feats if v in lab}
    dev = {v: r for v, r in rows.items() if r["set"] == "dev"}
    held = {v: r for v, r in rows.items() if r["set"] == "held_out"}
    out = {"lang": lang, "dev_voices": sorted(dev), "held_out_voices": sorted(held), "missing": sorted(set(feats) - set(rows)),
               "labels": {v: dict(set=r["set"], label=r["label"], **{k: lab[v]["summary"].get(k) for k in ("n", "mean", "lo", "hi")}) for v, r in rows.items()}}
    rule = choose(dev)
    out["rule"] = rule
    if rule is None:
        out.update(verdict="NO RULE", reason="no development voice has a slow or fast label (all \"either\")")
        return out
    out["held_out"] = evaluate(rule, held)
    out.update(verdict=out["held_out"]["verdict"], reason=out["held_out"]["reason"])
    return out


def verdict_lines(res: dict) -> list[str]:
    lines = []
    for lang, r in sorted(res.items()):
        rule = r.get("rule")
        rule_text = "no rule" if not rule else (f"{rule['feature']} {'>=' if ROUTER_FEATURES[rule['feature']] > 0 else '<='} {rule['threshold']:g}"
                                                 f" (dev correct {rule['correct']}/{rule['labelled']}{', a constant router' if rule['constant'] else ''})")
        lines.append(f"A4 {lang}: {r['verdict']}: {rule_text}; {r['reason']}")
    wire = [lang for lang, r in sorted(res.items()) if r["verdict"] == "PASS"]
    lines.append("A4 router: " + (f"PASS in {', '.join(wire)}: wire `delivery.ROUTER_RULE` for these languages (off by default)" if wire
                                  else "no language passes (or is testable): not wired"))
    return lines


def markdown(res: dict) -> str:
    out = ["# A4 router\n"]
    for lang, r in sorted(res.items()):
        out.append(f"## {lang}: {r['verdict']}\n\n{r['reason']}\n")
        out.append("| voice | set | slow - fast score (95% CI) | label | seconds/weight | pause share | articulation | router |\n|---|---|---|---|---|---|---|---|")
        rule = r.get("rule")
        for v, d in sorted(r["labels"].items(), key=lambda kv: (kv[1]["set"], kv[0])):
            f = r["features"][v]
            ci = "n=0" if not d.get("n") else f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] (n={d['n']})"
            router = "-" if not rule else says(f, rule["feature"], rule["threshold"])
            out.append(f"| {v} | {d['set']} | {ci} | {d['label']} | {f['seconds_per_weight']:.4f} | {f['pause_share']:.3f} | {f['articulation_rate']:.2f} | {router} |")
        out.append("")
    out.append("```\n" + "\n".join(verdict_lines(res)) + "\n```")
    return "\n".join(out) + "\n"


def run(runs: dict[str, Path], features: dict) -> dict:
    res = {}
    for lang, out in runs.items():
        feats = features[lang]
        lab = labels(R.Run(out), lang, sorted(feats))
        res[lang] = decide(lang, lab, feats)
        res[lang]["features"] = feats
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="<lang>=<run out folder>, once per language")
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--md", type=Path)
    a = p.parse_args()
    runs = {x.split("=", 1)[0]: Path(x.split("=", 1)[1]) for x in a.run}
    res = run(runs, json.loads(a.features.read_text(encoding="utf-8")))
    if a.out:
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if a.md:
        a.md.write_text(markdown(res), encoding="utf-8")
    print("\n".join(verdict_lines(res)))


if __name__ == "__main__":
    main()
