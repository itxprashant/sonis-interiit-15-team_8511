"""Where one call reaches each comma, against ways of dividing a grid among its phrases (sixth stage, mining).

    python -m eval.experiments.prosody_research.grid_shares outputs/prosody_research [--fit b c d] [--try a]

No audio is made here. From every finished one-call clip of the Part 2 speaker (arms A and S1, prompt as served, the
generator's own length or a plan's): the time at which the speech passes each cut of the carried plan, by forced
alignment. Against it, where a held silence would be put if the clip's time were divided among the phrases

    rule       by the frames the length rule gives each phrase as a call of its own (what H3 and H4 do)
    weight     by the phrases' text weight under that rule (the rule without its allowance for short texts)
    syllables  by syllables
    classes    by seconds per unit of four kinds of word, fitted on other replies: a native-script syllable, a syllable
               of an English word, a syllable of a number word inside a fact, and a spelled symbol (a letter or digit
               of a code)

and for each way: how far the cut is from the model's own, how often a word would be on the wrong side of it, and how
often it would fall inside a fact. ``--fit`` names the reply sets the class seconds are fitted on (by the second
letter of a reply id: ``b c d`` are the three exposed held-out sets), ``--try`` the sets they are tried on (``a`` /
``i``: the development replies).

Exploratory. The clips were generated with no hold in them, so the model's timing is its own; with a hold in the grid
it moves towards the hold. The tables say which division starts nearest; a pilot says what that buys.
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np
from frontend.handoff import backend as B

from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research.measure import LOW_CONFIDENCE, Run

CLASSES = D.UNIT_CLASSES
ONE_CALL = ("A", "S1")


def units_of(case: dict, first: int, last: int) -> dict:
    """Units of each class in words ``first..last`` of a job's case table (``design.unit_class`` on its columns)."""
    out = dict.fromkeys(CLASSES, 0)
    for i in range(first, last + 1):
        kind = D.unit_class(case["group"][i] is not None, case["typ"][i], case["lang"][i])
        out[kind] += 1 if kind == "spelled" else case["syllables"][i]
    return out


def cuts_of(root, voices=tuple(D.PART2_VOICE.values())) -> list[dict]:  # noqa: B008 - default evaluated once, as before
    """One row per (one-call clip, cut of the carried plan) whose two neighbouring words are confidently aligned."""
    rows = []
    for out in sorted(Path(root).glob("runs/*/out")):
        if not (out / "align.jsonl").exists() or not (out / "bind.json").exists():
            continue
        run = Run(out)
        for rid, req in run.requests.items():
            if (req["kind"] != "reply" or req.get("same_as") or req["arm"] not in ONE_CALL or req["voice"] not in voices or rid not in run.align
                    or any(req.get(k) for k in ("prompt_edit", "match_prompt", "extra_seconds", "speed", "min_seconds", "max_seconds"))):
                continue
            case = run.cases[req["case"]]
            al = run.align[rid]["dual"]
            if case["kind"] not in ("fact", "control", "medium") or any(t is None for t in al["times"]):
                continue
            lang = case["pair"][:2]
            segs = D.carried_plan(C.handoff(next(c for c in C.load(req["cases"]) if c["id"] == req["case"])), lang)
            if len(segs) < 2:
                continue
            times, conf = al["times"], al["confidence"]
            voice = run.bind["voices"][req["voice"]]
            phrases = []
            for k, seg in enumerate(segs):
                a, b = seg["words"]
                until = times[segs[k + 1]["words"][0]][0] if k + 1 < len(segs) else times[b][1]
                phrases.append(dict(units_of(case, a, b), span=until - times[a][0], weight=B.text_weight(seg["text"]),
                                    rule=B.estimate_frames(seg["text"], voice["ref_text"], voice["ref_frames"]), syllables=sum(case["syllables"][a:b + 1])))
            for k in range(len(segs) - 1):
                b = segs[k]["words"][1]
                if min(conf[b], conf[b + 1]) < LOW_CONFIDENCE:
                    continue
                rows.append({"run": out.parent.name, "id": rid, "lang": lang, "case": req["case"], "k": k, "t0": times[0][0], "total": times[-1][1] - times[0][0],
                                 "actual": (times[b][1] + times[b + 1][0]) / 2, "phrases": phrases, "last": b, "group": case["group"],
                                 "mid": [(t[0] + t[1]) / 2 for t in times], "sure": [c is not None and c >= LOW_CONFIDENCE for c in conf]})
    return rows


def set_of(case_id: str) -> str:
    """The reply set of a case by the second letter of its id (``ta05`` a, ``hi05`` i, ``tb01`` b, ``hc09`` c ...)."""
    return case_id[1]


def fit(cuts: list[dict]) -> tuple[dict, int]:
    """Seconds per unit of each class: least squares over the phrases of the clips in ``cuts`` (from a phrase's first
    word to the first word of the next), no constant term. -> ({class: seconds}, clips)."""
    X, y, seen = [], [], set()
    for c in cuts:
        if (c["run"], c["id"]) in seen:
            continue
        seen.add((c["run"], c["id"]))
        for p in c["phrases"]:
            X.append([p[k] for k in CLASSES])
            y.append(p["span"])
    coef, *_ = np.linalg.lstsq(np.array(X, dtype=float), np.array(y, dtype=float), rcond=None)
    return dict(zip(CLASSES, (round(float(x), 4) for x in coef))), len(seen)


def share(c: dict, of) -> float:
    """Share of the clip's time that is over at cut ``c["k"]`` when each phrase gets ``of(phrase)``."""
    got = [max(1e-6, of(p)) for p in c["phrases"]]
    return sum(got[:c["k"] + 1]) / sum(got)


def crossing(c: dict, s: float) -> tuple[int, bool]:
    """(confidently aligned words on the wrong side of a cut at share ``s``, is that cut inside a fact)."""
    t = c["t0"] + s * c["total"]
    early = sum(1 for i in range(c["last"] + 1, len(c["mid"])) if c["sure"][i] and c["mid"][i] < t)
    late = sum(1 for i in range(c["last"] + 1) if c["sure"][i] and c["mid"][i] > t)
    left = max((i for i in range(len(c["mid"])) if c["mid"][i] <= t), default=None)
    right = min((i for i in range(len(c["mid"])) if c["mid"][i] > t), default=None)
    inside = left is not None and right is not None and c["group"][left] is not None and c["group"][left] == c["group"][right]
    return early + late, bool(inside)


def ways(seconds: dict) -> dict:
    return {"rule": lambda p: p["rule"], "weight": lambda p: p["weight"], "syllables": lambda p: p["syllables"],
                "classes": lambda p: sum(p[k] * seconds[k] for k in CLASSES)}


def table(cuts: list[dict], seconds: dict, title: str) -> str:
    lines = [f"**{title}** ({len(cuts)} cuts in {len({(c['run'], c['id']) for c in cuts})} clips of {len({c['case'] for c in cuts})} replies)", "",
             "| the clip's time divided by | cut off the model's own, mean (s) | a word on the wrong side | the cut inside a fact |", "|---|---:|---:|---:|"]
    for name, of in ways(seconds).items():
        err = [abs(c["t0"] + share(c, of) * c["total"] - c["actual"]) for c in cuts]
        hit = [crossing(c, share(c, of)) for c in cuts]
        lines.append(f"| {name} | {statistics.fmean(err):.2f} | {sum(n > 0 for n, _ in hit)}/{len(cuts)} = {sum(n > 0 for n, _ in hit) / len(cuts):.2f} | "
                     f"{sum(i for _, i in hit)}/{len(cuts)} = {sum(i for _, i in hit) / len(cuts):.3f} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, help="the study's output root (holds runs/)")
    p.add_argument("--fit", nargs="+", default=["b", "c", "d"], help="reply sets the class seconds are fitted on")
    p.add_argument("--try", dest="tried", nargs="+", default=["a", "i"], help="reply sets they are tried on")
    a = p.parse_args()
    cuts = cuts_of(a.root)
    text = [f"# Dividing a grid among its phrases: {len(cuts)} cuts in {len({(c['run'], c['id']) for c in cuts})} one-call clips of the Part 2 speaker", ""]
    for lang in sorted({c["lang"] for c in cuts}):
        mine = [c for c in cuts if c["lang"] == lang]
        seconds, clips = fit([c for c in mine if set_of(c["case"]) in a.fit])
        rel = {k: round(v / seconds["native"], 2) for k, v in seconds.items()}
        text += [f"## {lang}", "", (f"Seconds per unit, fitted on {clips} clips of sets {' '.join(a.fit)}: {seconds}; against a native syllable: {rel}. "
                 f"Frozen in `design.CLASS_SECONDS`: {D.CLASS_SECONDS[lang]}."), "",
                 table([c for c in mine if set_of(c["case"]) in a.tried], seconds, f"Tried on sets {' '.join(a.tried)}"),
                 table([c for c in mine if set_of(c["case"]) in a.tried and any(p["spelled"] for p in c["phrases"][c["k"]:c["k"] + 2])], seconds,
                       "Of those, cuts with a spelled code in the phrase before or after")]
    print("\n".join(text))


if __name__ == "__main__":
    main()
