"""Every spelled code in every finished clip: the time the generator gave it against whether it was heard (fifth stage).

    python -m eval.experiments.prosody_research.code_time outputs/prosody_research [--write codes.csv]

No audio is made here. One row per (clip, code): where the code was generated (the whole reply, or one phrase of a
plan), the seconds that unit got, the code's share of the unit's text weight under the generator's own rule, hence the
seconds the rule implies for each symbol of the code; and what the recogniser wrote, read three ways:

    declared   the reading every written rule used: each letter or digit name a word of its own
    split      names the recogniser wrote together count too (``டிஎன்`` is T N)
    judged     the benchmark judge's verdict on the fact, which reads the digits

Exploratory: these are replies and voices everything else was built and tested on. The tables say where codes are
lost; they cannot confirm a remedy.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import statistics
from pathlib import Path

from frontend.handoff import backend as B

from eval.experiments.prosody_research import secondary as S
from eval.experiments.prosody_research import transcript as T
from eval.experiments.prosody_research.measure import (
    LOW_CONFIDENCE,
    Run,
    join_boundaries,
)

FRAME_RATE = 25.0
BINS = (0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.65, 9.0)       # seconds the rule implies per code symbol
SYMBOL = {name: sym for sym, names in T.DIGITS.items() for name in names}


def spelled(words) -> str:
    """The symbols a run of spoken words spells: digit names as digits, letters as themselves."""
    return "".join(SYMBOL.get(w.lower(), w.lower()) for w in words)


def code_groups(case, facts) -> list[dict]:
    """The protected groups of a case that spell one of its code facts: [{chars, tokens (word positions), commas}]."""
    out = []
    for f in facts:
        if f["cls"] not in S.CODES:
            continue
        chars = f["value"]["chars"].lower()
        groups = sorted(case["groups"], key=lambda g: g["tokens"][0])
        found = None
        for i in range(len(groups)):                                # the reader may write one code as two or three groups in a row
            tokens = []
            for g in groups[i:]:
                if tokens and g["tokens"][0] != tokens[-1] + 1:
                    break
                tokens = tokens + g["tokens"]
                if spelled(case["words"][t] for t in tokens) == chars:
                    found = tokens
                    break
            if found:
                break
        if found:
            inside = [b for b in case["boundaries"] if found[0] <= b["left"] and b["right"] <= found[-1]]
            out.append({"fact": f, "chars": chars, "tokens": found, "commas": sum(b["mark"] != "none" for b in inside)})
    return out


def unit_of(run, rid, case, tokens) -> dict | None:
    """The generator call a code was spoken in: {frames, first word, last word, pieces in the clip, phrase plan?}.
    A one-call clip is one unit (its own chunker's pieces are added up); in a plan the phrase that holds the code."""
    row = run.tts.get(rid)
    if not row:
        return None
    pieces = row.get("pieces") or []
    if not row.get("segmented") or len(pieces) < 2:
        return {"frames": row["frames"], "first": 0, "last": len(case["words"]) - 1, "pieces": max(1, len(pieces)), "plan": False}
    ends = join_boundaries(case["words"], pieces) + [len(case["words"]) - 1]
    start = 0
    for piece, end in zip(pieces, ends):
        if start <= tokens[0] and tokens[-1] <= end:
            return {"frames": piece["frames"], "first": start, "last": end, "pieces": len(pieces), "plan": True}
        start = end + 1
    return None                                                     # a code is never cut, so this is a malformed record


def weight_of(case, first, last) -> float:
    """Text weight of words ``first..last`` as the handoff writes them: letters, a space between words, half a unit
    for a mark the text keeps between two of them."""
    total = sum(B.text_weight(w) for w in case["words"][first:last + 1]) + B.WEIGHT["space"] * (last - first)
    marks = sum(1 for b in case["boundaries"] if first <= b["left"] and b["right"] <= last and b["mark"] != "none")
    return total + B.WEIGHT["punctuation"] * marks


def rows_of(run, name) -> list[dict]:
    from eval.runner.score import Judge
    judge, out = Judge(), []
    for rid, req in run.requests.items():
        src = run.source(rid)
        if req["kind"] != "reply" or req.get("same_as") or src not in run.asr:
            continue
        case, heard = run.cases[req["case"]], run.asr[src]["text"]
        for g in code_groups(case, S.facts_of(run, req["case"])):
            unit = unit_of(run, rid, case, g["tokens"])
            if unit is None:
                continue
            ending = S.ending_on_code(case, g["chars"])
            declared = T.code_heard(g["chars"], heard, ending=ending)
            split = T.code_heard(g["chars"], heard, ending=ending, split=True)
            seconds = unit["frames"] / FRAME_RATE
            unit_weight = weight_of(case, unit["first"], unit["last"])
            code_weight = weight_of(case, g["tokens"][0], g["tokens"][-1])
            unit_syllables = sum(case["syllables"][unit["first"]:unit["last"] + 1])
            code_syllables = sum(case["syllables"][i] for i in g["tokens"])
            times = (run.align.get(src, {}).get("dual") or {}).get("times") or []
            conf = (run.align.get(src, {}).get("dual") or {}).get("confidence") or []
            sure = bool(times) and all(times[i] is not None and conf[i] >= LOW_CONFIDENCE for i in g["tokens"])
            out.append({
                "run": name, "id": rid, "voice": req["voice"], "lang": case["pair"][:2], "arm": req["arm"], "case": req["case"], "kind": case["kind"], "rep": req["rep"],
                "prompt_edit": req.get("prompt_edit") or "", "chars": g["chars"], "symbols": len(g["chars"]), "letters": sum(c.isalpha() for c in g["chars"]),
                "doubled": sum(a == b for a, b in zip(g["chars"], g["chars"][1:])), "commas": g["commas"], "plan": unit["plan"], "pieces": unit["pieces"],
                "unit_seconds": round(seconds, 3), "unit_syllables": unit_syllables, "unit_rate": round(unit_syllables / seconds, 3),
                "code_share": round(code_weight / unit_weight, 4), "code_syllable_share": round(code_syllables / unit_syllables, 4),
                "implied_s_per_symbol": round(seconds * code_weight / unit_weight / len(g["chars"]), 4),
                "declared": declared["exact"], "split": declared["exact"] or split["exact"],
                "distance": min(declared["distance"], split["distance"]), "heard": split["heard"] if split["distance"] <= declared["distance"] else declared["heard"],
                "judged": bool(judge.heard(g["fact"], heard) or judge.value(g["fact"], heard, digits=True)),
                "spoken_s_per_symbol": round((times[g["tokens"][-1]][1] - times[g["tokens"][0]][0]) / len(g["chars"]), 4) if sure else ""})
    return out


def load(root) -> list[dict]:
    rows = []
    for asr in sorted(Path(root).glob("runs/*/out/asr.jsonl")):
        rows += rows_of(Run(asr.parent), asr.parent.parent.name)
    return rows


def share(rows, key="split") -> str:
    return f"{sum(r[key] for r in rows)}/{len(rows)} = {sum(r[key] for r in rows) / len(rows):.2f}" if rows else "–"


def by_time(rows, lang, title) -> str:
    lines = [f"**{title}**", "", "| seconds the rule implies per symbol | codes | exact, names written together counted | exact as declared | judge hears the fact |",
             "|---|---:|---:|---:|---:|"]
    for lo, hi in itertools.pairwise(BINS):
        rs = [r for r in rows if r["lang"] == lang and lo <= r["implied_s_per_symbol"] < hi]
        if rs:
            lines.append(f"| {lo:.2f}–{hi:.2f} | {len(rs)} | {share(rs)} | {share(rs, 'declared')} | {share(rs, 'judged')} |")
    return "\n".join(lines) + "\n"


def by_code(rows) -> str:
    lines = ["| language | code | letters | doubled | commas inside | clips | exact (split) | as declared | judged | commonest miss |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for lang, chars in sorted({(r["lang"], r["chars"]) for r in rows}):
        rs = [r for r in rows if (r["lang"], r["chars"]) == (lang, chars)]
        miss = {}
        for r in rs:
            if not r["split"]:
                miss[r["heard"]] = miss.get(r["heard"], 0) + 1
        top = max(miss, key=miss.get) if miss else ""
        lines.append(f"| {lang} | `{chars}` | {rs[0]['letters']} | {rs[0]['doubled']} | {rs[0]['commas']} | {len(rs)} | {share(rs)} | {share(rs, 'declared')} | "
                     f"{share(rs, 'judged')} | {'`' + top + '` × ' + str(miss[top]) if top else ''} |")
    return "\n".join(lines) + "\n"


def by_shape(rows) -> str:
    """One call against a phrase of a plan, and a doubled symbol against none, at like implied time."""
    lines = ["| language | where the code was spoken | doubled symbol | implied s per symbol (median) | codes | exact (split) |", "|---|---|---|---:|---:|---:|"]
    for lang in sorted({r["lang"] for r in rows}):
        for plan in (False, True):
            for doubled in (False, True):
                rs = [r for r in rows if r["lang"] == lang and r["plan"] == plan and bool(r["doubled"]) == doubled]
                if rs:
                    lines.append(f"| {lang} | {'a phrase of a plan' if plan else 'the whole reply in one call'} | {'yes' if doubled else 'no'} | "
                                 f"{statistics.median(r['implied_s_per_symbol'] for r in rs):.2f} | {len(rs)} | {share(rs)} |")
    return "\n".join(lines) + "\n"


def spoken(rows) -> str:
    lines = ["| language | codes heard exactly and confidently aligned | seconds per symbol as spoken: 10th percentile | median | 90th |", "|---|---:|---:|---:|---:|"]
    for lang in sorted({r["lang"] for r in rows}):
        xs = sorted(r["spoken_s_per_symbol"] for r in rows if r["lang"] == lang and r["split"] and r["spoken_s_per_symbol"] != "")
        if xs:
            q = lambda p, xs=xs: xs[min(len(xs) - 1, int(p * len(xs)))]
            lines.append(f"| {lang} | {len(xs)} | {q(0.10):.2f} | {q(0.50):.2f} | {q(0.90):.2f} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, help="the study's output root (holds runs/)")
    p.add_argument("--write", type=Path, help="also write one row per (clip, code) to this CSV")
    p.add_argument("--without", nargs="*", default=["hb770319"], help="codes left out of the time tables (a letter the recogniser misnames in every arm)")
    a = p.parse_args()
    rows = load(a.root)
    if a.write:
        with open(a.write, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    kept = [r for r in rows if r["chars"] not in a.without]
    text = [f"# Spelled codes in {len({r['run'] for r in rows})} runs: {len(rows)} (clip, code) pairs", "",
            f"Exact as declared {share(rows, 'declared')}; with names written together counted {share(rows)}; judge hears the fact {share(rows, 'judged')}.", "",
            "**Code by code**", "", by_code(rows)]
    for lang in sorted({r["lang"] for r in kept}):
        text.append(by_time(kept, lang, f"{lang}: by the seconds the generator's rule implies per symbol (without {', '.join(a.without)})"))
    text += ["**Where the code was spoken, and a doubled symbol**", "", by_shape(kept), "**As spoken**", "", spoken(kept)]
    print("\n".join(text))


if __name__ == "__main__":
    main()
