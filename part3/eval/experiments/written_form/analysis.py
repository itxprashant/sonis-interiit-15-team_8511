"""Descriptive analyses of E1 (no rule is applied here; README rules are in score.py).

    python -m eval.experiments.written_form.analysis e1 --runs wf_e1_a wf_e1_b wf_e1_c

- per pair and voice: W, G, E, seconds per arm (does the effect hold in every voice?)
- how Whisper writes a recovered English word (Latin letters vs native script) per arm
- the word types with the largest and smallest N - L effect (Part 2 voices pooled), with MMS's greedy native string
- duration: N - L seconds per reply, and whether the W gain tracks the added time
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict

import numpy as np

from eval.experiments.written_form.score import HERE, PART2_VOICES, load, mean

NATIVE = re.compile(r"[ऀ-ॿ஀-௿]")


def e1(a):
    clips = load(a.runs, HERE / "inputs" / "arms_e1.jsonl")
    ok = [c for c in clips if not c["failed"] and c.get("W")]
    print("clips", len(clips), "scored", len(ok), "failed", sum(c["failed"] for c in clips))
    for pair in ("hi-en", "ta-en"):
        print(f"\n== {pair}: per voice (W recovered, G native GOP, E English GOP, s seconds)")
        for voice in sorted({c["voice"] for c in ok}):
            line = []
            for arm in ("L", "N", "X"):
                cs = [c for c in ok if c["pair"] == pair and c["voice"] == voice and c["arm"] == arm]
                if cs:
                    line.append(f"{arm}: W {mean([mean([float(x) for x in c['W']]) for c in cs]):.3f} "
                                f"G {mean([mean(c.get('G') or []) for c in cs]):.2f} E {mean([mean(c.get('E') or []) for c in cs]):.2f} "
                                f"s {mean([c['seconds'] for c in cs]):.1f}")
            print(f"  {voice:18s}", " | ".join(line))
        # duration vs gain, per reply (Part 2 voices)
        cell = defaultdict(list)
        for c in ok:
            if c["pair"] == pair and c["voice"] in PART2_VOICES:
                cell[(c["reply"], c["arm"])].append(c)
        dW, dS = [], []
        for (r, arm), v in cell.items():
            if arm == "N" and (r, "L") in cell:
                dW.append(mean([mean([float(x) for x in c["W"]]) for c in v]) - mean([mean([float(x) for x in c["W"]]) for c in cell[(r, "L")]]))
                dS.append(mean([c["seconds"] for c in v]) - mean([c["seconds"] for c in cell[(r, "L")]]))
        if dW:
            print(f"  N-L per reply: dW {np.mean(dW):+.3f}, dSeconds {np.mean(dS):+.2f}, corr(dW, dS) {np.corrcoef(dW, dS)[0, 1]:+.2f}")
        # per type
        typ = defaultdict(lambda: defaultdict(list))
        heard = defaultdict(lambda: defaultdict(list))
        for (_r, arm), v in cell.items():
            for c in v:
                for i, k in enumerate(c["keys"]):
                    typ[k][arm].append(float(c["W"][i]))
                    if c.get("heard"):
                        heard[k][arm].append(c["heard"][i])
        rows = [(k, mean(v["N"]) - mean(v["L"]), len(v["L"]), mean(v["L"]), mean(v["N"])) for k, v in typ.items() if v["N"] and v["L"] and len(v["L"]) >= 6]
        rows.sort(key=lambda x: x[1])
        print("  types where Latin is heard better (N-L, n clips, W_L, W_N):")
        for k, d, n, wl, wn in rows[:12]:
            print(f"    {k:14s} {d:+.2f} n={n:3d} L {wl:.2f} N {wn:.2f}  MMS heard L: {heard[k]['L'][:2]} N: {heard[k]['N'][:2]}")
        print("  types where native is heard better:")
        for k, d, n, wl, wn in rows[-12:]:
            print(f"    {k:14s} {d:+.2f} n={n:3d} L {wl:.2f} N {wn:.2f}  MMS heard L: {heard[k]['L'][:2]} N: {heard[k]['N'][:2]}")
    # how Whisper writes English words it heard, per arm
    print("\n== Whisper's script for target words it recovered")
    from eval.experiments.written_form.score import PUNCT
    for pair in ("hi-en", "ta-en"):
        for arm in ("L", "N"):
            lat = nat = 0
            for c in ok:
                if c["pair"] != pair or c["arm"] != arm or c["voice"] not in PART2_VOICES:
                    continue
                toks = [PUNCT.sub("", t) for t in c["whisper"].split()]
                lat += sum(1 for t in toks if re.fullmatch(r"[A-Za-z]+", t or "") and t.lower() in set(c["keys"]))
                nat += sum(1 for t in toks if NATIVE.search(t or ""))
            print(f"  {pair} {arm}: Latin tokens equal to a target word {lat}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("e1")
    e.add_argument("--runs", nargs="+", required=True)
    a = p.parse_args(argv)
    {"e1": e1}[a.cmd](a)


if __name__ == "__main__":
    main()
