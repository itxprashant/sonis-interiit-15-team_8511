"""Mining of the clips already made: where one call loses words, and where its voice goes (eighth stage: README).

    python -m eval.experiments.prosody_research.one_call_mining outputs/prosody_research position
    python -m eval.experiments.prosody_research.one_call_mining outputs/prosody_research time-shares
    python -m eval.experiments.prosody_research.one_call_mining outputs/prosody_research layers --run prosody_ta_sampler_02 --speaker prosody_spk_06
    python -m eval.experiments.prosody_research.one_call_mining outputs/prosody_research lengths --run prosody_ta_sampler_02 --speaker prosody_spk_06 --arm X41

No audio is made here; exploratory, no rule.

  position     every one-call clip in the Part 2 speaker's voice (prompt as served, no plan, no grid), arm A: where each
               dropped run of native words starts in its reply, and the rate at which native words are dropped by
               third of the reply, inside and outside facts
  time-shares  for fully aligned clips: the share of the speech time taken by the first, middle and last third of the
               words, by arm
  layers       Jensen-Shannon divergence of each arm's token distribution from A's, speech frames, by codebook layer
               (A against A in two halves for the floor); and, per clip, each layer's typicality under A's distribution
               (leave one reply out) against Part 2's speaker measure
  lengths      per reply, the speaker measure of an arm against A's, and its correlation with the number of words
  pitch        per run and voice, every arm's median pitch and pitch range (the run's ``measures/f0.csv``: the replies
               with a written final tone) beside its mean speaker measure; ``--speaker`` may name several runs
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ONE_CALL_ARMS = ("A", "X42", "X41", "X22", "G30")
TIMED_ARMS = ("A", "X42", "X41", "X22", "G30", "Pj", "Fj", "H4")


def norm(word: str) -> str:
    return re.sub(r"[^\w]", "", word)


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def one_call(request) -> bool:
    grid = request.get("grid") or {}
    return not request.get("segments") and (not grid or grid.get("mode") == "whole") and not request.get("prompt_edit")


def dropped_indices(words, dropped: str, loose: bool = False) -> list[tuple[int, int]]:
    """(first, last) word index of every dropped run, located in the reply's words as a whole run; with ``loose``, a
    run not found whole is placed at the first word matching its first word. Runs found neither way are left out."""
    seq, out = [norm(w) for w in words], []
    for run in (dropped.split(" | ") if dropped else []):
        toks = [norm(t) for t in run.split()]
        hit = next((i for i in range(len(seq)) if seq[i:i + len(toks)] == toks), None)
        if hit is None and loose:
            hit = next((i for i, w in enumerate(seq) if w == toks[0]), None)
        if hit is not None:
            out.append((hit, hit + len(toks) - 1))
    return out


def position(root: Path) -> list[str]:
    runs, loose, tot, drop, n_clips = defaultdict(list), defaultdict(list), Counter(), Counter(), Counter()
    for out in sorted(root.glob("runs/*/out")):
        if not (out / "measures/asr.csv").exists():
            continue
        cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
        reqs = {r["id"]: r for r in read_jsonl(out / "requests.jsonl")}
        for a in csv.DictReader(open(out / "measures/asr.csv", encoding="utf-8")):  # noqa: SIM115 - handle lifetime kept as written
            rq = reqs.get(a["id"])
            if (a.get("duplicate") == "True" or a["kind"] not in ("fact", "control", "medium") or not a["voice"].startswith("member_k_pvcmix")
                    or not rq or not one_call(rq) or a["arm"] not in ONE_CALL_ARMS):
                continue
            case = cases[a["case"]]
            words, grp, lang = case["words"], case["group"], case["lang"]
            n_clips[a["arm"]] += 1
            located = dropped_indices(words, a["dropped"])
            runs[a["arm"]] += [first / max(1, len(words) - 1) for first, _ in located]
            loose[a["arm"]] += [first / max(1, len(words) - 1) for first, _ in dropped_indices(words, a["dropped"], loose=True)]
            if a["arm"] != "A" or rq.get("gen") or rq.get("grid"):
                continue
            gone = {i for first, last in located for i in range(first, last + 1)}
            for i in range(len(words)):
                if lang[i] == "en":                                       # the dropped-run reading tracks native words only
                    continue
                key = (a["kind"] == "medium", min(2, int(3 * i / len(words))), grp[i] is not None)
                tot[key] += 1
                drop[key] += i in gone
    lines = ["## Where one call drops its words", "",
             "Runs located whole in the reply; in brackets, with a run not found whole placed by its first word.", "",
             "| arm | clips | dropped runs | per clip | median position | first third | last third |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ONE_CALL_ARMS:
        p, q = runs[arm], loose[arm]
        cell = lambda v, f: f(v) if v else float("nan")
        lines.append(f"| {arm} | {n_clips[arm]} | {len(p)} ({len(q)}) | {len(p) / max(1, n_clips[arm]):.3f} ({len(q) / max(1, n_clips[arm]):.3f}) | "
                     f"{cell(p, statistics.median):.2f} ({cell(q, statistics.median):.2f}) | "
                     f"{sum(x < 1 / 3 for x in p) / max(1, len(p)):.2f} ({sum(x < 1 / 3 for x in q) / max(1, len(q)):.2f}) | "
                     f"{sum(x > 2 / 3 for x in p) / max(1, len(p)):.2f} ({sum(x > 2 / 3 for x in q) / max(1, len(q)):.2f}) |")
    lines += ["", "Current handoff, native words dropped per word, by third of the reply:", "",
              "| replies | words | first third | middle third | last third |", "|---|---|---:|---:|---:|"]
    for medium in (False, True):
        for fact in (True, False):
            lines.append(f"| {'15–25 s messages' if medium else 'single replies'} | {'inside a fact' if fact else 'other'} | "
                         + " | ".join(f"{drop[(medium, b, fact)]}/{tot[(medium, b, fact)]} = {drop[(medium, b, fact)] / max(1, tot[(medium, b, fact)]):.3f}" for b in range(3)) + " |")
    return lines


def time_shares(root: Path, runs=("prosody_ta_sampler_02", "prosody_ta_sampler_02b", "prosody_ta_sampler_01", "prosody_hi_sampler_01",
                                    "prosody_ta_grid_confirm_03")) -> list[str]:
    res = defaultdict(lambda: defaultdict(list))
    for run in runs:
        out = root / "runs" / run / "out"
        if not (out / "align.jsonl").exists():
            continue
        cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
        reqs = {r["id"]: r for r in read_jsonl(out / "requests.jsonl")}
        for al in read_jsonl(out / "align.jsonl"):
            rq = reqs.get(al["id"])
            if not rq or rq["kind"] != "reply" or not rq["voice"].startswith("member_k") or rq.get("same_as") or rq["arm"] not in TIMED_ARMS:
                continue
            times = al["dual"]["times"]
            if any(t is None for t in times) or len(times) < 9:
                continue
            n, t0, t1 = len(times), times[0][0], times[-1][1]
            if t1 <= t0:
                continue
            a, b = times[n // 3][0], times[2 * n // 3][0]
            key = (rq["language"], cases[rq["case"]]["kind"] == "medium")
            res[key][rq["arm"]].append(((a - t0) / (t1 - t0), (b - a) / (t1 - t0), t0))
    lines = ["## Share of the speech time taken by each third of the words (fully aligned clips; even = 0.333)", "",
             "| language | replies | arm | clips | first third | middle third | last third | first word at (s) |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for (lang, medium), arms in sorted(res.items()):
        for arm, v in sorted(arms.items()):
            f, m = statistics.fmean(x[0] for x in v), statistics.fmean(x[1] for x in v)
            lines.append(f"| {lang} | {'15–25 s messages' if medium else 'single replies'} | {arm} | {len(v)} | {f:.3f} | {m:.3f} | {1 - f - m:.3f} | "
                         f"{statistics.fmean(x[2] for x in v):.2f} |")
    return lines


def grids(root: Path, run: str, voice: str, speaker: dict) -> list[dict]:
    import soundfile as sf

    from eval.experiments.prosody_research import infill as G
    out = root / "runs" / run / "out"
    hop = int(json.loads((out / "bind.json").read_text(encoding="utf-8"))["generator"]["hop_length"])
    made = []
    for t in sorted((out / "tok").glob("*.npy")):
        rid = t.stem
        if rid.startswith("cal.") or rid.split(".")[2] != voice:
            continue
        tok = np.load(t).astype(np.int64)
        wave, rate = sf.read(out / "raw" / f"{rid}.flac", dtype="float32")
        speech = ~G.silent_frames(wave, rate, hop)[:tok.shape[1]]
        made.append({"id": rid, "arm": rid.split(".")[1], "case": rid.split(".")[0], "tok": tok[:, :speech.size][:, speech], "s": speaker.get((run, rid))})
    return made


def histogram(tokens) -> np.ndarray:
    h = np.full(1025, 0.5)
    for t in tokens:
        h += np.bincount(t, minlength=1025)[:1025]
    return h / h.sum()


def js(p, q) -> float:
    m = (p + q) / 2
    return float(0.5 * (p * np.log(p / m)).sum() + 0.5 * (q * np.log(q / m)).sum())


def layers(root: Path, run: str, voice: str, speaker: dict, field: str) -> list[str]:
    g = grids(root, run, voice, speaker)
    by = defaultdict(list)
    for x in g:
        by[x["arm"]].append(x)
    A = by["A"]
    lines = [f"## Token distributions by codebook layer, {voice}, run {run}", "",
             "| arm | " + " | ".join(f"layer {L}" for L in range(8)) + " | similarity |", "|---|" + "---:|" * 9]
    floor = [js(histogram([x["tok"][L] for x in A[0::2]]), histogram([x["tok"][L] for x in A[1::2]])) for L in range(8)]
    lines.append("| A against A (two halves) | " + " | ".join(f"{d:.4f}" for d in floor) + " | |")
    for arm in sorted(by):
        if arm == "A":
            continue
        d = [js(histogram([x["tok"][L] for x in A]), histogram([x["tok"][L] for x in by[arm]])) for L in range(8)]
        sims = [x["s"][field] for x in by[arm] if x["s"]]
        lines.append(f"| {arm} | " + " | ".join(f"{v:.4f}" for v in d) + f" | {statistics.fmean(sims) if sims else float('nan'):.3f} |")
    typ = {L: {} for L in range(8)}
    for case in sorted({x["case"] for x in g}):
        ref = [x for x in A if x["case"] != case]
        for L in range(8):
            lp = np.log(histogram([x["tok"][L] for x in ref]))
            for x in g:
                if x["case"] == case:
                    typ[L][x["id"]] = float(lp[x["tok"][L]].mean())
    lines += ["", "| clips | correlation of the speaker measure with each layer's typicality |", "|---|---|"]
    for name, arms in (("X41 only", ("X41",)), ("every arm", tuple(by))):
        cs = [x for x in g if x["arm"] in arms and x["s"]]
        if len(cs) < 3:
            continue
        sims = np.array([x["s"][field] for x in cs])
        lines.append(f"| {name} ({len(cs)}) | " + "  ".join(f"layer {L} {np.corrcoef(sims, [typ[L][x['id']] for x in cs])[0, 1]:+.2f}" for L in range(8)) + " |")
    return lines


def lengths(root: Path, run: str, voice: str, speaker_rows: list[dict], arm: str, field: str) -> list[str]:
    from eval.experiments.prosody_research import cases as C  # noqa: F401 - module or torch import kept as it was (side effects)
    out = root / "runs" / run / "out"
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    by = defaultdict(lambda: defaultdict(list))
    for r in speaker_rows:
        if r["run"] == run and r["voice"] == voice:
            by[r["case"]][r["arm"]].append(r[field])
    rows = []
    for case, arms in by.items():
        if arm in arms and "A" in arms:
            c = cases[case]
            english = sum(1 for l in c["lang"] if l == "en") / len(c["lang"])
            rows.append((statistics.fmean(arms[arm]) - statistics.fmean(arms["A"]), case, len(c["words"]), english))
    rows.sort()
    lines = [f"## The speaker measure under {arm} against A, reply by reply ({voice}, run {run})", "", "| reply | words | English share | {arm} − A |".replace("{arm}", arm), "|---|---:|---:|---:|"]
    lines += [f"| {case} | {w} | {e:.2f} | {d:+.3f} |" for d, case, w, e in rows]
    if len(rows) > 2:
        d, w, e = (np.array([r[i] for r in rows]) for i in (0, 2, 3))
        lines += ["", f"Correlation of the change with the number of words {np.corrcoef(d, w)[0, 1]:+.2f}, with the share of English words {np.corrcoef(d, e)[0, 1]:+.2f}."]
    return lines


def pitch(root: Path, runs: list[str], speaker_rows: list[dict]) -> list[str]:
    """Where the voice goes, in pitch: a push that loses the team speaker's voice widens his pitch range (ninth stage)."""
    sim = {(r["run"], r["id"]): r.get("similarity_enrollment", r.get("similarity")) for r in speaker_rows}
    lines = ["| run | voice | arm | replies | median pitch (Hz) | pitch range (st), mean | speaker measure, mean |", "|---|---|---|---:|---:|---:|---:|"]
    for run in runs:
        path = root / "runs" / run / "out" / "measures" / "f0.csv"
        if not path.exists():
            continue
        by = defaultdict(lambda: ([], [], []))
        for r in csv.DictReader(path.open(encoding="utf-8")):
            if r["median_hz"]:
                hz, st, sp = by[(r["voice"], r["arm"])]
                hz.append(float(r["median_hz"]))
                st.append(float(r["range_st"] or 0.0))
                if sim.get((run, r["id"])) is not None:
                    sp.append(sim[(run, r["id"])])
        for (voice, arm), (hz, st, sp) in sorted(by.items()):
            lines.append(f"| {run} | {voice} | {arm} | {len(hz)} | {statistics.median(hz):.1f} | {statistics.fmean(st):.2f} | "
                         f"{statistics.fmean(sp) if sp else float('nan'):.3f} |")
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("what", choices=("position", "time-shares", "layers", "lengths", "pitch"))
    p.add_argument("--run", nargs="+")
    p.add_argument("--voice", default="member_k_pvcmix_ta")
    p.add_argument("--speaker", help="the run holding speaker.jsonl")
    p.add_argument("--arm", default="X41")
    a = p.parse_args()
    if a.what == "position":
        lines = position(a.root)
    elif a.what == "time-shares":
        lines = time_shares(a.root)
    elif a.what == "pitch":
        rows = [r for run in (a.speaker or "").split(",") if run for r in read_jsonl(a.root / "runs" / run / "out" / "speaker.jsonl")]
        lines = pitch(a.root, a.run, rows)
    else:
        a.run = a.run[0]
        rows = read_jsonl(a.root / "runs" / a.speaker / "out" / "speaker.jsonl")
        field = "similarity_enrollment" if a.voice.startswith("member_k") else "similarity"
        if a.what == "layers":
            lines = layers(a.root, a.run, a.voice, {(r["run"], r["id"]): r for r in rows}, field)
        else:
            lines = lengths(a.root, a.run, a.voice, rows, a.arm, field)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
