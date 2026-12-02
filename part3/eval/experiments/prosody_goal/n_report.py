"""Report of the next block's probes N1-N4 (README "Next block", Amendment N-1). Exploratory: no gate, no verdict.

    python -m eval.experiments.prosody_goal.n_report <run out> --probe n1|n2|n3|n4 [--speaker speaker.jsonl [--run NAME]] [--out report.md]

Reads a pulled run's job files (``cases.json``, ``requests.jsonl``, ``tts.jsonl``, ``align.jsonl``, ``asr.jsonl``, ``f0.jsonl``, ``wav/``); ``prosody_research.measure``
need not have run. The aligner variant is the study's (``card.chosen_variant``: the run's admitted one, else ``dual/edges/sum``), silences, gaps, ``pause >= 150 ms``,
boundary classes, the confidence rule (both words >= ``measure.LOW_CONFIDENCE``), facts heard (``secondary.asr_rows``, the benchmark's Judge) and the bootstrap
(``measure.bootstrap``: reply as the unit, 10,000 resamples, seed 4) are the study's. A request that is another's clip (``same_as``) is no evidence either way and is left out of
a paired contrast. One seed per (reply, voice, arm).

  n1  question contour = mean pitch (semitones against the clip median, pyin track of the job) of the voiced frames of the last 500 ms of speech (up to 80 ms after the last
      word's end); per arm, question minus statement twin, paired per reply (twin of B is the twin's B, of A / Aqq / Anoq the twin's A), arm minus A on the question replies;
      facts heard.
  n2  per arm: codes exact (a spoken ``double d`` is read as ``d d``), facts heard, pauses inside the group (>= 150 ms at a boundary inside a spelled-code group; inside a
      number group; the extra boundary B_split adds inside a split word is counted apart), unplanned pauses (an unmarked boundary the arm's plan did not cut). Against B.
  n3  per arm: pauses right after a phrase's first word (the boundary after word 1 of every phrase of 2 or more words, pause >= 150 ms), pitch step at the joins
      (``pitch.py``'s before / reset / step at every cut the arm's plan made, each arm its own cuts), facts heard, marks with a pause, generation time. Against Pj.
  n4  per voice: pitch span and energy span per phrase (``card.clip_features``), facts heard, ECAPA to the enrollment (F3 as the guard: paired lower bound >= -0.03 and no
      clip under 0.5), B with the prompt as served against B with the enrollment-only prompt.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.experiments.prosody_goal import n_ops as N
from eval.experiments.prosody_research import acoustics as A
from eval.experiments.prosody_research import measure as M

PAUSE = A.PAUSE_S - M.EPS          # card, pitch (soundfile) and secondary (rapidfuzz, the benchmark's Judge) are imported where they are used: the rest runs anywhere
CONTOUR_S = 0.5
F3_LOWER, ECAPA_BAR = -0.03, 0.5


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None and x == x]  # noqa: PLR0124 - NaN test
    return statistics.fmean(xs) if xs else None


def num(x, nd=2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def fmt(c) -> str:
    return "-" if not c or not c.get("n") else M.fmt(c)


# ----------------------------------------------------------------------------------------------------------- per clip
def boundary_rows(run, req, src, variant: str, window: str, mode: str) -> tuple[list[dict], list, list] | None:
    """(one row per boundary between aligned words, the aligned word times, their confidences) of one clip, or None when the clip is not aligned.
    ``align_origin`` (a request that wrote a case word as two) maps every aligned word to its case word: a boundary between two parts of one word is ``inner``, any other
    boundary is the case's boundary ``origin[k]``."""
    al = run.align.get(src)
    if al is None:
        return None
    gaps, times = M.gaps_of(al, variant, window, mode)
    if gaps is None:
        return None
    conf = al[variant]["confidence"]
    case = run.cases[req["case"]]
    origin = req.get("align_origin") or list(range(len(times)))
    if len(origin) != len(times):
        return None
    planned, rows = set(req.get("planned_cuts") or []), []
    low = lambda k: conf[k] is None or conf[k] < M.LOW_CONFIDENCE
    for k, gap in enumerate(gaps):
        inner = origin[k] == origin[k + 1]
        sure = not (low(k) or low(k + 1))
        if inner:
            rows.append({"index": origin[k], "aligned": k, "inner": True, "cls": "inside_group", "typ": case["typ"][origin[k]], "gap": gap, "pause": gap >= PAUSE, "sure": sure, "planned": False})
            continue
        b = case["boundaries"][origin[k]]
        rows.append({"index": origin[k], "aligned": k, "inner": False, "cls": M.boundary_class(b), "typ": case["typ"][b["left"]], "gap": gap, "pause": gap >= PAUSE, "sure": sure,
                         "planned": origin[k] in planned})
    return rows, times, conf


def typ_kind(typ: str | None) -> str:
    return (typ or "").split(".")[0]


def clip_metrics(rows: list[dict]) -> dict:
    """Pause counts of one clip's boundaries, the confident ones only (the study's rule)."""
    sure = [r for r in rows if r["sure"]]
    own = [r for r in sure if not r["inner"]]
    marked = [r for r in own if r["cls"] in M.MARKED]
    return {
        "unplanned": sum(r["pause"] for r in own if r["cls"] in M.UNMARKED and not r["planned"]),
        "unplanned_inner": sum(r["pause"] for r in sure if r["inner"]),
        "pauses_code": sum(r["pause"] for r in own if r["cls"] == "inside_group" and typ_kind(r["typ"]) == "ID"),
        "pauses_number": sum(r["pause"] for r in own if r["cls"] == "inside_group" and typ_kind(r["typ"]) != "ID"),
        "pauses_inner": sum(r["pause"] for r in sure if r["inner"]),
        "marks": len(marked), "marks_paused": sum(r["pause"] for r in marked)}


def first_word_pauses(rows: list[dict], req: dict, n_words: int) -> dict:
    """The boundary after the first word of every phrase of 2 or more words: how many have a pause, of how many the aligner is sure of."""
    by = {r["index"]: r for r in rows if not r["inner"]}
    hit = n = 0
    for first, last in N.phrase_spans(req.get("segments"), n_words):
        b = by.get(first)
        if last > first and b is not None and b["sure"]:
            n += 1
            hit += b["pause"]
    return {"fw_pauses": hit, "fw_phrases": n}


def contour(run, src: str, times) -> float | None:
    """Mean pitch (semitones against the clip median) of the voiced frames of the last ``CONTOUR_S`` seconds of speech; None with fewer than six voiced frames."""
    row = run.f0.get(src)
    if row is None or any(t is None for t in times):
        return None
    track = np.array([np.nan if x is None else x for x in row["f0"]], dtype=float)
    if not np.isfinite(track).any():
        return None
    st = 12 * np.log2(track / float(np.nanmedian(track)))
    hop, end = row["hop_s"], times[-1][1]
    tail = st[max(0, int((end - CONTOUR_S) / hop)):min(len(st), int(end / hop) + 8)]
    tail = tail[np.isfinite(tail)]
    return float(tail.mean()) if tail.size >= 6 else None


def join_pitch(run, req, src: str, times, conf, cuts) -> dict:
    """``pitch.py``'s measures at every cut the request's own plan made: pitch before the cut, its reset after, the loudness step across it (dB)."""
    import soundfile as sf

    from eval.experiments.prosody_research import pitch as P
    path = run.out / "wav" / f"{src}.wav"
    out = {"joins": 0, "join_reset": None, "join_reset_abs": None, "join_step": None, "join_step_size": None}
    if not cuts or not path.exists() or any(t is None for t in times):
        return out
    wave, rate = sf.read(path, dtype="float32")
    st = P.semitones(P.track(wave, rate))
    reset, step = [], []
    for i in sorted(cuts):
        if i + 1 >= len(times) or min(conf[i], conf[i + 1]) < M.LOW_CONFIDENCE:
            continue
        before = P.level(st, times[i][1] - P.WINDOW_S, times[i][1] + 0.02)
        after = P.level(st, times[i + 1][0] - 0.02, times[i + 1][0] + P.WINDOW_S)
        la, lb = P.loudness(wave, rate, times[i][1] - 0.5, times[i][1]), P.loudness(wave, rate, times[i + 1][0], times[i + 1][0] + 0.5)
        if before is not None and after is not None:
            reset.append(after - before)
        if la is not None and lb is not None:
            step.append(lb - la)
    out["joins"] = len(cuts)
    out["join_reset"], out["join_reset_abs"] = mean(reset), mean([abs(x) for x in reset]) if reset else None
    out["join_step"], out["join_step_size"] = mean(step), mean([abs(x) for x in step]) if step else None
    return out


def load(out: Path, probe: str, speaker=None, run_name=None) -> list[dict]:
    """One dict per reply clip (``(case, voice, arm, rep)`` is its key) with every number the probe needs."""
    from eval.experiments.prosody_goal import card
    from eval.experiments.prosody_research import secondary as S
    run = M.Run(out)
    variant, window, mode = card.chosen_variant(run, out)
    for row in run.asr.values():                                    # a code said "double two" is two symbols (n_ops.expand_double)
        row["text"] = N.expand_double(row["text"])
    asr = {r["id"]: r for r in S.asr_rows(run)}
    spk = {}
    for r in speaker or []:
        if run_name is None or r.get("run") == run_name:
            spk[r["id"]] = r
    spans = {}
    if probe == "n4":
        spans = {(r["case"], r["voice"], r["arm"], r["rep"]): r for r in card.from_run(out, f"{variant}/{window}/{mode}")}
    clips = []
    for rid, req in sorted(run.requests.items()):
        if req["kind"] != "reply":
            continue
        src = run.source(rid)
        got = boundary_rows(run, req, src, variant, window, mode)
        if got is None:
            continue
        rows, times, conf = got
        case = run.cases[req["case"]]
        row = dict(id=rid, src=src, duplicate=src != rid, case=req["case"], voice=req["voice"], arm=req["arm"], rep=req["rep"], kind=case["kind"], final=case["final"],
                   generation_seconds=run.tts[src]["generation_seconds"] if src in run.tts else None, seconds=run.align[src]["seconds"],
                   **clip_metrics(rows))
        a = asr.get(rid)
        if a:
            row.update(facts=a["facts"], facts_heard=a["facts_heard"], codes=a["codes"], codes_exact=a["codes_exact"])
        if probe == "n1":
            row["contour"] = contour(run, src, times)
        if probe == "n3":
            row.update(first_word_pauses(rows, req, len(case["words"])))
            row.update(join_pitch(run, req, src, times, conf, req.get("planned_cuts") or []))
        if probe == "n4":
            f = spans.get((req["case"], req["voice"], req["arm"], req["rep"]), {})
            row.update(pitch_span_st=f.get("pitch_span_st"), energy_span_db=f.get("energy_span_db"), n_phrases=f.get("n_phrases"))
            s = spk.get(rid)
            if s:
                row["ecapa_enrollment"] = s.get("similarity_enrollment", s["similarity"] if req["voice"] == "member_k_zeroshot" else None)
        clips.append(row)
    return clips


# ------------------------------------------------------------------------------------------------------------ pairing
def index(clips: list[dict]) -> dict:
    return {(c["case"], c["voice"], c["arm"], c["rep"]): c for c in clips}


def contrast(clips: list[dict], arm: str, base: str, voice: str, field: str, name: str, cases=None, share: tuple[str, str] | None = None) -> dict:
    """Paired ``arm - base`` of ``field`` per (reply, repeat), repeats averaged within a reply, bootstrap over replies. ``share=(hits, n)``: the difference of hits / n."""
    ix = index(clips)
    per = defaultdict(list)
    for (case, v, a, rep), x in ix.items():
        y = ix.get((case, v, base, rep))
        if a != arm or v != voice or y is None or x["src"] == y["src"] or (cases is not None and case not in cases):
            continue
        if share:
            if not x.get(share[1]) or not y.get(share[1]):
                continue
            d = x[share[0]] / x[share[1]] - y[share[0]] / y[share[1]]
        else:
            if x.get(field) is None or y.get(field) is None:
                continue
            d = x[field] - y[field]
        per[case].append(d)
    return dict(M.bootstrap([statistics.fmean(v) for _, v in sorted(per.items())], name))


def cross_voice(clips: list[dict], arm: str, voice: str, base_voice: str, field: str, name: str) -> dict:
    ix = index(clips)
    per = defaultdict(list)
    for (case, v, a, rep), x in ix.items():
        y = ix.get((case, base_voice, arm, rep))
        if a != arm or v != voice or y is None or x.get(field) is None or y.get(field) is None:
            continue
        per[case].append(x[field] - y[field])
    return dict(M.bootstrap([statistics.fmean(v) for _, v in sorted(per.items())], name))


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def totals(cs: list[dict], hit: str, n: str) -> str:
    h, k = sum(c.get(hit) or 0 for c in cs), sum(c.get(n) or 0 for c in cs)
    return f"{h}/{k}"


def arms_of(clips, voice=None):
    return sorted({c["arm"] for c in clips if voice is None or c["voice"] == voice})


# ---------------------------------------------------------------------------------------------------------------- n1
def n1(clips: list[dict]) -> str:
    voices = sorted({c["voice"] for c in clips})
    L = ["## N1: question contour (semitones, mean pitch of the last 500 ms of speech against the clip median)", ""]
    for voice in voices:
        mine = [c for c in clips if c["voice"] == voice]
        q = [c for c in mine if not c["case"].endswith("~st")]
        tw = [c for c in mine if c["case"].endswith("~st")]
        L += [f"### {voice}", "", table(["arm", "question replies", "contour (question)", "contour (statement twin)", "facts heard"],
                                        [[arm, len({c["case"] for c in q if c["arm"] == arm and c["contour"] is not None}),
                                          num(mean(c["contour"] for c in q if c["arm"] == arm)), num(mean(c["contour"] for c in tw if c["arm"] == arm)),
                                          totals([c for c in mine if c["arm"] == arm], "facts_heard", "facts")] for arm in arms_of(mine)])]
        ix = index(mine)
        rows = []
        for arm in ("A", "B", "Aqq", "Anoq"):
            per = []
            for (case, v, a, rep), x in ix.items():
                twin = ix.get((case + "~st", v, "B" if arm == "B" else "A", rep))
                if a == arm and not case.endswith("~st") and twin is not None and x["contour"] is not None and twin["contour"] is not None:
                    per.append((case, x["contour"] - twin["contour"]))
            by = defaultdict(list)
            for case, d in per:
                by[case].append(d)
            rows.append([f"{arm} question - {'B' if arm == 'B' else 'A'} statement twin", fmt(M.bootstrap([statistics.fmean(v) for _, v in sorted(by.items())], f"n1|twin|{voice}|{arm}"))])
        for arm in ("B", "Aqq", "Anoq"):
            qs = {c["case"] for c in q}
            rows.append([f"{arm} - A (question replies)", fmt(contrast(q, arm, "A", voice, "contour", f"n1|arm|{voice}|{arm}", cases=qs))])
        L += [table(["paired per reply (mean [95% bootstrap], +n / -n)", "difference in contour (st)"], rows)]
        L += ["", "Facts heard against A, paired per reply (question replies):", "",
              table(["arm", "facts heard - A"], [[arm, fmt(contrast(q, arm, "A", voice, "facts_heard", f"n1|facts|{voice}|{arm}"))] for arm in ("B", "Aqq", "Anoq")])]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------------------------- n2
def n2(clips: list[dict]) -> str:
    voice = sorted({c["voice"] for c in clips})[0]  # noqa: FURB192 - empty input raises IndexError today
    mine = [c for c in clips if c["voice"] == voice]
    L = [f"## N2: readings on B ({voice})", ""]
    rows = []
    for arm in arms_of(mine):
        cs = [c for c in mine if c["arm"] == arm]
        rows.append([arm, len(cs), totals(cs, "codes_exact", "codes"), totals(cs, "facts_heard", "facts"), num(mean(c["pauses_code"] for c in cs)),
                     num(mean(c["pauses_number"] for c in cs)), num(mean(c["pauses_inner"] for c in cs)), num(mean(c["unplanned"] for c in cs))])
    L += [table(["arm", "clips", "codes exact", "facts heard", "pauses inside a code group / reply", "inside a number group / reply",
                 "inside a split word / reply", "unplanned pauses / reply"], rows)]
    rows = []
    for arm in ("B_dbl", "B_split"):
        if arm not in {c["arm"] for c in mine}:
            continue
        cases = {c["case"] for c in mine if c["arm"] == arm}
        rows.append([f"{arm} - B", fmt(contrast(mine, arm, "B", voice, "codes_exact", f"n2|codes|{arm}", cases)), fmt(contrast(mine, arm, "B", voice, "facts_heard", f"n2|facts|{arm}", cases)),
                     fmt(contrast(mine, arm, "B", voice, "pauses_code", f"n2|code|{arm}", cases)), fmt(contrast(mine, arm, "B", voice, "pauses_number", f"n2|number|{arm}", cases)),
                     fmt(contrast(mine, arm, "B", voice, "unplanned", f"n2|unplanned|{arm}", cases))])
    L += ["Paired against B, per reply (mean [95% bootstrap]; clips identical to B's are left out):", "",
          table(["contrast", "codes exact", "facts heard", "pauses inside a code group", "pauses inside a number group", "unplanned pauses"], rows)]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------------------------- n3
def n3(clips: list[dict]) -> str:
    L = ["## N3: Tamil plan shape", ""]
    for voice in sorted({c["voice"] for c in clips}):
        mine = [c for c in clips if c["voice"] == voice]
        rows = []
        for arm in arms_of(mine):
            cs = [c for c in mine if c["arm"] == arm]
            rows.append([arm, len(cs), totals(cs, "fw_pauses", "fw_phrases"), sum(c["joins"] for c in cs), num(mean(c["join_reset_abs"] for c in cs)), num(mean(c["join_step_size"] for c in cs)),
                         totals(cs, "facts_heard", "facts"), totals(cs, "marks_paused", "marks"), num(mean(c["generation_seconds"] for c in cs), 1), num(mean(c["unplanned"] for c in cs))])
        L += [f"### {voice}", "", table(["arm", "clips", "pauses right after a phrase's first word", "joins", "pitch reset at joins (absolute, st)", "loudness step at joins (absolute, dB)", "facts heard",
                                         "marks with a pause", "generation s", "unplanned pauses / reply"], rows)]
        rows = []
        for arm in ("Pj_min3", "Pj_major"):
            rows.append([f"{arm} - Pj", fmt(contrast(mine, arm, "Pj", voice, "", f"n3|fw|{voice}|{arm}", share=("fw_pauses", "fw_phrases"))),
                         fmt(contrast(mine, arm, "Pj", voice, "join_reset_abs", f"n3|reset|{voice}|{arm}")), fmt(contrast(mine, arm, "Pj", voice, "join_step_size", f"n3|step|{voice}|{arm}")),
                         fmt(contrast(mine, arm, "Pj", voice, "facts_heard", f"n3|facts|{voice}|{arm}")), fmt(contrast(mine, arm, "Pj", voice, "generation_seconds", f"n3|gen|{voice}|{arm}")),
                         fmt(contrast(mine, arm, "Pj", voice, "unplanned", f"n3|unplanned|{voice}|{arm}"))])
        L += ["Paired against Pj, per reply (share of first-word boundaries with a pause; clips identical to Pj's are left out):", "",
              table(["contrast", "first-word pause share", "pitch reset at joins", "loudness step at joins", "facts heard", "generation s", "unplanned pauses"], rows)]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------------------------- n4
def n4(clips: list[dict]) -> str:
    voices = sorted({c["voice"] for c in clips}, key=lambda v: v == "member_k_zeroshot")        # the Part 2 prompt first
    base, other = voices[0], voices[-1]
    L = [f"## N4: B with {base} (prompt as served) against B with {other} (enrollment only)", ""]
    rows = []
    for voice in voices:
        cs = [c for c in clips if c["voice"] == voice]
        rows.append([voice, len(cs), num(mean(c["pitch_span_st"] for c in cs)), num(mean(c["energy_span_db"] for c in cs)), totals(cs, "facts_heard", "facts"),
                     num(mean(c.get("ecapa_enrollment") for c in cs), 3), sum(1 for c in cs if (c.get("ecapa_enrollment") or 1) < ECAPA_BAR)])
    L += [table(["voice", "clips", "pitch span per phrase (st)", "energy span per phrase (dB)", "facts heard", "ECAPA to the enrollment", "clips under 0.5"], rows)]
    rows = [[f, fmt(cross_voice(clips, "B", other, base, f, f"n4|{f}"))] for f in ("pitch_span_st", "energy_span_db", "facts_heard", "ecapa_enrollment")]
    L += [f"{other} - {base}, paired per reply (mean [95% bootstrap]):", "", table(["measure", "difference"], rows)]
    d = cross_voice(clips, "B", other, base, "ecapa_enrollment", "n4|f3")
    low = [c for c in clips if c["voice"] == other and c.get("ecapa_enrollment") is not None and c["ecapa_enrollment"] < ECAPA_BAR]
    if d.get("n"):
        L += [(f"F3 guard (voice kept; reported, not gated): paired lower bound {d['lo']:+.3f} (bar {F3_LOWER:+.2f}), clips of {other} under {ECAPA_BAR}: {len(low)}. "
              f"{'Holds.' if d['lo'] >= F3_LOWER and not low else 'Does not hold.'}"), ""]
    else:
        L += ["F3 guard: not run (no speaker file: `cluster_n.sh MODE=speaker`, then `--speaker`).", ""]
    return "\n".join(L)


PROBES = {"n1": n1, "n2": n2, "n3": n3, "n4": n4}


def report(out: Path, probe: str, speaker=None, run_name=None) -> str:
    clips = load(Path(out), probe, speaker, run_name)
    if not clips:
        raise SystemExit(f"{out}: no aligned reply clip (job stages bind, tts, compose, align, asr, f0 must have run)")
    design = json.loads((Path(out) / "design.json").read_text(encoding="utf-8")).get("design", Path(out).parent.name) if (Path(out) / "design.json").exists() else probe
    head = [f"# {probe.upper()} {design}", "", ("Exploratory probe, one seed per (reply, voice, arm), no gate and no verdict. Differences are paired per reply, mean [95% bootstrap over replies, "
            "10,000 resamples, seed 4] (+n / -n = replies up / down). A measured effect is not a naturalness claim: the listeners' pack decides."), ""]
    return "\n".join(head) + "\n" + PROBES[probe](clips) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path, help="a pulled run's out/ folder")
    p.add_argument("--probe", required=True, choices=sorted(PROBES))
    p.add_argument("--speaker", type=Path, help="Part 2's speaker measure (speaker_check embed) of the run (n4: ECAPA to the enrollment)")
    p.add_argument("--run", help="the run's name in that file (its `run` column)")
    p.add_argument("--out-file", type=Path, dest="dest", help="markdown file (default: <run out>/measures/<probe>_report.md)")
    a = p.parse_args()
    speaker = [json.loads(l) for l in a.speaker.read_text(encoding="utf-8").splitlines() if l.strip()] if a.speaker else None
    text = report(a.out, a.probe, speaker, a.run)
    dest = a.dest or a.out / "measures" / f"{a.probe}_report.md"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
