"""The joins of the sentence architecture, against the same word boundary in another arm.

    python -m eval.experiments.prosody_research.cut_pitch <run>/out S4X42p H4X42

On the 15-25 s messages: at each join of two calls of a sentence arm (``cut``: the first-cap cut inside the first
sentence; ``sentence end``: between two sentences), the pitch reset (``pitch.level`` of the first voiced 250 ms after
the join minus the last 250 ms before it, semitones), the loudness step (500 ms after minus 500 ms before, dB) and the
gap between the aligned words, the sentence arm against the other arm on the same reply and repeat, averaged within a
message, an interval over messages. Run ``measure`` first. A pitch track is not a listener.

Exploratory when read by hand; the ninth stage's eleventh line reads ``joins`` as its criterion J (README)."""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import soundfile as sf

from eval.experiments.prosody_research import pitch as P
from eval.experiments.prosody_research.measure import LOW_CONFIDENCE, Run, bootstrap

KINDS = ("cut", "sentence end")
FIELDS = ("reset", "step", "gap")


def at(run, rid, i, cache=None):
    """Pitch reset, loudness step and gap at the boundary after word ``i`` of clip ``rid``, or None."""
    src = run.source(rid)
    if src not in run.align or not (run.out / "wav" / f"{src}.wav").exists():
        return None
    al = run.align[src]["dual"]
    times, conf = al["times"], al["confidence"]
    if i + 1 >= len(times) or times[i] is None or times[i + 1] is None or min(conf[i], conf[i + 1]) < LOW_CONFIDENCE:
        return None
    cache = {} if cache is None else cache
    if src not in cache:
        wave, rate = sf.read(run.out / "wav" / f"{src}.wav", dtype="float32")
        cache[src] = (wave, rate, P.semitones(P.track(wave, rate)))
    wave, rate, st = cache[src]
    before = P.level(st, times[i][1] - P.WINDOW_S, times[i][1] + 0.02)
    after = P.level(st, times[i + 1][0] - 0.02, times[i + 1][0] + P.WINDOW_S)
    la, lb = P.loudness(wave, rate, times[i][1] - 0.5, times[i][1]), P.loudness(wave, rate, times[i + 1][0], times[i + 1][0] + 0.5)
    return {"reset": None if before is None or after is None else after - before, "step": None if la is None or lb is None else lb - la,
                "gap": times[i + 1][0] - times[i][1]}


def rows(run: Run, arm: str, base: str, voice: str | None = None) -> dict:
    """{kind: [(case, arm's figures, base's figures)]} at every join of ``arm``'s calls on the 15-25 s messages."""
    out, cache = {k: [] for k in KINDS}, {}
    for rid, req in run.requests.items():
        if req.get("arm") != arm or req["kind"] != "reply" or (voice and req["voice"] != voice) or run.cases[req["case"]]["kind"] != "medium":
            continue
        groups = [m["phrases"] for m in ((run.tts.get(rid) or {}).get("grid") or {}).get("sentences") or []]
        other = rid.replace(f".{arm}.", f".{base}.")
        if len(groups) < 2 or other not in run.requests:
            continue
        segs = req["segments"]
        for g in groups[:-1]:
            i = segs[g[-1]]["words"][1]
            a, b = at(run, rid, i, cache), at(run, other, i, cache)
            if a and b:
                out["sentence end" if segs[g[-1]]["end_mark"] == "major" else "cut"].append((req["case"], a, b))
    return out


def paired(found: list, field: str, tag: str) -> dict:
    """arm − base in ``field``, averaged within a message, an interval over messages, and both means."""
    per = {}
    for case, a, b in found:
        if a[field] is not None and b[field] is not None:
            per.setdefault(case, []).append((a[field], b[field]))
    if not per:
        return {}
    d = bootstrap([statistics.fmean(x - y for x, y in v) for v in per.values()], tag)
    return dict(d, arm=statistics.fmean(x for v in per.values() for x, _ in v), base=statistics.fmean(y for v in per.values() for _, y in v),
                messages=len(per), joins=sum(map(len, per.values())))


def joins(run: Run, arm: str, base: str, voice: str | None = None, field: str = "reset") -> dict:
    """The eleventh line's J: ``field`` at every join (cuts and sentence ends together), ``arm`` − ``base``."""
    found = rows(run, arm, base, voice)
    return paired([x for k in KINDS for x in found[k]], field, f"joins|{arm}|{base}|{field}")


def main(out, arm, base):
    run = Run(Path(out))
    found = rows(run, arm, base)
    for kind in KINDS:
        print(f"{Path(out).parent.name} {kind}: {len(found[kind])} boundaries")
        for f in FIELDS:
            d = paired(found[kind], f, f"cut|{kind}|{f}")
            if d:
                print(f"   {f}: {arm} {d['arm']:+.2f}  {base} {d['base']:+.2f}  diff {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] ({d['messages']} messages)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
