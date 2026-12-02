"""E1 defect bench builder: clean clips -> dose-0 twins, three doses per family, nulls, the comma control; plus converters.

    python -m eval.experiments.prosody_goal.bench_build build clips.jsonl OUT_DIR [--families D1,D2,D3,D4,D5,D6,C,N] [--limit N]

Input, one JSON per clean clip::

    {clip_id, wav_path, speaker, lang, stratum: "native"|"tts", split: "fit"|"test" (optional: ``split_of(speaker)``),
     words: [{word, start, end, lang, mark_after, group, (syllables, sure)}], silences: [[s, e], ...] (optional)}

Output: ``OUT_DIR/wav/<wav_id>.wav`` (24 kHz mono float32) and ``OUT_DIR/bench.jsonl``, one row per wav::

    {wav_id, clip_id, twin_of, family, dose_level, dose_value, site, record, speaker, lang, stratum, split, words, wav}

``family`` is ``clean`` (the unedited clip at 24 kHz), ``D1..D6`` (dose 0 = the matched-processing twin, 1..3 the doses;
``twin_of`` of a dose-0 row is itself), ``C`` (the D1/D2 specificity control: the same silences inserted at a comma) or a null
``N_opus32 | N_gain_p1 | N_gain_m1 | N_stretch3 | N_world`` (``twin_of`` = the clean id, dose_level 1).
``words`` carries the clip's word times after the edit so the card can be computed on the edited audio. D7 (the ``morph/``
operators) is not built here: they are not in ``bench_ops``.

Deterministic (sites: ``bench_ops.site_rng``; split: ``rng_for`` seed 4) and resumable (a clip's rows are written to a shard
after its wavs; a finished shard is skipped on the next run). Clips with no eligible site simply have no row for that family;
clips that fail (e.g. no room tone) are listed in ``skipped.jsonl`` with the reason.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import re
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

from eval.experiments.prosody_goal import bench_ops as B
from eval.experiments.prosody_research import acoustics as A
from shared.rng import rng_for

SR = 24000
DOSES = {
    "D1": [150.0, 300.0, 600.0],            # ms of room tone at an unmarked switch
    "D2": [150.0, 300.0, 600.0],            # ms inside a protected number / code
    "C": [150.0, 300.0, 600.0],             # the same silences at a comma (specificity control)
    "D3": [100.0, 50.0, 30.0],              # residual ms of the cut comma pause
    "D4": [10.0, 20.0, 30.0],               # % compression of the first third
    "D5": [0.6, 0.4, 0.2],                  # pitch range kept
    "D6": [1.0, 2.0, 3.0],                  # semitones (and dB) step
}
DOSE0 = {"D1": 0.0, "D2": 0.0, "C": 0.0, "D3": None, "D4": 0.0, "D5": 1.0, "D6": 0.0}     # D3: the gap itself
NULLS = ("N_opus32", "N_gain_p1", "N_gain_m1", "N_stretch3", "N_world")
FAMILIES = ("D1", "D2", "D3", "D4", "D5", "D6", "C", "N")
MIN_WORDS_D4 = 6


def split_of(speaker: str) -> str:
    """Bench-fit for a third of the speakers, by hash (``rng_for`` seed 4); the rest are bench-test."""
    return "fit" if rng_for("prosody_goal_bench", "split", str(speaker), seed=4).random() < 1 / 3 else "test"


def safe(s: str) -> str:
    return re.sub(r"[^\w.+-]", "_", str(s))


# ------------------------------------------------------------------------------------------------------------ word times
def _shift(words, f):
    out = []
    for w in words:
        w = dict(w)
        w["start"], w["end"] = float(f(w["start"])), float(f(w["end"]))
        w["end"] = max(w["end"], w["start"])
        out.append(w)
    return out


def words_after_insert(words, rec):
    at, add = rec["at_sample"] / SR, rec["inserted_samples"] / SR
    return _shift(words, lambda t: t if t < at else t + add)


def words_after_cut(words, rec):
    a, b = rec["cut_from"] / SR, rec["cut_to"] / SR
    return _shift(words, lambda t: t if t <= a else a if t < b else t - (b - a))


def words_after_rush(words, rec):
    end, ratio = rec["span_end_sample"] / SR, rec["span_out_samples"] / max(rec["span_in_samples"], 1)
    delta = (rec["out_samples"] - rec["in_samples"]) / SR
    return _shift(words, lambda t: t * ratio if t <= end else t + delta)


def words_after_stretch(words, rec):
    ratio = rec["out_samples"] / max(rec["in_samples"], 1)
    return _shift(words, lambda t: t * ratio)


# ------------------------------------------------------------------------------------------------------------- audio io
def load24(path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = gcd(SR, int(sr))
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def write_wav(path: Path, x) -> None:
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, np.asarray(x, dtype=np.float32), SR, subtype="FLOAT")
    tmp.replace(path)


# ------------------------------------------------------------------------------------------------------------- one clip
def comma_site(words, sil, rng):
    """The control site: a comma boundary (any measured gap); the silence goes into the middle of the gap."""
    pairs = list(itertools.pairwise(words))
    elig = [i for i, (a, b) in enumerate(pairs) if str(a.get("mark_after")).strip().lower() in B.COMMA_MARKS]
    if not elig:
        return None
    i = rng.choice(elig)
    a, b = pairs[i]
    gs, ge = a["end"], max(b["start"], a["end"])
    return {"family": "C", "boundary": i, "at_s": (gs + ge) / 2, "gap_start": gs, "gap_end": ge, "gap_s": ge - gs, "words": [a.get("word"), b.get("word")],
                "eligible": len(elig)}


def _row(clip, wav_id, twin, family, level, value, site, rec, words):
    return {"wav_id": wav_id, "clip_id": clip["clip_id"], "twin_of": twin, "family": family, "dose_level": level, "dose_value": value, "site": site,
                "record": rec, "speaker": clip["speaker"], "lang": clip["lang"], "stratum": clip["stratum"], "split": clip["split"], "words": words,
                "wav": f"wav/{safe(wav_id)}.wav"}


def build_clip(clip: dict, out: Path, families=FAMILIES, nulls=NULLS) -> tuple[list[dict], list[dict]]:
    """Write the wavs of one clip; -> (rows, skips)."""
    cid = clip["clip_id"]
    clip = dict(clip, split=clip.get("split") or split_of(clip["speaker"]))
    wav = load24(clip["wav_path"])
    words = [dict(w) for w in clip["words"]]
    sil = [tuple(s) for s in clip["silences"]] if clip.get("silences") else [tuple(s) for s in A.silences(wav, SR)]
    wdir = out / "wav"
    rows, skips = [], []

    def emit(wav_id, x, *a):
        write_wav(wdir / f"{safe(wav_id)}.wav", x)
        rows.append(_row(clip, wav_id, *a))

    clean_id = f"{cid}__clean"
    emit(clean_id, wav, clean_id, "clean", 0, None, None, None, words)

    try:
        tone = B.room_tone(wav, SR, words)
    except ValueError as exc:
        tone = None
        skips.append({"clip_id": cid, "family": "D1,D2,C", "reason": str(exc)})

    def doses(fam, op, site, wordsfn):
        """op(level_value) -> (wave, rec); level 0 first (the twin), then 1..3."""
        d0_id = f"{cid}__{fam}_d0"
        vals = [DOSE0[fam] if DOSE0[fam] is not None else None] + DOSES[fam]
        for lvl, v in enumerate(vals):
            wid = f"{cid}__{fam}_d{lvl}"
            x, rec = op(v)
            emit(wid, x, d0_id, fam, lvl, v if v is not None else rec.get("residual_ms"), site, rec, wordsfn(words, rec))

    for fam in ("D1", "D2", "C"):
        if fam not in families:
            continue
        site = comma_site(words, sil, rng_for("prosody_goal_bench", cid, "C", seed=4)) if fam == "C" else \
            B.choose_sites(words, fam, B.site_rng(cid), sil)
        if site is None:
            continue
        if tone is None:
            continue
        doses(fam, lambda ms, s=site: B.insert_pause(wav, SR, s["at_s"], ms, tone), site, words_after_insert)
    if "D3" in families:
        site = B.choose_sites(words, "D3", B.site_rng(cid), sil)
        if site:
            s, e = int(round(site["gap_start"] * SR)), int(round(site["gap_end"] * SR))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
            full = (e - s) * 1000.0 / SR
            doses("D3", lambda ms: B.cut_pause(wav, SR, site["gap_start"], site["gap_end"], full if ms is None else ms), site, words_after_cut)
    if "D4" in families and len(words) >= MIN_WORDS_D4:
        doses("D4", lambda pct: B.rush_start(wav, SR, words, pct), None, words_after_rush)
    if "D5" in families:
        doses("D5", lambda keep: B.flatten_pitch(wav, SR, keep), None, lambda w, r: copy.deepcopy(w))
    if "D6" in families:
        site = B.choose_sites(words, "D6", B.site_rng(cid), sil)
        if site:
            doses("D6", lambda st, s=site: B.join_step(wav, SR, s["at_s"], st, st), site, lambda w, r: copy.deepcopy(w))
    if "N" in families:
        table = {
            "N_opus32": (lambda: B.opus_roundtrip(wav, SR, 32), lambda w, r: copy.deepcopy(w)),
            "N_gain_p1": (lambda: B.gain(wav, 1.0), lambda w, r: copy.deepcopy(w)),
            "N_gain_m1": (lambda: B.gain(wav, -1.0), lambda w, r: copy.deepcopy(w)),
            "N_stretch3": (lambda: B.stretch(wav, SR, 1.03), words_after_stretch),
            "N_world": (lambda: B.world_identity(wav, SR), lambda w, r: copy.deepcopy(w)),
        }
        for name, (op, wf) in table.items():
            if name not in nulls:
                continue
            x, rec = op()
            if x is None:
                skips.append({"clip_id": cid, "family": name, "reason": rec.get("reason")})
                continue
            emit(f"{cid}__{name}", x, clean_id, name, 1, None, None, rec, wf(words, rec))
    return rows, skips


def build(clips_path, out_dir, families=FAMILIES, limit=None, log=print, nulls=NULLS, part=None) -> dict:
    """Build the whole bench; returns timing and counts. Resumable: finished clip shards are kept.

    ``nulls``: the null edits to build (a machine without pyworld / ffmpeg drops N_world / N_opus32 instead of failing the clip).
    ``part=(i, n)``: only clips[i::n] (parallel processes share one OUT_DIR; clips are distinct so shards never collide) and no bench.jsonl;
    run once more without ``part`` to assemble it from the shards."""
    out = Path(out_dir)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    (out / "shards").mkdir(exist_ok=True)
    clips = [json.loads(l) for l in Path(clips_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    clips.sort(key=lambda c: c["clip_id"])
    if limit:
        clips = clips[:limit]
    if part:
        clips = clips[part[0]::part[1]]
    t0, done, built = time.monotonic(), 0, 0
    for c in clips:
        shard = out / "shards" / f"{safe(c['clip_id'])}.jsonl"
        if shard.exists():
            done += 1
            continue
        try:
            rows, skips = build_clip(c, out, families, nulls)
        except Exception as exc:                                        # one bad clip never stops the bench  # noqa: BLE001 - a failure is handled or skipped as before
            rows, skips = [], [{"clip_id": c["clip_id"], "family": "*", "reason": f"{type(exc).__name__}: {exc}"}]
        lines = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows] + \
                [json.dumps({"skipped": s}, ensure_ascii=False, sort_keys=True) for s in skips]
        tmp = shard.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        tmp.replace(shard)
        built += 1
    seconds = time.monotonic() - t0
    if part:
        info = {"part": list(part), "clips": len(clips), "built": built, "resumed": done, "seconds": round(seconds, 2)}
        log(json.dumps(info))
        return info
    n_rows = n_skip = 0
    with open(out / "bench.jsonl", "w", encoding="utf-8") as fb, open(out / "skipped.jsonl", "w", encoding="utf-8") as fs:
        for c in clips:
            shard = out / "shards" / f"{safe(c['clip_id'])}.jsonl"
            for line in shard.read_text(encoding="utf-8").splitlines():
                if '"skipped"' in line[:12]:
                    fs.write(json.dumps(json.loads(line)["skipped"], ensure_ascii=False, sort_keys=True) + "\n")
                    n_skip += 1
                else:
                    fb.write(line + "\n")
                    n_rows += 1
    info = {"clips": len(clips), "built": built, "resumed": done, "rows": n_rows, "skipped": n_skip, "seconds": round(seconds, 2),
                "seconds_per_built_clip": round(seconds / built, 2) if built else None}
    log(json.dumps(info))
    return info


# ------------------------------------------------------------------------------------------------------------- converters
def from_natural(rows, boundary_rows=None, wav_paths=None, stratum="native"):
    """Clean-clip records from the utterance rows ``p_align.finish`` writes (``id, speaker, corpus, lang, split, words, langs,
    times_a, silences, ...``).

    The utterance row has no marks or number/code groups; those are in the boundary rows (``utt, index, mark_chars, strength,
    in_group``), pass them as ``boundary_rows`` to get ``mark_after`` (strength ``minor`` with a comma, ``major``, else none)
    and ``group`` (a run of words joined by ``in_group`` boundaries). Without them every boundary is unmarked and no group
    exists (D3, D6 and D2 then have no site). ``wav_paths``: ``{utt id: path}`` (or a row's own ``wav_path``); rows with an
    ``error``, no path or an unaligned word (``times_a`` entry None) are dropped. ``split`` is by speaker (``split_of``)."""
    by_utt = {}
    for b in boundary_rows or []:
        by_utt.setdefault(b["utt"], {})[b["index"]] = b
    out = []
    for u in rows:
        path = (wav_paths or {}).get(u["id"]) or u.get("wav_path")
        times = u.get("times_a") or u.get("times")
        if u.get("error") or not path or not times or any(t is None for t in times):
            continue
        bs = by_utt.get(u["id"], {})
        n = len(u["words"])
        group, gid = [None] * n, 0
        for i in range(n - 1):
            if bs.get(i, {}).get("in_group"):
                if group[i] is None:
                    gid += 1
                    group[i] = f"g{gid}"
                group[i + 1] = group[i]
        conf = u.get("confidence_a") or u.get("confidence") or [None] * n
        words = []
        for i, w in enumerate(u["words"]):
            b = bs.get(i)
            mark = "none"
            if b:
                strength = b.get("strength") or "none"
                mark = "minor" if strength == "minor" else "major" if strength == "major" else "none"
            words.append({"word": w, "start": float(times[i][0]), "end": float(times[i][1]), "lang": u["langs"][i] if u.get("langs") else u["lang"],
                              "mark_after": mark if i < n - 1 else "none", "group": group[i], "sure": conf[i] is not None and conf[i] >= 0.05})
        out.append({"clip_id": f"{u.get('corpus', 'nat')}:{u['id']}", "wav_path": str(path), "speaker": str(u["speaker"]), "lang": u["lang"],
                        "stratum": stratum, "split": split_of(u["speaker"]), "words": words, "silences": u.get("silences")})
    return out


def from_study_run(out_dir, arms, voices=None, variant=None, limit=None):
    """Stratum ``tts`` clean clips from a pulled study run (``prosody_research.measure.Run``): the admitted aligner's word
    times, language / mark / group from ``cases.json`` (the plan's own cuts are not marks: a clip made of several segments is
    kept, its cut is just an unmarked boundary), the run's silences. ``speaker`` = the voice; same-file duplicates are skipped."""
    from eval.experiments.prosody_goal import card
    from eval.experiments.prosody_research import measure as M
    run = M.Run(out_dir)
    v, _window, _mode = (variant.split("/") + [None, None])[:3] if variant else card.chosen_variant(run, out_dir)
    arms = {arms} if isinstance(arms, str) else set(arms)
    voices = None if voices is None else ({voices} if isinstance(voices, str) else set(voices))
    out = []
    for rid in sorted(run.requests):
        req = run.requests[rid]
        if req["kind"] != "reply" or req["arm"] not in arms or (voices and req["voice"] not in voices) or run.source(rid) != rid:
            continue
        path = run.out / "wav" / f"{rid}.wav"
        al = run.align.get(rid)
        if al is None or not path.exists() or any(t is None for t in al[v]["times"]):
            continue
        case = run.cases[req["case"]]
        marks = ["none"] * len(case["words"])
        for b in case["boundaries"]:
            marks[b["left"]] = b["mark"]
        conf = al[v]["confidence"]
        words = [{"word": case["words"][i], "start": float(t[0]), "end": float(t[1]), "lang": case["lang"][i], "mark_after": marks[i],
                      "group": case["group"][i], "syllables": case["syllables"][i], "sure": conf[i] is not None and conf[i] >= M.LOW_CONFIDENCE}
                 for i, t in enumerate(al[v]["times"])]
        lang = case["pair"].split("-")[0] if case.get("pair") else req.get("language")
        out.append({"clip_id": rid, "wav_path": str(path), "speaker": req["voice"], "lang": lang, "stratum": "tts", "split": split_of(req["voice"]),
                        "words": words, "silences": al["silences"]})
        if limit and len(out) >= limit:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("clips")
    b.add_argument("out")
    b.add_argument("--families", default=",".join(FAMILIES))
    b.add_argument("--limit", type=int)
    b.add_argument("--nulls", default=",".join(NULLS), help="comma list of null edits to build (no pyworld / ffmpeg: N_gain_p1,N_gain_m1,N_stretch3)")
    b.add_argument("--part", help="i/N: build only clips i, i+N, ... (parallel processes, same OUT); assemble with a run without --part")
    s = sub.add_parser("study_clips", help="write a clips JSONL from a pulled study run")
    s.add_argument("run_out")
    s.add_argument("clips")
    s.add_argument("--arms", required=True)
    s.add_argument("--voices")
    s.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.cmd == "build":
        part = tuple(map(int, a.part.split("/"))) if a.part else None
        build(a.clips, a.out, tuple(a.families.split(",")), a.limit, nulls=tuple(n for n in a.nulls.split(",") if n), part=part)
    else:
        recs = from_study_run(a.run_out, a.arms.split(","), a.voices.split(",") if a.voices else None, limit=a.limit)
        Path(a.clips).write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in recs), encoding="utf-8")
        print(len(recs), "clips")


if __name__ == "__main__":
    main()
