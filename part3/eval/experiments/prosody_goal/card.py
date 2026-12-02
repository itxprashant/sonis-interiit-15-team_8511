"""E2 rubric card: per-clip measured features, a set-level switch pause excess, and z-scores against a native reference.

    python -m eval.experiments.prosody_goal.card run <out> [--variant dual/edges] [--reference card_reference.json] --write card.csv

Nothing here is a new definition: silences, gaps, pause >= 150 ms, boundary classes, the admitted-boundary rule (both words
at confidence >= ``measure.LOW_CONFIDENCE``), the pitch tracker, the bootstrap (10,000 resamples, seed 4) and articulation
rate are the study's (``eval.experiments.prosody_research``). README "E2. Rubric card" is the spec.

Words are dicts: ``start``, ``end`` (s), ``lang`` (en/hi/ta, the tagger's), ``mark`` (``none|minor|major``: the mark after the
word), ``syllables``, and optionally ``group`` (spelled-code group id or None), ``cut`` (the arm's plan placed a cut after this
word), ``sure`` (aligner confidence ok, default True), ``cls`` (the study's boundary class after this word, when known).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import statistics
from pathlib import Path

import numpy as np

from eval.experiments.prosody_research import acoustics as A
from eval.experiments.prosody_research import measure as M
from eval.experiments.prosody_research import pitch as P

EPS = 1e-6
DEFAULT_VARIANT = "dual/edges/sum"   # the admitted aligner variant named in the study README (no composites in a replicate run)
MIN_VOICED_FRAMES = 15          # a phrase with less than 150 ms of voiced frames has no span (chosen: README leaves open)
MIN_WORDS_PACE = 6              # fewer words than this: no thirds (chosen)
FEATURES = ("pitch_span_st", "energy_span_db", "npvi", "rate_first", "rate_mid", "rate_last", "rushed_index", "rate_all")
NAN = float("nan")


# ------------------------------------------------------------------------------------------------------------ boundaries
def boundary_table(words, gaps, admitted=None):
    """One dict per boundary: class (``switch|plain|marked|cut|other``), gap, pause, admitted.

    ``unmarked`` = the text has no mark there and the arm's plan placed no cut (README "Unplanned pause")."""
    out = []
    for i, (w, v) in enumerate(itertools.pairwise(words)):
        ok = bool(w.get("sure", True) and v.get("sure", True)) and (admitted is None or bool(admitted[i]))
        cls = w.get("cls")
        if cls is None:
            if w.get("group") is not None and w.get("group") == v.get("group"):
                cls = "inside_group"
            elif w.get("mark", "none") != "none":
                cls = "minor" if w["mark"] == "minor" else "major"
            else:
                cls = "switch" if w["lang"] != v["lang"] else "plain"
        cut = bool(w.get("cut"))
        kind = "cut" if cut and cls in ("switch", "plain") else cls if cls in ("switch", "plain") else "marked" if cls in M.MARKED else "other"
        out.append({"index": i, "cls": cls, "kind": kind, "gap": float(gaps[i]), "pause": gaps[i] >= A.PAUSE_S - EPS, "admitted": ok})
    return out


def _phrases(words):
    """[(first, last)] word indices: split after a word with a mark or a planned cut."""
    out, first = [], 0
    for i, w in enumerate(words):
        if i == len(words) - 1 or w.get("mark", "none") != "none" or w.get("cut"):
            out.append((first, i))
            first = i + 1
    return out


def _span(x, lo=5, hi=95):
    return float(np.percentile(x, hi) - np.percentile(x, lo))


def _npvi(words):
    d = [(w["end"] - w["start"]) / w["syllables"] if w.get("syllables") else None for w in words]
    ok = [w.get("sure", True) for w in words]
    terms = [abs(a - b) / ((a + b) / 2) for a, b, oa, ob in zip(d, d[1:], ok, ok[1:]) if oa and ob and a and b and a > 0 and b > 0]
    return 100 * float(np.mean(terms)) if terms else NAN


def _rate(words, lo, hi, sil):
    """Syllables per second over words[lo:hi]: first word start to last word end, silences >= 150 ms inside taken out."""
    if hi <= lo:
        return NAN
    a, b = words[lo]["start"], words[hi - 1]["end"]
    paused = 0.0
    for s, e in sil:
        s, e = max(s, a), min(e, b)
        if e - s >= A.PAUSE_S - EPS:
            paused += e - s
    speech = b - a - paused
    return sum(w["syllables"] for w in words[lo:hi]) / speech if speech > 0.05 else NAN


# ---------------------------------------------------------------------------------------------------------------- clip
def clip_features(wave, sr, words, silences=None, admitted=None, window="edges", gaps=None):
    """Features of one clip. ``gaps``: the boundary gaps if the caller has them (the study's own), else from ``silences``."""
    wave = np.asarray(wave, dtype=np.float64).reshape(-1)
    sil = [tuple(s) for s in (silences if silences is not None else A.silences(wave, sr))]
    row = {f: NAN for f in FEATURES}
    row.update(n_words=len(words), n_phrases=0, n_switch=0, n_switch_pause=0, n_plain=0, n_plain_pause=0, n_planned_cuts=0, n_marked=0,
               n_marked_pause=0, switch_share=NAN, plain_share=NAN, seconds=round(wave.size / sr, 3))
    if len(words) < 2:
        return row
    if gaps is None:
        gaps = A.boundary_gaps([(w["start"], w["end"]) for w in words], sil, window=window)
    for b in boundary_table(words, gaps, admitted):
        if not b["admitted"]:
            continue
        if b["kind"] == "cut":
            row["n_planned_cuts"] += 1
        elif b["kind"] in ("switch", "plain"):
            row[f"n_{b['kind']}"] += 1
            row[f"n_{b['kind']}_pause"] += b["pause"]
        elif b["kind"] == "marked":
            row["n_marked"] += 1
            row["n_marked_pause"] += b["pause"]
    if row["n_switch"]:
        row["switch_share"] = row["n_switch_pause"] / row["n_switch"]
    if row["n_plain"]:
        row["plain_share"] = row["n_plain_pause"] / row["n_plain"]
    # flat: pitch and energy span per phrase, averaged
    st = P.semitones(P.track(wave, sr))
    db = A.frame_db(wave, sr)
    voiced = np.flatnonzero(np.isfinite(st))
    centres = voiced * P.HOP_S + P.FRAME_S / 2
    energy_idx = np.minimum(2 * voiced + 2, db.size - 1)            # pitch frame k is centred at 10k + 20 ms; db frame j at 5j + 10 ms
    pit, en = [], []
    phrases = _phrases(words)
    row["n_phrases"] = len(phrases)
    for first, last in phrases:
        sel = (centres >= words[first]["start"]) & (centres <= words[last]["end"])
        if sel.sum() >= MIN_VOICED_FRAMES:
            pit.append(_span(st[voiced[sel]]))
            en.append(_span(db[energy_idx[sel]]))
    if pit:
        row["pitch_span_st"], row["energy_span_db"] = float(np.mean(pit)), float(np.mean(en))
    row["npvi"] = _npvi(words)
    # pace: thirds of the words
    n = len(words)
    if n >= MIN_WORDS_PACE and all(w.get("syllables") for w in words):
        parts = np.array_split(np.arange(n), 3)
        cuts = [0] + [int(p[-1]) + 1 for p in parts]
        row["rate_first"], row["rate_mid"], row["rate_last"] = (_rate(words, cuts[k], cuts[k + 1], sil) for k in range(3))
        rest = _rate(words, cuts[1], n, sil)
        row["rate_all"] = _rate(words, 0, n, sil)
        if rest and row["rate_first"] == row["rate_first"] and rest == rest:  # noqa: PLR0124 - NaN test
            row["rushed_index"] = row["rate_first"] / rest
    return row


def from_wav_and_words(wav, sr, words, **kw):
    """The bench clips' entry point (E1 scorer): a mono waveform and its aligned words (see the module docstring).
    A word with ``text`` and no ``syllables`` gets the study's count (``frontend.handoff.backend.syllables``)."""
    ws = []
    for w in words:
        w = dict(w)
        if not w.get("syllables") and w.get("text"):
            from frontend.handoff import backend as B
            w["syllables"] = B.syllables(w["text"])
        ws.append(w)
    return clip_features(wav, sr, ws, **kw)


# ------------------------------------------------------------------------------------------------------------------ set
def set_excess(rows, name="card", key=("case",)):
    """Switch pause excess of a set: per reply (rows sharing ``key``, repeats averaged) the share of unmarked switch
    boundaries with a pause minus the share at unmarked plain boundaries, for rows with >= 2 unmarked switches and >= 1
    plain; mean over replies with a bootstrap over replies (``measure.bootstrap``: 10,000 resamples, seed 4)."""
    per, replies = {}, set()
    for r in rows:
        k = tuple(r[c] for c in key)
        replies.add(k)
        if r["n_switch"] >= 2 and r["n_plain"] >= 1:
            per.setdefault(k, []).append(r["n_switch_pause"] / r["n_switch"] - r["n_plain_pause"] / r["n_plain"])
    diffs = [statistics.fmean(v) for _, v in sorted(per.items())]
    sw = [r for r in rows if r["n_switch"] >= 2 and r["n_plain"] >= 1]
    out = dict(M.bootstrap(diffs, f"card_switch_excess|{name}"), replies=len(replies), replies_with_2_switches=len(diffs),
               switch_share=round(sum(r["n_switch_pause"] for r in sw) / max(sum(r["n_switch"] for r in sw), 1), 4),
               plain_share=round(sum(r["n_plain_pause"] for r in sw) / max(sum(r["n_plain"] for r in sw), 1), 4))
    out["reply_sd"] = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else None
    return out


# ------------------------------------------------------------------------------------------------------------- native
def native_words(u, shift=0.0):
    """Word dicts of a native utterance row as ``natural.py`` writes it (``words, marks, syllables, times, confidence``),
    plus ``lang`` (list per word) and optional ``cuts``. ``shift`` is not used for real rows."""
    cuts = set(u.get("cuts") or [])
    conf = u.get("confidence") or [1.0] * len(u["words"])
    out = []
    for i, w in enumerate(u["words"]):
        t = u["times"][i]
        if t is None:
            return None
        out.append({"text": w, "start": t[0], "end": t[1], "lang": u["lang"][i], "mark": u["marks"][i], "syllables": u["syllables"][i], "cut": i in cuts,
                        "sure": conf[i] is not None and conf[i] >= M.LOW_CONFIDENCE})
    return out


def native_row(u, wave=None, sr=None):
    """Feature row of one native utterance. Without a waveform the audio features (pitch, energy) are NaN and pace,
    nPVI and the pause counts still come from ``silences`` of the row."""
    words = native_words(u)
    if words is None or u.get("error"):
        return None
    sil = [tuple(s) for s in u["silences"]]
    if wave is None:
        wave, sr = np.zeros(int(u["seconds"] * 1000)), 1000
        row = clip_features(wave, sr, words, silences=sil)
        row["pitch_span_st"] = row["energy_span_db"] = NAN
    else:
        row = clip_features(wave, sr, words, silences=sil)
    row.update(id=u["id"], speaker=u.get("speaker"), language=u.get("language"))
    return row


def _stats(vals):
    v = [x for x in vals if x is not None and x == x]  # noqa: PLR0124 - NaN test
    return {"n": len(v), "mean": statistics.fmean(v) if v else None, "sd": statistics.stdev(v) if len(v) > 1 else None}


def build_reference(rows, language, features=FEATURES + ("switch_diff",)):
    """Per-language mean / SD over native utterances of each per-clip feature, and the native switch pause excess.
    ``rows``: ``native_row`` outputs. ``switch_diff`` is the per-utterance share difference (>= 2 unmarked switches, >= 1 plain);
    its mean is the native excess and its SD is the spread z-scores use."""
    rows = [r for r in rows if r]
    for r in rows:
        r["switch_diff"] = (r["n_switch_pause"] / r["n_switch"] - r["n_plain_pause"] / r["n_plain"]) if r["n_switch"] >= 2 and r["n_plain"] >= 1 else NAN
    ref = {f: _stats([r[f] for r in rows]) for f in features}
    ref["switch_excess"] = dict(set_excess(rows, f"native|{language}", key=("id",)))
    return {"language": language, "utterances": len(rows), "features": ref}


def z_row(row, reference):
    """{feature: z} of one clip against ``reference`` (one language's ``build_reference`` dict or its JSON form)."""
    out = {}
    for f, s in reference["features"].items():
        if f in ("switch_excess", "switch_diff") or f not in row:
            continue
        x = row[f]
        out[f] = (x - s["mean"]) / s["sd"] if x == x and s.get("mean") is not None and s.get("sd") else NAN  # noqa: PLR0124 - NaN test
    return out


def z_set(excess, reference):
    """z of a set's switch pause excess (``set_excess``) against the native utterance-level spread: (mean - native mean) / native SD."""
    s = reference["features"]["switch_diff"]
    return (excess["mean"] - s["mean"]) / s["sd"] if excess.get("n") and s.get("mean") is not None and s.get("sd") else NAN


def write_reference(path, per_language):
    Path(path).write_text(json.dumps({r["language"]: r for r in per_language}, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def read_reference(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# -------------------------------------------------------------------------------------------------------- study runs
def chosen_variant(run, out):
    """The aligner variant the run was measured with: ``measures/validation.json`` if it exists, else the admission
    computed as ``measure.main`` does. -> (variant, window, gap mode)."""
    path = Path(out) / "measures" / "validation.json"
    val = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if val is None:
        val = M.validation(run)
        val["paired"] = M.paired_validation(run)
    chosen = val["paired"]["chosen"] or val["chosen"] or DEFAULT_VARIANT      # a run with no known-boundary clips has none
    parts = chosen.split("/")
    return parts[0], parts[1], parts[2] if len(parts) > 2 else M.GAP_MODE


def from_run(out_dir, variant=None, arms=None, voices=None):
    """Yield one feature row per reply clip of a pulled study run, keyed by (case, arm, voice, rep), under the admitted
    aligner variant and the study's confidence rule. Clips that are the same file as another request's are yielded
    with ``duplicate=True`` (measure.clip_rows' rule)."""
    import soundfile as sf
    run = M.Run(out_dir)
    v, window, mode = (variant.split("/") + [None, None])[:3] if variant else chosen_variant(run, out_dir)
    mode = mode or M.GAP_MODE
    for rid, req in run.requests.items():
        if req["kind"] != "reply" or (arms and req["arm"] not in arms) or (voices and req["voice"] not in voices):
            continue
        src = run.source(rid)
        path = run.out / "wav" / f"{src}.wav"
        if src not in run.align or not path.exists():
            continue
        case, al = run.cases[req["case"]], run.align[src]
        gaps, times = M.gaps_of(al, v, window, mode)
        if gaps is None:
            continue
        conf = al[v]["confidence"]
        plan = (run.requests.get(src) or req).get("segments") or []
        cuts = {s["words"][1] for s in plan[:-1]}
        marks = ["none"] * len(case["words"])
        classes = [None] * len(case["words"])
        for b in case["boundaries"]:
            marks[b["left"]] = b["mark"]
            classes[b["left"]] = M.boundary_class(b)
        words = [{"start": t[0], "end": t[1], "lang": case["lang"][i], "mark": marks[i], "syllables": case["syllables"][i], "group": case["group"][i],
                      "cut": i in cuts, "sure": conf[i] is not None and conf[i] >= M.LOW_CONFIDENCE, "cls": classes[i]}
                 for i, t in enumerate(times)]
        wave, sr = sf.read(path, dtype="float32", always_2d=True)
        row = clip_features(wave.mean(axis=1), sr, words, silences=al["silences"], gaps=gaps)
        yield dict(case=req["case"], arm=req["arm"], voice=req["voice"], rep=req["rep"], id=rid, kind=case["kind"], pair=case["pair"],
                   language=case["pair"].split("-")[0] if case.get("pair") else req.get("language"), duplicate=src != rid, **row)


def write_csv(path, rows):
    rows = list(rows)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and v != v else round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})  # noqa: PLR0124 - NaN test


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="card features for every reply clip of a pulled study run")
    r.add_argument("out", type=Path)
    r.add_argument("--variant", help="aligner variant 'single/edges[/sum]'; default: the run's admitted choice")
    r.add_argument("--reference", type=Path, help="card_reference.json (adds z_<feature> columns)")
    r.add_argument("--write", type=Path, required=True)
    r.add_argument("--arm", action="append")
    a = p.parse_args()
    rows = list(from_run(a.out, a.variant, arms=a.arm))
    if a.reference:
        ref = read_reference(a.reference)
        for row in rows:
            if row["language"] in ref:
                row.update({f"z_{k}": v for k, v in z_row(row, ref[row["language"]]).items()})
    write_csv(a.write, rows)
    print(f"{len(rows)} rows -> {a.write}")
    for arm in sorted({r["arm"] for r in rows}):
        mine = [r for r in rows if r["arm"] == arm and not r["duplicate"]]
        med = {k: statistics.median([r[k] for r in mine if r[k] == r[k]] or [NAN]) for k in FEATURES + ("n_switch", "switch_share", "plain_share")}
        print(arm, len(mine), {k: round(v, 3) for k, v in med.items()})
        print("  switch excess", {k: v for k, v in set_excess(mine, arm).items() if k in ("n", "mean", "lo", "hi", "replies", "replies_with_2_switches")})


if __name__ == "__main__":
    main()
