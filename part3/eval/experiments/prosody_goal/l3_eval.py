"""L3 on the GPU: the removal test, the pilot's token-effect check, and generation for the evaluation on ``cases_*_v20``.

    python -m eval.experiments.prosody_goal.l3_eval removal --out $W/prosody_goal/l3/removal [--adapter DIR] ...
    python -m eval.experiments.prosody_goal.l3_eval pilot --lang hi --adapter DIR --out $W/prosody_goal/l3/runs_eval/pilot_hi ...
    python -m eval.experiments.prosody_goal.l3_eval eval  --lang hi --adapter DIR --tags tags_hi.jsonl --out .../eval_hi ...
    python -m eval.experiments.prosody_goal.l3_eval effect <pilot out>          # CPU: recompute the pilot's rule from its files
    python -m eval.experiments.prosody_goal.l3_eval rule <eval out> --speaker <speaker.jsonl>     # CPU: README L3 rule 4, verdict lines

Loading, prompts, seeds, the instrumented generation path, alignment, recognition and the pitch track are the study's
(``prosody_research.job``); a run folder has the study's layout (requests.jsonl, cases.json, design.json, bind.json,
tts.jsonl, wav/, raw/, align.jsonl, asr.jsonl, f0.jsonl, report.json), so ``prosody_research.measure`` reads it.

removal  README L3 rule 1. 20 replies, same seeds: the base twice; then an adapter is put on (the trained one, or with
         no ``--adapter`` a random non-zero one, so that a left-over adapter would show), taken off, and the 20 are
         generated again. Pass: base = base and unloaded = base bit for bit, with the text table's digest and the
         whole state's digest unchanged; if the base is not bit-identical with itself, the digests must be unchanged
         and the unloaded-against-base difference must lie within the base-against-base range (read on ``raw``, the
         waveform before the generator's silence trimming, whose length is fixed; a length difference fails).
         One folder per exact adapter (``<root>/<run>_<checkpoint>_<manifest digest>``); pilot and eval refuse an
         adapter without a passed record there (README L3-2 f).
pilot    README L3 rule 2. 30 replies per language from the study's development sets (v10-v14; never this run's sets).
         In each, two unmarked ``plain`` boundaries get bnd_3 / bnd_4 and two get bnd_0, drawn with seed 4. Arm ``S``:
         only those four tags. Arm ``F``: every other boundary tagged too (bnd_0, and bnd_3 / bnd_4 at the handoff's
         minor / major marks) and the prompt transcript tagged from its own audio: the form the adapter is trained on.
         Voice: the Part 2 speaker. Gate (L3-2 c), arm S per language: pause rate (>= 150 ms) at the bnd_3/4 places
         minus at the bnd_0 places, paired within the reply: point >= 0.5 and bootstrap lower bound >= 0.3 over >= 25
         measurable replies, else "not measurable". The job exits non-zero when the gate is not passed.
eval     ``A`` the current handoff on the base model (Part 2's base, one call); ``U`` the same text with the adapter
         loaded (untagged parity); ``T`` the adapter with a tag at every boundary from ``tags_for`` and the prompt
         transcript tagged. A tagged call gets the frames the generator would give the untagged text, so the tags
         change where the time goes and not how much there is. No arm is chunked (L3-2 e); one seed by default.
rule     README L3 rule 4 with L3-2 on a pulled eval run: per voice, a verdict line per criterion (``l3_rule``).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import socket
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
from frontend.handoff import backend as B
from frontend.handoff import build as build_handoff

from eval.experiments.prosody_goal import cases_goal as G
from eval.experiments.prosody_goal import l3_data as LD
from eval.experiments.prosody_research import acoustics as A
from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import job as J
from eval.experiments.prosody_research import measure as M
from shared.rng import rng_for

SERVED_SHA256 = "730839316de585f4c8298ec0e1712efc10fb19c6fa4e36eb741cb8d51ebcf6aa"      # audit_cluster.md A1: models/omnivoice/model.safetensors
PILOT_SETS = ("v10", "v11", "v12", "v13", "v14")
HIGH = (3, 4)
MARK_BIN = {"none": 0, "minor": 3, "major": 4}
GATE_POINT, GATE_LOWER, GATE_REPLIES = 0.5, 0.3, 25                                     # README L3-2 (c)
MAX_ONE_CALL_S = 60.0                                                                    # a tagged reply longer than this is refused (L3-2 e: never chunked)
FAST = {"hi": "member_k_pvcmix_hi", "ta": "member_k_pvcmix_ta"}                                  # the Part 2 speaker

_study_path = C.path_of
C.path_of = lambda name: G.path_of(name) if G.path_of(name).exists() else _study_path(name)   # this run's sets load like the study's


# ------------------------------------------------------------------------------------------------------- text side
def handoff_of(case: dict, strict: bool = True):
    """The sidecar of a case. ``strict``: the frozen text must still be what the frontend writes (the evaluation sets).
    Not strict (the pilot, on the study's development sets, some frozen under an older renderer): whatever the
    frontend writes now; the text used is in requests.jsonl either way."""
    if strict:
        return C.handoff(case)
    return build_handoff(case["text"], case["labels"], case["pair"], case.get("word_native"))


def placeable(h) -> set:
    """Boundary indices (``Handoff.boundaries()``'s ``index``, the one ``measure`` uses) where a tag can be written:
    the word after the boundary starts a piece of the current handoff text and a space stands before it. A glued
    ending (stem and ending written as one word) has no such place."""
    starts = {i for i, sep, _ in h.pieces("current") if sep == " "}
    return {b.index for b in h.boundaries() if b.right in starts}


def tagged_handoff(h, tags: dict) -> str:
    """The current handoff text with ``<|bnd_k|>`` written before the word after boundary ``index`` for every entry of
    ``tags`` ({boundary index: bin}). Refuses a tag that has no place (``placeable``): nothing is skipped silently."""
    tags = {int(i): int(k) for i, k in tags.items()}
    lost = sorted(set(tags) - placeable(h))
    if lost:
        raise ValueError(f"no place in the handoff text for a tag at boundaries {lost}")
    after = {b.right: b.index for b in h.boundaries()}
    out, written = [], []
    for i, sep, piece in h.pieces("current"):
        n = after.get(i)
        if n in tags:
            out.append(" " + LD.tag(tags[n]))
            written.append(n)
        out.append(sep + piece)
    text = "".join(out)
    if LD.strip_tags(text) != h.text("current") or written != sorted(tags) or LD.tags_in(text) != [tags[n] for n in written]:
        raise ValueError("the tags are not in the text in boundary order, or they changed it")
    return text


def stored(tags: dict) -> dict:
    """{boundary index: bin} as a request keeps it (JSON keys are strings)."""
    return {str(i): int(k) for i, k in sorted((int(i), k) for i, k in tags.items())}


def plain_boundaries(h) -> list:
    """Boundary indices of the study's class ``plain``: no mark (in the handoff or the source), outside every protected
    group, not at a group's edge, no change of script, not glued."""
    ok = placeable(h)
    return [b.index for b in h.boundaries() if b.index in ok and M.boundary_class(dataclasses.asdict(b)) == "plain"]


def rule_tags(h) -> dict:
    """A tag for every boundary that can take one, from the text alone: bnd_3 at a minor mark, bnd_4 at a major one,
    bnd_0 elsewhere. The pilot's arm F uses it around the probed places; the stand-in when no Track P tags are given."""
    ok = placeable(h)
    return {b.index: MARK_BIN[b.mark] for b in h.boundaries() if b.index in ok}


def probe_tags(case_id: str, eligible: list, per_side: int = 2) -> dict | None:
    """``per_side`` places for bnd_3 / bnd_4 and as many for bnd_0 among ``eligible``, no two next to each other, drawn
    with seed 4. None when the reply has too few such places."""
    order = sorted(eligible)
    rng_for("pgoal_l3", "probe", case_id).shuffle(order)
    picked = []
    for i in order:
        if all(abs(i - j) >= 2 for j in picked):
            picked.append(i)
        if len(picked) == 2 * per_side:
            break
    if len(picked) < 2 * per_side:
        return None
    high, zero = sorted(picked[:per_side]), sorted(picked[per_side:])
    bins = {i: HIGH[n % 2] for n, i in enumerate(high)}
    bins.update({i: 0 for i in zero})
    return {"high": high, "zero": zero, "bins": {str(i): k for i, k in sorted(bins.items())}}


TAG_SOURCE = {"how": None, "rows": {}}


def tags_for(case: dict, h) -> dict:
    """THE HOOK: {boundary index: bin} from Track P's model, one entry for **every** boundary that can take a tag
    (``placeable``); a null there is refused. Filled from a file (``--tags file.jsonl``, rows ``{"id": case id,
    "tags": [bin | null per boundary of Handoff.boundaries()]}``) that the orchestrator writes with the promoted P
    model; an entry at a boundary with no place for a tag (a glued ending) is left out and the request lists that
    boundary under ``untaggable``. ``--tags rule`` is the text-only stand-in (smoke runs)."""
    if TAG_SOURCE["how"] == "rule":
        return rule_tags(h)
    if TAG_SOURCE["how"] == "file":
        tags, ok = TAG_SOURCE["rows"][case["id"]], placeable(h)
        if len(tags) != len(h.boundaries()):
            raise ValueError(f"{case['id']}: {len(tags)} tags for {len(h.boundaries())} boundaries")
        missing = [i for i in sorted(ok) if tags[i] is None]
        if missing:
            raise ValueError(f"{case['id']}: no tag at boundaries {missing}; arm T needs one at every boundary")
        return {i: int(tags[i]) for i in sorted(ok)}
    raise NotImplementedError("no tag source: pass --tags <file from Track P's model> or --tags rule")


def load_tags(arg: str | None):
    if arg == "rule":
        TAG_SOURCE.update(how="rule", rows={})
    elif arg:
        rows = {r["id"]: r["tags"] for r in LD.read_jsonl(arg)}
        TAG_SOURCE.update(how="file", rows=rows, sha256=hashlib.sha256(Path(arg).read_bytes()).hexdigest(), path=str(arg))


def with_l3(row: dict, **l3) -> dict:
    return dict(row, l3=l3)


def pilot_requests(lang: str, voices, n: int = 30, per_side: int = 2) -> list:
    design, rows, picked = f"l3_pilot_{lang}", [], 0
    cases = [dict(c, _set=f"{lang}_{v}") for v in PILOT_SETS for c in C.load(f"{lang}_{v}")]
    cases.sort(key=lambda c: (rng_for("pgoal_l3", "pilot", c["id"]).random(), c["id"]))
    for case in cases:
        h = handoff_of(case, strict=False)
        probe = probe_tags(case["id"], plain_boundaries(h), per_side)
        if probe is None:
            continue
        mine = {int(i): k for i, k in probe["bins"].items()}
        tags = {"S": mine, "F": {**rule_tags(h), **mine}}
        for voice in voices:
            for arm in ("S", "F"):
                rows.append(with_l3(D.reply(design, case, arm, "current", voice, 0, h, text=tagged_handoff(h, tags[arm]), gen=D.NO_CHUNK),
                                    model="adapter", plain=h.text("current"), probe=probe, tags=stored(tags[arm]), prompt_tagged=arm == "F"))
        picked += 1
        if picked == n:
            break
    return rows


def eval_requests(lang: str, voices, reps: int = 1) -> list:
    """Arms A (base, current handoff), U (adapter, no tag), T (adapter, a tag at every boundary that can take one);
    none of them chunked (README L3-2 e). One seed per (reply, voice, arm) by default (L3-1 v)."""
    design, rows = f"l3_eval_{lang}", []
    for case in (dict(c, _set=f"{lang}_v20") for c in G.load(f"{lang}_v20")):
        h = handoff_of(case)
        tags = tags_for(case, h)
        ok = placeable(h)
        if set(tags) != ok:
            raise ValueError(f"{case['id']}: tags at {sorted(set(tags) ^ ok)} missing or without a place")
        untaggable = sorted({b.index for b in h.boundaries()} - ok)
        tagged = tagged_handoff(h, tags)
        for voice in voices:
            for rep in range(reps):
                rows.append(with_l3(D.reply(design, case, "A", "current", voice, rep, h, gen=D.NO_CHUNK), model="base", plain=h.text("current")))
                rows.append(with_l3(D.reply(design, case, "U", "current", voice, rep, h, gen=D.NO_CHUNK), model="adapter", plain=h.text("current")))
                rows.append(with_l3(D.reply(design, case, "T", "current", voice, rep, h, text=tagged, gen=D.NO_CHUNK), model="adapter",
                                    plain=h.text("current"), tags=stored(tags), untaggable=untaggable, prompt_tagged=True))
    return rows


def removal_requests(n: int = 20) -> list:
    """``n`` replies, half per language, the Part 2 speaker, the frozen handoff text of the study's first development
    sets (text only: no handoff is rebuilt, so an old renderer's freeze is no obstacle)."""
    rows = []
    for lang in ("hi", "ta"):
        for case in list(C.load(f"{lang}_v1"))[:n // 2]:
            voice = FAST[lang]
            rows.append({"id": f"{case['id']}.A.{voice}.r0", "design": "l3_removal", "kind": "reply", "case": case["id"], "cases": f"{lang}_v1", "arm": "A",
                             "policy": "current", "voice": voice, "language": lang, "rep": 0, "seed": D.seed_for(case["id"], voice, 0), "text": case["expected"],
                             "gen": {}, "speed": None, "segments": None})
    return rows


def case_table(requests, strict: bool = True) -> dict:
    """``job.case_table`` with a choice of handoff builder (same fields, so ``measure`` reads it)."""
    out = {}
    for name, cid in sorted({(r["cases"], r["case"]) for r in requests}):
        case = next(c for c in C.load(name) if c["id"] == cid)
        h = handoff_of(case, strict)
        ws = h.words()
        pos = {tok: n for n, tok in enumerate(ws)}
        out[cid] = {
            "id": cid, "pair": case["pair"], "kind": case["kind"], "control_of": case["control_of"], "final": case["final"], "raw": case["text"],
            "tagged": h.tagged, "texts": {p: h.text(p) for p in D.TEXT_ARMS.values()},
            "words": [h.tokens[i].core for i in ws], "syllables": [B.syllables(h.tokens[i].core) for i in ws],
            "lang": [h.tokens[i].lang for i in ws], "group": [h.tokens[i].group for i in ws], "kind_of": [h.tokens[i].kind for i in ws],
            "typ": [h.tokens[i].typ for i in ws],
            "boundaries": [dict(dataclasses.asdict(b), left=pos[b.left], right=pos[b.right]) for b in h.boundaries()],
            "groups": [dict(g, tokens=[pos[t] for t in g["tokens"]]) for g in h.groups()], "facts": case["facts"]}
    return out


# ------------------------------------------------------------------------------------------------------ the rules
def token_effect(requests, align: dict) -> dict:
    """README L3 rule 2 (with L3-2 c) from a pilot run's rows. Per (language, voice, arm): the reply-level difference
    "share of its bnd_3/4 places with a pause >= 150 ms" minus "share of its bnd_0 places with one" (admitted aligner:
    dual, edges, all silent time; places next to a low-confidence word left out), the study's paired bootstrap over
    replies. ``gate``: arm S per language. Pass = point estimate >= 0.5 and paired lower bound >= 0.3 over at least
    25 replies with a measurable probed place on both sides; fewer is "not measurable" (= stop L3)."""
    cells = {}
    for r in requests:
        probe, row = (r.get("l3") or {}).get("probe"), align.get(r["id"])
        if not probe or row is None:
            continue
        gaps, _ = M.gaps_of(row, "dual", "edges")
        if gaps is None:
            continue
        conf = row["dual"]["confidence"]
        heard = lambda idx, conf=conf, gaps=gaps: [gaps[i] >= A.PAUSE_S - M.EPS for i in idx if min(conf[i], conf[i + 1]) >= M.LOW_CONFIDENCE]
        high, zero = heard(probe["high"]), heard(probe["zero"])
        if not high or not zero:
            continue
        cell = cells.setdefault((r["language"], r["voice"], r["arm"]), {})
        cell.setdefault(r["case"], []).append((sum(high) / len(high), sum(zero) / len(zero)))
    out, gate = [], []
    for (lang, voice, arm), by_case in sorted(cells.items()):
        diffs = [float(np.mean([h - z for h, z in clips])) for _, clips in sorted(by_case.items())]
        stat = M.bootstrap(diffs, f"l3_token_effect|{lang}|{voice}|{arm}")
        if len(diffs) < GATE_REPLIES:
            verdict = "not measurable"
        else:
            verdict = "pass" if stat["mean"] >= GATE_POINT and stat["lo"] >= GATE_LOWER else "fail"
        out.append({"language": lang, "voice": voice, "arm": arm, "replies": len(diffs),
                        "rate_high": round(float(np.mean([h for clips in by_case.values() for h, _ in clips])), 4),
                        "rate_zero": round(float(np.mean([z for clips in by_case.values() for _, z in clips])), 4),
                        "difference": stat, "verdict": verdict})
        if arm == "S":
            gate.append({"language": lang, "voice": voice, "arm": arm, "replies": len(diffs), "point": stat.get("mean"), "lower": stat.get("lo"), "verdict": verdict})
    asked = sorted({(r["language"], r["voice"]) for r in requests if (r.get("l3") or {}).get("probe") and r["arm"] == "S"})
    for lang, voice in asked:                                                # an arm S with no measurable reply at all
        if not any((g["language"], g["voice"]) == (lang, voice) for g in gate):
            gate.append({"language": lang, "voice": voice, "arm": "S", "replies": 0, "point": None, "lower": None, "verdict": "not measurable"})
    return {"rule": f"arm S: pause rate at bnd_3/bnd_4 minus at bnd_0, point >= {GATE_POINT} and paired lower bound >= {GATE_LOWER} "
                     f"over >= {GATE_REPLIES} measurable replies (README L3-2 c)",
                "cells": out, "gate": sorted(gate, key=lambda g: (g["language"], g["voice"])),
                "passed": bool(gate) and all(g["verdict"] == "pass" for g in gate)}


def difference(a: np.ndarray, b: np.ndarray) -> float:
    """Largest absolute sample difference of two waveforms (inf when their lengths differ)."""
    return float(np.max(np.abs(a - b))) if a.shape == b.shape and a.size else (0.0 if a.shape == b.shape else float("inf"))


def removal_verdict(base_vs_base: list, unloaded_vs_base: list, table_same: bool, state_same: bool,
                    raw_base: list | None = None, raw_unloaded: list | None = None) -> dict:
    """README L3 rule 1 from the per-reply differences of the returned waveforms (0.0 = bit-identical). When the base is
    not bit-identical with itself the range is read on the waveforms before the generator's own silence trimming
    (``raw_*``: a fixed frame count, so the lengths agree); a difference of inf (other lengths) fails."""
    base_exact, unloaded_exact = all(d == 0.0 for d in base_vs_base), all(d == 0.0 for d in unloaded_vs_base)
    range_base, range_unloaded = (raw_base, raw_unloaded) if raw_base is not None and raw_unloaded is not None else (base_vs_base, unloaded_vs_base)
    if base_exact:
        branch, passed = "base is bit-identical with itself", unloaded_exact and table_same and state_same
    else:
        branch = "base is not bit-identical with itself"
        finite = all(np.isfinite(d) for d in list(range_base) + list(range_unloaded))
        passed = bool(state_same and table_same and finite and max(range_unloaded) <= max(range_base))
    return {"branch": branch, "passed": bool(passed), "base_identical": base_exact, "unloaded_identical": unloaded_exact, "table_same": bool(table_same),
                "state_same": bool(state_same), "replies": len(base_vs_base), "base_range": max(range_base), "unloaded_range": max(range_unloaded)}


def ratio_bootstrap(top: list, bottom: list, name: str, n: int = 10000) -> dict:
    """mean(top) / mean(bottom) over the same replies with a percentile interval from resampling replies together
    (seed 4). No ratio when the bottom mean is zero."""
    t, b = np.asarray(top, dtype=float), np.asarray(bottom, dtype=float)
    if t.size == 0 or b.mean() == 0:
        return {"n": int(t.size), "top": round(float(t.mean()), 4) if t.size else None, "bottom": 0.0 if t.size else None}
    idx = np.random.default_rng(rng_for("prosody_bootstrap", name).getrandbits(32)).integers(0, t.size, (n, t.size))
    tops, bottoms = t[idx].mean(axis=1), b[idx].mean(axis=1)
    ratios = np.where(bottoms > 0, tops / np.where(bottoms > 0, bottoms, 1.0), np.inf)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"n": int(t.size), "top": round(float(t.mean()), 4), "bottom": round(float(b.mean()), 4), "ratio": round(float(t.mean() / b.mean()), 4),
                "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def paired(by_case_a: dict, by_case_b: dict, name: str) -> dict:
    """Bootstrap of a - b over the replies both have."""
    cases = sorted(set(by_case_a) & set(by_case_b))
    return M.bootstrap([by_case_a[c] - by_case_b[c] for c in cases], name)


def l3_rule(requests: dict, clips: list, bounds: list, asr: list, speaker: list, fast=None) -> dict:
    """README L3 rule 4 with Amendment L3-2, per voice of one run (= one language). Inputs: the run's requests by id,
    ``measure.clip_rows`` (clips, boundaries), ``secondary.asr_rows`` and ``speaker_check``'s rows. Repeats are
    averaged within a reply; intervals are the study's bootstrap over replies.

    untagged parity  U against A: facts-heard share, paired lower bound >= -0.02; F3: ECAPA to the enrollment (the
                     prompt audio when no enrollment column exists), paired lower bound >= -0.03 and no U clip under 0.5.
    tagged marks     T: share of marked boundaries (minor, major; confidently aligned) with a pause >= 150 ms >= 0.90,
                     every T clip generated in one call.
    slow voices      (every voice but the Part 2 speaker) unplanned pauses per reply, T over A, ratio of means,
                     bootstrap upper bound <= 0.5; facts heard T against A paired lower bound >= -0.02. Unplanned in T:
                     a pause at an unmarked boundary not tagged bnd_3 / bnd_4 (a boundary that could take no tag counts);
                     in A: every pause at an unmarked boundary.
    first audio      T is one call (one piece, not chunked, not segmented)."""
    fast = set(FAST.values()) if fast is None else set(fast)

    def mean_by_case(rows, arm, voice, value):
        per = {}
        for r in rows:
            if r["arm"] == arm and r["voice"] == voice and value(r) is not None:
                per.setdefault(r["case"], []).append(value(r))
        return {c: float(np.mean(v)) for c, v in per.items()}

    facts = lambda r: int(r["facts_heard"]) / int(r["facts"]) if int(r["facts"]) else None
    field = "similarity_enrollment" if speaker and all("similarity_enrollment" in r for r in speaker) else "similarity"
    planned = {rid: {int(i) for i, k in ((r.get("l3") or {}).get("tags") or {}).items() if int(k) in HIGH} for rid, r in requests.items()}
    unplanned = {}
    for b in bounds:
        if b["cls"] in M.UNMARKED and b["sure"]:
            hit = bool(b["pause"]) and b["index"] not in planned.get(b["id"], set())
            unplanned[b["id"]] = unplanned.get(b["id"], 0) + int(hit)
    aligned = [dict(c, unplanned=unplanned.get(c["id"], 0)) for c in clips if c["aligned"]]
    out = {}
    for voice in sorted({c["voice"] for c in clips}):
        v, lines = {}, []
        f = {arm: mean_by_case(asr, arm, voice, facts) for arm in "AUT"}
        e = {arm: mean_by_case(speaker, arm, voice, lambda r: r.get(field)) for arm in "AUT"}
        v["parity_facts"] = paired(f["U"], f["A"], f"l3_rule|{voice}|U-A|facts")
        v["parity_speaker"] = dict(paired(e["U"], e["A"], f"l3_rule|{voice}|U-A|{field}"), field=field,
                                   lowest=min((r[field] for r in speaker if r["arm"] == "U" and r["voice"] == voice), default=None))
        ok_facts = bool(v["parity_facts"].get("n")) and v["parity_facts"]["lo"] >= -0.02
        ok_f3 = bool(v["parity_speaker"].get("n")) and v["parity_speaker"]["lo"] >= -0.03 and v["parity_speaker"]["lowest"] >= 0.5
        measured = lambda stat: "not measurable" if not stat.get("n") else None
        lines.append(("untagged parity: facts heard", measured(v["parity_facts"]) or ("pass" if ok_facts else "fail"),
                      f"U - A {v['parity_facts'].get('mean')} [{v['parity_facts'].get('lo')}, {v['parity_facts'].get('hi')}], n {v['parity_facts'].get('n')}"))
        lines.append(("untagged parity: F3", measured(v["parity_speaker"]) or ("pass" if ok_f3 else "fail"),
                      f"U - A {v['parity_speaker'].get('mean')} [{v['parity_speaker'].get('lo')}, {v['parity_speaker'].get('hi')}], lowest U clip {v['parity_speaker']['lowest']} ({field})"))
        marks = [b for b in bounds if b["arm"] == "T" and b["voice"] == voice and b["cls"] in M.MARKED and b["sure"]]
        t_clips = [c for c in clips if c["arm"] == "T" and c["voice"] == voice]
        one_call = bool(t_clips) and all(c["pieces"] == 1 and not c["chunked"] for c in t_clips)
        share = sum(bool(b["pause"]) for b in marks) / len(marks) if marks else None
        v["tagged_marks"] = {"marks": len(marks), "with_pause": sum(bool(b["pause"]) for b in marks), "share": None if share is None else round(share, 4), "one_call": one_call}
        lines.append(("tagged: marks with a pause", "not measurable" if share is None else ("pass" if share >= 0.90 and one_call else "fail"),
                      f"{v['tagged_marks']['with_pause']} of {len(marks)} = {v['tagged_marks']['share']}, one call {one_call}"))
        lines.append(("first audio = one call", "not measurable" if not t_clips else ("pass" if one_call else "fail"),
                      f"{len(t_clips)} T clips, first audio {round(float(np.mean([c['first_audio_seconds'] for c in t_clips])), 3) if t_clips else None} s"))
        if voice not in fast:
            up = {arm: mean_by_case(aligned, arm, voice, lambda r: r["unplanned"]) for arm in "AT"}
            cases = sorted(set(up["A"]) & set(up["T"]))
            v["unplanned_ratio"] = ratio_bootstrap([up["T"][c] for c in cases], [up["A"][c] for c in cases], f"l3_rule|{voice}|T/A|unplanned")
            v["tagged_facts"] = paired(f["T"], f["A"], f"l3_rule|{voice}|T-A|facts")
            r_ok = v["unplanned_ratio"].get("hi") is not None and v["unplanned_ratio"]["hi"] <= 0.5
            f_ok = bool(v["tagged_facts"].get("n")) and v["tagged_facts"]["lo"] >= -0.02
            lines.append(("slow voice: unplanned pauses halved", "not measurable" if "ratio" not in v["unplanned_ratio"] else ("pass" if r_ok else "fail"),
                          (f"T {v['unplanned_ratio'].get('top')} / A {v['unplanned_ratio'].get('bottom')} per reply = {v['unplanned_ratio'].get('ratio')}, "
                          f"upper {v['unplanned_ratio'].get('hi')}, n {v['unplanned_ratio'].get('n')}")))
            lines.append(("slow voice: facts heard", measured(v["tagged_facts"]) or ("pass" if f_ok else "fail"),
                          f"T - A {v['tagged_facts'].get('mean')} [{v['tagged_facts'].get('lo')}, {v['tagged_facts'].get('hi')}]"))
        v["lines"] = [{"criterion": name, "verdict": verdict, "detail": detail} for name, verdict, detail in lines]
        v["slow"] = voice not in fast
        v["passed"] = all(verdict == "pass" for _, verdict, _ in lines)
        out[voice] = v
    return out


def run_rule(a):
    """CPU: ``rule <run out> --speaker <speaker.jsonl>`` after the run was pulled and ``speaker_check`` was run on it."""
    from eval.experiments.prosody_research import secondary
    out = Path(a.out)
    run = M.Run(out)
    clips, bounds = M.clip_rows(run, "dual", "edges")
    speaker = [r for r in LD.read_jsonl(a.speaker) if r["id"] in run.requests]
    result = l3_rule(run.requests, clips, bounds, secondary.asr_rows(run), speaker)
    J.write_json(out / "l3_rule.json", result)
    for voice, v in result.items():
        for line in v["lines"]:
            print(f"{voice:24s} {line['verdict']:15s} {line['criterion']}: {line['detail']}")
        print(f"{voice:24s} {'PASS' if v['passed'] else 'NOT PASSED'} ({'slow' if v['slow'] else 'Part 2 speaker'})")


# -------------------------------------------------------------------------------------------------------- GPU side
def manifest_of(a) -> dict:
    return {"models": {"tts": str(a.tts), "aligner": str(a.aligner), "asr": str(a.asr)}, "data": {"voices": str(a.voices)},
                "git_sha": a.git_sha, "remote_workspace": str(a.workspace)}


def guard(a):
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    if not Path(a.out).resolve().is_relative_to(Path(a.workspace).resolve()):
        raise SystemExit("outputs must stay inside this run's own workspace")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA allocation required")


def frames_for(model, prompt, plain: str) -> int:
    return int(model._estimate_target_tokens(plain, prompt.ref_text, int(prompt.ref_audio_tokens.size(-1))))


def generate(model, r, prompts, tagged_prompts=None, shares=None, max_seconds: float = MAX_ONE_CALL_S):
    """One clip through the study's instrumented path. A request with tags (in its text or its prompt) is given the
    frames of its untagged text under the untagged prompt; one that would need more than ``max_seconds`` in its one
    call is refused, never chunked. -> (final, raw, facts, seconds)."""
    import torch
    prompt, cfg, l3 = prompts[r["voice"]], J.generation_config(r["gen"]), r.get("l3") or {}
    duration = expected = None
    if LD.tags_in(r["text"]) or l3.get("prompt_tagged"):
        rate = float(model.audio_tokenizer.config.frame_rate)
        expected = frames_for(model, prompt, l3["plain"])
        if expected / rate > max_seconds:
            raise ValueError(f"{r['id']}: {expected / rate:.1f} s is more than one call is given ({max_seconds:.0f} s); a tagged reply is not chunked")
        duration = (expected + 0.5) / rate
        if l3.get("prompt_tagged") and tagged_prompts and r["voice"] in tagged_prompts:
            prompt = tagged_prompts[r["voice"]]
    torch.manual_seed(r["seed"])
    t0 = time.monotonic()
    final, raw, facts = J.traced_generate(model, r["text"], r["language"], prompt, cfg, speed=r["speed"], duration=duration)
    torch.cuda.synchronize()
    seconds = time.monotonic() - t0
    if facts["chunked"] and r["gen"].get("audio_chunk_threshold"):
        raise ValueError(f"{r['id']}: generated in pieces although its request forbids chunking")
    if expected is not None and not facts["chunked"] and facts["frames"] != expected:
        raise ValueError(f"{r['id']}: {facts['frames']} frames, the untagged text has {expected}")
    tagged_prompt = bool(duration is not None and prompt is not prompts[r["voice"]])
    facts.update(requested_seconds=duration, prompt_tagged=tagged_prompt,
                 prompt_tagged_share=(shares or {}).get(r["voice"], 0.0) if l3.get("prompt_tagged") else None)
    return final, raw, facts, seconds


def synth(out, requests, model, prompts, which, tagged_prompts=None, shares=None, max_seconds: float = MAX_ONE_CALL_S):
    (out / "wav").mkdir(exist_ok=True)
    (out / "raw").mkdir(exist_ok=True)
    ledger, rate = J.Ledger(out / "tts.jsonl"), int(model.sampling_rate)
    todo = [r for r in requests if r["l3"]["model"] == which and r["id"] not in ledger.rows]
    J.log(stage="tts", model=which, todo=len(todo), done=len(ledger.rows))
    for n, r in enumerate(todo):
        final, raw, facts, seconds = generate(model, r, prompts, tagged_prompts, shares, max_seconds)
        if not final.size or not np.isfinite(final).all() or not np.any(final):
            raise ValueError(f"{r['id']}: empty, non-finite or silent waveform")
        wav, flac = out / "wav" / f"{r['id']}.wav", out / "raw" / f"{r['id']}.flac"
        J.write_wav(wav, final, rate)
        J.write_wav(flac, raw, rate, flac=True)
        ledger.add(J.tts_row(r, dict(facts, l3_model=which), final, raw, rate, seconds, J.sha(wav), J.sha(flac)))
        if n % 25 == 0:
            J.log(stage="tts", model=which, complete=n + 1, remaining=len(todo) - n - 1)


def tag_prompts(model, prompts, voice_info, aligner_path, out) -> tuple[dict, dict]:
    """({voice: its prompt with the transcript tagged}, {voice: share of its boundaries that carry a tag}). The bins are
    measured on the prompt as the model hears it (the package's own level rule and silence trimming), with aligner A
    alone: there is no second aligner at inference. A boundary A is unsure of still takes A's bin (counted under
    ``unsure``); a prompt A cannot align word for word stays untagged (share 0). Written to ``prompt_tags.json`` and,
    per clip, to ``tts.jsonl`` (``prompt_tagged_share``)."""
    import torch
    from omnivoice.utils.audio import load_audio, remove_silence

    from eval.experiments.prosody_goal import p_align as P
    from eval.experiments.prosody_goal import p_text as T
    from eval.experiments.prosody_research import natural as N
    sr, made, record, mms, shares = int(model.sampling_rate), {}, {}, None, {}
    for vid in sorted(prompts):
        lang, prompt = voice_info[vid]["language"], prompts[vid]
        if lang not in P.ADAPTER:
            continue
        wave = load_audio(voice_info[vid]["path"], sr)
        rms = float(np.sqrt(np.mean(wave ** 2)))
        wave = wave * 0.1 / rms if 0 < rms < 0.1 else wave
        wave = np.asarray(remove_silence(wave, sr, mid_sil=200, lead_sil=100, trail_sil=200)).reshape(-1).astype(np.float32)
        parsed = T.parse("rasa", lang, prompt.ref_text, tags=False)
        wave16 = P.to_16k(wave, sr)
        mms = mms or P.MMS.load(aligner_path, lang)
        mms.use(P.ADAPTER[lang])
        native = mms.emissions([wave16])[0]
        mms.use("eng")
        english = mms.emissions([wave16])[0]
        a = J.align_clip(parsed["words"], native, mms.vocabs[P.ADAPTER[lang]], english, mms.vocabs["eng"])
        pieces = prompt.ref_text.split()
        if a["unaligned"] or any(t is None for t in a["times"]) or len(pieces) != len(parsed["words"]):
            record[vid] = {"tagged": False, "tagged_share": 0.0, "why": "the transcript could not be aligned word for word"}
            shares[vid] = 0.0
            continue
        rows = N.boundary_rows([{"id": vid, "speaker": vid, "words": parsed["words"], "marks": parsed["marks"], "syllables": parsed["syllables"],
                                     "times": a["times"], "confidence": a["confidence"], "silences": [list(s) for s in A.silences(wave, sr)]}])
        rows = sorted(rows, key=lambda r: r["index"])
        bins = [P.pause_bin(r["gap"]) for r in rows]
        text = LD.tag_text(pieces, bins)
        made[vid] = dataclasses.replace(prompt, ref_text=text)
        shares[vid] = round(sum(k is not None for k in bins) / max(len(bins), 1), 4)
        record[vid] = {"tagged": True, "tagged_share": shares[vid], "unsure": sum(not r["sure"] for r in rows), "ref_text": text, "bins": bins,
                           "seconds": round(wave.size / sr, 3)}
    del mms
    torch.cuda.empty_cache()
    J.write_json(out / "prompt_tags.json", record)
    return made, shares


def model_digests(model) -> dict:
    from eval.experiments.prosody_goal import l3_train as L
    return {"state": L.state_sha256(model), "table": L.tensor_sha256(model.llm.get_input_embeddings().weight)}


def load_base(a, requests):
    """(model, prompts, voice info, digest of the weights file); refuses a checkpoint other than the served one."""
    manifest = manifest_of(a)
    digest = J.sha(Path(a.tts) / "model.safetensors")
    if digest != a.base_sha256:
        raise SystemExit(f"model.safetensors is {digest}, the served checkpoint is {a.base_sha256}")
    model = J.load_generator(manifest)
    prompts, info = J.make_prompts(model, requests, manifest, Path(__file__).resolve().parents[3])
    return model, prompts, info, digest


def put_adapter(a, model, base_sha256, seed=4):
    """Attach ``--adapter``; with none (the removal smoke before any training) a random one whose LoRA is not zero."""
    import torch

    from eval.experiments.prosody_goal import l3_train as L
    tokenizer = model.text_tokenizer
    if a.adapter:
        handle, info = L.load(model, tokenizer, a.adapter, base_sha256)
    else:
        gen = torch.Generator().manual_seed(seed)
        table = model.llm.get_input_embeddings().weight
        rows = L.init_rows(table, tokenizer) + 0.02 * torch.randn(len(LD.TOKENS), table.size(1), generator=gen)
        handle, info = L.attach(model, tokenizer, rows=rows, lora=L.LORA), {"random": True}
        with torch.no_grad():
            for name, p in sorted(model.named_parameters()):
                if "lora_B" in name:
                    p.copy_((0.02 * torch.randn(p.shape, generator=gen)).to(p))
    model.eval()
    return handle, info


def adapter_identity(adapter) -> dict:
    """What names one exact adapter: the digest of its manifest (which lists the digest of every file of it) and a
    folder name made of its run, its checkpoint and that digest. No adapter: the random one of the first smoke."""
    if adapter is None:
        return {"name": "random", "sha256": None, "path": None}
    adapter = Path(adapter)
    digest = J.sha(adapter / "l3_manifest.json")
    return {"name": f"{adapter.resolve().parent.name}_{adapter.name}_{digest[:10]}", "sha256": digest, "path": str(adapter)}


def removal_passed(root, adapter) -> dict:
    """The removal record of this exact adapter, or the reason there is none that passed (README L3-2 f)."""
    who = adapter_identity(adapter)
    path = Path(root) / who["name"] / "removal.json"
    if not path.exists():
        raise SystemExit(f"no removal test of this adapter ({path}): run MODE=removal with ADAPTER={adapter} first")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not record.get("passed") or (record.get("adapter") or {}).get("sha256") != who["sha256"]:
        raise SystemExit(f"the removal test at {path} did not pass or is of another adapter")
    return {"path": str(path), "job_id": record.get("job_id"), "branch": record.get("branch"), "adapter_sha256": who["sha256"]}


def bind(out, requests, a, model, voice_info, extra) -> dict:
    import omnivoice
    import torch
    from omnivoice import OmniVoiceGenerationConfig
    manifest = manifest_of(a)
    report = {"design": requests[0]["design"], "requests_sha256": D.digest(requests), "git_sha": a.git_sha, "hostname": socket.gethostname(),
                  "job_id": os.environ.get("JOB_ID"), "python": sys.executable,
                  "versions": {n: metadata.version(n) for n in ("torch", "transformers", "numpy", "torchaudio", "soundfile", "omnivoice", "librosa", "peft")},
                  "gpu": torch.cuda.get_device_name(0), "omnivoice_code": {"imported": J.code_digest(Path(omnivoice.__file__).parent)},
                  "models": {k: J.fingerprint(v) for k, v in manifest["models"].items()},
                  "generator": {"dtype": "float16", "frame_rate": float(model.audio_tokenizer.config.frame_rate), "sampling_rate": int(model.sampling_rate),
                                 "hop_length": int(model.audio_tokenizer.config.hop_length), "defaults": dataclasses.asdict(OmniVoiceGenerationConfig()),
                                 "normalize_text": False, "batch_size": 1, "load_asr": False,
                                 "seeding": "torch.manual_seed(seed) before each clip; the generator draws only from torch"},
                  "voices": voice_info, "l3": extra}
    J.write_json(out / "bind.json", report)
    return report


def run_removal(a):
    guard(a)
    import torch

    from eval.experiments.prosody_goal import l3_train as L
    who = adapter_identity(a.adapter)
    out = Path(a.out) / who["name"]                                          # one folder per exact adapter: nothing is overwritten
    if (out / "removal.json").exists() and not a.again:
        raise SystemExit(f"{out}/removal.json exists: this adapter was tested already (--again to test it once more)")
    out.mkdir(parents=True, exist_ok=True)
    requests = removal_requests(a.n)
    model, prompts, _info, digest = load_base(a, requests)
    before = model_digests(model)
    raws = []

    def run(rows, keep=True):
        got = {}
        for r in rows:
            final, raw, _, _ = generate(model, r, prompts)
            got[r["id"]] = final
            if keep:
                raws.append((r["id"], raw))
        return got

    first, second = run(requests), run(requests)
    handle, adapter = put_adapter(a, model, digest)
    sample = [LD.tag_text(r["text"].split(), [k % LD.BINS for k in range(len(r["text"].split()) - 1)]) for r in requests[:4]]
    tokens = L.check_tokenizer(handle.base_tokenizer, handle.tokenizer, handle.ids, sample + [r["text"] for r in requests])
    loaded = run(requests[:3], keep=False)                                  # the adapter on, untagged text
    probe = with_l3(dict(requests[0], text=sample[0]), plain=requests[0]["text"])
    tagged_wave = generate(model, probe, prompts)[0]                        # the adapter on, a tag at every boundary: the token path runs
    L.detach(handle)
    after = model_digests(model)
    third = run(requests)
    ids = [r["id"] for r in requests]
    n = len(ids)
    raw1, raw2, raw3 = (dict(raws[k * n:(k + 1) * n]) for k in range(3))     # before the generator's own trimming: a fixed frame count
    verdict = removal_verdict([difference(first[i], second[i]) for i in ids], [difference(first[i], third[i]) for i in ids],
                              table_same=before["table"] == after["table"], state_same=before["state"] == after["state"],
                              raw_base=[difference(raw1[i], raw2[i]) for i in ids], raw_unloaded=[difference(raw1[i], raw3[i]) for i in ids])
    report = dict(verdict, base_sha256=digest, digests_before=before, digests_after=after,
                  adapter=dict(who, random=a.adapter is None, step=adapter.get("step")),
                  adapter_changed_output=[difference(first[r["id"]], loaded[r["id"]]) != 0.0 for r in requests[:3]], tokenizer=tokens,
                  tagged_clip={"samples": int(tagged_wave.size), "finite": bool(np.isfinite(tagged_wave).all())},
                  clips={i: {"samples": int(first[i].size), "sha256": hashlib.sha256(np.ascontiguousarray(first[i], dtype="<f4").tobytes()).hexdigest(),
                                 "base_vs_base": difference(first[i], second[i]), "unloaded_vs_base": difference(first[i], third[i]),
                                 "raw_base_vs_base": difference(raw1[i], raw2[i]), "raw_unloaded_vs_base": difference(raw1[i], raw3[i])} for i in ids},
                  seeds={r["id"]: r["seed"] for r in requests}, job_id=os.environ.get("JOB_ID"), git_sha=a.git_sha,
                  versions={n: metadata.version(n) for n in ("torch", "transformers", "omnivoice", "peft")}, gpu=torch.cuda.get_device_name(0))
    if not any(report["adapter_changed_output"]):
        report.update(passed=False, why="the adapter left the output unchanged while it was on: the test would not see a left-over adapter")
    J.write_json(out / "removal.json", report)
    J.log(**{k: v for k, v in report.items() if k != "clips"})
    if not report["passed"]:
        raise SystemExit("removal test FAILED: L3 stops (README L3 rule 1)")


def run_generation(a, mode: str):
    guard(a)
    import torch

    from eval.experiments.prosody_goal import l3_train as L
    load_tags(a.tags)
    removal = removal_passed(a.removal_root, a.adapter)                      # README L3-2 (f): no audio from an adapter not shown removable
    declared = [FAST[a.lang]] if mode == "pilot" else [FAST[a.lang]] + list(D.HELD_OUT_SLOW[a.lang])     # L3-1 (ii): the pilot has one voice
    voices = a.voice_list.split(",") if a.voice_list else declared
    requests = pilot_requests(a.lang, voices, a.n) if mode == "pilot" else eval_requests(a.lang, voices, a.reps)
    if a.limit:
        keep = sorted({r["case"] for r in requests})[:a.limit]
        requests = [r for r in requests if r["case"] in keep]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table = case_table(requests, strict=mode != "pilot")
    frozen = {"design": requests[0]["design"], "requests_sha256": D.digest(requests), "cases_sha256": D.digest(table)}
    marker = out / "design.json"
    if marker.exists() and json.loads(marker.read_text()) != frozen:
        raise SystemExit("this output folder holds another request table; use a new run")
    J.write_json(marker, frozen)
    (out / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in requests), encoding="utf-8")
    J.write_json(out / "cases.json", table)
    stages, started, manifest = [s for s in a.stages.split(",") if s], time.monotonic(), manifest_of(a)
    if "tts" in stages:
        model, prompts, info, digest = load_base(a, requests)
        before = model_digests(model)
        synth(out, requests, model, prompts, "base")
        handle, adapter = put_adapter(a, model, digest)
        tokens = L.check_tokenizer(handle.base_tokenizer, handle.tokenizer, handle.ids, sorted({r["text"] for r in requests}))
        tagged, shares = {}, {}
        if a.prompt_tags == "aligned" and any(r["l3"].get("prompt_tagged") for r in requests):
            tagged, shares = tag_prompts(model, prompts, info, a.aligner, out)
        if tagged:
            L.check_tokenizer(handle.base_tokenizer, handle.tokenizer, handle.ids, [p.ref_text for p in tagged.values()])
        synth(out, requests, model, prompts, "adapter", tagged, shares, a.max_seconds)
        L.detach(handle)
        clean = model_digests(model) == before
        bind(out, requests, a, model, info, {"adapter": dict(adapter_identity(a.adapter), step=adapter.get("step"), base=adapter.get("base"), files=adapter.get("files")),
                                                "base_sha256": digest, "removed_cleanly": clean, "removal": removal, "tokenizer": tokens,
                                                "prompt_tags": a.prompt_tags, "prompts_tagged": sorted(tagged), "prompt_tagged_share": shares,
                                                "tags": {k: v for k, v in TAG_SOURCE.items() if k != "rows"}, "max_seconds": a.max_seconds,
                                                "length_rule": "a tagged call gets the frames of its untagged text under the untagged prompt"})
        del model, prompts, handle
        torch.cuda.empty_cache()
        if not clean:
            raise SystemExit("the model was not the base again after the adapter was taken off: this run's audio is not usable")
    if "align" in stages:
        J.stage_align(out, requests, manifest, table)
    if "asr" in stages:
        J.stage_asr(out, requests, manifest)
    if "f0" in stages:
        J.stage_f0(out, requests, table)
    done = {name: len(J.Ledger(out / f"{name}.jsonl").rows) for name in ("tts", "align", "asr", "f0")}
    report = dict(frozen, stages=stages, requests=len(requests), synthesized_expected=len(requests), done=done, complete=done["tts"] == len(requests),
                  elapsed_seconds=round(time.monotonic() - started, 1), human_review="pending", quality="not automatically scored")
    effect = None
    if mode == "pilot" and done["align"]:
        effect = token_effect(requests, J.Ledger(out / "align.jsonl").rows)
        J.write_json(out / "token_effect.json", effect)
        report["token_effect"] = {"gate": effect["gate"], "passed": effect["passed"]}
    J.write_json(out / "report.json", report)
    J.log(**report)
    if effect is not None and not effect["passed"] and not a.limit:           # a --limit smoke cannot reach 25 replies
        raise SystemExit(f"pilot gate not passed: {[(g['language'], g['verdict']) for g in effect['gate']]} (README L3-2 c: L3 stops)")


def run_effect(a):
    out = Path(a.out)
    effect = token_effect(LD.read_jsonl(out / "requests.jsonl"), J.Ledger(out / "align.jsonl").rows)
    J.write_json(out / "token_effect.json", effect)
    print(json.dumps(effect, ensure_ascii=False, sort_keys=True, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("removal", "pilot", "eval", "effect", "rule"))
    p.add_argument("out_positional", nargs="?", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--lang", choices=("hi", "ta"))
    p.add_argument("--adapter", type=Path, default=None, help="a checkpoint folder written by l3_train")
    p.add_argument("--tags", default=None, help="eval: 'rule' or the JSONL of Track P's tags (tags_for)")
    p.add_argument("--prompt-tags", default="aligned", choices=("aligned", "none"))
    p.add_argument("--tts", type=Path)
    p.add_argument("--aligner", type=Path)
    p.add_argument("--asr", type=Path)
    p.add_argument("--voices", type=Path, help="folder of the prompt audio (voices.json names the files)")
    p.add_argument("--workspace", type=Path, help="every output must be under it")
    p.add_argument("--base-sha256", default=SERVED_SHA256)
    p.add_argument("--voice-list", default=None, help="comma-separated voices instead of the declared ones")
    p.add_argument("--n", type=int, default=None, help="replies: 20 for removal, 30 for the pilot")
    p.add_argument("--reps", type=int, default=1, help="seeds per (reply, voice, arm); README L3-1 (v)")
    p.add_argument("--removal-root", type=Path, help="pilot / eval: where MODE=removal wrote (a passed test of this adapter is required)")
    p.add_argument("--again", action="store_true", help="removal: test an adapter that already has a removal.json")
    p.add_argument("--max-seconds", type=float, default=MAX_ONE_CALL_S, help="a tagged reply needing more than this in its one call is refused")
    p.add_argument("--speaker", type=Path, help="rule: speaker.jsonl written by prosody_research.speaker_check for this run")
    p.add_argument("--limit", type=int, default=0, help="smoke: the first replies only")
    p.add_argument("--stages", default="tts,align,asr,f0")
    p.add_argument("--git-sha", default=None)
    a = p.parse_args()
    a.out = a.out or a.out_positional
    if a.out is None:
        p.error("an output folder is needed")
    if a.mode == "effect":
        return run_effect(a)
    if a.mode == "rule":
        if not a.speaker:
            p.error("--speaker <speaker.jsonl> is needed")
        return run_rule(a)
    if a.mode != "removal" and (not a.lang or not a.adapter or not a.removal_root):
        p.error("--lang, --adapter and --removal-root are needed")
    a.n = a.n or (20 if a.mode == "removal" else 30)
    run_removal(a) if a.mode == "removal" else run_generation(a, a.mode)


if __name__ == "__main__":
    main()
