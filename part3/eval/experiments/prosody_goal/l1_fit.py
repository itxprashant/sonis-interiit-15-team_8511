"""Fit the L1 length model (README "L1 length model"): a CPU step that runs on the cluster, inside a job, and reads the data in place.

    python -m eval.experiments.prosody_goal.l1_fit --runs $W/member_c_part3_prosody/runs --labels $W/prosody_goal/p_align/labels --out $W/prosody_goal/l1

Two fits, no audio and no GPU, deterministic (no sampling; the bootstrap and the speaker split use seed 4 through ``shared.rng``):

1. Sufficient frames. Unit = one phrase of a plan arm (each call is one phrase) in a stored run of the prosody study, development voices only (no voice of
   ``design.HELD_OUT_SLOW``), replies of the study's sets ``v1..v14`` only. Outcome: a phrase that holds facts, "every fact in it heard" (the
   benchmark judge on the clip's Indic-Transcribe transcript, as ``measure``'s facts_heard); a phrase without facts, "no word of it dropped" (``transcript``'s
   omitted-content rule), which gives the ``plain`` class an outcome. A fact belongs to the phrase whose own text the judge finds a reading of it in (a spelled
   code: the phrase that holds its tokens). Logistic regression on log(seconds per unit of text weight the phrase was given), log(the prompt's seconds per unit
   weight), content class (multi-hot MONEY / DATETIME / ID; PHONE is ID, RANGE is MONEY), language, ridge 1e-2, Newton steps. A clip is counted once
   (``wav_sha256``). The held-out-run check fits without one run family at a time and predicts it.
2. Natural frames. Per language, from Track P's aligned native utterances (``utterances.jsonl`` of every set; reserved speakers dropped; one aligner's word
   times): per phrase (cut at the marks the text carries) the speech seconds, pauses (>= 150 ms) taken out, times the utterance's articulation rate = syllables at
   the speaker's own rate, regressed on native syllables, Latin syllables, words and the end mark (OLS, one trimming pass at 4 MAD).

Writes ``model.json`` (coefficients, support, centring) and ``fit_report.json`` + ``fit_report.md`` beside it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from frontend.handoff import backend as B

from eval.experiments.prosody_goal import l1_length as L
from shared.rng import rng_for

RIDGE, MIN_PHRASES, MIN_FAILURES = 1e-2, 200, 30
MAX_SET = 14                                        # replies of the study's sets v1..v14 only (README Common protocol)
LOW_CONFIDENCE, PAUSE_S = 0.05, 0.150
FEATURES = ("const", "log_spw", "log_prompt_spw", "ta", "MONEY", "DATETIME", "ID")
HELD_OUT_VOICES = {"ta": ("v3_gu_female_en_ta", "v3_gu_male_en_ta", "v3_bn_male_bn_ta"), "hi": ("v3_gu_female_en_hi", "v3_gu_male_en_hi", "v3_bn_male_bn_hi")}


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def family(run: str) -> str:
    """``prosody_hi_confirm_02a`` -> ``confirm``; ``prosody_spk_07`` -> ``spk``: the run's line of work, without language or number."""
    name = re.sub(r"^prosody_", "", run)
    name = re.sub(r"^(ta|hi)_", "", name)
    return re.sub(r"_\d+[a-z_]*$", "", name) or run


def set_number(name: str) -> int | None:
    m = re.search(r"_v(\d+)$", name or "")
    return int(m.group(1)) if m else None


# ------------------------------------------------------------------------------------------------------------ logistic
def fit_logistic(X: np.ndarray, y: np.ndarray, ridge: float = RIDGE, iters: int = 60) -> np.ndarray:
    """Ridge logistic regression by Newton steps (no penalty on column 0); deterministic."""
    w = np.zeros(X.shape[1])
    pen = np.eye(X.shape[1]) * ridge
    pen[0, 0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        grad = X.T @ (p - y) + pen @ w
        hess = (X * (p * (1 - p))[:, None]).T @ X + pen + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


def predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))


def auc(p: np.ndarray, y: np.ndarray) -> float | None:
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allp = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allp):                                      # average ranks over ties
        j = i
        while j + 1 < len(allp) and allp[j + 1] == allp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def design(rows: list[dict], center: dict) -> np.ndarray:
    return np.array([[1.0, r["log_spw"] - center["log_spw"], r["log_prompt_spw"] - center["log_prompt_spw"], float(r["lang"] == "ta"),
                      *[float(c in r["classes"]) for c in L.CLASSES]] for r in rows])


def fit_sufficient(rows: list[dict]) -> dict:
    """The logistic for the phrase rows, and how it is to be used (``usable``): enough phrases and failures, and more frames help."""
    center = {"log_spw": float(np.mean([r["log_spw"] for r in rows])), "log_prompt_spw": float(np.mean([r["log_prompt_spw"] for r in rows]))} if rows else {"log_spw": 0.0, "log_prompt_spw": 0.0}
    y = np.array([r["heard"] for r in rows], dtype=float)
    out = {"n": len(rows), "failures": int((y == 0).sum()), "center": center, "p_target": L.P_TARGET}
    if not rows:
        return dict(out, usable=False, why="no phrases")
    w = fit_logistic(design(rows, center), y)
    coef = dict(zip(FEATURES, (float(x) for x in w)))
    xs = [r["log_spw"] for r in rows]
    out.update(coef=coef, support={"log_spw": [float(min(xs)), float(max(xs))]})
    why = []
    if len(rows) < MIN_PHRASES:
        why.append(f"{len(rows)} phrases < {MIN_PHRASES}")
    if out["failures"] < MIN_FAILURES:
        why.append(f"{out['failures']} phrases with a fact or word missed < {MIN_FAILURES}")
    if coef["log_spw"] <= 0:
        why.append("more frames per unit weight do not raise P (log_spw coefficient <= 0)")
    out.update(usable=not why, why="; ".join(why))
    return out


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    order = np.argsort(p, kind="mergesort")
    out = []
    for chunk in np.array_split(order, bins):
        if len(chunk):
            out.append({"n": int(len(chunk)), "predicted": round(float(p[chunk].mean()), 4), "observed": round(float(y[chunk].mean()), 4)})  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    return out


def evaluate(train: list[dict], test: list[dict]) -> dict | None:
    if not train or not test:
        return None
    center = {"log_spw": float(np.mean([r["log_spw"] for r in train])), "log_prompt_spw": float(np.mean([r["log_prompt_spw"] for r in train]))}
    w = fit_logistic(design(train, center), np.array([r["heard"] for r in train], dtype=float))
    y = np.array([r["heard"] for r in test], dtype=float)
    p = predict(design(test, center), w)
    base = float(np.mean([r["heard"] for r in train]))
    top = p >= L.P_TARGET
    return {"n": len(test), "observed": round(float(y.mean()), 4), "predicted": round(float(p.mean()), 4), "logloss": round(logloss(p, y), 4),
                "logloss_base_rate": round(logloss(np.full_like(y, base), y), 4), "brier": round(float(((p - y) ** 2).mean()), 4),
                "auc": None if auc(p, y) is None else round(auc(p, y), 4), "predicted_ge_95": int(top.sum()),
                "observed_where_predicted_ge_95": None if not top.any() else round(float(y[top].mean()), 4)}


# ------------------------------------------------------------------------------------------------------ study runs -> phrases
def code_tokens(case: dict, fact: dict) -> list[int] | None:
    from eval.experiments.prosody_research import code_time as C
    g = C.code_groups(case, [fact])
    return g[0]["tokens"] if g else None


def dropped_indices(case: dict, heard: str) -> set[int]:
    """Words of a reply the recogniser dropped by ``transcript.omitted_content``'s rule, as indices (a run of two or more, or a single of three letters or more)."""
    from eval.experiments.prosody_research import transcript as T
    words = case["words"]
    glued = [b["right"] for b in case["boundaries"] if b["glued"]]
    recall = T.native_recall(words, heard)
    near = set(glued) | {g + 1 for g in glued}
    native = [i for i, w in enumerate(words) if T.NATIVE.search(w)]
    order = {i: k for k, i in enumerate(native)}
    missing = [i for i in recall["omitted_at"] if i not in near]
    runs, run = [], []
    for i in missing:
        if run and order[i] == order[run[-1]] + 1:
            run.append(i)
        else:
            if len(run) >= 2:
                runs.append(run)
            run = [i]
    if len(run) >= 2:
        runs.append(run)
    in_runs = {i for r in runs for i in r}
    return in_runs | {i for i in missing if i not in in_runs and len(words[i]) >= 3}


def phrase_ranges(req: dict, case: dict, pieces: list[dict]) -> list[tuple[int, int]] | None:
    segs = req["segments"]
    if all(s.get("words") for s in segs):
        return [tuple(s["words"]) for s in segs]
    from eval.experiments.prosody_research.measure import join_boundaries
    ends = join_boundaries(case["words"], pieces) + [len(case["words"]) - 1]
    if len(ends) != len(pieces):
        return None
    start, out = 0, []
    for e in ends:
        out.append((start, e))
        start = e + 1
    return out


def run_phrases(out: Path, name: str, judge, held_out: set[str], seen: set, counts: Counter, assign_cache: dict) -> list[dict]:
    from eval.experiments.prosody_research import secondary as S
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    bind = json.loads((out / "bind.json").read_text(encoding="utf-8")) if (out / "bind.json").exists() else {}
    voices = bind.get("voices", {})
    tts = {r["id"]: r for r in read_jsonl(out / "tts.jsonl")}
    asr = {r["id"]: r for r in read_jsonl(out / "asr.jsonl")}
    shim = SimpleNamespace(cases=cases)
    rows = []
    for req in read_jsonl(out / "requests.jsonl"):
        if req["kind"] != "reply" or req.get("same_as") or not req.get("segments") or len(req["segments"]) < 2:
            continue
        counts["plan clips"] += 1
        if req["voice"] in held_out:
            counts["held-out voice, left out"] += 1
            continue
        number = set_number(req.get("cases"))
        if number is None or number > MAX_SET:
            counts["reply set not v1-v14, left out"] += 1
            continue
        t, a = tts.get(req["id"]), asr.get(req["id"])
        if not t or not a or not t.get("pieces") or len(t["pieces"]) != len(req["segments"]):
            counts["no tts / asr / piece record"] += 1
            continue
        if (t.get("wav_sha256"), name if not t.get("wav_sha256") else "") in seen:
            counts["same clip as an earlier run"] += 1
            continue
        seen.add((t.get("wav_sha256"), name if not t.get("wav_sha256") else ""))
        case = cases[req["case"]]
        ranges = phrase_ranges(req, case, t["pieces"])
        if ranges is None:
            counts["phrase ranges unknown"] += 1
            continue
        heard_text = a["text"]
        facts = S.facts_of(shim, req["case"])
        key = (req.get("cases") or req.get("set") or name, req["case"], tuple(f["surface"] for f in facts),
               tuple(p["text"] for p in t["pieces"]))           # case ids repeat across reply sets with other facts
        if key not in assign_cache:
            where = []
            for f in facts:
                toks = code_tokens(case, f) if f["cls"] in ("ID", "PHONE") else None
                if toks:
                    hit = [k for k, (lo, hi) in enumerate(ranges) if lo <= toks[0] <= hi]
                else:
                    hit = [k for k, p in enumerate(t["pieces"]) if judge.strict(f, p["text"])[0]]
                where.append(hit[0] if len(hit) == 1 else None)
            assign_cache[key] = where
        where = assign_cache[key]
        counts["facts unassigned (no single phrase)"] += sum(w is None for w in where)
        said = [bool(judge.heard(f, heard_text) or judge.value(f, heard_text, digits=True)) for f in facts]
        dropped = dropped_indices(case, heard_text)
        prompt = t.get("prompt") or req["voice"]
        info = voices.get(prompt) or voices.get(req["voice"]) or {}
        spw = info.get("seconds_per_weight")
        if not spw:
            counts["no prompt rate in bind.json"] += 1
            continue
        for k, (piece, (lo, hi)) in enumerate(zip(t["pieces"], ranges)):
            mine = [i for i, w in enumerate(where) if w == k]
            weight = B.text_weight(piece["text"])
            if weight <= 0 or piece["frames"] <= 0:
                continue
            classes = tuple(sorted({L.ALIAS.get(facts[i]["cls"], facts[i]["cls"]) for i in mine} & set(L.CLASSES)))
            if mine:
                heard = int(all(said[i] for i in mine))
            else:
                heard = int(not any(lo <= i <= hi for i in dropped))
            rows.append({"run": name, "family": family(name), "voice": req["voice"], "lang": req["language"], "case": req["case"], "arm": req["arm"], "rep": req["rep"],
                             "phrase": k, "frames": piece["frames"], "weight": round(weight, 2), "classes": list(classes), "has_facts": bool(mine), "heard": heard,
                             "log_spw": math.log(piece["frames"] / L.FRAME_RATE / weight), "log_prompt_spw": math.log(spw), "prompt_spw": spw})
    return rows


def collect(runs_dir: Path, held_out: set[str], only: list[str] | None = None) -> tuple[list[dict], dict]:
    from eval.runner.score import Judge
    judge, seen, counts, cache, rows, used = Judge(), set(), Counter(), {}, [], {}
    for path in sorted(runs_dir.glob("*/out/tts.jsonl")):
        out, name = path.parent, path.parent.parent.name
        if only and name not in only:
            continue
        if not (out / "asr.jsonl").exists() or not (out / "cases.json").exists():
            continue
        got = run_phrases(out, name, judge, held_out, seen, counts, cache)
        if got:
            used[name] = len(got)
        rows += got
    return rows, {"counts": dict(counts), "phrases_by_run": used}


# ----------------------------------------------------------------------------------------------------- native utterances -> phrases
def reserved_speakers(path: Path | None) -> set[str]:
    if path and Path(path).exists():
        return set(json.loads(Path(path).read_text(encoding="utf-8"))["all"])
    return set()


def clean_utterance(u: dict) -> bool:
    flags = u.get("flags") or {}
    return (not u.get("error") and u.get("times_a") and u.get("words") and u.get("articulation_rate") and 2.0 <= u["articulation_rate"] <= 9.0
            and (u.get("mms_cer") is None or u["mms_cer"] <= 0.25) and not (flags.get("fillers") or flags.get("false_starts") or flags.get("repetitions")
                                                                           or flags.get("events") or flags.get("unintelligible")))


def utterance_phrases(u: dict) -> list[dict]:
    """Phrases of one aligned utterance cut at the marks its text carries: {text, y (syllables at the speaker's own rate), speech seconds}."""
    tokens, words, times = u["text"].split(), u["words"], u["times_a"]
    if len(tokens) != len(words) or len(times) != len(words):
        return []
    conf = u.get("confidence_a") or [1.0] * len(words)
    sil = [tuple(x) for x in u.get("silences") or []]
    out, start = [], 0
    for i, tok in enumerate(tokens):
        if i + 1 < len(tokens) and tok[-1:] not in L.MINOR | L.MAJOR:
            continue
        ok = all(times[j] is not None and conf[j] >= LOW_CONFIDENCE for j in range(start, i + 1))
        if ok:
            s, e = times[start][0], times[i][1]
            paused = sum(max(0.0, min(e, b) - max(s, a)) for a, b in sil if b - a >= PAUSE_S - 1e-6)
            speech = e - s - paused
            if speech >= 0.2:
                out.append({"text": " ".join(tokens[start:i + 1]), "speech": speech, "y": speech * u["articulation_rate"]})
        start = i + 1
    return out


def natural_rows(labels: Path, reserved: set[str], limit: int | None = None) -> tuple[dict, dict]:
    rows = defaultdict(list)
    stats = Counter()
    for shard in sorted(labels.glob("*/shard_*.utterances.jsonl")):
        corpus = shard.parent.name
        for k, u in enumerate(read_jsonl(shard)):
            if limit and k >= limit:
                break
            stats["utterances"] += 1
            if u.get("speaker") in reserved:
                stats["reserved speaker, left out"] += 1
                continue
            if u.get("lang") not in ("hi", "ta") or not clean_utterance(u):
                stats["not clean / other language"] += 1
                continue
            for p in utterance_phrases(u):
                f = L.phrase_features(p["text"])
                rows[u["lang"]].append({"corpus": corpus, "speaker": u["speaker"], "y": p["y"], "speech": p["speech"], "artic": u["articulation_rate"],
                                            "x": [f[k] for k in L.NATURAL_FEATURES]})
    return rows, dict(stats)


def speaker_held(speaker: str) -> bool:
    return int(hashlib.sha1(f"4|natural|{speaker}".encode()).hexdigest()[:8], 16) % 5 == 0


def ols_trimmed(X: np.ndarray, y: np.ndarray, mad: float = 4.0) -> np.ndarray:
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ w
    keep = np.abs(res - np.median(res)) <= mad * 1.4826 * np.median(np.abs(res - np.median(res)))
    return np.linalg.lstsq(X[keep], y[keep], rcond=None)[0] if keep.sum() > X.shape[1] else w


def fit_natural(rows: list[dict]) -> dict:
    out = {"n_phrases": len(rows), "speakers": len({r["speaker"] for r in rows}), "features": list(L.NATURAL_FEATURES)}
    if len(rows) < 100:
        return dict(out, coef={k: 0.0 for k in L.NATURAL_FEATURES}, coef_note="too few phrases; a flat 1 syllable per syllable", usable=False)
    X, y = np.array([r["x"] for r in rows]), np.array([r["y"] for r in rows])
    w = ols_trimmed(X, y)
    pred = X @ w
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    train = [i for i, r in enumerate(rows) if not speaker_held(r["speaker"])]
    held = [i for i, r in enumerate(rows) if speaker_held(r["speaker"])]
    check = None
    if len(train) > 50 and len(held) > 50:                    # fit without 20% of the speakers (seed 4 hash) and predict them
        w2 = ols_trimmed(X[train], y[train])
        e = y[held] - X[held] @ w2
        check = {"speakers_held": len({rows[i]["speaker"] for i in held}), "n": len(held), "r2": round(float(1 - (e ** 2).sum() / ((y[held] - y[held].mean()) ** 2).sum()), 4),
                     "median_abs_pct_error": round(float(np.median(np.abs(e) / np.maximum(y[held], 1e-6))), 4)}
    by_corpus = {}
    for c in sorted({r["corpus"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["corpus"] == c]
        by_corpus[c] = {"n": len(idx), "actual_over_predicted": round(float(y[idx].sum() / pred[idx].sum()), 4)}
    return dict(out, coef={k: round(float(v), 5) for k, v in zip(L.NATURAL_FEATURES, w)}, r2=round(float(r2), 4), speaker_holdout=check,
                median_abs_pct_error=round(float(np.median(np.abs(y - pred) / np.maximum(y, 1e-6))), 4), by_corpus=by_corpus, usable=True,
                mean_speech_seconds=round(float(np.mean([r["speech"] for r in rows])), 3))


# ------------------------------------------------------------------------------------------------------------------ the fit
def bootstrap_coef(rows: list[dict], n: int = 200) -> dict:
    """95% interval of each coefficient, resampling replies (cases) in the fit's data; seed 4."""
    by_case = defaultdict(list)
    for r in rows:
        by_case[(r["family"], r["case"])].append(r)
    keys = sorted(by_case)
    rng = np.random.default_rng(rng_for("l1_fit", "bootstrap").getrandbits(32))
    draws = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        sample = [r for i in pick for r in by_case[keys[i]]]
        f = fit_sufficient(sample)
        if "coef" in f:
            draws.append([f["coef"][k] for k in FEATURES])
    if not draws:
        return {}
    d = np.array(draws)
    return {k: [round(float(np.percentile(d[:, i], 2.5)), 4), round(float(np.percentile(d[:, i], 97.5)), 4)] for i, k in enumerate(FEATURES)}


def build(rows: list[dict], utts: dict, counts: dict, utt_stats: dict, bootstrap: int = 200) -> tuple[dict, dict]:
    suff = fit_sufficient(rows)
    y = np.array([r["heard"] for r in rows], dtype=float)
    report = {"sufficient": {"n_phrases": len(rows), "n_clips": len({(r["run"], r["case"], r["arm"], r["voice"], r["rep"]) for r in rows}), "n_cases": len({r["case"] for r in rows}),
                                  "heard_share": None if not len(y) else round(float(y.mean()), 4), "counts": counts,
                                  "by_class": {c or "plain": {"n": sum(1 for r in rows if (c in r["classes"] if c else not r["classes"])),
                                                               "heard": round(float(np.mean([r["heard"] for r in rows if (c in r["classes"] if c else not r["classes"])] or [float("nan")])), 4)}
                                           for c in (None, *L.CLASSES)},
                                  "by_lang": {lang: {"n": sum(r["lang"] == lang for r in rows), "heard": round(float(np.mean([r["heard"] for r in rows if r["lang"] == lang] or [float("nan")])), 4)}
                                           for lang in ("hi", "ta")},
                                  "by_voice": dict(sorted(Counter(r["voice"] for r in rows).items())), "by_family": dict(sorted(Counter(r["family"] for r in rows).items()))},
                  "natural": {}}
    if "coef" in suff and len(rows) >= 2:
        center = suff["center"]
        p = predict(design(rows, center), np.array([suff["coef"][k] for k in FEATURES]))
        report["sufficient"]["calibration_in_sample"] = calibration(p, y)
        report["sufficient"]["logloss"] = round(logloss(p, y), 4)
        report["sufficient"]["logloss_base_rate"] = round(logloss(np.full_like(y, y.mean()), y), 4)
        report["sufficient"]["auc"] = auc(p, y)
        report["sufficient"]["coef_ci95"] = bootstrap_coef(rows, bootstrap) if bootstrap else {}
        fams = sorted({r["family"] for r in rows})
        report["sufficient"]["held_out_run_family"] = {f: evaluate([r for r in rows if r["family"] != f], [r for r in rows if r["family"] == f]) for f in fams}
        pooled = []
        for f in fams:
            train, test = [r for r in rows if r["family"] != f], [r for r in rows if r["family"] == f]
            if train and test:
                c = {"log_spw": float(np.mean([r["log_spw"] for r in train])), "log_prompt_spw": float(np.mean([r["log_prompt_spw"] for r in train]))}
                w = fit_logistic(design(train, c), np.array([r["heard"] for r in train], dtype=float))
                pooled += list(zip(predict(design(test, c), w), [r["heard"] for r in test]))
        if pooled:
            pp, yy = np.array([a for a, _ in pooled]), np.array([b for _, b in pooled], dtype=float)
            report["sufficient"]["held_out_pooled"] = {"n": len(yy), "calibration": calibration(pp, yy), "auc": auc(pp, yy), "predicted_ge_95": int((pp >= L.P_TARGET).sum()),
                                                           "observed_where_predicted_ge_95": None if not (pp >= L.P_TARGET).any() else round(float(yy[pp >= L.P_TARGET].mean()), 4)}
        # what the fitted rule asks for: seconds of a 40-weight phrase (about 8 Hindi words) under a typical prompt, by class
        if suff.get("usable"):
            spw = float(math.exp(center["log_prompt_spw"]))
            ex = "आपके घर की T V को दीवार पर लगाने का खर्चा एक हज़ार रुपये होगा,"
            report["sufficient"]["example_seconds"] = {(",".join(cl) or "plain"): round(L.sufficient_seconds({"sufficient": suff}, ex, cl, spw, "hi"), 3)
                                                      for cl in ((), ("MONEY",), ("DATETIME",), ("ID",))}
    natural = {}
    for lang in ("hi", "ta"):
        natural[lang] = fit_natural(utts.get(lang, []))
        report["natural"][lang] = {k: v for k, v in natural[lang].items()}
    report["natural"]["utterance_counts"] = utt_stats
    model = {"version": 1, "seed": 4, "p_target": L.P_TARGET, "edge_s": L.EDGE_S, "sufficient": suff, "natural": natural,
                 "held_out_voices": sorted(v for vs in HELD_OUT_VOICES.values() for v in vs), "max_set": MAX_SET}
    return model, report


def markdown(model: dict, report: dict) -> str:
    s, nat = report["sufficient"], report["natural"]
    lines = ["# L1 fit", "",
             (f"Sufficient frames: {s['n_phrases']} phrases from {s['n_clips']} plan clips over {s['n_cases']} replies; development voices only "
             f"({', '.join(f'{v} {n}' for v, n in s['by_voice'].items())}). Share heard {s['heard_share']}. Usable: {model['sufficient'].get('usable')} "
             f"{model['sufficient'].get('why') or ''}"), "",
             "| class | phrases | heard |", "|---|---:|---:|"]
    lines += [f"| {c} | {v['n']} | {v['heard']} |" for c, v in s["by_class"].items()]
    if "coef" in model["sufficient"]:
        ci = s.get("coef_ci95", {})
        lines += ["", "| coefficient | value | 95% (resampling replies) |", "|---|---:|---|"]
        lines += [f"| {k} | {v:+.3f} | {ci.get(k, '')} |" for k, v in model["sufficient"]["coef"].items()]
    lines += ["", f"In-sample log-loss {s.get('logloss')} against base rate {s.get('logloss_base_rate')}, AUC {s.get('auc')}.", "",
              "Held out by run family:", "", "| family | n | observed | predicted | AUC | log-loss (base) | predicted >= .95: n, observed |", "|---|---:|---:|---:|---:|---|---|"]
    for f, e in (s.get("held_out_run_family") or {}).items():
        if e:
            lines.append(f"| {f} | {e['n']} | {e['observed']} | {e['predicted']} | {e['auc']} | {e['logloss']} ({e['logloss_base_rate']}) | {e['predicted_ge_95']}, {e['observed_where_predicted_ge_95']} |")
    hp = s.get("held_out_pooled")
    if hp:
        lines += ["", f"Pooled held-out predictions: AUC {hp['auc']}, predicted >= .95 on {hp['predicted_ge_95']} phrases, observed {hp['observed_where_predicted_ge_95']}.",
                  "", "| predicted | observed | n |", "|---:|---:|---:|"] + [f"| {c['predicted']} | {c['observed']} | {c['n']} |" for c in hp["calibration"]]
    lines += ["", "Natural frames (equivalent syllables at the speaker's own rate = coefficients . features):", "",
              "| language | utterance phrases | speakers | R2 | held-out speakers R2 | coefficients |", "|---|---:|---:|---:|---:|---|"]
    for lang in ("hi", "ta"):
        n = nat[lang]
        lines.append(f"| {lang} | {n['n_phrases']} | {n['speakers']} | {n.get('r2')} | {(n.get('speaker_holdout') or {}).get('r2')} | {n['coef']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True, help="the study's runs folder (<run>/out/{tts,asr,requests}.jsonl, cases.json, bind.json)")
    p.add_argument("--labels", type=Path, required=True, help="Track P's p_align/labels folder (<set>/shard_*.utterances.jsonl)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reserved", type=Path, default=Path(__file__).with_name("reserved_speakers.json"))
    p.add_argument("--only-runs", nargs="*", help="a smoke: these runs only")
    p.add_argument("--utterance-limit", type=int, help="a smoke: first N utterances per shard")
    p.add_argument("--bootstrap", type=int, default=200)
    a = p.parse_args(argv)
    held = {v for vs in HELD_OUT_VOICES.values() for v in vs}
    rows, counts = collect(a.runs, held, a.only_runs)
    print(f"sufficient: {len(rows)} phrases from {len(counts['phrases_by_run'])} runs; {counts['counts']}", flush=True)
    utts, stats = natural_rows(a.labels, reserved_speakers(a.reserved), a.utterance_limit)
    print(f"natural: {({k: len(v) for k, v in utts.items()})} phrases; {stats}", flush=True)
    model, report = build(rows, utts, counts, stats, a.bootstrap)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "model.json").write_text(json.dumps(model, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (a.out / "fit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    (a.out / "fit_report.md").write_text(markdown(model, report), encoding="utf-8")
    (a.out / "phrases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    print(markdown(model, report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
