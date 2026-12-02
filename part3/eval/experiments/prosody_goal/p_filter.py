"""Track P quality filter (README Amendment P3-1) and its check on rated clips.

    python -m eval.experiments.prosody_goal.p_filter select --labels <p_align/labels> --out <dir> [--hours 20] [--vaani]
    python -m eval.experiments.prosody_goal.p_filter check rated.jsonl [--boot 10000]

select  Reads every ``<set>/shard_*.utterances.jsonl``. An utterance passes iff ``detector_ok``; ``snr_db`` >= 25 (None fails); no noise
        tag, filler, repetition, false start, unintelligible word or event; articulation rate in [3.5, 6.8] syll/s; pitch span
        p95 - p5 >= 4 st; ``mms_cer`` <= 0.30. Candidates are the train split of Rasa and IndicTTS (Vaani only with ``--vaani``,
        which stays off until Member A has scored its filter packs: D8). Score = z(snr_db) + z(pitch_span_st) - z(mms_cer), z over the
        passing candidates of the language. Per language the best-scoring passing utterances are taken until ``--hours`` (20) of audio.
        Writes ``finetune_utts.txt`` (the ``--utts`` list of ``p_model finetune``: set-qualified ids, one per line) and
        ``filter_report.json`` (pass rates per corpus and per failed criterion, the cut).
check   ``rated.jsonl``: one clip per line with ``clip``, ``rating`` and the utterance features of ``p_align`` (``detector_ok``, ``snr_db``,
        ``flags``, ``articulation_rate``, ``pitch_span_st``, ``mms_cer``; a SpeechArenaBench set aligned by ``p_align`` gives exactly this,
        its ``rating`` coming from the manifest). The pass rate of the top-rated third minus the bottom-rated third, bootstrap over clips
        (10,000 resamples, seed 4); "ok" when the lower bound is above 0, else the filter is rewritten before fine-tuning.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SNR_MIN, RATE_LO, RATE_HI, PITCH_MIN, CER_MAX = 25.0, 3.5, 6.8, 4.0, 0.30
CRITERIA = ("error", "detector_ok", "snr", "flags", "articulation_rate", "pitch_span", "mms_cer")
FLAG_KEYS = ("noise_tags", "events")                       # lists: any entry fails
FLAG_COUNTS = ("fillers", "repetitions", "false_starts", "unintelligible")
FINETUNE_CORPORA = ("rasa", "indictts")
BOOT_B, BOOT_SEED = 10_000, 4


def failures(u: dict) -> list[str]:
    """The criteria an utterance row fails (empty = passes). A missing feature fails its criterion."""
    if u.get("error"):
        return ["error"]
    out = []
    if not u.get("detector_ok"):
        out.append("detector_ok")
    if u.get("snr_db") is None or u["snr_db"] < SNR_MIN:
        out.append("snr")
    flags = u.get("flags") or {}
    if any(flags.get(k) for k in FLAG_KEYS) or any(flags.get(k) for k in FLAG_COUNTS):
        out.append("flags")
    if u.get("articulation_rate") is None or not RATE_LO <= u["articulation_rate"] <= RATE_HI:
        out.append("articulation_rate")
    if u.get("pitch_span_st") is None or u["pitch_span_st"] < PITCH_MIN:
        out.append("pitch_span")
    if u.get("mms_cer") is None or u["mms_cer"] > CER_MAX:
        out.append("mms_cer")
    return out


def qualified(set_name: str, utt: str) -> str:
    return utt if utt.startswith(set_name + "/") else f"{set_name}/{utt}"


def zscores(values) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    sd = v.std()
    return (v - v.mean()) / sd if len(v) and sd > 0 else np.zeros(len(v))


def score_all(rows: list[dict]) -> list[float]:
    """Filter score of rows that all pass, z within the given rows (call it per language)."""
    return list(zscores([r["snr_db"] for r in rows]) + zscores([r["pitch_span_st"] for r in rows]) - zscores([r["mms_cer"] for r in rows]))


def read_utterances(labels: Path) -> list[dict]:
    rows = []
    for path in sorted(Path(labels).glob("*/shard_*.utterances.jsonl")) or sorted(Path(labels).glob("shard_*.utterances.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                u = json.loads(line)
                rows.append(dict(u, id=qualified(path.parent.name, u["id"]), set=path.parent.name))
    return rows


def select(rows: list[dict], hours: float = 20.0, vaani: bool = False) -> dict:
    """-> dict(utts (ids), report). ``rows``: utterance rows of ``p_align`` (any corpus, any split)."""
    allowed = FINETUNE_CORPORA + (("vaani",) if vaani else ())
    report = {"thresholds": {"snr_db_min": SNR_MIN, "articulation_rate": [RATE_LO, RATE_HI], "pitch_span_st_min": PITCH_MIN, "mms_cer_max": CER_MAX},
                  "vaani_in_fine_tune": vaani, "hours_cap": hours, "corpora": {}, "selected": {}}
    for r in rows:
        r["_fail"] = failures(r)
        c = report["corpora"].setdefault(f"{r['corpus']}/{r['lang']}", {"utterances": 0, "passed": 0, "hours": 0.0, "hours_passed": 0.0,
                                                                          "failed_criterion": {k: 0 for k in CRITERIA}})
        c["utterances"] += 1
        c["hours"] += (r.get("seconds") or 0.0) / 3600
        if not r["_fail"]:
            c["passed"] += 1
            c["hours_passed"] += (r.get("seconds") or 0.0) / 3600
        for k in r["_fail"]:
            c["failed_criterion"][k] += 1
    for c in report["corpora"].values():
        c["pass_rate"] = round(c["passed"] / max(c["utterances"], 1), 4)
        c["hours"], c["hours_passed"] = round(c["hours"], 3), round(c["hours_passed"], 3)
    chosen = []
    for lang in sorted({r["lang"] for r in rows}):
        pool = [r for r in rows if r["lang"] == lang and r["corpus"] in allowed and r.get("split") == "train" and not r["_fail"]]
        for r, sc in zip(pool, score_all(pool)):
            r["_score"] = sc
        pool.sort(key=lambda r: (-r["_score"], r["id"]))
        took, secs = [], 0.0
        for r in pool:
            if secs + r["seconds"] > hours * 3600:
                break
            took.append(r)
            secs += r["seconds"]
        chosen += took
        report["selected"][lang] = {"passing_train_candidates": len(pool), "candidate_hours": round(sum(r["seconds"] for r in pool) / 3600, 2),
                                        "utterances": len(took), "hours": round(secs / 3600, 2), "by_corpus": {c: sum(r["corpus"] == c for r in took) for c in allowed},
                                        "score_range": [round(took[-1]["_score"], 3), round(took[0]["_score"], 3)] if took else None}
    return {"utts": [r["id"] for r in chosen], "report": report}


def pass_rate_gap(rated: list[dict], B=BOOT_B, seed=BOOT_SEED) -> dict:
    """Pass rate of the top-rated third minus the bottom-rated third of ``rated`` (rows with ``rating`` and the features), bootstrap over
    clips (each third resampled on its own). Ties in rating are broken by clip name."""
    ordered = sorted(rated, key=lambda r: (r["rating"], str(r.get("clip", r.get("id", "")))))
    k = len(ordered) // 3
    if k < 2:
        return {"n": len(ordered), "ok": False, "reason": "fewer than 6 rated clips"}
    low = np.array([not failures(r) for r in ordered[:k]], dtype=float)
    high = np.array([not failures(r) for r in ordered[-k:]], dtype=float)
    rng = np.random.default_rng(seed)
    diffs = np.array([high[rng.integers(0, k, k)].mean() - low[rng.integers(0, k, k)].mean() for _ in range(B)])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"n": len(ordered), "third": k, "pass_rate_top": float(high.mean()), "pass_rate_bottom": float(low.mean()), "difference": float(high.mean() - low.mean()),
                "lower": float(lo), "upper": float(hi), "ok": bool(lo > 0), "boot": B}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("select")
    s.add_argument("--labels", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--hours", type=float, default=20.0, help="per language")
    s.add_argument("--vaani", action="store_true", help="let Vaani utterances in (off until the Vaani filter packs are scored)")
    c = sub.add_parser("check")
    c.add_argument("rated", type=Path)
    c.add_argument("--boot", type=int, default=BOOT_B)
    a = p.parse_args()
    if a.mode == "select":
        got = select(read_utterances(a.labels), a.hours, a.vaani)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "finetune_utts.txt").write_text("".join(f"{u}\n" for u in got["utts"]), encoding="utf-8")
        (a.out / "filter_report.json").write_text(json.dumps(got["report"], indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(got["report"], indent=1, sort_keys=True))
    else:
        rated = [json.loads(l) for l in a.rated.read_text(encoding="utf-8").splitlines() if l.strip()]
        got = pass_rate_gap([r for r in rated if r.get("rating") is not None], a.boot)
        print(json.dumps(got, indent=1, sort_keys=True))
        print("filter check:", "ok (lower bound > 0)" if got["ok"] else "NOT ok: rewrite the filter before fine-tuning")


if __name__ == "__main__":
    main()
