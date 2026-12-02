"""E1 admission: score metrics on the defect bench (``bench_build``) under the README's admission rule.

    python -m eval.experiments.prosody_goal.bench_score card_metrics BENCH_DIR [--out metrics_card.jsonl]
    python -m eval.experiments.prosody_goal.bench_score score BENCH_DIR METRICS.jsonl [more.jsonl ...] --out OUT_DIR

Metric files: JSONL ``{wav_id, metric, value}``; the better direction and type of every metric is ``bench_metrics.json``
(declared before scoring). Everything is computed on ``split == "test"`` per (metric, family, lang, stratum).

Rules (README "E1"): 1. paired AUC at the middle dose >= 0.75 (P(twin better), ties 0.5; pairs are the clip's own dose-0 twin
and its damaged wav); 2. continuous metrics: mean paired drop non-decreasing low <= mid <= high and the 2.5th percentile of
the bootstrap (over clips, 10,000, seed 4) of the mean (high - low) paired drop > 0; count metrics: AUC >= 0.75 at every dose;
3. every null edit paired against the clean clip: AUC in [0.40, 0.60]; 4. D1 / D2: the same silence at a comma (family ``C``,
middle dose) gives AUC in [0.40, 0.60]; failing only that is "pause amount". A cell with fewer than 100 twins (complete clips
with a finite value at every dose; for D1/D2 also the control) is "too few". S1 gate: open when some pause metric is admitted.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS_JSON = Path(__file__).with_name("bench_metrics.json")
MIN_TWINS = 100
AUC_MIN, NULL_LO, NULL_HI = 0.75, 0.40, 0.60
BOOT, SEED = 10000, 4
FAMILIES = ("D1", "D2", "D3", "D4", "D5", "D6")
NULL_FAMILIES = ("N_opus32", "N_gain_p1", "N_gain_m1", "N_stretch3", "N_world")
PAUSE_METRICS = ("switch_pause_excess", "unmarked_pause_rate", "pause_surprisal")
CARD_METRICS = ("switch_pause_excess", "unmarked_pause_rate", "pitch_span_st", "energy_span_db", "npvi", "artic_rate_third1",
                "rushed_start_index")
NAN = float("nan")


def read_directions(path=METRICS_JSON) -> dict:
    return {k: v for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items() if not k.startswith("_")}


# ------------------------------------------------------------------------------------------------------------ statistics
def sign_of(better: str) -> float:
    """+1 when a higher value is the cleaner clip, -1 when lower."""
    if better not in ("higher", "lower"):
        raise ValueError("better must be 'higher' or 'lower'")
    return 1.0 if better == "higher" else -1.0


def paired_auc(twin, dosed, better: str) -> float:
    """P(score(twin) better than score(damaged)), ties 0.5, over paired clips (NaN pairs dropped)."""
    t, d = np.asarray(twin, float), np.asarray(dosed, float)
    ok = np.isfinite(t) & np.isfinite(d)
    if not ok.any():
        return NAN
    diff = sign_of(better) * (t[ok] - d[ok])
    return float(((diff > 1e-12) + 0.5 * (np.abs(diff) <= 1e-12)).mean())


def paired_drop(twin, dosed, better: str) -> np.ndarray:
    """Per clip damage: positive when the damaged clip is worse than its twin."""
    return sign_of(better) * (np.asarray(twin, float) - np.asarray(dosed, float))


def _auc_matrix(diff: np.ndarray) -> np.ndarray:
    return (diff > 1e-12) + 0.5 * (np.abs(diff) <= 1e-12)


def bootstrap_idx(n: int, key: int = 0) -> np.ndarray:
    return np.random.default_rng(SEED + key).integers(0, n, (BOOT, n))


def cell_stats(twin: np.ndarray, doses: list, better: str, kind: str) -> dict:
    """Admission numbers of one cell. ``twin`` (n,), ``doses`` three (n,) arrays (complete: no NaN)."""
    n = len(twin)
    drops = [paired_drop(twin, d, better) for d in doses]
    out = {"n_twins": int(n), "auc": [paired_auc(twin, d, better) for d in doses], "drop_mean": [float(x.mean()) if n else NAN for x in drops]}
    if n:
        idx = bootstrap_idx(n)
        out["auc_ci"] = [[float(v) for v in np.percentile(_auc_matrix(x)[idx].mean(axis=1), [2.5, 97.5])] for x in drops]
        hl = (drops[2] - drops[0])
        lb = np.percentile(hl[idx].mean(axis=1), [2.5, 97.5])
        out["high_minus_low"] = float(hl.mean())
        out["high_minus_low_lower"], out["high_minus_low_upper"] = float(lb[0]), float(lb[1])
    out["nondecreasing"] = bool(n and out["drop_mean"][0] <= out["drop_mean"][1] <= out["drop_mean"][2])
    return out


# ------------------------------------------------------------------------------------------------------------- the table
def load_bench(path) -> list[dict]:
    p = Path(path)
    p = p / "bench.jsonl" if p.is_dir() else p
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_metrics(paths) -> dict:
    """{metric: {wav_id: value}}"""
    out = defaultdict(dict)
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["metric"]][r["wav_id"]] = NAN if r["value"] is None else float(r["value"])
    return out


def _twins(rows, family, values, dose_ids=(0, 1, 2, 3)):
    """{(lang, stratum): ([clip ids], twin array, [dose1, dose2, dose3] arrays)} over complete test clips of ``family``."""
    by_clip = defaultdict(dict)
    meta = {}
    for r in rows:
        if r["family"] == family and r["split"] == "test":
            by_clip[r["clip_id"]][r["dose_level"]] = r["wav_id"]
            meta[r["clip_id"]] = (r["lang"], r["stratum"])
    groups = defaultdict(list)
    for cid in sorted(by_clip):
        ids = by_clip[cid]
        if all(k in ids for k in dose_ids):
            groups[meta[cid]].append(tuple(values.get(ids[k], NAN) for k in dose_ids))
    out = {}
    for key, vals in groups.items():
        a = np.array(vals, float)
        a = a[np.isfinite(a).all(axis=1)]
        out[key] = (a[:, 0], [a[:, 1], a[:, 2], a[:, 3]])
    return out


def _null_pairs(rows, values):
    """{(null, lang, stratum): (clean array, edited array)}"""
    clean = {r["wav_id"]: r for r in rows if r["family"] == "clean"}
    groups = defaultdict(list)
    for r in rows:
        if r["family"] in NULL_FAMILIES and r["split"] == "test" and r["twin_of"] in clean:
            groups[(r["family"], r["lang"], r["stratum"])].append((values.get(r["twin_of"], NAN), values.get(r["wav_id"], NAN)))
    return {k: np.array(v, float)[np.isfinite(np.array(v, float)).all(axis=1)].T for k, v in groups.items()}


def evaluate(rows, metrics: dict, directions: dict, allow_missing_nulls: bool = False) -> dict:
    """The admission table: ``{cells: [...], gate: {...}, n_gates}``.

    A null that was not built fails rule 3 by default. ``allow_missing_nulls`` (a bench built where pyworld / ffmpeg are absent) records the
    missing ones in the cell's ``nulls_missing`` and applies rule 3 to the built ones; with NO null built rule 3 still fails."""
    cells = []
    for metric in sorted(metrics):
        if metric not in directions:
            raise KeyError(f"metric {metric!r} has no declared direction in bench_metrics.json")
        better, kind = directions[metric]["better"], directions[metric]["type"]
        values = metrics[metric]
        nulls = _null_pairs(rows, values)
        control = _twins(rows, "C", values)
        for fam in FAMILIES:
            tw = _twins(rows, fam, values)
            for (lang, stratum), (twin, doses) in sorted(tw.items()):
                st = cell_stats(twin, doses, better, kind)
                fail, _notes = [], []
                if st["n_twins"] < MIN_TWINS:
                    status = "too few"
                else:
                    status = None
                a = st["auc"]
                if not a[1] >= AUC_MIN:
                    fail.append(f"rule1: AUC at mid dose {a[1]:.3f} < {AUC_MIN:.2f}")
                if kind == "count":
                    if not all(x >= AUC_MIN for x in a):
                        fail.append(f"rule2: AUC < {AUC_MIN:.2f} at some dose ({', '.join(f'{x:.3f}' for x in a)})")
                else:
                    if not st["nondecreasing"]:
                        fail.append("rule2: mean drop not non-decreasing ({})".format(", ".join(f"{x:.4g}" for x in st["drop_mean"])))
                    if not (st.get("high_minus_low_lower", NAN) > 0):
                        fail.append("rule2: high-low lower bound {:.4g} <= 0".format(st.get("high_minus_low_lower", NAN)))
                null_auc = {}
                for nf in NULL_FAMILIES:
                    pair = nulls.get((nf, lang, stratum))
                    if pair is None or pair.shape[1] == 0:
                        null_auc[nf] = None
                        continue
                    null_auc[nf] = paired_auc(pair[0], pair[1], better)
                missing = [k for k, v in null_auc.items() if v is None]
                bad = [k for k, v in null_auc.items() if v is not None and not NULL_LO <= v <= NULL_HI]
                if bad:
                    fail.append("rule3: null " + ", ".join(f"{k} AUC {null_auc[k]:.3f}" for k in bad))
                if missing and (not allow_missing_nulls or len(missing) == len(null_auc)):
                    fail.append("rule3: null not built: " + ", ".join(missing))
                spec = None
                if fam in ("D1", "D2"):
                    c = control.get((lang, stratum))
                    spec = {"n_twins": 0 if c is None else int(len(c[0])), "auc": None}  # noqa: RUF046 - kept as written, the value may be a numpy scalar
                    if c is not None:
                        spec["auc"] = paired_auc(c[0], c[1][1], better)
                    if spec["n_twins"] < MIN_TWINS:
                        status = "too few"
                    elif not NULL_LO <= spec["auc"] <= NULL_HI:
                        fail.append("rule4: comma control AUC {:.3f}".format(spec["auc"]))
                if status is None:
                    if not fail:
                        status = "admitted"
                    elif len(fail) == 1 and fail[0].startswith("rule4"):
                        status = "admitted: pause amount"
                    else:
                        status = "not admitted"
                cells.append(dict(metric=metric, family=fam, lang=lang, stratum=stratum, status=status, failing=fail, better=better,
                                  type=kind, null_auc=null_auc, nulls_missing=missing, specificity=spec, **st))
    gate = s1_gate(cells)
    return {"cells": cells, "gate": gate, "n_gates": len(cells)}


def s1_gate(cells) -> dict:
    """Is any pause column admitted? ``level`` "pause at a switch / in a group" (full), "pause amount" (control failed only), or none."""
    full = [c for c in cells if c["metric"] in PAUSE_METRICS and c["family"] in ("D1", "D2") and c["status"] == "admitted"]
    amount = [c for c in cells if c["metric"] in PAUSE_METRICS and c["family"] in ("D1", "D2") and c["status"] == "admitted: pause amount"]
    few = [c for c in cells if c["metric"] in PAUSE_METRICS and c["family"] in ("D1", "D2") and c["status"] == "too few"]
    level = "full" if full else "pause amount" if amount else "none"
    return {"open": bool(full or amount), "level": level,
                "admitted_cells": [f"{c['metric']}/{c['family']}/{c['lang']}/{c['stratum']}" for c in full + amount],
                "too_few_cells": len(few),
                "verdict": (f"S1 gate open: a pause column is admitted ({level})") if (full or amount) else
                ("S1 gate closed: no pause column admitted; later stages use the study's measures only"
                 + (f"; {len(few)} pause cells too few to decide" if few else ""))}


def markdown(res: dict) -> str:
    f = lambda x: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"
    lines = ["| metric | family | lang | stratum | n | AUC lo/mid/hi | drop lo/mid/hi | hi-lo lower | null AUC range | control AUC | status | failing |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        nv = [v for v in c["null_auc"].values() if v is not None]
        nr = "-" if not nv else f"{min(nv):.2f}-{max(nv):.2f}"
        lines.append("| {} | {} | {} | {} | {:d} | {} | {} | {} | {} | {} | {} | {} |".format(
            c["metric"], c["family"], c["lang"], c["stratum"], c["n_twins"], "/".join(f(x) for x in c["auc"]),
            "/".join(f"{x:.4g}" for x in c["drop_mean"]), f(c.get("high_minus_low_lower")), nr,
            f(c["specificity"]["auc"]) if c["specificity"] else "n/a", c["status"], "; ".join(c["failing"]) or ""))
    miss = sorted({tuple(c.get("nulls_missing") or ()) for c in res["cells"]} - {()})
    if miss:
        lines += ["", "Nulls not built (rule 3 applied to the built ones only): " + "; ".join(", ".join(m) for m in miss)]
    lines += ["", "Gates run: {:d} (declared single tests, no multiplicity correction).".format(res["n_gates"]), "", "**" + res["gate"]["verdict"] + "**"]
    return "\n".join(lines) + "\n"


def score(bench, metric_files, out_dir, allow_missing_nulls=False) -> dict:
    rows = load_bench(bench)
    res = evaluate(rows, load_metrics(metric_files), read_directions(), allow_missing_nulls)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "admission.json").write_text(json.dumps(res, indent=1, sort_keys=True, ensure_ascii=False, default=float), encoding="utf-8")
    (out / "admission.md").write_text(markdown(res), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------------------------------------- card metrics
def card_metric_values(wave, sr, words, silences=None) -> dict:
    """The E2 card features on one clip, under the metric names of ``bench_metrics.json``. ``switch_pause_excess`` is set-level;
    per clip it is the share of unmarked switch boundaries holding a pause >= 150 ms (NaN with none). ``unmarked_pause_rate`` =
    pauses over all unmarked boundaries (switch, plain, inside a group)."""
    from eval.experiments.prosody_goal import card
    from eval.experiments.prosody_research import acoustics as A
    ws = []
    for w in words:
        d = dict(w)
        m = d.get("mark_after", d.get("mark"))
        d["mark"] = "none" if m is None or str(m).strip().lower() in ("", "none") else ("minor" if str(m).strip().lower() in (",", "comma", "minor") else "major")
        d["text"] = d.get("text") or d.get("word")
        ws.append(d)
    if any(not w.get("syllables") for w in ws):
        from frontend.handoff import backend as FB
        for w in ws:
            if not w.get("syllables"):
                w["syllables"] = FB.syllables(w["text"])
    wave = np.asarray(wave, dtype=np.float64).reshape(-1)
    sil = [tuple(s) for s in (silences if silences is not None else A.silences(wave, sr))]
    gaps = A.boundary_gaps([(w["start"], w["end"]) for w in ws], sil, window="edges") if len(ws) > 1 else []
    row = card.clip_features(wave, sr, ws, silences=sil, gaps=gaps)
    un = [b for b in (card.boundary_table(ws, gaps) if len(ws) > 1 else []) if b["admitted"] and b["cls"] in ("switch", "plain", "inside_group")]
    return {"switch_pause_excess": row["switch_share"], "unmarked_pause_rate": (sum(b["pause"] for b in un) / len(un)) if un else NAN,
                "pitch_span_st": row["pitch_span_st"], "energy_span_db": row["energy_span_db"], "npvi": row["npvi"],
                "artic_rate_third1": row["rate_first"], "rushed_start_index": row["rushed_index"]}


def card_metrics(bench, out_path=None, limit=None) -> dict:
    import soundfile as sf
    rows = load_bench(bench)
    base = Path(bench) if Path(bench).is_dir() else Path(bench).parent
    out_path = Path(out_path) if out_path else base / "metrics_card.jsonl"
    if limit:
        rows = rows[:limit]
    t0 = time.monotonic()
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            wave, sr = sf.read(base / r["wav"], dtype="float32", always_2d=True)
            try:
                vals = card_metric_values(wave.mean(axis=1), sr, r["words"])
            except Exception as exc:  # noqa: BLE001 - a failure is handled or skipped as before
                vals = {k: NAN for k in CARD_METRICS}
                print("card failed on", r["wav_id"], type(exc).__name__, exc)
            f.writelines(json.dumps({"wav_id": r["wav_id"], "metric": k, "value": None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)}) + "\n" for k, v in vals.items())
    s = time.monotonic() - t0
    return {"wavs": len(rows), "seconds": round(s, 2), "seconds_per_wav": round(s / max(len(rows), 1), 3), "out": str(out_path)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("card_metrics")
    c.add_argument("bench")
    c.add_argument("--out")
    c.add_argument("--limit", type=int)
    s = sub.add_parser("score")
    s.add_argument("bench")
    s.add_argument("metrics", nargs="+")
    s.add_argument("--out", required=True)
    s.add_argument("--allow-missing-nulls", action="store_true", help="bench built without pyworld / ffmpeg: rule 3 on the nulls that exist")
    a = ap.parse_args()
    if a.cmd == "card_metrics":
        print(json.dumps(card_metrics(a.bench, a.out, a.limit)))
    else:
        res = score(a.bench, a.metrics, a.out, a.allow_missing_nulls)
        print(markdown(res))


if __name__ == "__main__":
    main()
