#!/usr/bin/env python3
"""Part 4 results measures, computed exactly as the problem statement defines them (Part 4
"Evaluation", "Usable coverage", "Undefined scores", "Unavailable measures", Appendix A).

  python -m scoring.part4_score --seed 123 \
      --set TEAMA=path/to/teamA_set --set TEAMB=path/to/teamB_set \
      --scores system=outputs/part4_system.csv --scores baseline=outputs/part4_baseline.csv \
      --out evaluation/part4 [--criteria pronunciation]

A contributed set is a folder with inputs/manifest.csv and answers/{ratings,heard_words,clip_metadata}.csv.
A scores CSV has clip_id, criterion, score, predicted_word. Its clip_id is either the pooled ID
"team_id/clip_id" or, when only one --set is given, the set's own clip_id. The first --scores is the
system; every other one is compared with it on identical bootstrap draws.

Measures (5 points):
  Agreement (3)  per set, criterion and language: clips whose two ratings differ by at most 1; the set
                 counts if it keeps >= 30 such clips and each listener's ratings and their mean vary.
                 Spearman(score, mean rating) and the listener reference Spearman(listener 1, listener 2)
                 are averaged over sets per criterion-language, then over the criterion-languages.
                 Points = 3 x mean correlation / mean reference, kept in [0, 3] (if the reference <= 0:
                 3 x the correlation kept in [0, 1]). A constant vector has correlation 0.
  Word ID (1)    minimal-pair clips where two different listeners gave the same heard_word (unclear
                 included), in sets with >= 10 such items in that language. Points = accuracy of predicted_word.
  Pairwise (1)   naturalness and speaker_similarity: pairs of clips of one set with the same text_id and
                 language, different system_id (speaker similarity: the same reference audio), rated by the
                 same two listeners, each of whom strictly prefers the same clip (each listener's own rating of
                 clip A against that listener's rating of clip B); sets with >= 10 such pairs per
                 criterion-language. A predicted tie is wrong. Points = mean accuracy of the criteria.
  Unavailable measures move their points as the PS says. A missing output zeroes Part 4.
CIs: Appendix A bootstrap, keys part4_agreement/<team_id>/<language>/<criterion>,
part4_word_identification and part4_pairwise_ranking/<criterion>.

Interpretation choices, where the PS leaves room (printed in the summary too):
  - Agreement: "listener 1" and "listener 2" of a clip are its two ratings ordered by rater_id. With the
    same two raters on every clip of a set, this is exactly per-listener; otherwise it is the closest
    reading (agreement needs only the two ratings of each clip, so this fallback is kept there).
  - Pairwise ranking compares listeners, not positions: a pair counts only when the same two rater_ids
    rated both clips, and each listener's preference is that listener's own two ratings. A pair whose
    clips were rated by different raters has no "both listeners" and is left out; the coverage report
    gives the count.
  - Word identification needs the heard words of two different rater_ids.
  - A clip with other than two ratings (or heard words) for a criterion, or whose two come from the same
    rater_id, is left out and reported in the coverage.
  - Ratings, words, predicted words and rater_ids are compared after Unicode NFC and stripping outer spaces.
"""
import argparse
import json
import math
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .appendix_a import REPLICATES, ci, draws, pair_id, pooled_id

CRITERIA = ("naturalness", "pronunciation", "speaker_similarity")
RANK_CRITERIA = ("naturalness", "speaker_similarity")
LANG = {"hindi": "hi", "hi": "hi", "hin": "hi", "tamil": "ta", "ta": "ta", "tam": "ta"}
MIN_AGREE_CLIPS, MIN_WORD_ITEMS, MIN_PAIRS = 30, 10, 10


def nfc(s):
    return unicodedata.normalize("NFC", str(s)).strip()


def spearman(x, y):
    """Spearman with average ranks; 0 when either vector is constant (PS undefined-score rule)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return 0.0
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else 0.0


# ------------------------------------------------------------------ data
def load_set(team, folder):
    folder = Path(folder)
    rd = lambda p: pd.read_csv(folder / p, dtype=str, keep_default_na=False)
    man, meta = rd("inputs/manifest.csv"), rd("answers/clip_metadata.csv")
    rat = rd("answers/ratings.csv")
    hw = rd("answers/heard_words.csv") if (folder / "answers/heard_words.csv").exists() else \
        pd.DataFrame(columns=["clip_id", "rater_id", "heard_word"])
    man = man.merge(meta[["clip_id", "system_id", "text_id"]], on="clip_id", how="left")
    man["lang"] = man.language.str.strip().str.lower().map(LANG)
    for c in ("target_word", "contrast", "reference_audio_path"):
        if c not in man.columns:
            man[c] = ""
    man["pid"] = [pooled_id(team, c) for c in man.clip_id]
    rat = rat.assign(rating=pd.to_numeric(rat.rating), criterion=rat.criterion.str.strip(),
                     rater_id=rat.rater_id.map(nfc))
    hw = hw.assign(rater_id=hw.rater_id.map(nfc))
    return {"team": team, "man": man.set_index("clip_id", drop=False), "ratings": rat, "heard": hw}


def listener_pairs(rat, criterion):
    """(pairs, bad, same). pairs: clip_id -> (rating of listener 1, rating of listener 2, (rater 1, rater 2)),
    listeners ordered by rater_id in UTF-8 byte order. Left out: bad, the clips without exactly two ratings; same,
    the clips whose two ratings come from one rater_id."""
    out, bad, same = {}, [], []
    for clip, g in rat[rat.criterion == criterion].groupby("clip_id"):
        if len(g) != 2:
            bad.append(clip)
            continue
        if g.rater_id.iloc[0] == g.rater_id.iloc[1]:
            same.append(clip)
            continue
        g = g.sort_values("rater_id", key=lambda s: s.map(lambda v: str(v).encode("utf-8")))
        out[clip] = (float(g.rating.iloc[0]), float(g.rating.iloc[1]), tuple(g.rater_id))
    return out, bad, same


def load_scores(path, sets):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not df.clip_id.str.contains("/").all():
        if "team_id" in df.columns:
            df["clip_id"] = [pooled_id(t, c) for t, c in zip(df.team_id, df.clip_id)]
        elif len(sets) == 1:
            df["clip_id"] = [pooled_id(sets[0]["team"], c) for c in df.clip_id]
        else:
            sys.exit(f"{path}: clip_id must be pooled (team_id/clip_id) when several sets are scored")
    score = {(r.clip_id, r.criterion.strip()): r.score for r in df.itertuples()}
    pred = {r.clip_id: r.predicted_word for r in df.itertuples() if r.criterion.strip() == "pronunciation"}
    return score, pred


# ------------------------------------------------------------------ items
def agreement_cells(sets, criteria, report):
    """[(team, language, criterion, [(pid, mean, l1, l2)] sorted by pid)] for qualifying cells. Listener 1 and 2
    are the clip's two ratings ordered by rater_id; a clip whose two ratings come from the same rater is left out."""
    cells = []
    for s in sets:
        for crit in criteria:
            pairs, bad, same = listener_pairs(s["ratings"], crit)
            if bad:
                report.append(f"{s['team']} {crit}: {len(bad)} clips without exactly two ratings left out")
            if same:
                report.append(f"{s['team']} {crit}: {len(same)} clips whose two ratings come from one rater left out")
            for lang in ("hi", "ta"):
                rows = [(s["man"].pid[c], (a + b) / 2, a, b) for c, (a, b, _) in pairs.items()
                        if c in s["man"].index and s["man"].lang[c] == lang and abs(a - b) <= 1]
                rows = sorted(rows, key=lambda r: r[0].encode("utf-8"))
                l1, l2, m = (np.array([r[i] for r in rows]) for i in (2, 3, 1))
                ok = len(rows) >= MIN_AGREE_CLIPS and np.ptp(l1) > 0 and np.ptp(l2) > 0 and np.ptp(m) > 0
                report.append(f"coverage agreement {s['team']} {lang} {crit}: {len(rows)} usable clips"
                              f" -> {'counts' if ok else 'does not count'}")
                if ok:
                    cells.append((s["team"], lang, crit, rows))
    return cells


def word_items(sets, report):
    """[(pid, target, contrast, agreed word)] sorted by pid, from qualifying set-languages. An item needs exactly two
    heard words from two different rater_ids, and the same word from both."""
    items = []
    for s in sets:
        man, hw = s["man"], s["heard"]
        mp = man[(man.target_word.str.strip() != "") & (man.contrast.str.strip() != "")]
        for lang in ("hi", "ta"):
            agreed, n_bad, n_same = [], 0, 0
            for c in mp[mp.lang == lang].clip_id:
                g = hw[hw.clip_id == c]
                if len(g) != 2:
                    n_bad += 1
                    continue
                if g.rater_id.iloc[0] == g.rater_id.iloc[1]:
                    n_same += 1
                    continue
                words = [nfc(w) for w in g.heard_word]
                if words[0] == words[1]:
                    agreed.append((man.pid[c], nfc(man.target_word[c]), nfc(man.contrast[c]), words[0]))
            ok = len(agreed) >= MIN_WORD_ITEMS
            left = "".join(f"; {n} {why} left out" for n, why in (
                (n_bad, "items without exactly two heard words"),
                (n_same, "items whose two heard words come from one rater")) if n)
            report.append(f"coverage word ID {s['team']} {lang}: {len(agreed)} agreed items{left}"
                          f" -> {'counts' if ok else 'does not count'}")
            if ok:
                items += agreed
    return sorted(items, key=lambda r: r[0].encode("utf-8"))


def rank_pairs(sets, criteria, report):
    """{criterion: [(pair_id, pid_a, pid_b, +1 if a preferred else -1)] sorted by pair_id}.

    A pair counts only when the same two rater_ids rated both clips and each of them strictly prefers the same clip,
    comparing that listener's own rating of clip a with that listener's rating of clip b. Pairs whose clips were rated
    by different raters are left out and counted in the coverage line."""
    out = {}
    for crit in [c for c in RANK_CRITERIA if c in criteria]:
        allp = []
        for s in sets:
            man = s["man"]
            lp, _, _ = listener_pairs(s["ratings"], crit)   # clips left out here are reported by agreement_cells
            for lang in ("hi", "ta"):
                clips = [c for c in man[man.lang == lang].clip_id if c in lp]
                found, other_raters = [], 0
                for i, a in enumerate(clips):
                    for b in clips[i + 1:]:
                        if man.text_id[a] != man.text_id[b] or man.system_id[a] == man.system_id[b]:
                            continue
                        if crit == "speaker_similarity" and (not man.reference_audio_path[a].strip() or
                                                             man.reference_audio_path[a] != man.reference_audio_path[b]):
                            continue
                        (a1, a2, ra), (b1, b2, rb) = lp[a], lp[b]
                        if set(ra) != set(rb):
                            other_raters += 1
                            continue
                        rating_a, rating_b = dict(zip(ra, (a1, a2))), dict(zip(rb, (b1, b2)))
                        d1, d2 = (np.sign(rating_a[r] - rating_b[r]) for r in ra)
                        if d1 != 0 and d1 == d2:
                            found.append((pair_id(man.pid[a], man.pid[b]), man.pid[a], man.pid[b], int(d1)))
                ok = len(found) >= MIN_PAIRS
                left = f"; {other_raters} pairs not rated by the same two raters left out" if other_raters else ""
                report.append(f"coverage pairwise {s['team']} {lang} {crit}: {len(found)} usable pairs{left}"
                              f" -> {'counts' if ok else 'does not count'}")
                if ok:
                    allp += found
        if allp:
            out[crit] = sorted(allp, key=lambda r: r[0].encode("utf-8"))
    return out


# ------------------------------------------------------------------ measures
def agreement_value(cells, score, take=None, breakdown=None):
    """(points, mean correlation, mean reference); take = {cell index: positions} for a replicate.
    breakdown (dict) receives {(language, criterion): (mean corr, mean ref, n sets)}."""
    by_cl = {}
    for k, (team, lang, crit, rows) in enumerate(cells):
        sel = rows if take is None else [rows[i] for i in take[k]]
        x = [float(score[(r[0], crit)]) for r in sel]
        by_cl.setdefault((lang, crit), []).append((spearman(x, [r[1] for r in sel]),
                                                   spearman([r[2] for r in sel], [r[3] for r in sel])))
    if not by_cl:
        return None, None, None
    cl = {k: (float(np.mean([c for c, _ in v])), float(np.mean([r for _, r in v])), len(v)) for k, v in by_cl.items()}
    if breakdown is not None:
        breakdown.update(cl)
    corr = float(np.mean([v[0] for v in cl.values()]))
    ref = float(np.mean([v[1] for v in cl.values()]))
    pts = 3 * min(max(corr, 0), 1) if ref <= 0 else 3 * min(max(corr / ref, 0), 1)
    return float(pts), corr, ref


def word_value(items, pred, take=None):
    sel = items if take is None else [items[i] for i in take]
    ok = []
    for pid, t, c, agreed in sel:
        p = nfc(pred.get(pid, ""))
        ok.append(p in (t, c, "unclear") and p == agreed)
    return float(np.mean(ok)) if ok else None


def pair_value(pairs, score, takes=None):
    accs = []
    for crit, ps in pairs.items():
        sel = ps if takes is None else [ps[i] for i in takes[crit]]
        hit = []
        for _, a, b, d in sel:
            sa, sb = float(score[(a, crit)]), float(score[(b, crit)])
            hit.append(sa != sb and np.sign(sa - sb) == d)
        accs.append(np.mean(hit))
    return float(np.mean(accs)) if accs else None


def missing_outputs(sets, criteria, score, pred):
    """[(pooled clip id, criterion or 'predicted_word')] for every missing or non-numeric output."""
    miss = []
    for s in sets:
        man = s["man"]
        for c in man.clip_id:
            pid = man.pid[c]
            for crit in criteria:
                try:
                    ok = math.isfinite(float(score.get((pid, crit), "")))
                except ValueError:
                    ok = False
                if not ok:
                    miss.append((pid, crit))
            if "pronunciation" in criteria and man.target_word[c].strip() and man.contrast[c].strip() \
                    and not str(pred.get(pid, "")).strip():
                miss.append((pid, "predicted_word"))
    return miss


def combine(agree, word, pair):
    """Total of the 5 results points with the PS rules for unavailable measures."""
    w = {"agreement": 3.0, "word_id": 1.0, "pairwise": 1.0}
    have = {"agreement": agree is not None, "word_id": word is not None, "pairwise": pair is not None}
    if not any(have.values()):
        return 2.5, w, "no measure has qualifying data: neutral 2.5"
    if have["agreement"]:
        for m in ("word_id", "pairwise"):
            if not have[m]:
                w["agreement"] += w[m]; w[m] = 0.0
    else:
        avail = [m for m in ("word_id", "pairwise") if have[m]]
        w = {"agreement": 0.0, "word_id": 0.0, "pairwise": 0.0}
        for m in avail:
            w[m] = 5.0 / len(avail)
    total = (w["agreement"] / 3 * agree if have["agreement"] else 0) + \
            (w["word_id"] * word if have["word_id"] else 0) + (w["pairwise"] * pair if have["pairwise"] else 0)
    return float(total), w, ""


def evaluate(seed, cells, items, pairs, score, pred):
    """Point values and 1,000 bootstrap replicates of every measure for one scores file."""
    breakdown = {}
    p, c, f = agreement_value(cells, score, breakdown=breakdown)
    vals = {"agreement_points": p, "agreement_corr": c, "agreement_ref": f, "word_id": word_value(items, pred),
            "pairwise": pair_value(pairs, score), "agreement_by_cell": breakdown}
    reps = {k: [] for k in vals if k != "agreement_by_cell"}
    for r in range(1, REPLICATES + 1):
        take = {k: draws(seed, f"part4_agreement/{team}/{lang}/{crit}", r, len(rows))
                for k, (team, lang, crit, rows) in enumerate(cells)}
        p, c, f = agreement_value(cells, score, take) if cells else (None, None, None)
        reps["agreement_points"].append(p); reps["agreement_corr"].append(c); reps["agreement_ref"].append(f)
        reps["word_id"].append(word_value(items, pred, draws(seed, "part4_word_identification", r, len(items)))
                               if items else None)
        reps["pairwise"].append(pair_value(pairs, score, {c: draws(seed, f"part4_pairwise_ranking/{c}", r, len(ps))
                                                          for c, ps in pairs.items()}) if pairs else None)
    return vals, reps


def fmt_ci(v, reps):
    if v is None:
        return "n/a (no qualifying data)"
    lo, hi = ci(reps)
    return f"{v:.4f} [{lo:.4f}, {hi:.4f}]"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--set", action="append", required=True, help="TEAM_ID=folder")
    ap.add_argument("--scores", action="append", required=True, help="NAME=scores.csv (first one = system)")
    ap.add_argument("--criteria", default=",".join(CRITERIA),
                    help="comma list; default all three (a partial run is reported but not a full Part 4 score)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    criteria = [c.strip() for c in a.criteria.split(",") if c.strip()]
    sets = [load_set(*s.split("=", 1)) for s in a.set]
    report = []
    cells, items = agreement_cells(sets, criteria, report), \
        word_items(sets, report) if "pronunciation" in criteria else []
    pairs = rank_pairs(sets, criteria, report)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["PART 4 RESULTS MEASURES (problem statement rules, Appendix A bootstrap)",
             f"seed {a.seed}; sets: {', '.join(s['team'] for s in sets)}; criteria: {', '.join(criteria)}"
             + ("" if set(criteria) == set(CRITERIA) else "  [PARTIAL: not a full Part 4 score]"), "",
             "Coverage:"] + [f"  {r}" for r in report] + [""]
    result, all_reps = {"seed": a.seed, "criteria": criteria, "coverage": report, "scores": {}}, {}
    for spec in a.scores:
        name, path = spec.split("=", 1)
        score, pred = load_scores(path, sets)
        miss = missing_outputs(sets, criteria, score, pred)
        if miss:
            lines.append(f"{name}: {len(miss)} MISSING OUTPUTS (Part 4 scores 0), e.g. {miss[:3]}")
            score = dict(score)
            for pid, crit in miss:               # still compute the measures for diagnosis: missing -> 0
                if crit in CRITERIA:
                    score[(pid, crit)] = "0"
        vals, reps = evaluate(a.seed, cells, items, pairs, score, pred)
        total, weights, note = combine(vals["agreement_points"], vals["word_id"], vals["pairwise"])
        if miss:
            total, note = 0.0, "missing outputs: Part 4 scores 0"
        all_reps[name] = reps
        cells_txt = [f"    {lang} {crit:18} Spearman {c:+.4f}  listener ref {r:+.4f}  ({n} set{'s' * (n > 1)})"
                     for (lang, crit), (c, r, n) in sorted(vals["agreement_by_cell"].items())]
        vals["agreement_by_cell"] = {f"{k[0]}/{k[1]}": v for k, v in vals["agreement_by_cell"].items()}
        result["scores"][name] = {"values": vals, "points_total": total, "weights": weights, "note": note,
                                  "missing_outputs": len(miss),
                                  "ci": {k: (ci(v) if vals[k] is not None else None) for k, v in reps.items()}}
        lines += [f"== {name} ({path})",
                  f"  agreement points  {fmt_ci(vals['agreement_points'], reps['agreement_points'])}  of 3",
                  f"    mean Spearman   {fmt_ci(vals['agreement_corr'], reps['agreement_corr'])}",
                  f"    listener ref    {fmt_ci(vals['agreement_ref'], reps['agreement_ref'])}"] + cells_txt + [
                  f"  word ID accuracy  {fmt_ci(vals['word_id'], reps['word_id'])}  ({len(items)} items)",
                  f"  pairwise accuracy {fmt_ci(vals['pairwise'], reps['pairwise'])}"
                  f"  ({', '.join(f'{c}: {len(p)} pairs' for c, p in pairs.items()) or 'no pairs'})",
                  f"  points {total:.2f} of 5  (weights {weights}) {note}", ""]
    names = [s.split("=", 1)[0] for s in a.scores]
    for other in names[1:]:
        lines.append(f"== {names[0]} - {other} (same draws)")
        for k in ("agreement_points", "agreement_corr", "word_id", "pairwise"):
            x, y = result["scores"][names[0]]["values"][k], result["scores"][other]["values"][k]
            if x is None or y is None:
                continue
            d = [p - q for p, q in zip(all_reps[names[0]][k], all_reps[other][k])]
            lo, hi = ci(d)
            lines.append(f"  {k:17} {x - y:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        lines.append("")
    lines += ["Interpretation choices: agreement takes listener 1 and 2 of a clip as its two ratings ordered by",
              "rater_id; a ranking pair counts only when the same two raters rated both clips, each listener's",
              "preference from that listener's own two ratings; word ID needs two different raters; words and",
              "rater ids compared after NFC + strip; clips without exactly two ratings (or heard words) from two",
              "different raters are left out (counted in coverage)."]
    (out / "part4_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "part4_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
