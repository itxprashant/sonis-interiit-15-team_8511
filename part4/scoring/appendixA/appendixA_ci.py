#!/usr/bin/env python3
"""Appendix A (end-term protocol) 95% bootstrap CIs for the Part 4 measures whose original intervals did not conform:
real-vs-TTS AUC (E18 family, here the SSL-AASIST E40 rows and the UTMOS22 / e31_raw / E52 block), Blizzard 2015
TTS-system correlations (E33 / E40 / E52), and speaker retrieval top-1 / EER (S5, S6, S7).
Table arithmetic on stored scores only: no audio, no model. Inputs: scoring/appendixA/inputs (see README.md).

BOOTSTRAP UNIT AND SELECTION STRING, DECLARED BEFORE ANY NUMBER WAS COMPUTED
(seed 0; `selection` = the `measure` string given to naturalness.common.bootstrap_draws; items are taken in
ascending UTF-8 byte order of their id before the draws index them, as Appendix A requires)

 1. Real-vs-TTS AUC (SSL-AASIST DF first-window logit; UTMOS22). item = one scored clip. The real clips and the TTS
    clips are two separate populations resampled with separate draws, as the nearest Appendix A scripts do for
    AUC-type measures (exp_e38_tiered / exp_e52_principled: real_<corpus> vs examtts).
      real clips (n=50 per corpus)  aasist_df_first/real/<corpus>/<lang>        e38/test/real_<corpus>/<lang> (UTMOS22)
      TTS clips (arena exam, n=426 hi / 314 ta)  aasist_df_first/arena/<lang>   e38/test/examtts/<lang>      (UTMOS22)
    The UTMOS22 block deliberately reuses the e38/test/... strings of exp_e52_test.csv so it can be checked against it.
    Complete-window subset rows (E40): aasist_df_<first|mean>_subset/real/<corpus>/<lang> and .../arena/<lang>.
 2. Blizzard 2015 (six tests hi/ta x RD/SUS/ML). TTS-system Spearman: item = one TTS system of the test (letter id);
    the draws resample systems (this is what exp_e33 / exp_e34 / exp_e40 / exp_e52 resample). natural > TTS AUC:
    item = one scored clip; natural clips and TTS clips are separate populations. Mean over the six tests uses
    the same replicate index in every test.
      AASIST  aasist_df_first/bz/<lang>/<sec>/tts_system | natural | tts_clip
      UTMOS22 / stored system scores  e38/test/bz/<lang>/<sec>/sys | nat | tts   (same strings as exp_e52)
      E33 reference table             e33/<lang>/<sec>/tts_system
    The spearman is naturalness.common.spearman (0 for a constant vector); no replicate is dropped.
 3. ASVspoof 2021 LA sample (E40 port check): item = one utterance; bona fide and spoof utterances are separate
    populations: aasist_df_first/asv/bonafide | spoof.
 4. Speaker retrieval and verification (S6 TEST pool, S5 never-seen corpora; guideline wording: "over items").
      top-1:  item = one query clip (a clip whose speaker has another recording in the pool; its own recording is
              excluded from the gallery); selection spk/<pool>/top1/query, spk/<pool>/top1_<Hindi|Tamil>/query.
      EER:    item = one verification trial (an unordered pair of clips, id = the two clip ids in UTF-8 order
              joined with '~'); ALL trials of the evaluated set form one population, so the number of genuine trials
              varies by replicate; selection spk/<pool>/eer_<all|Hindi|Tamil>/trial.
      Every system of a pool uses the SAME draws, so paired differences are computed replicate by replicate.
    Next to each item interval the speaker-cluster interval is re-derived (unit = speaker, as in the original
    exp_s6_eval.boot_ci with the strings s6|test|spk and s6|s5|<corpus>|<lang>|spk) because the guideline wording is
    "items" while the generalisation question is about new speakers; its values are expected to equal the published
    ones (flag `spk_matches_published`).
    The trial population is large (up to 279,000 trials x 1,000 replicates), so for EER the draws are generated
    with naturalness.common.sha_int in worker processes instead of the lru-cached bootstrap_draws; a self-test
    asserts that this generator gives exactly the bootstrap_draws values on a small population.

POINT ESTIMATES MUST REPRODUCE the published ones (tolerance 6e-4 for rounded sources); an item that does not is
reported as NOT REPRODUCED and receives no interval.

    python scoring/appendixA/appendixA_ci.py            (about 15 minutes on 8 cores; writes results/*.csv)
"""
from __future__ import annotations

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
IN, OUT = HERE / "inputs", HERE / "results"
REPO = Path(os.environ.get("TTSCOMP_ROOT", HERE.parent.parent))
sys.path.insert(0, str(REPO))
from naturalness.common import bootstrap_draws, ci_from_replicates, sha_int, spearman  # noqa: E402  (Appendix A, unchanged)

SEED = 0
TOL = 6e-4
CORPORA = [("kathbath", "hi", "real_kathbath_hi"), ("lahaja", "hi", "real_lahaja_hi"),
           ("vaani_hi", "hi", "real_vaani_hi_hi"), ("kathbath", "ta", "real_kathbath_ta")]
TESTS = [("hi", "RD"), ("hi", "SUS"), ("hi", "ML"), ("ta", "RD"), ("ta", "SUS"), ("ta", "ML")]
FAILED: list[str] = []


# --------------------------------------------------------------------------- helpers
def draws(measure: str, n: int) -> np.ndarray:
    return bootstrap_draws(SEED, measure, n)


def ci(reps) -> tuple[float, float]:
    return ci_from_replicates([float(v) for v in reps])


def by_id(ids, *arrays):
    """Items in ascending UTF-8 byte order of their id (Appendix A)."""
    o = sorted(range(len(ids)), key=lambda i: str(ids[i]).encode("utf-8"))
    return [np.asarray(ids)[o]] + [np.asarray(a, float)[o] for a in arrays]


def auc(p, q) -> float:
    return float((p[:, None] > q[None, :]).mean() + 0.5 * (p[:, None] == q[None, :]).mean())


def auc_reps(pid, ps, nid, ns, m_pos, m_neg):
    _, ps = by_id(pid, ps)
    _, ns = by_id(nid, ns)
    dp, dn = draws(m_pos, len(ps)), draws(m_neg, len(ns))
    return auc(ps, ns), np.array([auc(ps[a], ns[b]) for a, b in zip(dp, dn)])


def f6(x) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.6f}"


def parse_ci(s):
    if not isinstance(s, str) or "[" not in s:
        return (np.nan, np.nan)
    a, b = s.split("[")[-1].rstrip("]").split(",")
    return float(a), float(b)


ROWS: list[dict] = []


def add(block, model, measure, n, est, lo, hi, old_lo=np.nan, old_hi=np.nan, old_src="", status="recomputed", unit=""):
    ROWS.append({"block": block, "model": model, "measure": measure, "unit": unit, "n_items": n, "estimate": f6(est),
                 "ci_lo": f6(lo), "ci_hi": f6(hi), "old_lo": f6(old_lo), "old_hi": f6(old_hi), "old_source": old_src, "status": status})


def reproduces(name, got, want) -> bool:
    ok = bool(np.isfinite(want)) and abs(got - want) <= TOL
    if not ok:
        FAILED.append(f"{name}: got {got:.5f}, published {want}")
        print("NOT REPRODUCED", FAILED[-1], flush=True)
    return ok


# --------------------------------------------------------------------------- Blizzard
def mos_table(sysdf):
    """(lang, test) -> {system: mos} from the stored per-system table."""
    out = {}
    for r in sysdf.itertuples():
        out.setdefault((r.lang, r.test), {})[r.system] = float(r.mos)
    return out


def bz_from_clips(clips, mos, tags):
    """clips: DataFrame(group 'lang|sec|system', id, score). Returns per-test dict with point values and replicates."""
    res = {}
    for L, sec in TESTS:
        sub = clips[clips.group.str.startswith(f"{L}|{sec}|")]
        sysarr = sub.group.str.split("|").str[2].to_numpy()
        keep = np.array([s in mos[(L, sec)] for s in sysarr])
        sub, sysarr = sub[keep], sysarr[keep]
        tts = sorted(set(sysarr) - {"A"})
        x = sub.score.to_numpy(float)
        sm = np.array([x[sysarr == s].mean() for s in tts])
        mm = np.array([mos[(L, sec)][s] for s in tts])
        d = draws(tags["sys"](L, sec), len(tts))
        sr_reps = np.array([spearman(sm[r], mm[r]) for r in d])
        nat = sub[sysarr == "A"]
        syn = sub[sysarr != "A"]
        a, a_reps = auc_reps(nat.id.to_numpy(), nat.score, syn.id.to_numpy(), syn.score, tags["nat"](L, sec), tags["tts"](L, sec))
        res[(L, sec)] = {"sr": spearman(sm, mm), "sr_reps": sr_reps, "n_sys": len(tts), "auc": a, "auc_reps": a_reps,
                         "n_nat": len(nat), "n_tts": len(syn)}
    return res


# --------------------------------------------------------------------------- naturalness blocks
def block_aasist():
    A = pd.read_csv(IN / "aasist_clip_scores.csv", dtype={"id": str, "group": str})
    old = pd.read_csv(IN / "published_e40_aasist.csv")
    old = old[old.ckpt == "df"]
    for L in ("hi", "ta"):
        for corpus, l2, test in [c for c in CORPORA if c[1] == L]:
            pos = A[(A.set == "real") & (A.group == f"{corpus}|{l2}")]
            neg = A[A.set == f"arena_{L}"]
            o = old[(old.protocol == "first") & (old.test == test)].iloc[0]
            est, reps = auc_reps(pos.id.to_numpy(), pos["first"], neg.id.to_numpy(), neg["first"],
                                 f"aasist_df_first/real/{corpus}/{l2}", f"aasist_df_first/arena/{L}")
            nm = f"SSL-AASIST DF first window | {test}"
            if reproduces(nm, est, float(o.value)):
                add("aasist_auc", "SSL-AASIST DF (first)", test, f"{len(pos)} real / {len(neg)} TTS", est, *ci(reps),
                    float(o.ci_lo), float(o.ci_hi), "exp_e40_aasist.csv (auc_ci, 500 draws, np.percentile)", unit="clip")
            else:
                add("aasist_auc", "SSL-AASIST DF (first)", test, "", est, np.nan, np.nan, status="NOT REPRODUCED", unit="clip")
        # complete-window subset (protocol sensitivity rows)
        neg = A[A.set == f"arena_{L}"]
        full = neg[neg["mean"].notna()]
        if len(full) < 20:
            continue
        for corpus, l2, test in [c for c in CORPORA if c[1] == L]:
            pos = A[(A.set == "real") & (A.group == f"{corpus}|{l2}")]
            for p in ("first", "mean"):
                o = old[(old.protocol == f"{p}_subset") & (old.test == test)].iloc[0]
                est, reps = auc_reps(pos.id.to_numpy(), pos[p], full.id.to_numpy(), full[p],
                                     f"aasist_df_{p}_subset/real/{corpus}/{l2}", f"aasist_df_{p}_subset/arena/{L}")
                nm = f"SSL-AASIST DF {p} subset | {test}"
                if reproduces(nm, est, float(o.value)):
                    add("aasist_auc_subset", f"SSL-AASIST DF ({p}, complete-window subset)", test,
                        f"{len(pos)} real / {len(full)} of {len(neg)} TTS", est, *ci(reps), float(o.ci_lo), float(o.ci_hi),
                        "exp_e40_aasist.csv (auc_ci)", unit="clip")
                else:
                    add("aasist_auc_subset", f"SSL-AASIST DF ({p}, complete-window subset)", test, "", est, np.nan, np.nan,
                        status="NOT REPRODUCED", unit="clip")

    # Blizzard with AASIST
    sysdf = pd.read_csv(IN / "published_e52_blizzard_systems.csv")
    mos = mos_table(sysdf[sysdf.model == "UTMOS"])
    bz = A[A.set == "blizzard"].rename(columns={"first": "score"})[["id", "group", "score"]]
    tags = {"sys": lambda L, s: f"aasist_df_first/bz/{L}/{s}/tts_system", "nat": lambda L, s: f"aasist_df_first/bz/{L}/{s}/natural",
            "tts": lambda L, s: f"aasist_df_first/bz/{L}/{s}/tts_clip"}
    res = bz_from_clips(bz, mos, tags)
    for key, nm_old, col in (("sr", "blizzard_tts_sys_srcc", "sr_reps"), ("auc", "blizzard_nat_auc", "auc_reps")):
        o = old[(old.protocol == "first") & (old.test == nm_old)].iloc[0]
        est = float(np.mean([res[t][key] for t in TESTS]))
        reps = np.mean([res[t][col] for t in TESTS], axis=0)
        n = f"6 tests, {sum(res[t]['n_nat'] + res[t]['n_tts'] for t in TESTS)} clips"
        if reproduces(f"SSL-AASIST Blizzard {nm_old}", est, float(o.value)):
            add("aasist_blizzard", "SSL-AASIST DF (first)", nm_old + "_mean6", n, est, *ci(reps), float(o.ci_lo), float(o.ci_hi),
                "exp_e40_aasist.csv (Appendix A draws, np.percentile endpoints)",
                unit="TTS system" if key == "sr" else "clip")
        else:
            add("aasist_blizzard", "SSL-AASIST DF (first)", nm_old + "_mean6", "", est, np.nan, np.nan, status="NOT REPRODUCED")
    for (L, sec) in TESTS:
        r = res[(L, sec)]
        add("aasist_blizzard", "SSL-AASIST DF (first)", f"tts_sys_srcc_{L}_{sec}", f"{r['n_sys']} TTS systems", r["sr"], *ci(r["sr_reps"]), unit="TTS system")
        add("aasist_blizzard", "SSL-AASIST DF (first)", f"nat_auc_{L}_{sec}", f"{r['n_nat']} nat / {r['n_tts']} TTS", r["auc"], *ci(r["auc_reps"]), unit="clip")

    # ASVspoof 2021 LA port check
    asv = pd.read_csv(IN / "e40_asv_sample_scores.csv")
    o = pd.read_csv(IN / "published_e40_asv.csv").iloc[0]
    b, s = asv[asv.bonafide == 1], asv[asv.bonafide == 0]
    est, reps = auc_reps(b.utterance.to_numpy(), b.logit_bonafide, s.utterance.to_numpy(), s.logit_bonafide,
                         "aasist_df_first/asv/bonafide", "aasist_df_first/asv/spoof")
    if reproduces("ASVspoof LA sample AUC", est, float(o.asv_auc)):
        add("aasist_asv_sample", "SSL-AASIST DF", "asv21_la_sample_auc", f"{len(b)} bona fide / {len(s)} spoof", est, *ci(reps),
            float(o.asv_auc_lo), float(o.asv_auc_hi), "exp_e40_verify.csv (auc_ci)", unit="utterance")


def block_e52_models():
    """UTMOS22 recomputed from per-clip scores; the four models' TTS-system correlations recomputed from the stored
    per-system scores; e31_raw / E52 / UTMOSv2 real-vs-TTS and natural>TTS AUC passed through from exp_e52_test.csv."""
    U = pd.read_csv(IN / "utmos_clip_scores.csv", dtype={"id": str, "group": str})
    pub = pd.read_csv(IN / "published_e52_test.csv").set_index(["model", "metric"])
    # (a) UTMOS22 real > exam TTS
    for L in ("hi", "ta"):
        neg = U[U.set == f"arena_{L}"]
        for corpus, l2, test in [c for c in CORPORA if c[1] == L]:
            pos = U[(U.set == "real") & (U.group == f"{corpus}|{l2}")]
            key_ = test.rsplit("_" + L, 1)[0]  # real_kathbath, real_lahaja, real_vaani_hi
            est, reps = auc_reps(pos.id.to_numpy(), pos.utmos, neg.id.to_numpy(), neg.utmos, f"e38/test/{key_}/{L}", f"e38/test/examtts/{L}")
            p = pub.loc[("UTMOS", test)]
            if reproduces(f"UTMOS22 {test}", est, float(p.value)):
                same = abs(ci(reps)[0] - p.ci_lo) < 1e-9 and abs(ci(reps)[1] - p.ci_hi) < 1e-9
                add("utmos22_auc", "UTMOS22", test, f"{len(pos)} real / {len(neg)} TTS", est, *ci(reps), p.ci_lo, p.ci_hi,
                    "exp_e52_test.csv (already e38 draws)" + ("; identical" if same else "; differs in the last digits: item order"), unit="clip")
            else:
                add("utmos22_auc", "UTMOS22", test, "", est, np.nan, np.nan, status="NOT REPRODUCED")
    # (b) Blizzard natural > TTS AUC for UTMOS22 from per-clip scores
    sysdf = pd.read_csv(IN / "published_e52_blizzard_systems.csv")
    mos = mos_table(sysdf[sysdf.model == "UTMOS"])
    bz = U[U.set == "blizzard"].rename(columns={"utmos": "score"})[["id", "group", "score"]]
    tags = {"sys": lambda L, s: f"e38/test/bz/{L}/{s}/sys", "nat": lambda L, s: f"e38/test/bz/{L}/{s}/nat",
            "tts": lambda L, s: f"e38/test/bz/{L}/{s}/tts"}
    res = bz_from_clips(bz, mos, tags)
    est = float(np.mean([res[t]["auc"] for t in TESTS]))
    reps = np.mean([res[t]["auc_reps"] for t in TESTS], axis=0)
    p = pub.loc[("UTMOS", "bz_nat_auc")]
    if reproduces("UTMOS22 Blizzard natural>TTS AUC", est, float(p.value)):
        add("e52_blizzard", "UTMOS22", "bz_nat_auc_mean6", "6 tests", est, *ci(reps), p.ci_lo, p.ci_hi, "exp_e52_test.csv", unit="clip")
    # (c) TTS-system correlation from the stored per-system scores, four models
    for model in ("e31_raw", "UTMOS", "UTMOSv2", "E52 chosen"):
        label = {"UTMOS": "UTMOS22", "e31_raw": "e31_raw", "UTMOSv2": "UTMOSv2", "E52 chosen": "E52"}[model]
        per = {}
        for L, sec in TESTS:
            sub = sysdf[(sysdf.model == model) & (sysdf.lang == L) & (sysdf.test == sec) & (sysdf.system != "A")].sort_values("system")
            sm, mm = sub.mean_score.to_numpy(float), sub.mos.to_numpy(float)
            d = draws(f"e38/test/bz/{L}/{sec}/sys", len(sm))
            per[(L, sec)] = (spearman(sm, mm), np.array([spearman(sm[r], mm[r]) for r in d]), len(sm))
            p = pub.loc[(model, f"bz_tts_srcc_{L}_{sec}")]
            if reproduces(f"{label} Blizzard rho {L}/{sec}", per[(L, sec)][0], float(p.value)):
                lo, hi = ci(per[(L, sec)][1])
                add("e52_blizzard", label, f"bz_tts_srcc_{L}_{sec}", f"{len(sm)} TTS systems", per[(L, sec)][0], lo, hi, p.ci_lo, p.ci_hi,
                    "exp_e52_test.csv" + ("; identical" if abs(lo - p.ci_lo) < 1e-9 and abs(hi - p.ci_hi) < 1e-9 else "; DIFFERENT"), unit="TTS system")
        for agg, tests in (("bz_tts_srcc", TESTS), ("bz_tts_srcc_hi", [t for t in TESTS if t[0] == "hi"]), ("bz_tts_srcc_ta", [t for t in TESTS if t[0] == "ta"])):
            est = float(np.mean([per[t][0] for t in tests]))
            reps = np.mean([per[t][1] for t in tests], axis=0)
            p = pub.loc[(model, agg)]
            if reproduces(f"{label} {agg}", est, float(p.value)):
                lo, hi = ci(reps)
                add("e52_blizzard", label, agg + ("_mean6" if agg == "bz_tts_srcc" else "_mean3"), f"{len(tests)} tests", est, lo, hi, p.ci_lo, p.ci_hi,
                    "exp_e52_test.csv" + ("; identical" if abs(lo - p.ci_lo) < 1e-9 and abs(hi - p.ci_hi) < 1e-9 else "; DIFFERENT"), unit="TTS system")
    # (d) e31_raw / E52 / UTMOSv2 AUCs: per-clip scores are not on disk; the interval is already Appendix A (copied)
    for model in ("e31_raw", "E52 chosen", "UTMOSv2"):
        label = {"e31_raw": "e31_raw", "UTMOSv2": "UTMOSv2", "E52 chosen": "E52"}[model]
        for test in [c[2] for c in CORPORA] + ["bz_nat_auc", "GEN"]:
            p = pub.loc[(model, test)]
            add("e52_stored_auc", label, test + ("_mean6" if test == "bz_nat_auc" else ""), "", p.value, p.ci_lo, p.ci_hi, p.ci_lo, p.ci_hi,
                "exp_e52_test.csv", status="already Appendix A (copied, not recomputed: per-clip scores not stored)",
                unit="clip")


def block_e33():
    sysdf = pd.read_csv(IN / "published_e33_blizzard_systems.csv")
    pub = pd.read_csv(IN / "published_e33_blizzard.csv")
    for model in ("e31_raw (default)", "e10b_anc0", "UTMOS"):
        per = {}
        for L, sec in TESTS:
            sub = sysdf[(sysdf.model == model) & (sysdf.lang == L) & (sysdf.test == sec) & (sysdf.system != "A")].sort_values("system")
            sm, mm = sub.mean_score.to_numpy(float), sub.mos.to_numpy(float)
            d = draws(f"e33/{L}/{sec}/tts_system", len(sm))
            per[(L, sec)] = (spearman(sm, mm), np.array([spearman(sm[r], mm[r]) for r in d]))
            o = pub[(pub.model == model) & (pub.lang == L) & (pub.test == sec)].iloc[0]
            if reproduces(f"E33 {model} {L}/{sec}", per[(L, sec)][0], float(o.sys_srcc_tts)):
                lo, hi = ci(per[(L, sec)][1])
                olo, ohi = parse_ci(o.tts_ci)
                add("e33_blizzard", model, f"sys_srcc_tts_{L}_{sec}", f"{len(sm)} TTS systems", per[(L, sec)][0], lo, hi, olo, ohi,
                    "exp_e33_blizzard.csv (rng.choice, 2000 draws, nanpercentile; scores rounded to 3 decimals in the source)", unit="TTS system")
        est = float(np.mean([v[0] for v in per.values()]))
        lo, hi = ci(np.mean([v[1] for v in per.values()], axis=0))
        add("e33_blizzard", model, "sys_srcc_tts_mean6", "6 tests", est, lo, hi, status="recomputed (E33 reported no mean-of-6 interval)", unit="TTS system")


# --------------------------------------------------------------------------- speaker
def eer_w(y, w):
    tp, fp = np.cumsum(w * y), np.cumsum(w * (1 - y))
    P, N = tp[-1], fp[-1]
    if P <= 0 or N <= 0:
        return float("nan")
    fnr, fpr = 1 - tp / P, fp / N
    i = np.argmin(np.abs(fnr - fpr))
    return float((fnr[i] + fpr[i]) / 2)


_CTX: dict = {}


def _init(ctx, repo):
    sys.path.insert(0, repo)
    _CTX.update(ctx)


def _rep_chunk(task):
    measure, n, reps = task
    ctx = _CTX
    out = np.empty((len(reps), len(ctx["y"])))
    for k, r in enumerate(reps):
        d = np.fromiter((sha_int(f"{SEED}|bootstrap|{measure}|{r}|{j}") % n for j in range(n)), dtype=np.int64, count=n)
        cnt = np.bincount(d, minlength=n).astype(np.float64)
        for s in range(len(ctx["y"])):
            out[k, s] = eer_w(ctx["y"][s], cnt[ctx["ord"][s]])
    return reps, out


def trial_replicates(measure, n, ys, ords, workers=8):
    """(1000, n_systems) EER replicates; the draws of replicate r are those of bootstrap_draws(SEED, measure, n)[r-1]."""
    chunks = [(measure, n, list(range(a, min(a + 10, 1001)))) for a in range(1, 1001, 10)]
    out = np.empty((1000, len(ys)))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=({"y": ys, "ord": ords}, str(REPO))) as ex:
        for reps, vals in ex.map(_rep_chunk, chunks):
            out[np.array(reps) - 1] = vals
    return out


def selftest_draws():
    n, m = 37, "selftest/draws"
    ref = bootstrap_draws(SEED, m, n)
    for r in (1, 500, 1000):
        mine = np.fromiter((sha_int(f"{SEED}|bootstrap|{m}|{r}|{j}") % n for j in range(n)), dtype=np.int64, count=n)
        assert (mine == ref[r - 1]).all()
    ys, ords = [np.array([1.0, 0.0] * 5 + [0.0] * 27)], [np.arange(n)]
    a = trial_replicates(m, n, ys, ords, workers=2)[:, 0]
    b = np.array([eer_w(ys[0], np.bincount(d, minlength=n).astype(float)) for d in ref])
    assert np.array_equal(a, b, equal_nan=True)


class Pool:
    def __init__(self, tag):
        c = pd.read_csv(IN / f"spk_{tag}_clips.csv", dtype={"clip": str, "spk": str, "rec": str, "lang": str})
        z = np.load(IN / f"spk_{tag}_scores.npz")
        self.tag, self.systems = tag, [str(s) for s in z["systems"]]
        self.clip, self.spk, self.lang, self.rec = c["clip"].to_numpy(), c["spk"].to_numpy(), c["lang"].to_numpy(), c["rec"].to_numpy()
        self.spk_idx = c["spk_rank"].to_numpy()
        self.nspk = int(self.spk_idx.max()) + 1
        n = len(c)
        self.iu = np.triu_indices(n, 1)
        self.i, self.j = self.iu
        self.same = self.spk[self.i] == self.spk[self.j]
        self.vec = {s: z["scores"][k].astype(np.float64) for k, s in enumerate(self.systems)}
        self.n = n

    def full(self, s):
        M = np.zeros((self.n, self.n))
        M[self.iu] = self.vec[s]
        return M + M.T

    def hits(self, s):
        S = self.full(s)
        same_rec = self.rec[:, None] == self.rec[None, :]
        has_other = ((self.spk[:, None] == self.spk[None, :]) & ~same_rec).any(axis=1)
        S[same_rec] = -np.inf
        top = np.argmax(S, axis=1)
        return np.where(has_other)[0], (self.spk[top] == self.spk).astype(float)[has_other]

    def masks(self, sets):
        out = {}
        for name in sets:
            out[name] = np.ones(len(self.i), bool) if name == "all" else (self.lang[self.i] == name) & (self.lang[self.j] == name)
        return out


def spk_cluster(pool, measure_draws, q_by_sys, masks, rep_names):
    """Speaker-cluster intervals exactly as exp_s6_eval.boot_ci (units = speakers)."""
    d = bootstrap_draws(SEED, measure_draws, pool.nspk)
    mult = np.zeros((len(d), pool.nspk))
    for r, dd in enumerate(d):
        np.add.at(mult[r], dd, 1)
    reps = {}
    for s in pool.systems:
        q, h1 = q_by_sys[s]
        qs = pool.spk_idx[q]
        for L in (None, "Hindi", "Tamil"):
            k = np.ones(len(q), bool) if L is None else pool.lang[q] == L
            if not k.any():
                continue
            hs = np.bincount(qs[k], weights=h1[k], minlength=pool.nspk)
            ns = np.bincount(qs[k], minlength=pool.nspk).astype(float)
            reps[(s, "top1" if L is None else f"top1_{L}")] = (mult @ hs) / np.maximum(mult @ ns, 1e-9)
        for name, mask in masks.items():
            ii, jj, same = pool.spk_idx[pool.i[mask]], pool.spk_idx[pool.j[mask]], pool.same[mask]
            sc = pool.vec[s][mask]
            o = np.argsort(-sc, kind="stable")
            ii, jj, same = ii[o], jj[o], same[o]
            y = same.astype(float)
            reps[(s, f"eer_{name}")] = np.array([eer_w(y, np.where(same, m[ii], m[ii] * m[jj])) for m in mult])
    return reps


def old_speaker_table():
    t = {}
    for f, kind in (("published_s6_test.csv", "test"), ("published_s7_test.csv", "test")):
        for r in pd.read_csv(IN / f).itertuples():
            t[("s6test", r.system)] = r._asdict()
    for f in ("published_s6_s5.csv", "published_s7_s5.csv"):
        for r in pd.read_csv(IN / f).itertuples():
            t[(f"s5_{r.corpus}_{r.language}", r.system)] = r._asdict()
    return t


def block_speaker(pools):
    old = old_speaker_table()
    pair_rows = []
    REF = "campp+ecapa"
    for tag, spec in pools:
        P = Pool(tag)
        measures = ["all", "Hindi", "Tamil"] if tag == "s6test" else ["all"]
        masks = P.masks(measures)
        hit = {s: P.hits(s) for s in P.systems}
        pool_name = "S6 TEST" if tag == "s6test" else "S5 " + tag.replace("s5_", "").replace("_", " ")
        sel_pool = "s6test" if tag == "s6test" else "s5/" + "/".join(tag.split("_", 1)[1].rsplit("_", 1))
        # speaker-cluster (original unit)
        mdraw = "s6|test|spk" if tag == "s6test" else "s6|s5|" + "|".join(tag.split("_", 1)[1].rsplit("_", 1)) + "|spk"
        cl = spk_cluster(P, mdraw, hit, masks, measures)
        # item level, top-1
        item = {}
        for lang in (None, "Hindi", "Tamil"):
            if lang and tag != "s6test":
                continue
            name = "top1" if lang is None else f"top1_{lang}"
            for s in P.systems:
                q, h1 = hit[s]
                k = np.ones(len(q), bool) if lang is None else P.lang[q] == lang
                qid, hv = by_id(P.clip[q][k], h1[k])
                d = draws(f"spk/{sel_pool}/{name}/query", len(hv))
                item[(s, name)] = (float(hv.mean()), np.array([hv[x].mean() for x in d]), len(hv))
        # item level, EER (trial population)
        for name in measures:
            mask = masks[name]
            ia, ib = P.clip[P.i[mask]].astype(str), P.clip[P.j[mask]].astype(str)
            tid = np.where(ia < ib, np.char.add(np.char.add(ia, "~"), ib), np.char.add(np.char.add(ib, "~"), ia))
            idpos = np.empty(len(tid), dtype=np.int64)
            idpos[np.argsort(tid, kind="stable")] = np.arange(len(tid))
            ys, ords = [], []
            for s in P.systems:
                o = np.argsort(-P.vec[s][mask], kind="stable")
                ys.append(P.same[mask][o].astype(float))
                ords.append(idpos[o])
            reps = trial_replicates(f"spk/{sel_pool}/eer_{name}/trial", len(tid), ys, ords)
            for k, s in enumerate(P.systems):
                item[(s, f"eer_{name}")] = (eer_w(ys[k], np.ones(len(tid))), reps[:, k], len(tid))
        for (s, name), (est, reps, n) in item.items():
            o = old.get((tag, s))
            ocol = {"top1": "top1", "top1_Hindi": "top1_Hindi", "top1_Tamil": "top1_Tamil"}.get(name, name)
            old_est = old_lo = old_hi = np.nan
            if o is not None:
                ci_key = (ocol + "_ci") if (ocol + "_ci") in o else None
                if ocol in o and ci_key:
                    old_est = float(o[ocol]) if not isinstance(o[ocol], str) else np.nan
                    old_lo, old_hi = parse_ci(o[ci_key])
            creps = cl[(s, name)]
            clo, chi = ci(creps)
            lo, hi = ci(reps)
            ok = reproduces(f"{pool_name} | {s} | {name}", est, old_est) if np.isfinite(old_est) else True
            row = {"pool": pool_name, "system": s, "measure": name, "item_unit": "query clip" if name.startswith("top1") else "verification trial",
                   "n_items": n, "estimate": f6(est), "item_lo": f6(lo), "item_hi": f6(hi), "spk_lo": f6(clo), "spk_hi": f6(chi),
                   "old_lo": f6(old_lo), "old_hi": f6(old_hi),
                   "spk_matches_published": "" if np.isnan(old_lo) else str(f"[{clo:.4f}, {chi:.4f}]" == f"[{old_lo:.4f}, {old_hi:.4f}]"),
                   "status": "recomputed" if ok else "NOT REPRODUCED"}
            if not ok:
                row.update(item_lo="", item_hi="", spk_lo="", spk_hi="")
            ROWS_SPK.append(row)
            if s != REF and ok:
                e0, r0, _ = item[(REF, name)]
                dlo, dhi = ci(reps - r0)
                slo, shi = ci(creps - cl[(REF, name)])
                pair_rows.append({"pool": pool_name, "system": s, "vs": REF, "measure": name, "diff": f6(est - e0),
                                  "item_lo": f6(dlo), "item_hi": f6(dhi), "spk_lo": f6(slo), "spk_hi": f6(shi)})
        print("pool done", tag, flush=True)
    return pair_rows


ROWS_SPK: list[dict] = []


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def headline(pairs):
    """The numbers quoted in the report: one row per (model, measure), Appendix A interval and the old one."""
    nat = {(r["model"], r["measure"], r["block"]): r for r in ROWS}
    out = []
    pick = {"UTMOS22": [("utmos22_auc", m) for m in ("real_kathbath_hi", "real_lahaja_hi", "real_vaani_hi_hi", "real_kathbath_ta")]
            + [("e52_blizzard", "bz_tts_srcc_mean6"), ("e52_blizzard", "bz_nat_auc_mean6")]}
    for m in ("e31_raw", "E52"):
        pick[m] = [("e52_stored_auc", t) for t in ("real_kathbath_hi", "real_lahaja_hi", "real_vaani_hi_hi", "real_kathbath_ta")] \
            + [("e52_blizzard", "bz_tts_srcc_mean6"), ("e52_stored_auc", "bz_nat_auc_mean6")]
    pick["SSL-AASIST DF (first)"] = [("aasist_auc", t) for t in ("real_kathbath_hi", "real_lahaja_hi", "real_vaani_hi_hi", "real_kathbath_ta")] \
        + [("aasist_blizzard", "blizzard_tts_sys_srcc_mean6"), ("aasist_blizzard", "blizzard_nat_auc_mean6")]
    for model, lst in pick.items():
        for block, meas in lst:
            r = nat[(model, meas, block)]
            out.append({"area": "naturalness", "model": model, "measure": meas, "estimate": r["estimate"], "appendixA_lo": r["ci_lo"],
                        "appendixA_hi": r["ci_hi"], "second_lo": "", "second_hi": "", "old_lo": r["old_lo"], "old_hi": r["old_hi"],
                        "status": r["status"]})
    for r in ROWS_SPK:
        if r["pool"] == "S6 TEST" and r["system"] in ("campp+ecapa", "wavlm_sv@raw") and r["measure"] in ("top1", "top1_Hindi", "top1_Tamil", "eer_all"):
            out.append({"area": "speaker (item interval; second = speaker-cluster interval)", "model": r["system"], "measure": r["measure"],
                        "estimate": r["estimate"], "appendixA_lo": r["item_lo"], "appendixA_hi": r["item_hi"], "second_lo": r["spk_lo"],
                        "second_hi": r["spk_hi"], "old_lo": r["old_lo"], "old_hi": r["old_hi"], "status": r["status"]})
    for r in pairs:
        if r["pool"] == "S6 TEST" and r["system"] == "wavlm_sv@raw" and r["measure"] in ("top1", "eer_all"):
            out.append({"area": "speaker paired difference vs campp+ecapa", "model": r["system"], "measure": r["measure"], "estimate": r["diff"],
                        "appendixA_lo": r["item_lo"], "appendixA_hi": r["item_hi"], "second_lo": r["spk_lo"], "second_hi": r["spk_hi"],
                        "old_lo": "", "old_hi": "", "status": "recomputed"})
    return out


def main():
    OUT.mkdir(exist_ok=True)
    selftest_draws()
    block_aasist()
    block_e52_models()
    block_e33()
    pools = [("s6test", None)] + [(f"s5_{n}_{l}", None) for n, l in
                                  (("kathbath", "Hindi"), ("kathbath", "Tamil"), ("lahaja", "Hindi"), ("vaani_hi", "Hindi"))]
    pairs = block_speaker(pools)
    write_csv(OUT / "naturalness_appendixA.csv", ROWS)
    write_csv(OUT / "speaker_appendixA.csv", ROWS_SPK)
    write_csv(OUT / "speaker_paired_appendixA.csv", pairs)
    write_csv(OUT / "headline.csv", headline(pairs))
    (OUT / "reproduction_failures.txt").write_text("\n".join(FAILED) + ("\n" if FAILED else ""), encoding="utf-8")
    print(f"done; {len(FAILED)} point estimate(s) not reproduced")
    return 2 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
