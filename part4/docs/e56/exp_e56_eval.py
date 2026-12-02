"""Experiment E56: formal paired re-evaluation of E53 (G) and E54 (H) against e31_raw (A), exactly the E55 protocol.

Protocol and honesty statement: results/exp_e56_protocol.md (written before any number here). Cached features only.
E53/E54 TEST point estimates were published before this run: it is a re-evaluation with intervals, not a blind test.

    python -m naturalness.exp_e56_eval
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "4"

import csv
import json
import time

import numpy as np
from scipy.stats import spearmanr

from naturalness.common import bootstrap_draws, ci_from_replicates, spearman
from naturalness.exp_e38_tiered import Data, clipset, pair_acc, auc
from naturalness.exp_e42_blizzard import CACHE, RESULTS, SHIFT_TOL, NOISY_TOL, log_run, write_csv
from naturalness.exp_e51_gc4 import E51Model
from naturalness.exp_e53_distill import E53Model
from naturalness.exp_e54_aasist import E54Model

CANDS = ["A_e31_raw", "B_E52", "G_E53", "H_E54"]


def load_chosen(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))["chosen"]


def read_csv_rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    from naturalness.exp_e33_blizzard import TASKS, clips as bz_clips, mos_table

    started = time.time()
    ch = {"B_E52": load_chosen("exp_e52_chosen.json"), "G_E53": load_chosen("exp_e53_chosen.json"),
          "H_E54": load_chosen("exp_e54_chosen.json"), "A_e31_raw": {"hi": {}, "ta": {}}}
    cls = {"A_e31_raw": E51Model, "B_E52": E51Model, "G_E53": E53Model, "H_E54": E54Model}
    D = Data()
    bzs = np.load(CACHE / "e33_blizzard.npz")
    allbz = bz_clips()
    memo = {}

    def draws(tag, n):
        k = (tag, n)
        if k not in memo:
            memo[k] = bootstrap_draws(0, f"e38/test/{tag}", n)
        return memo[k]

    res = {}
    clip_rows = {n: [] for n in CANDS}

    def put(name, metric, point, reps):
        res[(name, metric)] = (float(point), np.asarray(reps, float))

    def auc_reps(pos, neg, tp, tn):
        dp, dn = draws(tp, len(pos)), draws(tn, len(neg))
        return auc(pos, neg), [auc(pos[dp[k]], neg[dn[k]]) for k in range(len(dp))]

    for L in ("hi", "ta"):
        ex = D.X.S[L]["exam"]
        sets = {"exam": clipset(D, ex["keys"], D.e31(ex["early"], L))}
        for corpus, R in D.X.S[L]["test_real"].items():
            sets[f"real_{corpus}"] = clipset(D, R["keys"], D.e31(R["early"], L))
        bz_tests = []
        for (LL, sec) in TASKS:
            if LL != L:
                continue
            mos = mos_table(L, sec)
            sub = [c for c in allbz if c[2] == L and c[3] == sec and f"early/{c[0]}" in bzs.files and mos and c[4] in mos]
            if sub:
                keys = [f"bz/{c[0]}" for c in sub]
                sets[f"bz_{sec}"] = clipset(D, keys, D.e31(np.stack([bzs[f"early/{c[0]}"] for c in sub]), L))
                bz_tests.append((sec, np.array([c[4] for c in sub]), mos))
        mango = {}
        for tag, split in (("mango_clean_all", "all"), ("mango_clean_test", "test")):
            M = D.mango_set(L, split)
            mango[tag] = (clipset(D, M["keys"], M["e"]), M["mos"])
        Mn = D.mango_set(L, "test", noisy=True)
        mango["mango_noisy"] = (clipset(D, Mn["keys"], Mn["e"]), Mn["mos"])
        Mref = D.mango_set(L, "test", systems=("REF",))
        sets["mango_ref_test"] = clipset(D, Mref["keys"], Mref["e"])
        sets["mango_tts_test"] = mango["mango_clean_test"][0]
        nsets = {}
        for v in ("deployed", "loso"):
            Mc, Mnn = D.mango_set(L, "test"), D.mango_set(L, "test", noisy=True)
            ec, en = (D.e31(Mc["early"], L), D.e31(Mnn["early"], L)) if v == "deployed" else (Mc["e"], Mnn["e"])
            nsets[v] = (clipset(D, Mc["keys"], ec), clipset(D, Mnn["keys"], en), Mc["mos"])

        for name in CANDS:
            Mdl = cls[name](D, L)
            cfg = ch[name][L]
            P = {k: Mdl.parts(S["keys"], S["e"]) for k, S in sets.items()}
            PM = {k: (Mdl.parts(S["keys"], S["e"]), mos, S["keys"]) for k, (S, mos) in mango.items()}
            PN = {v: (Mdl.parts(Sc["keys"], Sc["e"]), Mdl.parts(Sn["keys"], Sn["e"]), mos) for v, (Sc, Sn, mos) in nsets.items()}
            P_tr = Mdl.parts(D.X.S[L]["train"]["keys"], D.e31(D.X.S[L]["train"]["early"], L))
            sc = lambda PP: Mdl.score_parts(cfg, PP)
            s = {k: sc(P[k]) for k in sets}
            for k in sets:
                if k != "mango_tts_test":
                    clip_rows[name] += [(key, k, L, float(v)) for key, v in zip(sets[k]["keys"], s[k])]
            for k, (PMk, mos, keys) in PM.items():
                if k != "mango_clean_test":
                    clip_rows[name] += [(key, k, L, float(v)) for key, v in zip(keys, sc(PMk))]

            ok = pair_acc(s["exam"], ex)
            put(name, f"arena_{L}", ok.mean(), [ok[d].mean() for d in draws(f"arena/{L}", len(ok))])
            okv = pair_acc(s["exam"], ex, "vq")
            put(name, f"vq_{L}", okv.mean(), [okv[d].mean() for d in draws(f"vq/{L}", len(okv))])
            for k in sets:
                if k.startswith("real_"):
                    put(name, f"{k}_{L}", *auc_reps(s[k], s["exam"], f"{k}/{L}", f"examtts/{L}"))
            put(name, f"mango_ref_auc_test_{L}", *auc_reps(s["mango_ref_test"], s["mango_tts_test"], f"mref/{L}", f"mtts/{L}"))
            for sec, sysarr, mos in bz_tests:
                x = s[f"bz_{sec}"]
                systems = sorted(set(sysarr))
                tts = [y for y in systems if y != "A"]
                sm = np.array([x[sysarr == y].mean() for y in tts])
                mm = np.array([np.mean(mos[y]) for y in tts])
                dd = draws(f"bz/{L}/{sec}/sys", len(tts))
                put(name, f"bz_tts_srcc_{L}_{sec}", spearmanr(sm, mm).statistic, [spearman(sm[d], mm[d]) for d in dd])
                if "A" in systems:
                    put(name, f"bz_nat_auc_{L}_{sec}", *auc_reps(x[sysarr == "A"], x[sysarr != "A"], f"bz/{L}/{sec}/nat", f"bz/{L}/{sec}/tts"))
            for k, (PMk, mos, _keys) in PM.items():
                x = sc(PMk)
                put(name, f"{k}_{L}", spearman(x, mos), [spearman(x[d], mos[d]) for d in draws(f"{k}/{L}", len(x))])
            sd_ref = float(sc(P_tr).std() + 1e-9)
            for v, (Pc, Pn, mos) in PN.items():
                c_, n_ = sc(Pc), sc(Pn)
                put(name, f"noise_{v}_shift_{L}", (n_ - c_).mean() / sd_ref, [])
                put(name, f"noise_{v}_up_{L}", (n_ > c_).mean(), [])
                put(name, f"noise_{v}_noisy_srcc_{L}", spearman(n_, mos), [])
            print(f"[{L}] {name} scored", flush=True)

    for name in CANDS:
        reals = [m for (n_, m) in res if n_ == name and m.startswith("real_")]
        gen_pt = np.mean([res[(name, "arena_hi")][0], res[(name, "arena_ta")][0], np.mean([res[(name, m)][0] for m in reals])])
        gen_reps = np.mean([res[(name, "arena_hi")][1], res[(name, "arena_ta")][1], np.mean([res[(name, m)][1] for m in reals], axis=0)], axis=0)
        put(name, "GEN", gen_pt, gen_reps)
        put(name, "real_mean", np.mean([res[(name, m)][0] for m in reals]), np.mean([res[(name, m)][1] for m in reals], axis=0))
        for agg in ("bz_tts_srcc", "bz_nat_auc"):
            ms = [m for (n_, m) in res if n_ == name and m.startswith(agg + "_") and m.count("_") == agg.count("_") + 2]
            put(name, agg, np.mean([res[(name, m)][0] for m in ms]), np.nanmean([res[(name, m)][1] for m in ms], axis=0))
            for L in ("hi", "ta"):
                ml = [m for m in ms if m.startswith(f"{agg}_{L}_")]
                put(name, f"{agg}_{L}", np.mean([res[(name, m)][0] for m in ml]), np.nanmean([res[(name, m)][1] for m in ml], axis=0))

    metrics = list(dict.fromkeys(m for (_, m) in res))
    rows = []
    for name in CANDS:
        for m in metrics:
            pt, reps = res[(name, m)]
            a_pt, a_reps = res[("A_e31_raw", m)]
            b_pt, b_reps = res[("B_E52", m)]
            r = {"model": name, "metric": m, "value": pt}
            if len(reps):
                r["ci_lo"], r["ci_hi"] = ci_from_replicates(reps)
                r["diff_vs_A"] = pt - a_pt
                r["diff_lo"], r["diff_hi"] = ci_from_replicates(reps - a_reps)
                r["diff_vs_B"] = pt - b_pt
                r["dB_lo"], r["dB_hi"] = ci_from_replicates(reps - b_reps)
            rows.append(r)
    write_csv(rows, RESULTS / "exp_e56_test.csv")
    for name in ("G_E53", "H_E54"):
        with open(RESULTS / f"exp_e56_scores_{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["clip_id", "set", "language", "score"])
            w.writerows([(a, b, c, f"{d:.6f}") for a, b, c, d in clip_rows[name]])

    # ---- reproduction checks
    repro = {}
    e55 = {(r["model"], r["metric"]): r for r in read_csv_rows(RESULTS / "exp_e55_test.csv")}
    for mine in ("A_e31_raw", "B_E52"):
        worst, wm, wc = 0.0, "", 0.0
        for m in metrics:
            r = e55.get((mine, m))
            if r and r["value"] != "":
                d = abs(res[(mine, m)][0] - float(r["value"]))
                if d > worst:
                    worst, wm = d, m
            if r and r.get("ci_lo", "") != "" and len(res[(mine, m)][1]):
                lo, hi = ci_from_replicates(res[(mine, m)][1])
                wc = max(wc, abs(lo - float(r["ci_lo"])), abs(hi - float(r["ci_hi"])))
        repro[f"{mine}_vs_e55_test"] = {"max_abs_diff": worst, "metric": wm, "max_abs_ci_diff": wc}
        ref = {(r["clip_id"], r["set"], r["language"]): float(r["score"]) for r in read_csv_rows(RESULTS / f"exp_e55_scores_{mine}.csv")}
        worst, n = 0.0, 0
        for a, b, c, d in clip_rows[mine]:
            if (a, b, c) in ref:
                worst = max(worst, abs(ref[(a, b, c)] - float(f"{d:.6f}")))
                n += 1
        repro[f"{mine}_clip_scores_vs_e55"] = {"max_abs_diff": worst, "n_compared": n, "n_mine": len(clip_rows[mine])}
    for mine, fn, theirs in (("G_E53", "exp_e53_test.csv", "E53 chosen"), ("H_E54", "exp_e54_test.csv", "E54 chosen")):
        ref = {(r["model"], r["metric"]): r for r in read_csv_rows(RESULTS / fn)}
        worst, wm, wc = 0.0, "", 0.0
        for m in metrics:
            r = ref.get((theirs, m))
            if r and r["value"] != "":
                d = abs(res[(mine, m)][0] - float(r["value"]))
                if d > worst:
                    worst, wm = d, m
        repro[f"{mine}_vs_{fn}"] = {"max_abs_diff": worst, "metric": wm}

    # ---- decision rule (E55, unchanged)
    A = {m: res[("A_e31_raw", m)] for m in metrics}
    reg_metrics = ["arena_hi", "arena_ta", "real_mean", "mango_clean_all_hi", "mango_clean_all_ta", "mango_noisy_hi", "mango_noisy_ta"]
    verdict = {"repro": repro, "cands": {}}
    for name in ("B_E52", "G_E53", "H_E54"):
        gd = res[(name, "GEN")][1] - A["GEN"][1]
        glo, ghi = ci_from_replicates(gd)
        regs = {m: res[(name, m)][0] - A[m][0] for m in reg_metrics}
        noise_ok = all(
            res[(name, f"noise_{q}_shift_{L}")][0] <= A[f"noise_{q}_shift_{L}"][0] + SHIFT_TOL and
            res[(name, f"noise_{q}_noisy_srcc_{L}")][0] >= A[f"noise_{q}_noisy_srcc_{L}"][0] - NOISY_TOL
            for q in ("deployed", "loso") for L in ("hi", "ta"))
        r1, r2, r3 = bool(glo > 0), bool(all(v >= -0.02 for v in regs.values())), bool(noise_ok)
        verdict["cands"][name] = {"GEN": res[(name, "GEN")][0], "GEN_gain": res[(name, "GEN")][0] - A["GEN"][0],
                                  "GEN_gain_ci": [glo, ghi], "regress": regs, "rule_i": r1, "rule_ii": r2,
                                  "rule_iii_noise_ok": r3, "pass": bool(r1 and r2 and r3)}
        if name != "B_E52":
            bd = res[(name, "GEN")][1] - res[("B_E52", "GEN")][1]
            verdict["cands"][name]["GEN_gain_vs_B"] = res[(name, "GEN")][0] - res[("B_E52", "GEN")][0]
            verdict["cands"][name]["GEN_gain_vs_B_ci"] = list(ci_from_replicates(bd))
    (RESULTS / "exp_e56_verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print(json.dumps(verdict, indent=1))
    log_run("exp_e56_eval", started)


if __name__ == "__main__":
    main()
