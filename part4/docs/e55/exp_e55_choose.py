"""Experiment E55: which naturalness scorer is the Part 4 headline (e31_raw, E52, or a simple combination)?

Protocol and decision rule: results/exp_e55_protocol.md (written before TEST was touched). Cached features only.

    python -m naturalness.exp_e55_choose dev     DEV table, selects F's weight, freezes results/exp_e55_dev.json
    python -m naturalness.exp_e55_choose test    TEST once -> results/exp_e55_test.csv, _verdict.json, per-clip scores
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "4"

import csv
import json
import sys
import time

import numpy as np
from scipy.stats import spearmanr

from naturalness.common import bootstrap_draws, ci_from_replicates, spearman
from naturalness.exp_e38_tiered import Data, auc, clipset, pair_acc
from naturalness.exp_e42_blizzard import CACHE, RESULTS, SHIFT_TOL, NOISY_TOL, kendall_conc, log_run, write_csv
from naturalness.exp_e46_pq_regime import REAL_DEV_TOL, STUDIO_DEV_TOL, ARENA_DEV_TOL, SPL_MIN_AUC
from naturalness.exp_e51_gc4 import E51Model

CANDS = ["A_e31_raw", "B_E52", "C_E52_noU2", "D_avgAB", "E_gate_noUT", "F_gated_ut_blend"]
F_WS = (0.1, 0.2, 0.3, 0.5)
COST_S = {  # docs numbers, seconds per 10 s clip, laptop CPU
    "A_e31_raw": 1.18,
    "B_E52": 1.18 + 1.13 + 1.93 + 24.2,   # e31 + UTMOS22 + Audiobox + UTMOSv2(5 folds); DSP/classifier time not in the docs
    "C_E52_noU2": 1.18 + 1.13 + 1.93,
    "D_avgAB": 1.18 + 1.13 + 1.93 + 24.2,
    "E_gate_noUT": 1.18 + 1.13 + 1.93,   # pr still uses the UTMOS22 reference sigmoid
    "F_gated_ut_blend": 1.18 + 1.13 + 1.93,
}


def sub_u2(P):
    Q = dict(P)
    z = dict(P["z"])
    z["u2"] = np.asarray(z["ut"]).copy()
    Q["z"] = z
    return Q


class Cand:
    """All six candidate scorers for one language, from E51Model parts."""

    def __init__(self, Mdl, L, cfgB, P_tr, wF=0.0):
        self.M, self.L, self.cfg, self.wF = Mdl, L, cfgB, wF
        self.statA = (float(P_tr["ze"].mean()), float(P_tr["ze"].std() + 1e-9))
        sB = Mdl.score_parts(cfgB, P_tr)
        self.statB = (float(sB.mean()), float(sB.std() + 1e-9))

    def score(self, name, P):
        M, cfg = self.M, self.cfg
        ze = P["ze"]
        if name == "A_e31_raw":
            return np.asarray(ze, float)
        if name == "B_E52":
            return M.score_parts(cfg, P)
        if name == "C_E52_noU2":
            return M.score_parts(cfg, sub_u2(P))
        if name == "D_avgAB":
            a = (ze - self.statA[0]) / self.statA[1]
            b = (M.score_parts(cfg, P) - self.statB[0]) / self.statB[1]
            return 0.5 * (a + b)
        if name == "E_gate_noUT":
            w_pq = 1.0 / (1.0 + np.exp(np.clip((P["pq"] - cfg["pq_thr"]) / 0.35, -30.0, 30.0)))
            w_spl = np.clip((0.6 - P["p_cont"]) / 0.4, 0.0, 1.0)
            w_deg = np.maximum(w_pq, w_spl)
            s_deg = ze - cfg["sp"] * np.clip(0.8 - P["p_cont"], 0.0, 1.0)
            s_tts = (1.0 - w_deg) * ze + w_deg * s_deg
            s_clean = P["pr"] * ze + (1.0 - P["pr"]) * s_tts
            return P["gc"] * s_clean + (1.0 - P["gc"]) * ze
        if name == "F_gated_ut_blend":
            s_tts = (1.0 - self.wF) * ze + self.wF * P["z"]["ut"]
            return P["gc"] * (P["pr"] * ze + (1.0 - P["pr"]) * s_tts) + (1.0 - P["gc"]) * ze
        if name == "gate_identity":  # gate with identity inside the tier: must equal A
            return P["gc"] * (P["pr"] * ze + (1.0 - P["pr"]) * ze) + (1.0 - P["gc"]) * ze
        raise KeyError(name)


# ------------------------------------------------------------------ DEV
def dev_bundle(D, L, Mdl):
    tr, dev = D.X.S[L]["train"], D.X.S[L]["dev_real"]
    m_dev = D.mango_set(L, "dev")
    m_ref = D.mango_set(L, "dev", systems=("REF",))
    P = {
        "train": Mdl.parts(tr["keys"], D.e31(tr["early"], L)),
        "dev_real": Mdl.parts(dev["keys"], D.e31(dev["early"], L)),
        "mango_dev": Mdl.parts(m_dev["keys"], m_dev["e"]),
        "mango_ref_dev": Mdl.parts(m_ref["keys"], m_ref["e"]),
    }
    P["spliced"] = Mdl.adv_spliced_parts(P["mango_ref_dev"]["ze"])
    keys = {"train": tr["keys"], "dev_real": dev["keys"], "mango_dev": m_dev["keys"], "mango_ref_dev": m_ref["keys"]}
    return tr, m_dev, P, keys


def dev_stats(S, tr, m_dev):
    """Arrays whose resampling gives every DEV component (same definitions as exp_e52 select)."""
    return {"ok": pair_acc(S["train"], tr), "s_tr": S["train"], "d": S["dev_real"], "m": S["mango_dev"],
            "f": S["mango_ref_dev"], "sp": S["spliced"], "mos": m_dev["mos"]}


def dev_point(x):
    r = {"arena_dev": float(x["ok"].mean()), "real_dev": auc(x["d"], x["s_tr"]),
         "mango_dev": kendall_conc(x["m"], x["mos"]), "studio_dev": auc(x["f"], x["m"]), "spl_dev": auc(x["f"], x["sp"])}
    r["dev5"] = sum(r.values()) / 5.0
    return r


def dev_reps(x, L):
    da = bootstrap_draws(0, f"e55/dev/arena/{L}", len(x["ok"]))
    dr = bootstrap_draws(0, f"e55/dev/real/{L}", len(x["d"]))
    dt = bootstrap_draws(0, f"e55/dev/tts/{L}", len(x["s_tr"]))
    dm = bootstrap_draws(0, f"e55/dev/mango/{L}", len(x["m"]))
    df = bootstrap_draws(0, f"e55/dev/ref/{L}", len(x["f"]))
    out = []
    for k in range(len(da)):
        comp = (x["ok"][da[k]].mean(), auc(x["d"][dr[k]], x["s_tr"][dt[k]]),
                kendall_conc(x["m"][dm[k]], x["mos"][dm[k]]), auc(x["f"][df[k]], x["m"][dm[k]]),
                auc(x["f"][df[k]], x["sp"][df[k]]))
        out.append(comp)
    return np.array(out)  # (1000, 5)


def stage_dev() -> None:
    started = time.time()
    ch = json.loads((RESULTS / "exp_e52_chosen.json").read_text(encoding="utf-8"))["chosen"]
    D = Data()
    rows, frozen = [], {"F_w": {}, "E_cfg": {}}
    for L in ("hi", "ta"):
        Mdl = E51Model(D, L)
        tr, m_dev, P, _ = dev_bundle(D, L, Mdl)
        # identity check of the pure gate
        c0 = Cand(Mdl, L, ch[L], P["train"])
        for k, Pk in P.items():
            assert np.allclose(c0.score("gate_identity", Pk), Pk["ze"]), "pure gate is not the identity"
        # F selection on DEV
        base = dev_point(dev_stats({k: c0.score("A_e31_raw", Pk) for k, Pk in P.items()}, tr, m_dev))
        best_w, best5 = 0.0, base["dev5"]
        for w in F_WS:
            c = Cand(Mdl, L, ch[L], P["train"], wF=w)
            r = dev_point(dev_stats({k: c.score("F_gated_ut_blend", Pk) for k, Pk in P.items()}, tr, m_dev))
            ok = (r["real_dev"] >= base["real_dev"] - REAL_DEV_TOL and r["studio_dev"] >= base["studio_dev"] - STUDIO_DEV_TOL
                  and r["arena_dev"] >= base["arena_dev"] - ARENA_DEV_TOL and r["spl_dev"] >= SPL_MIN_AUC)
            print(f"[{L}] F w={w}: DEV5 {r['dev5']:.4f} (A {base['dev5']:.4f}) cons_ok={ok}", flush=True)
            if ok and r["dev5"] > best5:
                best_w, best5 = w, r["dev5"]
        frozen["F_w"][L] = best_w
        frozen["E_cfg"][L] = {"pq_thr": ch[L]["pq_thr"], "sp": ch[L]["sp"]}
        print(f"[{L}] F weight chosen on DEV: {best_w}", flush=True)
        c = Cand(Mdl, L, ch[L], P["train"], wF=best_w)
        X = {n: dev_stats({k: c.score(n, Pk) for k, Pk in P.items()}, tr, m_dev) for n in CANDS}
        reps = {n: dev_reps(X[n], L) for n in CANDS}
        for n in CANDS:
            pt = dev_point(X[n])
            rep5 = reps[n].mean(axis=1)
            d5 = rep5 - reps["A_e31_raw"].mean(axis=1)
            row = {"lang": L, "cand": n, **pt}
            for j, key in enumerate(("arena_dev", "real_dev", "mango_dev", "studio_dev", "spl_dev")):
                row[f"{key}_lo"], row[f"{key}_hi"] = ci_from_replicates(reps[n][:, j])
            row["dev5_lo"], row["dev5_hi"] = ci_from_replicates(rep5)
            row["dev5_minus_A"] = pt["dev5"] - dev_point(X["A_e31_raw"])["dev5"]
            row["dev5_diff_lo"], row["dev5_diff_hi"] = ci_from_replicates(d5)
            rows.append(row)
            print(f"[{L}] {n:18s} DEV5 {pt['dev5']:.4f} [{row['dev5_lo']:.4f},{row['dev5_hi']:.4f}] "
                  f"vs A {row['dev5_minus_A']:+.4f} [{row['dev5_diff_lo']:+.4f},{row['dev5_diff_hi']:+.4f}]  "
                  f"A={pt['arena_dev']:.3f} R={pt['real_dev']:.3f} M={pt['mango_dev']:.3f} St={pt['studio_dev']:.3f} Sp={pt['spl_dev']:.3f}", flush=True)
        # per-clip DEV scores
        for n in CANDS:
            dev_scores.setdefault(n, [])
            for k, Pk in P.items():
                s = c.score(n, Pk)
                if k == "spliced":
                    continue
                dev_scores[n] += [(key, f"dev_{k}", L, float(v)) for key, v in zip(_KEYS(D, L, k, tr, m_dev), s)]
    write_csv(rows, RESULTS / "exp_e55_dev.csv")
    (RESULTS / "exp_e55_dev.json").write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    for n in CANDS:
        _append_scores(n, dev_scores[n], first=True)
    log_run("exp_e55_dev", started)


dev_scores: dict = {}


def _KEYS(D, L, k, tr, m_dev):
    if k == "train":
        return tr["keys"]
    if k == "dev_real":
        return D.X.S[L]["dev_real"]["keys"]
    if k == "mango_dev":
        return m_dev["keys"]
    return D.mango_set(L, "dev", systems=("REF",))["keys"]


def _append_scores(name, rows, first=False):
    path = RESULTS / f"exp_e55_scores_{name}.csv"
    with open(path, "w" if first else "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if first:
            w.writerow(["clip_id", "set", "language", "score"])
        w.writerows([(a, b, c, f"{d:.6f}") for a, b, c, d in rows])


# ------------------------------------------------------------------ TEST
def stage_test() -> None:
    from naturalness.exp_e33_blizzard import TASKS, clips as bz_clips, mos_table

    out_csv = RESULTS / "exp_e55_test.csv"
    if out_csv.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{out_csv} exists: test is scored once (pass --force only to regenerate)")
    started = time.time()
    ch = json.loads((RESULTS / "exp_e52_chosen.json").read_text(encoding="utf-8"))["chosen"]
    frozen = json.loads((RESULTS / "exp_e55_dev.json").read_text(encoding="utf-8"))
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
    sysrows = []
    clip_rows = {n: [] for n in CANDS}

    def put(name, metric, point, reps):
        res[(name, metric)] = (float(point), np.asarray(reps, float))

    def auc_reps(pos, neg, tp, tn):
        dp, dn = draws(tp, len(pos)), draws(tn, len(neg))
        return auc(pos, neg), [auc(pos[dp[k]], neg[dn[k]]) for k in range(len(dp))]

    for L in ("hi", "ta"):
        Mdl = E51Model(D, L)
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

        P = {k: Mdl.parts(S["keys"], S["e"]) for k, S in sets.items()}
        PM = {k: (Mdl.parts(S["keys"], S["e"]), mos, S["keys"]) for k, (S, mos) in mango.items()}
        PN = {v: (Mdl.parts(Sc["keys"], Sc["e"]), Mdl.parts(Sn["keys"], Sn["e"]), mos) for v, (Sc, Sn, mos) in nsets.items()}
        tr_keys = D.X.S[L]["train"]["keys"]
        P_tr = Mdl.parts(tr_keys, D.e31(D.X.S[L]["train"]["early"], L))
        C = Cand(Mdl, L, ch[L], P_tr, wF=frozen["F_w"][L])

        for name in CANDS:
            s = {k: C.score(name, P[k]) for k in sets}
            for k in sets:
                if k != "mango_tts_test":
                    clip_rows[name] += [(key, k, L, float(v)) for key, v in zip(sets[k]["keys"], s[k])]
            for k, (PMk, mos, keys) in PM.items():
                if k == "mango_clean_test":
                    continue  # a subset of mango_clean_all
                clip_rows[name] += [(key, k, L, float(v)) for key, v in zip(keys, C.score(name, PMk))]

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
                x = C.score(name, PMk)
                put(name, f"{k}_{L}", spearman(x, mos), [spearman(x[d], mos[d]) for d in draws(f"{k}/{L}", len(x))])

            sd_ref = float(C.score(name, P_tr).std() + 1e-9)
            for v, (Pc, Pn, mos) in PN.items():
                c_, n_ = C.score(name, Pc), C.score(name, Pn)
                put(name, f"noise_{v}_shift_{L}", (n_ - c_).mean() / sd_ref, [])
                put(name, f"noise_{v}_up_{L}", (n_ > c_).mean(), [])
                put(name, f"noise_{v}_noisy_srcc_{L}", spearman(n_, mos), [])
        print(f"[{L}] scored", flush=True)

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
            b_pt, b_reps = res[("A_e31_raw", m)]
            r = {"model": name, "metric": m, "value": pt}
            if len(reps):
                r["ci_lo"], r["ci_hi"] = ci_from_replicates(reps)
                r["diff_vs_A"] = pt - b_pt
                r["diff_lo"], r["diff_hi"] = ci_from_replicates(reps - b_reps)
            rows.append(r)
    write_csv(rows, out_csv)
    for name in CANDS:
        _append_scores(name, clip_rows[name])

    # ---- reproduction check vs exp_e52_test.csv
    ref = {}
    with open(RESULTS / "exp_e52_test.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ref[(r["model"], r["metric"])] = r
    repro = {}
    for mine, theirs in (("A_e31_raw", "e31_raw"), ("B_E52", "E52 chosen")):
        worst = 0.0
        worst_m = ""
        for m in metrics:
            r = ref.get((theirs, m))
            if r and r["value"] != "":
                d = abs(res[(mine, m)][0] - float(r["value"]))
                if d > worst:
                    worst, worst_m = d, m
        repro[mine] = {"max_abs_diff": worst, "metric": worst_m}

    # ---- decision rule
    A = {m: res[("A_e31_raw", m)] for m in metrics}
    reg_metrics = ["arena_hi", "arena_ta", "real_mean", "mango_clean_all_hi", "mango_clean_all_ta", "mango_noisy_hi", "mango_noisy_ta"]
    verdict = {"repro": repro, "frozen": frozen, "cands": {}}
    for name in CANDS[1:]:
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
                                  "rule_iii_noise_ok": r3, "pass": bool(r1 and r2 and r3), "cost_s_per_10s_clip": COST_S[name]}
    passed = [n for n, v in verdict["cands"].items() if v["pass"]]
    if passed:
        best_g = max(verdict["cands"][n]["GEN_gain"] for n in passed)
        near = [n for n in passed if verdict["cands"][n]["GEN_gain"] >= best_g - 0.005]
        verdict["headline"] = min(near, key=lambda n: COST_S[n])
    else:
        verdict["headline"] = "A_e31_raw"
    verdict["cost_s_per_10s_clip"] = COST_S
    (RESULTS / "exp_e55_verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")

    print("\n=== TEST SUMMARY ===")
    for name in CANDS:
        print(f"  {name:18s} " + "  ".join(f"{m}={res[(name, m)][0]:.3f}" for m in
              ("arena_hi", "arena_ta", "real_mean", "GEN", "bz_tts_srcc", "bz_nat_auc", "mango_clean_all_hi", "mango_noisy_hi",
               "mango_clean_all_ta", "mango_noisy_ta")))
    print(json.dumps(verdict, indent=1))
    log_run("exp_e55_test", started)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dev"
    {"dev": stage_dev, "test": stage_test}[cmd]()
