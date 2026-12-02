"""Pilot decisions with the bars fixed BEFORE running (team-approved plan, 2026-11-29). Reads results/eval_dev24.

  python train/pilots/decide.py A   -> results/pilots/A.md + decision.json; adds the B systems (adapter blend-back)
  python train/pilots/decide.py B   -> results/pilots/B.md; adds the C system (best-of-8)
  python train/pilots/decide.py C   -> results/pilots/C.md; writes the list of winners to confirm on v4b

Measures (dev24; Part 4 on hi + ta, mean of the two languages; PS on Bhojpuri):
  sim4 = Part 4 speaker similarity, pron4 = Part 4 pronunciation, nat4 = Part 4 naturalness,
  bcer = Bhojpuri Whisper CER, bsim = Bhojpuri WavLM-SV.
Bars:
  A (vs the same model's current blend 0.5): sim4 >= +0.15, pron4 >= -0.01, bcer <= +0.005, bsim >= -0.002;
    winner = the passing setting with the highest sim4 (per model: untrained / trained).
  B (beta < 1 vs beta = 1, same inference): sim4 gain >= half the training loss (untrained minus trained sim4 under
    that inference), nat4 >= -0.03; winner = the LARGEST passing beta (keeps the most of training).
  C (best-of-8 vs its own single sample = candidate 0): sim4 >= +0.10 and bcer <= -0.005.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from common import ROOT  # noqa: E402

RES = ROOT / "results" / "eval_dev24"
PIL = ROOT / "results" / "pilots"
SYS = ROOT / "train" / "pilots" / "systems_pilot.json"
DEC = PIL / "decision.json"


def meas(s):
    f = RES / f"details_{s}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    h = d[d.tgt.isin(["hi", "ta"])]
    b = d[d.tgt == "bho"]

    def m2(c):
        if c not in h or h[c].isna().all():
            return float("nan")
        return float(h.groupby("tgt")[c].mean().mean())
    return {"sim4": m2("p4_speaker_similarity"), "pron4": m2("p4_pronunciation"), "nat4": m2("p4_naturalness"),
            "bcer": float(b.cer.mean()), "bsim": float(b.sim.mean()), "cer_main": float(d.cer_main.mean())
            if "cer_main" in d else float("nan"), "n": len(d)}


def table(rows, ref):
    out = ["| system | sim4 | pron4 | nat4 | Bhojpuri CER | Bhojpuri WavLM-SV | dsim4 | dpron4 | dbcer | dbsim | pass |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, m, ok in rows:
        out.append(f"| {name} | {m['sim4']:.3f} | {m['pron4']:.3f} | {m['nat4']:.3f} | {m['bcer']:.3f} | "
                   f"{m['bsim']:.3f} | {m['sim4'] - ref['sim4']:+.3f} | {m['pron4'] - ref['pron4']:+.3f} | "
                   f"{m['bcer'] - ref['bcer']:+.4f} | {m['bsim'] - ref['bsim']:+.4f} | {ok} |")
    return out


def load():
    return json.loads(SYS.read_text()), (json.loads(DEC.read_text()) if DEC.exists() else {})


def save(cfgj, dec):
    SYS.write_text(json.dumps(cfgj, indent=2, ensure_ascii=False) + "\n")
    DEC.write_text(json.dumps(dec, indent=2) + "\n")


def stage_A():
    cfgj, dec = load()
    md = ["# Pilot A: separate guidance per reference (dev24, 480 items; predicted metrics only)", ""]
    for m, ref in (("u", "P_u_blend"), ("t", "P_t_blend")):
        r = meas(ref)
        rows, best = [], None
        for s in sorted(x for x in cfgj["systems"] if x.startswith(f"P_{m}_g_")):
            q = meas(s)
            if q is None:
                continue
            ok = (q["sim4"] - r["sim4"] >= 0.15 and q["pron4"] - r["pron4"] >= -0.01
                  and q["bcer"] - r["bcer"] <= 0.005 and q["bsim"] - r["bsim"] >= -0.002)
            rows.append((s, q, "PASS" if ok else "-"))
            if ok and (best is None or q["sim4"] > meas(best)["sim4"]):
                best = s
        zs = meas("P_zs")
        md += [f"## {'untrained' if m == 'u' else 'trained proposed'} OmniVoice (reference: current blend 0.5)", ""]
        md += table([(ref + " (reference)", r, "")] + rows + ([("P_zs (zero-shot)", zs, "")] if zs else []), r)
        md += ["", f"winner: {best or 'none passes the bar'}", ""]
        dec[f"A_{m}"] = best
    # B systems: adapter blend-back of the trained model, inference = A's trained winner or the current blend
    inf = cfgj["systems"][dec["A_t"]]["infer"] if dec.get("A_t") else {"mode": "blend", "lam": 0.5}
    base = cfgj["systems"]["P_t_blend"]
    dec["B_infer"] = inf
    dec["B_ref"] = dec.get("A_t") or "P_t_blend"
    dec["B_uref"] = dec.get("A_u") or "P_u_blend"
    if dec.get("A_t") and dec.get("A_u") is None:                 # untrained reference under the SAME inference
        twin = dec["A_t"].replace("P_t_", "P_u_")
        dec["B_uref"] = twin if twin in cfgj["systems"] else "P_u_blend"
    for b in (0.0, 0.25, 0.5, 0.75):
        cfgj["systems"][f"P_B_beta{int(b * 100):03d}"] = {
            "label": f"trained proposed OmniVoice blended back toward base, beta {b}", "ckpt": base["ckpt"],
            "pset": "ours_new_nn", "infer": inf, "lora_beta": b}
    save(cfgj, dec)
    PIL.mkdir(parents=True, exist_ok=True)
    (PIL / "A.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def stage_B():
    cfgj, dec = load()
    one, u = meas(dec["B_ref"]), meas(dec["B_uref"])
    gap = u["sim4"] - one["sim4"]
    rows, best = [], None
    for b in (0.75, 0.5, 0.25, 0.0):
        s = f"P_B_beta{int(b * 100):03d}"
        q = meas(s)
        if q is None:
            continue
        ok = gap > 0 and q["sim4"] - one["sim4"] >= 0.5 * gap and q["nat4"] - one["nat4"] >= -0.03
        rows.append((s, q, "PASS" if ok else "-"))
        if ok and best is None:
            best = s
    md = ["# Pilot B: adapter blend-back (dev24)", "",
          f"training loss to recover (untrained minus trained sim4, same inference): {gap:+.3f}; bar = half of it", ""]
    md += table([(dec["B_ref"] + " (beta 1, reference)", one, "")] + rows, one)
    # per target language (beta could be chosen per language)
    md += ["", "per target language, Part 4 speaker similarity (hi, ta) / Bhojpuri WavLM-SV + Whisper CER:", ""]
    for s in [dec["B_ref"]] + [r[0] for r in rows]:
        d = pd.read_csv(RES / f"details_{s}.csv")
        g = d.groupby("tgt").agg(p4sim=("p4_speaker_similarity", "mean"), sim=("sim", "mean"), cer=("cer", "mean"))
        md.append(f"- {s}: " + "; ".join(f"{t}: P4 sim {g.at[t, 'p4sim']:.3f} WavLM {g.at[t, 'sim']:.3f} CER "
                                       f"{g.at[t, 'cer']:.3f}" for t in g.index))
    md += ["", f"winner: {best or 'none passes the bar'}"]
    dec["B"] = best
    # C: best-of-8 on the best configuration so far (trained model)
    src = best or dec["B_ref"]
    c = dict(cfgj["systems"][src])
    c.update(label=c["label"] + ", best-of-8 (non-judge selection)", nbest=8)
    cfgj["systems"]["P_C_best8"] = c
    dec["C_src"] = src
    save(cfgj, dec)
    (PIL / "B.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def stage_C():
    cfgj, dec = load()
    one, q = meas(dec["C_src"]), meas("P_C_best8")
    if q is None:
        sys.exit("FAIL: P_C_best8 has no scores")
    ok = q["sim4"] - one["sim4"] >= 0.10 and q["bcer"] - one["bcer"] <= -0.005
    md = ["# Pilot C: best-of-8 with non-judge selection (dev24)", "",
          "Reference = the same configuration's single sample (= candidate 0).", ""]
    md += table([(dec["C_src"] + " (single sample)", one, ""), ("P_C_best8", q, "PASS" if ok else "-")], one)
    sel = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("bestofn_P_C_best8_[0-9]*.csv"))])
    md += ["", f"selector view: CER cand0 {sel.cer_cand0.mean():.3f} -> chosen {sel.cer_chosen.mean():.3f}; "
           f"CAM++ cand0 {sel.cam_cand0.mean():.3f} -> chosen {sel.cam_chosen.mean():.3f}; "
           f"chosen = candidate 0 in {(sel.chosen == 0).mean():.0%} of items"]
    dec["C"] = "P_C_best8" if ok else None
    winners = [x for x in (dec.get("A_u"), dec.get("A_t"), dec.get("B"), dec.get("C")) if x]
    dec["confirm"] = winners + (["P_u_blend", "P_t_blend"] if winners else [])
    md += ["", f"winner: {dec['C'] or 'none passes the bar'}", "", f"to confirm on v4b: {dec['confirm'] or 'nothing'}"]
    save(cfgj, dec)
    (PIL / "C.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    {"A": stage_A, "B": stage_B, "C": stage_C}[sys.argv[1]]()
