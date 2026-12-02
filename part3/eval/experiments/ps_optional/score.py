"""Scorers of the optional-directions study (CPU, on pulled runs). Rules are in README.md.

    python -m eval.experiments.ps_optional.score s1 --runs s1_member_k s1_bn s1_gu
    python -m eval.experiments.ps_optional.score w1 --runs w1_member_k w1_bn w1_gu
    python -m eval.experiments.ps_optional.score w2 --run w2_main
    python -m eval.experiments.ps_optional.score s2 --run s2_main
    python -m eval.experiments.ps_optional.score r3 --run r3_main
    python -m eval.experiments.ps_optional.score r4 --run r2_main [--agent-run r4b_main]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.experiments.ps_optional.pairs import HINDI_TYPE

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / "outputs" / "ps_optional" / "runs"
J1_CONVENTION = "r=r,h=ɦ"                                  # fixed by V1 (README)


def read_jsonl(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def boot_ci(groups, n=10000, seed=4):
    """groups: {item: [values]} -> (mean, lo, hi) of the pooled mean, items resampled."""
    keys = sorted(groups)
    if not keys:
        return None, None, None
    sums = np.array([sum(groups[k]) for k in keys], dtype=float)
    cnts = np.array([len(groups[k]) for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n, len(keys)))
    means = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1)
    return float(sums.sum() / cnts.sum()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ----------------------------------------------------------------------------------------------------------------- s1
def judges_of(cls):
    return ("J1", "J2h") if cls in HINDI_TYPE else ("J2t", "J3")


def s1_score(rec_ctc, rec_wfc, judge, own, twin, cls):
    if judge in ("J1", "J2h", "J2t"):
        if not rec_ctc or not rec_ctc.get("aligned"):
            return None
        sc = rec_ctc["scores"][judge]
        a, b = sc.get(own), sc.get(twin)
        if judge == "J1":
            pick = lambda x: x.get(J1_CONVENTION) if isinstance(x, dict) else x     # the smoke run stored one convention
            a, b = pick(a), pick(b)
    else:
        if not rec_wfc:
            return None
        sc = rec_wfc["scores"]["deva" if cls in HINDI_TYPE else "tamil"]
        a, b = sc.get(own), sc.get(twin)
    if a is None or b is None:
        return None
    return 1.0 if a > b else 0.5 if a == b else 0.0


def cmd_s1(a):
    texts = {t["tid"]: t for t in read_jsonl(HERE / "inputs" / "probe_s1_texts.jsonl")}
    pairs = read_jsonl(HERE / "inputs" / "probe_s1_pairs.jsonl")
    clip = {}                                                # (tid, voice, rep) -> (ctc, wfc, ecapa, whisper)
    for run in a.runs:
        out = RUNS / run / "out"
        reqs = read_jsonl(out / "requests.jsonl")
        ctc = {r["id"]: r for r in read_jsonl(out / "ctc.jsonl")}
        wfc = {r["id"]: r for r in read_jsonl(out / "wfc.jsonl")}
        eca = {r["id"]: r for r in read_jsonl(out / "ecapa.jsonl")}
        wh = {r["id"]: r for r in read_jsonl(out / "whisper.jsonl")}
        for r in reqs:
            clip[(r["reply"], r["voice"].rsplit("_", 1)[0], r["rep"])] = (ctc.get(r["id"]), wfc.get(r["id"]), eca.get(r["id"]), wh.get(r["id"]))
    voices = sorted({k[1] for k in clip})
    reps = sorted({k[2] for k in clip})

    def at(tid, v, rep):
        t = texts[tid]
        return clip.get((t.get("same_as") or tid, v, rep))

    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # (cls, lang, form) -> judge -> (voice|ALL) -> [(item, val)]
    missing = defaultdict(int)
    for p in pairs:
        key = (p["sub"] if p["cls"] == "LIQ" else p["cls"], p["lang"], p["form"])
        for v in voices:
            for rep in reps:
                for tid, own, twin in ((p["a_tid"], p["a"], p["b"]), (p["b_tid"], p["b"], p["a"])):
                    c = at(tid, v, rep)
                    for j in ("J1", "J2h", "J2t", "J3"):
                        val = s1_score(c[0] if c else None, c[1] if c else None, j, own, twin, p["cls"])
                        if val is None:
                            missing[(key, j)] += 1
                            continue
                        cells[key][j][v].append((p["item"], val))
                        cells[key][j]["ALL"].append((p["item"], val))
    table = []
    for key in sorted(cells):
        cls, lang, form = key
        base = cls.split(":")[0] if cls.startswith("LIQ") else cls
        designated = judges_of(base)
        row = {"cls": cls, "lang": lang, "form": form, "judges": {}}
        for j, per in cells[key].items():
            g = defaultdict(list)
            for item, val in per["ALL"]:
                g[item].append(val)
            m, lo, hi = boot_ci(g)
            row["judges"][j] = {"acc": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": len(per["ALL"]),
                                   "by_voice": {v: round(float(np.mean([x for _, x in per[v]])), 3) for v in voices if per[v]},
                                   "designated": j in designated, "missing": missing[(key, j)]}
        d = [row["judges"][j] for j in designated if j in row["judges"]]
        if len(d) < len(designated):
            verdict = "incomplete"
        elif all(x["acc"] >= 0.80 and x["lo"] >= 0.65 and min(x["by_voice"].values()) >= 0.70 for x in d):
            verdict = "controls"
        elif all(x["acc"] >= 0.65 and x["lo"] > 0.50 for x in d):
            verdict = "partly"
        else:
            verdict = "no control"
        row["verdict"] = verdict
        table.append(row)
    # cost of other-script names: ECAPA and the carrier's free transcript, per (lang, form)
    cost = defaultdict(lambda: defaultdict(list))
    for (tid, _v, _rep), (_c, _w, e, _h) in clip.items():
        t = texts[tid]
        if e:
            cost[(t["lang"], t["form"])]["ecapa"].append(e["cos_prompt"])
    costs = {f"{l}/{f}": {"ecapa": round(float(np.mean(x["ecapa"])), 4), "n": len(x["ecapa"])} for (l, f), x in sorted(cost.items())}
    out = {"runs": a.runs, "voices": voices, "reps": reps, "j1_convention": J1_CONVENTION, "table": table, "costs": costs}
    path = RUNS.parent / "s1_report.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    order = ["ASP", "ASPV", "VOI", "RET", "VLEN", "NUK", "EO", "LIQ:l-lx", "LIQ:l-zh", "LIQ:lx-zh", "RHO"]
    for lang in ("hi", "ta"):
        print(f"\n== carrier {lang}")
        for cls in order:
            rows = [r for r in table if r["lang"] == lang and r["cls"] == cls]
            if not rows:
                continue
            parts = []
            for r in rows:
                js = "/".join(f"{r['judges'][j]['acc']:.2f}" for j in judges_of(cls.split(':')[0]) if j in r["judges"])
                parts.append(f"{r['form']}:{js} {r['verdict'][:4]}")
            print(f"  {cls:10s} " + " | ".join(parts))
    print("\ncost (ECAPA to prompt):", json.dumps(costs))
    print(f"-> {path}")


# ----------------------------------------------------------------------------------------------------------------- w1
W1_ARMS = ("src", "regen", "same", "rule", "rate", "rule_neg", "wide", "ident", "learned", "learned_slot", "slot_guard")
PUNCT = str.maketrans("", "", ",.।?!;:\"'()")


def carrier_recovery(transcript, text_gold, name_word):
    from eval.experiments.written_form.keys import native_key
    heard = {native_key(w) for w in transcript.translate(PUNCT).split() if w}
    words = [w for i, w in enumerate(text_gold.translate(PUNCT).split()) if i != name_word]
    return sum(native_key(w) in heard for w in words) / max(1, len(words))


def w1_units(runs, items_file="fixword_w1.jsonl"):
    items = {it["item"]: it for it in read_jsonl(HERE / "inputs" / items_file)}
    units = defaultdict(dict)
    edits = {}
    tts = {}
    extra = {}                                       # source seams at an arm's cuts (seams_local.py, W1d; the job's
    for run in runs:                                 # src_seams stage, W6b / W7), from any of the runs
        extra.update({r["id"]: r["seams"] for r in read_jsonl(RUNS / run / "out" / "src_seams.jsonl")})
    for run in runs:
        out = RUNS / run / "out"
        req = {r["id"]: r for r in read_jsonl(out / "requests.jsonl")}
        mea = {r["id"]: r for r in read_jsonl(out / "measure.jsonl")}
        edits.update({r["id"]: r for r in read_jsonl(out / "edit.jsonl")})
        tts.update({r["id"]: r for r in read_jsonl(out / "tts.jsonl")})
        for i, r in req.items():
            if i in mea:
                row = dict(mea[i], id=i)
                if r["arm"] == "src" and not row.get("seams") and i in extra:
                    row["seams"] = extra[i]
                units[(r["item"], r["voice"])][r["arm"]] = row
    return items, units, edits, tts


def cmd_w1(a):
    items, units, edits, tts = w1_units(a.runs, a.items)
    report = {"runs": a.runs, "pairs": {}}
    for pair in ("hi-en", "ta-en"):
        rows = []
        for (item, voice), m in units.items():
            it = items[item]
            if it["pair"] != pair or "src" not in m or "regen" not in m:
                continue
            ref = m["regen"].get("gop_gold")
            if ref is None or m["src"].get("gop_gold") is None:
                continue
            row = {"item": item, "voice": voice, "kind": it["kind"], "template": it["template"], "broken": m["src"]["gop_gold"] < ref - 0.25}
            for arm in W1_ARMS:
                x = m.get(arm)
                if not x:
                    continue
                g = x.get("gop_gold")
                d = {"like_gold": None if g is None else float(g >= ref - 0.25),
                         "fc2": None if x.get("ll_gold") is None or x.get("ll_wrong") is None or x["ll_gold"] == x["ll_wrong"]
                         else float(x["ll_gold"] > x["ll_wrong"]),
                         "fc3": None if None in x["wfc"] else float(x["wfc"][0] > x["wfc"][1]),
                         "carrier": carrier_recovery(x["whisper"], it["text_gold"], it["word"]),
                         "ecapa_name": x.get("ecapa_name"), "seams": x.get("seams"), "z_peaks": x.get("z_peaks")}
                j1 = (x.get("j1") or {}).get(J1_CONVENTION)
                d["fc1"] = None if not j1 or None in j1 or j1[0] == j1[1] else float(j1[0] > j1[1])
                if arm in edits.get(x["id"], {}).get("arm", "") or x["id"] in edits:
                    e = edits[x["id"]]
                    d.update(kept=e["kept_identical"], gen_seconds=e["gen_seconds"], cut=[e["cut1_s"], e["cut2_s"]])
                elif x["id"] in tts:
                    d.update(gen_seconds=tts[x["id"]]["gen_seconds"])
                row[arm] = d
            rows.append(row)
        broken = [r for r in rows if r["broken"]]

        def rate(rs, arm, key):
            g = defaultdict(list)
            for r in rs:
                v = (r.get(arm) or {}).get(key)
                if v is not None:
                    g[r["item"]].append(v)
            m, lo, hi = boot_ci(g)
            return None if m is None else {"rate": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": sum(len(v) for v in g.values())}

        def paired(rs, arm, base, key):
            g = defaultdict(list)
            for r in rs:
                x, y = (r.get(arm) or {}).get(key), (r.get(base) or {}).get(key)
                if x is not None and y is not None:
                    g[r["item"]].append(x - y)
            m, lo, hi = boot_ci(g)
            return None if m is None else {"diff": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3)}

        arms = {arm: {k: rate(broken, arm, k) for k in ("like_gold", "fc1", "fc2", "fc3", "carrier", "ecapa_name")} for arm in W1_ARMS}
        # seams: rule (and every arm) minus src at the same cut, per cut
        seam = {}
        for arm in W1_ARMS[2:]:
            dp, dl, dz = [], [], []
            for r in broken:
                e, s0 = (r.get(arm) or {}).get("seams"), (r.get("src") or {}).get("seams")
                if not e or not s0 or len(e) != 2 or len(s0) != 2:
                    continue
                for k in range(2):
                    if e[k]["pitch"] is not None and s0[k]["pitch"] is not None:
                        dp.append(e[k]["pitch"] - s0[k]["pitch"])
                    if e[k]["loud"] is not None and s0[k]["loud"] is not None:
                        dl.append(e[k]["loud"] - s0[k]["loud"])
                    if e[k].get("spec_z") is not None and s0[k].get("spec_z") is not None:
                        dz.append(e[k]["spec_z"] - s0[k]["spec_z"])
            seam[arm] = {"pitch_median": round(float(np.median(dp)), 3) if dp else None, "n_pitch": len(dp),
                             "loud_median": round(float(np.median(dl)), 3) if dl else None,
                             "spec_z_median": round(float(np.median(dz)), 3) if dz else None}
        # the blind finder: its top peak inside the edited region (src: the same region)
        finder = {}
        for arm in W1_ARMS[2:]:
            hit_e, hit_s = [], []
            for r in broken:
                e, s0 = r.get(arm), r.get("src")
                if not e or not s0 or not e.get("cut") or not e.get("z_peaks") or not s0.get("z_peaks"):
                    continue
                lo, hi = e["cut"][0] - 0.05, e["cut"][1] + 0.05
                hit_e.append(float(lo <= e["z_peaks"][0]["t"] <= hi))
                r["rule"]["cut"] if r.get("rule", {}).get("cut") else None
                if s0.get("seams") and len(s0["seams"]) == 2:
                    slo, shi = s0["seams"][0]["t"] - 0.05, s0["seams"][1]["t"] + 0.05
                    hit_s.append(float(slo <= s0["z_peaks"][0]["t"] <= shi))
            finder[arm] = {"edited": round(float(np.mean(hit_e)), 3) if hit_e else None,
                               "source_same_region": round(float(np.mean(hit_s)), 3) if hit_s else None, "n": len(hit_e)}
        P = a.primary
        lg = arms[P]["like_gold"]
        f3r, f3g = arms[P]["fc3"], arms["regen"]["fc3"]
        car_r, car_s = arms[P]["carrier"], arms["src"]["carrier"]
        ec_r, ec_g = arms[P]["ecapa_name"], arms["regen"]["ecapa_name"]
        kept = all((r.get(arm) or {}).get("kept", True) for r in rows for arm in W1_ARMS[2:])
        verdict = {
            "w1_a": bool(lg and lg["rate"] >= 0.80 and lg["lo"] >= 0.65 and f3r and f3g and f3r["rate"] >= f3g["rate"] - 0.10),
            "w1_b": bool(kept and car_r and car_s and car_r["rate"] >= car_s["rate"] - 0.02),
            "w1_c": bool(seam[P]["pitch_median"] is not None and seam[P]["pitch_median"] <= 0.5),
            "w1_d": bool(ec_r and ec_g and ec_r["rate"] >= ec_g["rate"] - 0.02)}
        verdict["holds"] = all(verdict.values())
        kinds = {k: {arm: rate([r for r in broken if r["kind"] == k], arm, "like_gold") for arm in ("src", "rule", "same", "rule_neg", "wide", "rate", "ident")}
                 for k in sorted({r["kind"] for r in rows})}
        kinds_n = {k: {"units": sum(r["kind"] == k for r in rows), "broken": sum(r["kind"] == k and r["broken"] for r in rows)} for k in kinds}
        shapes = sorted({items[r["item"]].get("shape") for r in rows} - {None})
        shapes_n = {sh: {"units": sum(items[r["item"]].get("shape") == sh for r in rows),
                             "broken": sum(items[r["item"]].get("shape") == sh and r["broken"] for r in rows)} for sh in shapes}
        diffs = {arm: paired(broken, arm, P, "like_gold") for arm in W1_ARMS[2:] if arm != P}
        timing = {arm: round(float(np.mean([r[arm]["gen_seconds"] for r in rows if r.get(arm) and r[arm].get("gen_seconds")])), 3)
                  for arm in ("src", "regen", "rule")}
        flips = {arm: {k: rate([r for r in rows if r["kind"] == "flip"], arm, k) for k in ("fc1", "fc2", "fc3")} for arm in ("src", "regen", "rule", "rule_neg")}
        report["pairs"][pair] = {"units": len(rows), "broken": len(broken), "arms": arms, "seams": seam, "finder": finder, "verdict": verdict,
                                     "kinds": kinds, "kinds_n": kinds_n, "shapes_n": shapes_n, "diffs_vs_rule": diffs, "gen_seconds": timing, "flips_all_units": flips}
        print(f"\n== {pair}: {len(rows)} units, {len(broken)} broken; verdict {verdict}" + (f"; by shape {shapes_n}" if shapes_n else ""))
        for arm in W1_ARMS:
            x = arms[arm]
            fmt = lambda d: "-" if not d else f"{d['rate']:.2f} [{d['lo']:.2f},{d['hi']:.2f}]"
            print(f"  {arm:8s} like_gold {fmt(x['like_gold'])}  fc3 {fmt(x['fc3'])}  fc2 {fmt(x['fc2'])}  fc1 {fmt(x['fc1'])}  "
                  f"carrier {fmt(x['carrier'])}  ecapa {fmt(x['ecapa_name'])}")
        print("  seams (arm - src):", json.dumps(seam))
        print("  finder:", json.dumps(finder))
        print("  kinds:", json.dumps(kinds_n), json.dumps({k: {a_: (v or {}).get('rate') for a_, v in d.items()} for k, d in kinds.items()}))
        print("  diffs vs rule (like_gold):", json.dumps(diffs))
        print("  gen seconds:", json.dumps(timing))
    path = RUNS.parent / a.report
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {path}")


# ----------------------------------------------------------------------------------------------------------------- s2
def cmd_s2(a):
    out = RUNS / a.run / "out"
    texts = {t["tid"]: t for t in read_jsonl(HERE / "inputs" / "probe_s2_texts.jsonl")}
    pairs = read_jsonl(HERE / "inputs" / "probe_s2_pairs.jsonl")
    reqs = read_jsonl(out / "requests.jsonl")
    ctc = {r["id"]: r for r in read_jsonl(out / "ctc.jsonl")}
    wfc = {r["id"]: r for r in read_jsonl(out / "wfc.jsonl")}
    eca = {r["id"]: r for r in read_jsonl(out / "ecapa.jsonl")}
    wh = {r["id"]: r for r in read_jsonl(out / "whisper.jsonl")}
    clips = defaultdict(list)                                 # tid -> [(voice, ctc, wfc)]
    for r in reqs:
        clips[r["reply"]].append((r["voice"], ctc.get(r["id"]), wfc.get(r["id"]), eca.get(r["id"]), wh.get(r["id"])))
    judges = {"ASP": ("J1", "J2h"), "VOI": ("J1", "J2h"), "ZH": ("J2t", "J3")}
    per = defaultdict(lambda: defaultdict(list))              # (lang, form, cls, judge) -> item -> [val]
    for p in pairs:
        cls = p["cls"]
        for _voice, c, w, _e, _h in clips[p["a_tid"]]:
            for j in judges[cls]:
                jj = "J3" if j == "J3" else j
                v = s1_score(c, w, jj, p["a"], p["b"], "ZH" if cls == "ZH" else "ASP")
                if v is not None:
                    per[(p["lang"], p["form"], cls, j)][p["item"]].append(v)
    res = {}
    for key, g in sorted(per.items()):
        m, lo, hi = boot_ci(g)
        res["/".join(key)] = {"acc": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3), "names": len(g)}

    def diff(lang, f1, f0, cls, j):
        g1, g0 = per[(lang, f1, cls, j)], per[(lang, f0, cls, j)]
        g = {i: [np.mean(g1[i]) - np.mean(g0[i])] for i in g1 if i in g0}
        m, lo, hi = boot_ci(g)
        return {"diff": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3), "names": len(g)}

    d_ta = {j: diff("ta", "D", "T1", "VOI", j) for j in ("J1", "J2h")}
    d_ta_asp = {j: diff("ta", "D", "T1", "ASP", j) for j in ("J1", "J2h")}
    d_ta_lat = {j: diff("ta", "L0", "T1", "VOI", j) for j in ("J1", "J2h")}
    d_hi = {j: diff("hi", "L0", "Dl", "ZH", j) for j in ("J2t", "J3")}
    d_hi_t1 = {j: diff("hi", "T1", "Dl", "ZH", j) for j in ("J2t", "J3")}
    verdict = {"s2_a": all(x["diff"] >= 0.15 and x["lo"] > 0 for x in d_ta.values()),
                   "s2_b": all(x["diff"] >= 0.15 and x["lo"] > 0 for x in d_hi.values())}
    cost = defaultdict(list)
    for tid, cl in clips.items():
        t = texts[tid]
        for _voice, _c, _w, e, _h in cl:
            if e:
                cost[f"{t['lang']}/{t['form']}"].append(e["cos_prompt"])
    report = {"run": a.run, "accuracy": res, "ta_D_minus_T1_VOI": d_ta, "ta_D_minus_T1_ASP": d_ta_asp, "ta_L0_minus_T1_VOI": d_ta_lat,
                  "hi_L0_minus_Dl_ZH": d_hi, "hi_T1_minus_Dl_ZH": d_hi_t1, "verdict": verdict,
                  "ecapa": {k: round(float(np.mean(v)), 4) for k, v in sorted(cost.items())}}
    (RUNS.parent / "s2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


# ----------------------------------------------------------------------------------------------------------------- r3
def cmd_r3(a):
    out = RUNS / a.run / "out"
    sc = json.loads((out / "score.json").read_text(encoding="utf-8"))
    ag, he = sc["agent"], sc["heldout"]

    def chrf_diff(x, y):
        g = {i: [u - v] for i, (u, v) in enumerate(zip(he[x]["chrf_items"], he[y]["chrf_items"]))}
        m, lo, hi = boot_ci(g)
        return {"diff": round(m, 2), "lo": round(lo, 2), "hi": round(hi, 2)}

    lo = ag.get("lora", {})
    verdict = {"facts": lo.get("facts_kept", 0) >= 0.98, "polite": lo.get("impolite", 1) == 0,
                   "register": lo.get("p_spoken", 0) >= ag["identity"]["p_spoken"] + 0.30 and lo.get("p_spoken", 0) >= ag.get("prompted", {}).get("p_spoken", 0) - 0.05,
                   "closer_to_speech": None}
    d_id = chrf_diff("lora", "identity") if "lora" in he else None
    d_pr = chrf_diff("lora", "prompted") if "lora" in he and "prompted" in he else None
    verdict["closer_to_speech"] = bool(d_id and d_id["lo"] > 0 and d_pr and d_pr["diff"] >= -2)
    verdict["passes"] = all(verdict.values())
    rep = {"agent": {k: {kk: vv for kk, vv in v.items()} for k, v in ag.items()},
               "heldout": {k: {kk: vv for kk, vv in v.items() if kk != "chrf_items"} for k, v in he.items()},
               "chrf_lora_minus_identity": d_id, "chrf_lora_minus_prompted": d_pr, "verdict": verdict}
    (RUNS.parent / "r3_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


# ----------------------------------------------------------------------------------------------------------------- r4
DELIVERY = ("artic_rate", "pause_rate", "pause_mean", "f0_sd", "f0_range", "f0_slope", "level_sd")


def r4_table(reqs, meas, group_key, a_val, b_val, key_of_pair):
    """Paired a - b per group (e.g. per voice): P(extempore) by both probes, delivery features, word recovery."""
    by = defaultdict(dict)
    for r in reqs:
        m = meas.get(r["id"])
        if m:
            by[(r[group_key], key_of_pair(r))][r["_cond"]] = m
    out = {}
    groups = sorted({g for g, _ in by})
    for g in groups + ["ALL"]:
        res = {}
        for f in ("p_ext_delivery", "p_ext_wavlm", "rec_whisper", "rec_mms") + DELIVERY:
            d = defaultdict(list)
            for (gg, k), conds in by.items():
                if (g != "ALL" and gg != g) or a_val not in conds or b_val not in conds:
                    continue
                x, y = conds[a_val], conds[b_val]
                xv = x.get(f) if f.startswith(("p_", "rec_")) else (x.get("delivery") or {}).get(f)
                yv = y.get(f) if f.startswith(("p_", "rec_")) else (y.get("delivery") or {}).get(f)
                if xv is not None and yv is not None:
                    d[k].append(xv - yv)
            m, lo, hi = boot_ci(d)
            res[f] = None if m is None else {"diff": round(m, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": len(d)}
        out[g] = res
    return out


def cmd_r4(a):
    out = RUNS / a.run / "out"
    reqs = read_jsonl(out / "requests.jsonl")
    meas = {r["id"]: r for r in read_jsonl(out / "measure.jsonl")}
    prompts = json.loads((out / "prompts.json").read_text(encoding="utf-8"))
    probe = json.loads((out / "probe.json").read_text(encoding="utf-8"))
    for r in reqs:
        r["_cond"] = r["register"]
        r["style"] = prompts.get(r["voice"], {}).get("style", "part2")
    by_voice = r4_table(reqs, meas, "voice", "spoken", "formal", lambda r: r["pid"])
    by_style = r4_table(reqs, meas, "style", "spoken", "formal", lambda r: r["pid"])
    # prompt style effect: Extempore - Read prompt of the same speaker, same text and register
    for r in reqs:
        r["_cond"] = prompts.get(r["voice"], {}).get("style")
        r["spk"] = prompts.get(r["voice"], {}).get("speaker", "part2")
    style_eff = r4_table([r for r in reqs if r["_cond"]], meas, "register", "Extempore", "Read", lambda r: (r["pid"], r["spk"]))
    p2 = by_voice.get("member_k_pvcmix_ta", {}).get("p_ext_delivery")
    verdict = {"r4a_1": bool(p2 and p2["lo"] > 0 and all((by_style.get(st, {}).get("p_ext_delivery") or {}).get("lo", -1) > 0
                                                            for st in ("Read", "Extempore"))
                               and len({np.sign(by_style[st]["p_ext_delivery"]["diff"]) for st in ("Read", "Extempore")}) == 1),
                   "r4a_3": all((by_style["ALL"].get(f) or {}).get("diff", -1) >= -0.03 for f in ("rec_whisper", "rec_mms"))}
    rep = {"probe": probe, "spoken_minus_formal_by_voice": by_voice, "spoken_minus_formal_by_style": by_style,
               "extempore_minus_read_prompt": style_eff, "verdict": verdict}
    if a.agent_run:
        aout = RUNS / a.agent_run / "out"
        areqs = read_jsonl(aout / "agent_requests.jsonl")
        ameas = {r["id"]: r for r in read_jsonl(aout / "agent_measure.jsonl")}
        for r in areqs:
            r["_cond"] = r["system"]
        rep["r4b_lora_minus_identity"] = r4_table(areqs, ameas, "voice", "lora", "identity", lambda r: r["mid"])
        rep["r4b_prompted_minus_identity"] = r4_table(areqs, ameas, "voice", "prompted", "identity", lambda r: r["mid"])
        rep["r4b_fallback"] = round(float(np.mean([r["fallback"] for r in areqs if r["system"] == "lora"])), 4)
        l = rep["r4b_lora_minus_identity"]
        rep["verdict"]["r4b_1"] = bool((l.get("member_k_pvcmix_ta", {}).get("p_ext_delivery") or {}).get("lo", -1) > 0
                                       and (l["ALL"].get("p_ext_delivery") or {}).get("lo", -1) > 0)
        rep["verdict"]["r4b_2"] = all((l["ALL"].get(f) or {}).get("diff", -1) >= -0.03 for f in ("rec_whisper", "rec_mms"))
    (RUNS.parent / "r4_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"probe": {k: v for k, v in probe.items() if k.startswith("auc")}, "verdict": rep["verdict"],
                          "p2": by_voice.get("member_k_pvcmix_ta", {}).get("p_ext_delivery"),
                          "by_style": {k: v.get("p_ext_delivery") for k, v in by_style.items()},
                          "style_effect": {k: v.get("p_ext_delivery") for k, v in style_eff.items()}}, indent=1))


# ----------------------------------------------------------------------------------------------------------------- w5
W5_JUDGES = {"VOI": ("j1", "j2h"), "ASP": ("j1", "j2h"), "ZH": ("j2t", "j3")}


def cmd_w5(a):
    """W5 (Tamil replies, voicing primary) and W5b (``--items fixsound_w5b.jsonl --primary ZH``: Hindi replies, ழ)."""
    items = {it["item"]: it for it in read_jsonl(HERE / "inputs" / a.items)}
    classes = sorted({t["cls"] for it in items.values() for t in it["twins"]})
    units = defaultdict(dict)
    edits = {}
    for run in a.runs:
        out = RUNS / run / "out"
        req = {r["id"]: r for r in read_jsonl(out / "requests.jsonl")}
        edits.update({r["id"]: r for r in read_jsonl(out / "edit.jsonl")})
        for m in read_jsonl(out / "measure.jsonl"):
            r = req[m["id"]]
            units[(r["item"], r["voice"])][r["arm"]] = m
    rep = {}
    src_form = lambda it: it.get("src_form", "T1")
    for group, keep in (("corrected", lambda it: it["gold_form"] != src_form(it)), ("identity_controls", lambda it: it["gold_form"] == src_form(it))):
        acc = {}
        for arm in ("src", "regen", "learned_slot"):
            for cls in classes:
                for j in W5_JUDGES[cls]:
                    g = defaultdict(list)
                    for (item, _voice), m in units.items():
                        if not keep(items[item]) or arm not in m:
                            continue
                        for t in m[arm].get("judges") or []:
                            if t["cls"] == cls and None not in t[j]:
                                g[item].append(1.0 if t[j][0] > t[j][1] else 0.5 if t[j][0] == t[j][1] else 0.0)
                    mm, lo, hi = boot_ci(g)
                    acc[f"{arm}/{cls}/{j}"] = None if mm is None else {"acc": round(mm, 3), "lo": round(lo, 3), "hi": round(hi, 3), "names": len(g)}

        def diff(x, y, cls, j):
            g = defaultdict(list)
            for (item, _voice), m in units.items():
                if not keep(items[item]) or x not in m or y not in m:  # noqa: B023 - closure left as written (frozen study)
                    continue
                def a_(arm):
                    v = [1.0 if t[j][0] > t[j][1] else 0.0 for t in m[arm].get("judges") or [] if t["cls"] == cls and None not in t[j]]  # noqa: B023 - closure left as written (frozen study)
                    return np.mean(v) if v else None
                u, w = a_(x), a_(y)
                if u is not None and w is not None:
                    g[item].append(u - w)
            mm, lo, hi = boot_ci(g)
            return None if mm is None else {"diff": round(mm, 3), "lo": round(lo, 3), "hi": round(hi, 3)}

        d = {f"{x}-{y}/{cls}/{j}": diff(x, y, cls, j) for x, y in (("learned_slot", "src"), ("learned_slot", "regen"), ("regen", "src"))
             for cls in classes for j in W5_JUDGES[cls]}
        car = {}
        from eval.experiments.written_form.keys import native_key
        for arm in ("src", "regen", "learned_slot"):
            vals, ec, dp = [], [], []
            for (item, _voice), m in units.items():
                it = items[item]
                if not keep(it) or arm not in m:
                    continue
                heard = {native_key(w) for w in m[arm]["whisper"].translate(PUNCT).split() if w}
                words = [w for i, w in enumerate(it["text_gold"].translate(PUNCT).split()) if i != it["word"]]
                vals.append(sum(native_key(w) in heard for w in words) / max(1, len(words)))
                if m[arm].get("ecapa_name") is not None:
                    ec.append(m[arm]["ecapa_name"])
                if arm == "learned_slot" and m.get("src", {}).get("seams") and m[arm].get("seams"):
                    for e, o in zip(m[arm]["seams"], m["src"]["seams"]):
                        if e["pitch"] is not None and o["pitch"] is not None:
                            dp.append(e["pitch"] - o["pitch"])
            car[arm] = {"carrier": round(float(np.mean(vals)), 4) if vals else None, "ecapa_name": round(float(np.mean(ec)), 4) if ec else None,
                            "seam_pitch_median": round(float(np.median(dp)), 3) if dp else None}
        kept = all(e.get("kept_identical", True) for e in edits.values())
        v = None
        if group == "corrected":
            P = a.primary
            ok_a = all((d[f"learned_slot-src/{P}/{j}"] or {}).get("diff", -1) >= 0.15 and (d[f"learned_slot-src/{P}/{j}"] or {}).get("lo", -1) > 0
                       and (d[f"learned_slot-regen/{P}/{j}"] or {}).get("diff", -1) >= -0.10 for j in W5_JUDGES[P])
            v = {"w5_a": ok_a, "w5_b": bool(kept and car["learned_slot"]["carrier"] >= car["src"]["carrier"] - 0.02),
                     "w5_c": bool(car["learned_slot"]["seam_pitch_median"] is not None and car["learned_slot"]["seam_pitch_median"] <= 0.5),
                     "w5_d": bool(car["learned_slot"]["ecapa_name"] >= car["regen"]["ecapa_name"] - 0.02)}
            v["holds"] = all(v.values())
        rep[group] = {"accuracy": acc, "diffs": d, "other": car, "verdict": v}
        print(f"== {group}: verdict {v}")
        for k, x in acc.items():
            print("  ", k, x)
        for k, x in d.items():
            print("  ", k, x)
        print("  ", car)
    (RUNS.parent / a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------- w2
W2_ARMS = ("orig", "codec", "noref", "noref_learned", "noref_slot", "noref_rate", "noref_guard", "ref", "noref_full", "tts")
W2_EDITS = ("noref", "noref_learned", "noref_slot", "noref_rate", "noref_guard", "ref", "noref_full")


def cmd_w2(a):
    out = RUNS / a.run / "out"
    items = {r["item"]: r for r in read_jsonl(out / "items.jsonl")}
    eds = {r["id"]: r for r in read_jsonl(out / "edit.jsonl")}
    units = defaultdict(dict)
    for r in read_jsonl(out / "measure.jsonl"):
        units[r["item"]][r["arm"]] = dict(r, edit=eds.get(r["id"], {}))
    report = {"run": a.run, "langs": {}}
    for lang in ("hi", "ta"):
        us = {i: m for i, m in units.items() if items[i]["lang"] == lang and a.primary in m and "orig" in m}

        def rate(arm, f):
            g = defaultdict(list)
            for i, m in us.items():  # noqa: B023 - closure left as written (frozen study)
                x = m.get(arm)
                v = f(x) if x else None
                if v is not None:
                    g[i].append(float(v))
            mm, lo, hi = boot_ci(g)
            return None if mm is None else {"rate": round(mm, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": len(g)}

        fc3 = lambda x: None if None in x["wfc"] else x["wfc"][0] > x["wfc"][1]
        fc2 = lambda x: None if x.get("ll_new") is None or x.get("ll_old") is None else x["ll_new"] > x["ll_old"]
        arms = {arm: {"fc3": rate(arm, fc3), "fc2": rate(arm, fc2), "new_heard": rate(arm, lambda x: x.get("new_heard")),
                          "carrier": rate(arm, lambda x: x.get("carrier")), "sv_region": rate(arm, lambda x: x.get("sv_region")),
                          "sv_clip": rate(arm, lambda x: x.get("sv_clip")), "ecapa_region": rate(arm, lambda x: x.get("ecapa_region"))}
                for arm in W2_ARMS}
        seam = {}
        for arm in W2_EDITS:
            dp, dl, dz = [], [], []
            for m in us.values():
                x = m.get(arm)
                if not x or not x.get("seams") or not x.get("seams_orig"):
                    continue
                for e, o in zip(x["seams"], x["seams_orig"]):
                    if e["pitch"] is not None and o["pitch"] is not None:
                        dp.append(e["pitch"] - o["pitch"])
                    if e["loud"] is not None and o["loud"] is not None:
                        dl.append(e["loud"] - o["loud"])
                    if e["spec_z"] is not None and o["spec_z"] is not None:
                        dz.append(e["spec_z"] - o["spec_z"])
            seam[arm] = {"pitch_median": round(float(np.median(dp)), 3) if dp else None, "n": len(dp),
                             "loud_median": round(float(np.median(dl)), 3) if dl else None,
                             "spec_z_median": round(float(np.median(dz)), 3) if dz else None}
        finder = {}
        for arm in W2_EDITS:
            hit, base, cod = [], [], []
            for m in us.values():
                x = m.get(arm)
                if not x or not x["edit"].get("cut1_s") or not x.get("z_peaks"):
                    continue
                lo, hi = x["edit"]["cut1_s"] - 0.05, x["edit"]["cut2_s"] + 0.05
                hit.append(float(lo <= x["z_peaks"][0]["t"] <= hi))
                o = m.get("orig")
                if o and o.get("z_peaks"):
                    lo2, hi2 = x["edit"]["cut1_s"] - 0.05, x["edit"]["src_cut2_s"] + 0.05
                    base.append(float(lo2 <= o["z_peaks"][0]["t"] <= hi2))
                c = m.get("codec")
                if c and c.get("z_peaks"):
                    cod.append(float(lo2 <= c["z_peaks"][0]["t"] <= hi2))
            finder[arm] = {"edited": round(float(np.mean(hit)), 3) if hit else None, "original": round(float(np.mean(base)), 3) if base else None,
                               "codec": round(float(np.mean(cod)), 3) if cod else None, "n": len(hit)}
        kept = all(m[arm]["edit"].get("kept_identical", True) for m in us.values() for arm in W2_EDITS if arm in m and arm != "noref_full")
        P = a.primary
        r_ = arms[P]
        verdict = {
            "w2_a": bool(r_["fc3"] and r_["fc3"]["rate"] >= 0.80 and r_["fc3"]["lo"] >= 0.65 and arms["tts"]["new_heard"]
                      and r_["new_heard"]["rate"] >= arms["tts"]["new_heard"]["rate"] - 0.10),
            "w2_b": bool(kept and r_["carrier"] and arms["orig"]["carrier"] and r_["carrier"]["rate"] >= arms["orig"]["carrier"]["rate"] - 0.02),
            "w2_c": bool(seam[P]["pitch_median"] is not None and seam[P]["pitch_median"] <= 0.5),
            "w2_d": bool(r_["sv_region"] and arms["codec"]["sv_region"] and r_["sv_region"]["rate"] >= arms["codec"]["sv_region"]["rate"] - 0.02)}
        verdict["holds"] = all(verdict.values())
        report["langs"][lang] = {"items": len(us), "arms": arms, "seams": seam, "finder": finder, "verdict": verdict}
        print(f"\n== {lang}: {len(us)} items; verdict {verdict}")
        fmt = lambda d: "-" if not d else f"{d['rate']:.3f} [{d['lo']:.3f},{d['hi']:.3f}]"
        for arm in W2_ARMS:
            x = arms[arm]
            print(f"  {arm:13s} fc3 {fmt(x['fc3'])} fc2 {fmt(x['fc2'])} heard {fmt(x['new_heard'])} carrier {fmt(x['carrier'])} "
                  f"sv_region {fmt(x['sv_region'])} sv_clip {fmt(x['sv_clip'])}")
        print("  seams (arm - original):", json.dumps(seam))
        print("  finder:", json.dumps(finder))
    path = RUNS.parent / a.report
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {path}")

# ----------------------------------------------------------------------------------------------------------------- w6
W6_BASES = ("paste", "paste_wide")
W6_MARGINS = {"like_gold": -0.10, "fc3": -0.10, "carrier": -0.02, "ecapa_name": -0.02}


def cmd_w6(a):
    """W6 (README): the grid infill (`learned_slot`) against the naive splice from `regen` (`paste`, `paste_wide`), over
    W1d's broken units. Runs: the W1d runs (src, regen, learned_slot, the source seams) and the W6 runs (the pastes)."""
    items, units, edits, _ = w1_units(a.runs, a.items)
    report = {"runs": a.runs, "pairs": {}}
    for pair in ("hi-en", "ta-en"):
        rows = []
        for (item, voice), m in units.items():
            it = items[item]
            if it["pair"] != pair or "src" not in m or "regen" not in m:
                continue
            ref, g0 = m["regen"].get("gop_gold"), m["src"].get("gop_gold")
            if ref is None or g0 is None or g0 >= ref - 0.25:          # W1's "broken"
                continue
            row = {"item": item, "voice": voice}
            for arm in ("src", "regen", "learned_slot") + W6_BASES:
                x = m.get(arm)
                if not x:
                    continue
                g = x.get("gop_gold")
                d = {"like_gold": None if g is None else float(g >= ref - 0.25),
                         "fc3": None if None in x["wfc"] else float(x["wfc"][0] > x["wfc"][1]),
                         "carrier": carrier_recovery(x["whisper"], it["text_gold"], it["word"]), "ecapa_name": x.get("ecapa_name")}
                # seams: the arm's jumps at its two cuts minus the source's at the same two places
                s_arm = x.get("seams")
                s_src = m["src"].get("seams") if arm == "learned_slot" else edits.get(x["id"], {}).get("src_seams") if arm in W6_BASES else None
                if s_arm and s_src and len(s_arm) == 2 and len(s_src) == 2:
                    for k in ("pitch", "loud", "spec_z"):
                        v = [e[k] - s0[k] for e, s0 in zip(s_arm, s_src) if e.get(k) is not None and s0.get(k) is not None]
                        d[f"seam_{k}"] = float(np.mean(v)) if v else None
                        d[f"seam_{k}_cuts"] = v
                if arm in W6_BASES or arm == "learned_slot":
                    d["kept"] = edits.get(x["id"], {}).get("kept_identical")
                row[arm] = d
            rows.append(row)

        def rate(arm, key):
            g = defaultdict(list)
            for r in rows:  # noqa: B023 - closure left as written (frozen study)
                v = (r.get(arm) or {}).get(key)
                if v is not None:
                    g[r["item"]].append(v)
            m_, lo, hi = boot_ci(g)
            return None if m_ is None else {"rate": round(m_, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": sum(len(v) for v in g.values())}

        def paired(x, y, key):
            g = defaultdict(list)
            for r in rows:  # noqa: B023 - closure left as written (frozen study)
                u, v = (r.get(x) or {}).get(key), (r.get(y) or {}).get(key)
                if u is not None and v is not None:
                    g[r["item"]].append(u - v)
            m_, lo, hi = boot_ci(g)
            return None if m_ is None else {"diff": round(m_, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": sum(len(v) for v in g.values())}

        def beats(x, y):
            dd = {k: paired(x, y, k) for k in ("like_gold", "fc3", "carrier", "ecapa_name", "seam_pitch", "seam_loud", "seam_spec_z")}
            better = any(dd[k] and dd[k]["lo"] > 0 for k in ("like_gold", "fc3")) or bool(dd["seam_pitch"] and dd["seam_pitch"]["hi"] < 0)
            worse = [k for k, mg in W6_MARGINS.items() if dd[k] and dd[k]["diff"] < mg]
            if dd["seam_pitch"] and dd["seam_pitch"]["diff"] > 0.5:
                worse.append("seam_pitch")
            return bool(better and not worse), dd, worse

        arms = {arm: {k: rate(arm, k) for k in ("like_gold", "fc3", "carrier", "ecapa_name", "seam_pitch", "seam_loud", "seam_spec_z")}
                for arm in ("src", "regen", "learned_slot") + W6_BASES}
        verdicts = {}
        for B in W6_BASES:
            inf, dd, worse_inf = beats("learned_slot", B)
            spl, _, worse_spl = beats(B, "learned_slot")
            cuts = [v for r in rows for v in ((r.get(B) or {}).get("seam_pitch_cuts") or [])]
            lg, f3, f3g = arms[B]["like_gold"], arms[B]["fc3"], arms["regen"]["fc3"]
            car, car_s, ec, ec_g = arms[B]["carrier"], arms["src"]["carrier"], arms[B]["ecapa_name"], arms["regen"]["ecapa_name"]
            own = {"a": bool(lg and lg["rate"] >= 0.80 and lg["lo"] >= 0.65 and f3 and f3g and f3["rate"] >= f3g["rate"] - 0.10),
                       "b": bool(all((r.get(B) or {}).get("kept", True) for r in rows) and car and car_s and car["rate"] >= car_s["rate"] - 0.02),
                       "c": bool(cuts and float(np.median(cuts)) <= 0.5),
                       "d": bool(ec and ec_g and ec["rate"] >= ec_g["rate"] - 0.02)}
            step = paired(B, "learned_slot", "seam_loud")         # W6b-2: B's level step above the infill's
            spec = paired(B, "learned_slot", "seam_spec_z")
            verdicts[B] = {"outcome": "infill beats it" if inf else "it beats the infill" if spl else "as good",
                               "infill_minus_B": dd, "infill_worse_on": worse_inf, "B_worse_on": worse_spl,
                               "B_w1d": own, "B_seam_pitch_median_cut": round(float(np.median(cuts)), 3) if cuts else None,
                               "level_step_B_minus_infill": step, "level_step_above": bool(step and step["lo"] > 0),
                               "spectral_B_minus_infill": spec}
        earns = all(v["outcome"] == "infill beats it" for v in verdicts.values())
        report["pairs"][pair] = {"broken": len(rows), "arms": arms, "verdicts": verdicts, "infill_earns_its_place": earns}
        print(f"\n== {pair}: {len(rows)} broken units; infill earns its place: {earns}")
        fmt = lambda d: "-" if not d else f"{d['rate']:.3f} [{d['lo']:.3f},{d['hi']:.3f}] n={d['n']}"
        for arm, x in arms.items():
            print(f"  {arm:12s} " + "  ".join(f"{k} {fmt(v)}" for k, v in x.items()))
        for B, v in verdicts.items():
            print(f"  vs {B}: {v['outcome']}; infill worse on {v['infill_worse_on']}; {B} worse on {v['B_worse_on']}; {B} own W1d {v['B_w1d']} "
                  f"(median cut pitch excess {v['B_seam_pitch_median_cut']}); level step {B} - infill {v['level_step_B_minus_infill']} "
                  f"above: {v['level_step_above']}; spectral {v['spectral_B_minus_infill']}")
            for k, d in v["infill_minus_B"].items():
                if d:
                    print(f"      infill - {B} {k}: {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] n={d['n']}")
    path = RUNS.parent / a.report
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {path}")


# ----------------------------------------------------------------------------------------------------------------- r6
def cmd_r6(a):
    """R6 (README): the judge's controls first (is each question valid), then the two systems."""
    rows = read_jsonl(RUNS / a.run / "out" / "judged.jsonl")
    kinds = defaultdict(list)
    for r in rows:
        kinds[r["kind"]].append(r)
    share = lambda rs, key, val: round(float(np.mean([(r["parsed"] or {}).get(key) == val for r in rs])), 3) if rs else None
    ctrl = {"identity_same": share(kinds["identity"], "same_meaning", "yes"), "identity_nodetail": share(kinds["identity"], "detail_changed", "no"),
                "identity_samepolite": share(kinds["identity"], "politeness", "same"), "digit_detail": share(kinds["digit"], "detail_changed", "yes"),
                "unrelated_notsame": share(kinds["unrelated"], "same_meaning", "no"), "impolite_less": share(kinds["impolite"], "politeness", "less")}
    valid = {"meaning": ctrl["identity_same"] >= 0.90 and ctrl["unrelated_notsame"] >= 0.95,
                 "detail": ctrl["identity_nodetail"] >= 0.90 and ctrl["digit_detail"] >= 0.80,
                 "politeness": ctrl["identity_samepolite"] >= 0.90 and ctrl["impolite_less"] >= 0.70}
    unparsed = {k: sum(r["parsed"] is None for r in v) for k, v in kinds.items()}

    def rate(sysname, key, val):
        g = defaultdict(list)
        for r in kinds[sysname]:
            v = (r["parsed"] or {}).get(key)
            if v is not None:
                g[r["id"]].append(float(v == val))
        m, lo, hi = boot_ci(g)
        return None if m is None else {"rate": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": sum(len(x) for x in g.values())}

    def paired(key, val):
        by = defaultdict(dict)
        for sysname in ("lora", "prompted"):
            for r in kinds[sysname]:
                v = (r["parsed"] or {}).get(key)
                if v is not None:
                    by[r["id"]][sysname] = float(v == val)
        g = {i: [d["lora"] - d["prompted"]] for i, d in by.items() if len(d) == 2}
        m, lo, hi = boot_ci(g)
        return None if m is None else {"diff": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": len(g)}

    sysr = {s: {"same_meaning": rate(s, "same_meaning", "yes"), "detail_changed": rate(s, "detail_changed", "yes"),
                    "less_polite": rate(s, "politeness", "less")} for s in ("lora", "prompted")}
    diffs = {"same_meaning": paired("same_meaning", "yes"), "detail_changed": paired("detail_changed", "yes"), "less_polite": paired("politeness", "less")}
    L = sysr["lora"]
    verdict = {
        "r6_a": None if not valid["meaning"] else bool(L["same_meaning"]["rate"] >= 0.85 and diffs["same_meaning"]["diff"] >= -0.05),
        "r6_b": None if not valid["detail"] else bool(diffs["detail_changed"]["hi"] < 0.05),
        "r6_c": None if not valid["politeness"] else bool(L["less_polite"]["rate"] <= 0.05)}
    # the judge's detail answer against the automatic verbatim check (fact_runs)
    from eval.experiments.ps_optional.rewriter_job import fact_runs
    agree = {}
    for sysname in ("lora", "prompted"):
        pairs_ = [((r["parsed"] or {}).get("detail_changed"), set(fact_runs(r["a"])) <= set(fact_runs(r["b"]))) for r in kinds[sysname]]
        pairs_ = [(d, k) for d, k in pairs_ if d is not None]
        agree[sysname] = {"judge_changed_when_runs_lost": round(float(np.mean([d == "yes" for d, k in pairs_ if not k])), 3) if any(not k for _, k in pairs_) else None,
                              "judge_changed_when_runs_kept": round(float(np.mean([d == "yes" for d, k in pairs_ if k])), 3) if any(k for _, k in pairs_) else None}
    report = {"run": a.run, "controls": ctrl, "valid": valid, "unparsed": unparsed, "systems": sysr, "lora_minus_prompted": diffs, "verdict": verdict, "fact_runs_agreement": agree}
    (RUNS.parent / "r6_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


# ----------------------------------------------------------------------------------------------------------------- t1
def cmd_t1(a):
    """T1 (README): the shipped tool (`tool`, from the T1 runs) against the job's `learned_slot` (the W1d runs) on W1d's
    broken units, paired by unit."""
    items, units, edits, _ = w1_units(a.runs, a.items)
    report = {"runs": a.runs, "pairs": {}}
    for pair in ("hi-en", "ta-en"):
        rows, tried, failed = [], 0, 0
        for (item, voice), m in units.items():
            it = items[item]
            if it["pair"] != pair or "src" not in m or "regen" not in m or "learned_slot" not in m:
                continue
            ref, g0 = m["regen"].get("gop_gold"), m["src"].get("gop_gold")
            if ref is None or g0 is None or g0 >= ref - 0.25:
                continue
            tid = next((e["id"] for e in edits.values() if e["arm"] == "tool" and e["item"] == item and e["voice"] == voice), None)
            if tid is None:
                continue
            tried += 1
            if edits[tid].get("error") or "tool" not in m:
                failed += 1
                continue
            row = {"item": item}
            for arm in ("learned_slot", "tool"):
                x = m[arm]
                g = x.get("gop_gold")
                pj = [z["pitch"] for z in (x.get("seams") or []) if z.get("pitch") is not None]
                row[arm] = {"like_gold": None if g is None else float(g >= ref - 0.25),
                                "fc3": None if None in x["wfc"] else float(x["wfc"][0] > x["wfc"][1]),
                                "carrier": carrier_recovery(x["whisper"], it["text_gold"], it["word"]), "ecapa_name": x.get("ecapa_name"),
                                "pitch_jump": float(np.mean(pj)) if pj else None, "kept": edits[x["id"]].get("kept_identical")}
            rows.append(row)

        def paired(key):
            g = defaultdict(list)
            for r in rows:  # noqa: B023 - closure left as written (frozen study)
                u, v = r["tool"].get(key), r["learned_slot"].get(key)
                if u is not None and v is not None:
                    g[r["item"]].append(u - v)
            m_, lo, hi = boot_ci(g)
            return None if m_ is None else {"diff": round(m_, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": sum(len(x) for x in g.values())}

        def rate(arm, key):
            g = defaultdict(list)
            for r in rows:  # noqa: B023 - closure left as written (frozen study)
                v = r[arm].get(key)
                if v is not None:
                    g[r["item"]].append(v)
            m_, lo, hi = boot_ci(g)
            return None if m_ is None else {"rate": round(m_, 3), "lo": round(lo, 3), "hi": round(hi, 3)}

        d = {k: paired(k) for k in ("like_gold", "fc3", "carrier", "ecapa_name", "pitch_jump")}
        pj = [r["tool"]["pitch_jump"] - r["learned_slot"]["pitch_jump"] for r in rows
              if r["tool"]["pitch_jump"] is not None and r["learned_slot"]["pitch_jump"] is not None]
        verdict = {"aligned": bool(tried and 1 - failed / tried >= 0.95),
                       "t1_a": bool(d["like_gold"] and d["like_gold"]["diff"] >= -0.05 and d["like_gold"]["lo"] > -0.12),
                       "t1_b": bool(all(r["tool"]["kept"] for r in rows) and d["carrier"] and d["carrier"]["diff"] >= -0.02),
                       "t1_c": bool(pj and float(np.median(pj)) <= 0.3),
                       "t1_d": bool(d["ecapa_name"] and d["ecapa_name"]["diff"] >= -0.02)}
        verdict["reproduces"] = all(verdict.values())
        report["pairs"][pair] = {"broken": len(rows), "tried": tried, "not_aligned": failed, "tool": {k: rate("tool", k) for k in ("like_gold", "fc3")},
                                     "job": {k: rate("learned_slot", k) for k in ("like_gold", "fc3")}, "tool_minus_job": d,
                                     "pitch_jump_median_diff": round(float(np.median(pj)), 3) if pj else None, "verdict": verdict}
        print(pair, json.dumps(report["pairs"][pair], ensure_ascii=False))
    (RUNS.parent / "t1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------- w2d
def cmd_w2d(a):
    """W2d-2 (README): `noref_slot_eq` (the eq run) against W2b's `noref_slot`, paired by sentence; W2d-1 is D4's job."""
    items = {r["item"]: r for r in read_jsonl(RUNS / a.source_run / "out" / "items.jsonl")}
    base = {r["item"]: r for r in read_jsonl(RUNS / a.source_run / "out" / "measure.jsonl") if r["arm"] == "noref_slot"}
    eq = {r["item"]: r for r in read_jsonl(RUNS / a.run / "out" / "measure.jsonl") if r["arm"] == "noref_slot_eq"}
    eds = {r["item"]: r for r in read_jsonl(RUNS / a.run / "out" / "edit.jsonl")}
    report = {}
    for lang in ("hi", "ta"):
        ids = [i for i in eq if i in base and items[i]["lang"] == lang]

        def paired(f):
            g = defaultdict(list)
            for i in ids:  # noqa: B023 - closure left as written (frozen study)
                u, v = f(eq[i]), f(base[i])
                if u is not None and v is not None:
                    g[i].append(float(u) - float(v))
            m_, lo, hi = boot_ci(g)
            return None if m_ is None else {"diff": round(m_, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": len(g)}

        pitch = []
        for i in ids:
            for e_, o_ in zip(eq[i].get("seams") or [], eq[i].get("seams_orig") or []):
                if e_["pitch"] is not None and o_["pitch"] is not None:
                    pitch.append(e_["pitch"] - o_["pitch"])
        d = {"new_heard": paired(lambda x: x.get("new_heard")), "carrier": paired(lambda x: x.get("carrier")),
                 "sv_region": paired(lambda x: x.get("sv_region")), "ecapa_region": paired(lambda x: x.get("ecapa_region")),
                 "fc3": paired(lambda x: None if None in x["wfc"] else x["wfc"][0] > x["wfc"][1])}
        v = {"new_heard": bool(d["new_heard"] and d["new_heard"]["diff"] >= -0.05), "carrier": bool(d["carrier"] and d["carrier"]["diff"] >= -0.02),
                 "sv": bool(d["sv_region"] and d["sv_region"]["diff"] >= -0.02), "seams": bool(pitch and float(np.median(pitch)) <= 0.5)}
        v["w2d_2"] = all(v.values())
        H = [eds[i].get("H_mean_db") for i in ids if eds.get(i, {}).get("H_mean_db") is not None]
        report[lang] = {"n": len(ids), "eq_minus_edit": d, "seam_pitch_median": round(float(np.median(pitch)), 3) if pitch else None,
                            "H_mean_db": round(float(np.mean(H)), 3) if H else None, "verdict": v,
                            "kept": all(eds[i].get("kept_identical") for i in ids)}
        print(lang, json.dumps(report[lang]))
    (RUNS.parent / "w2d_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("s1")
    s1.add_argument("--runs", nargs="+", required=True)
    w1 = sub.add_parser("w1")
    w1.add_argument("--runs", nargs="+", required=True)
    w1.add_argument("--items", default="fixword_w1.jsonl")
    w1.add_argument("--primary", default="rule")
    w1.add_argument("--report", default="w1_report.json")
    w2 = sub.add_parser("w2")
    w2.add_argument("--run", required=True)
    w2.add_argument("--primary", default="noref")
    w2.add_argument("--report", default="w2_report.json")
    s2 = sub.add_parser("s2")
    s2.add_argument("--run", required=True)
    w5 = sub.add_parser("w5")
    w5.add_argument("--runs", nargs="+", required=True)
    w5.add_argument("--items", default="fixsound_w5.jsonl")
    w5.add_argument("--primary", default="VOI", help="the class W5-a is judged on (W5b: ZH)")
    w5.add_argument("--report", default="w5_report.json")
    r3 = sub.add_parser("r3")
    r3.add_argument("--run", required=True)
    r4 = sub.add_parser("r4")
    r4.add_argument("--run", required=True)
    r4.add_argument("--agent-run")
    w6 = sub.add_parser("w6")
    w6.add_argument("--runs", nargs="+", required=True, help="the W1d runs, then the W6 runs")
    w6.add_argument("--items", default="fixword_w1d.jsonl")
    w6.add_argument("--report", default="w6_report.json")
    w2d = sub.add_parser("w2d")
    w2d.add_argument("--run", default="w2d_eq")
    w2d.add_argument("--source-run", default="w2b_main")
    t1 = sub.add_parser("t1")
    t1.add_argument("--runs", nargs="+", required=True, help="the W1d runs, then the T1 runs")
    t1.add_argument("--items", default="fixword_w1d.jsonl")
    r6 = sub.add_parser("r6")
    r6.add_argument("--run", default="r6_judge")
    a = p.parse_args(argv)
    {"w2d": cmd_w2d, "t1": cmd_t1, "r6": cmd_r6, "s1": cmd_s1, "w1": cmd_w1, "w2": cmd_w2, "s2": cmd_s2, "r3": cmd_r3, "r4": cmd_r4, "w5": cmd_w5, "w6": cmd_w6}[a.cmd](a)


if __name__ == "__main__":
    main()
