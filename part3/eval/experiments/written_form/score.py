"""Score pulled runs of the written-form study (CPU) and apply the rules fixed in README.md.

    python -m eval.experiments.written_form.score e1 --runs wf_e1_a wf_e1_b [--out outputs/written_form/e1_report.json]

Per clip and target word: ``W`` Whisper recovered the word (Latin letters, or native script by sound key against the
word's native spellings, a glued suffix allowed), ``G`` best native GOP over the candidate spellings, ``E`` English GOP.
Per clip: the mean GOP of the non-target words, the ECAPA cosine to the voice's prompt, seconds.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.experiments.written_form.build import is_transliteration
from eval.experiments.written_form.keys import latin_key, native_key, similar
from shared.paths import outputs_for

RUNS = outputs_for("written_form") / "runs"
HERE = Path(__file__).resolve().parent
PART2_VOICES = ("member_k_pvcmix", "v3_bn_male_bn", "v3_gu_female_en", "v3_gu_female_gu", "v3_gu_male_en")
HALF_A = ("member_k_pvcmix", "v3_bn_male_bn")
NATIVE_RX = re.compile(r"[ऀ-ॿ஀-௿]")
PUNCT = re.compile(r"^[\W_]+|[\W_]+$")


def read_jsonl(path):
    p = Path(path)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()] if p.exists() else []


def voice_base(voice: str) -> str:
    return voice.rsplit("_", 1)[0]


# ------------------------------------------------------------------------------------------------- whisper matching
def candidate_keys(spell_row):
    cands = [x for x, _ in spell_row.get("xlit", [])]
    if spell_row.get("llm") and is_transliteration(spell_row["llm"], spell_row.get("xlit", [])):
        cands.insert(0, spell_row["llm"])
    return [k for k in dict.fromkeys(native_key(c) for c in cands) if k]


def recovered(transcript: str, targets, spell):
    """-> [bool per target]: each transcript token (or two neighbours joined) can be used once."""
    toks = [PUNCT.sub("", t) for t in transcript.split()]
    toks = [t for t in toks if t]
    units = []                                              # (token indices, script, key)
    for i, t in enumerate(toks):
        units.append(((i,), *_key(t)))
        if i + 1 < len(toks):
            units.append(((i, i + 1), *_key(t + toks[i + 1])))
    used, out = set(), []
    for t in targets:
        lk = latin_key(t["key"])
        nks = candidate_keys(spell.get(t["key"], {}))
        hit = None
        for idx, script, k in units:
            if used & set(idx) or not k:
                continue
            if script == "lat" and similar(k, lk, 0.8):
                hit = idx
            elif script == "nat":
                for nk in nks:
                    if similar(k, nk, 0.75) or (t.get("suffix") and len(nk) >= 3 and k.startswith(nk[:max(3, len(nk) - 1)])):
                        hit = idx
                        break
            if hit:
                break
        if hit:
            used |= set(hit)
        out.append(hit is not None)
    return out


def _key(tok):
    if NATIVE_RX.search(tok):
        return "nat", native_key(tok)
    return "lat", latin_key(tok)


# ----------------------------------------------------------------------------------------------------------- loading
def load(run_ids, table_path, conformer_runs=(), spell_paths=(HERE / "inputs" / "spell.jsonl",)):
    table = {(r["reply"], r["arm"]): r for r in read_jsonl(table_path)}
    spell = defaultdict(dict)
    for path in spell_paths:
        for s in read_jsonl(path):
            if s["key"] not in spell[s["pair"]]:
                spell[s["pair"]][s["key"]] = s
    conf = {}
    for crid in conformer_runs:
        for r in read_jsonl(RUNS / crid / "out" / "conformer.jsonl"):
            conf[(r["run"], r["id"])] = r["text"]
    clips = []
    for rid in run_ids:
        out = RUNS / rid / "out"
        reqs = {r["id"]: r for r in read_jsonl(out / "requests.jsonl")}
        tts = {r["id"]: r for r in read_jsonl(out / "tts.jsonl")}
        wh = {r["id"]: r for r in read_jsonl(out / "whisper.jsonl")}
        mms = {r["id"]: r for r in read_jsonl(out / "mms.jsonl")}
        ec = {r["id"]: r for r in read_jsonl(out / "ecapa.jsonl")}
        for cid, q in reqs.items():
            row = table[(q["reply"], q["arm"])]
            t = tts.get(cid)
            rec = {"id": cid, "run": rid, "reply": q["reply"], "pair": q["pair"], "arm": q["arm"], "voice": voice_base(q["voice"]),
                       "rep": q["rep"], "failed": t is None or t.get("error") is not None, "seconds": (t or {}).get("seconds")}
            targets = row["targets"]
            rec["keys"] = [x["key"] for x in targets]
            if not rec["failed"] and cid in wh:
                rec["W"] = recovered(wh[cid]["text"], targets, spell[q["pair"]])
                rec["whisper"] = wh[cid]["text"]
            if not rec["failed"] and (rid, cid) in conf:
                rec["C"] = recovered(conf[(rid, cid)], targets, spell[q["pair"]])
            m = mms.get(cid)
            if m and m.get("aligned"):
                tg = m["targets"]
                rec["G"] = [max([v for v in x["native"].values() if v is not None], default=None) if x else None for x in tg]
                rec["E"] = [x["english"] if x else None for x in tg]
                rec["heard"] = [x["heard_native"] if x else None for x in tg]
                tw = {x["word"] for x in targets}
                nt = [g for i, g in enumerate(m["word_gop"]) if i not in tw and g is not None]
                rec["nontarget_gop"] = float(np.mean(nt)) if nt else None
            if cid in ec:
                rec["ecapa"] = ec[cid]["cos_prompt"]
            clips.append(rec)
    return clips


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def clip_summary(c):
    return {"W": mean([float(x) for x in c["W"]]) if c.get("W") else None, "G": mean(c.get("G") or []), "E": mean(c.get("E") or []),
                "C": mean([float(x) for x in c["C"]]) if c.get("C") else None,
                "NT": c.get("nontarget_gop"), "ECAPA": c.get("ecapa"), "seconds": c.get("seconds"), "failed": float(c["failed"])}


def boot_ci(diffs, n=10000, seed=4):
    d = np.asarray([x for x in diffs if x is not None], dtype=float)
    if len(d) < 3:
        return None
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return [round(float(d.mean()), 4), round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def kappa(a, b, labels=("N", "L", "tie")):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)


# ---------------------------------------------------------------------------------------------------------------- e1
def e1(a):
    clips = load(a.runs, HERE / "inputs" / a.table, a.conformer)
    if a.exclude_keys:                                     # sensitivity: drop word types from every measure
        drop = set(a.exclude_keys)
        for c in clips:
            keep = [i for i, k in enumerate(c["keys"]) if k not in drop]
            for m in ("W", "G", "E", "C", "heard", "keys"):
                if c.get(m) is not None:
                    c[m] = [c[m][i] for i in keep]
    report = {"runs": a.runs, "clips": len(clips), "failed": sum(c["failed"] for c in clips)}
    for pair in ("hi-en", "ta-en"):
        pc = [c for c in clips if c["pair"] == pair]
        res = report[pair] = {}
        for group, voices in (("part2", PART2_VOICES), ("fleurs", ("fleurs",))):
            cell = defaultdict(list)                      # (reply, arm) -> clip summaries
            for c in pc:
                if c["voice"] in voices:
                    cell[(c["reply"], c["arm"])].append(clip_summary(c))
            replies = sorted({r for r, _ in cell})
            per = {(r, arm): {m: mean([s[m] for s in v]) for m in ("W", "G", "E", "C", "NT", "ECAPA", "seconds", "failed")}
                   for (r, arm), v in cell.items()}
            g = res[group] = {"replies": len(replies), "arms": {}}
            for arm in ("L", "N", "X"):
                g["arms"][arm] = {m: mean([per[(r, arm)][m] for r in replies if (r, arm) in per])
                                  for m in ("W", "G", "E", "C", "NT", "ECAPA", "seconds", "failed")}
            for x, y in (("N", "L"), ("X", "L"), ("X", "N")):
                g[f"{x}-{y}"] = {m: boot_ci([(per[(r, x)][m] - per[(r, y)][m]) if per.get((r, x), {}).get(m) is not None
                                             and per.get((r, y), {}).get(m) is not None else None for r in replies])
                                 for m in ("W", "G", "E", "C", "NT", "ECAPA", "seconds")}
        res["e1_a"] = decide_a(res["part2"]["N-L"])
        res["e1_b"] = decide_b(res["part2"]["N-L"], res["part2"]["arms"])
        res["e1_c"] = per_word(pc)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({p: {"a": report[p]["e1_a"], "b": report[p]["e1_b"], "c": {k: v for k, v in report[p]["e1_c"].items() if k != "types"}}
                      for p in ("hi-en", "ta-en")}, ensure_ascii=False, indent=1))


def decide_a(d):
    w, g = d["W"], d["G"]
    if w is None or g is None:
        return "no data"

    def wins(sign):
        above = lambda ci: (ci[1] > 0) if sign > 0 else (ci[2] < 0)
        near = lambda ci, tol: (ci[0] * sign) > -tol
        return (above(w) and above(g)) or (above(w) and near(g, 0.05) and g[1] <= 0 <= g[2]) or \
               (above(g) and near(w, 0.02) and w[1] <= 0 <= w[2])
    return "native wins" if wins(+1) else "latin wins" if wins(-1) else "no uniform winner"


def decide_b(d, arms):
    nt, ec = d["NT"], d["ECAPA"]
    ok = (nt is None or nt[0] >= -0.05) and (ec is None or ec[0] >= -0.01) and (arms["N"]["failed"] or 0) <= (arms["L"]["failed"] or 0)
    return {"safe": ok, "nontarget": nt, "ecapa": ec}


def per_word(pc):
    """E1-c: per word type, N - L on W in two halves of the Part 2 voices; kappa of the halves' labels."""
    pairs = defaultdict(lambda: defaultdict(list))          # key -> half -> [W_N - W_L]
    occ = defaultdict(set)
    by = {(c["reply"], c["arm"], c["voice"], c["rep"]): c for c in pc if c["voice"] in PART2_VOICES and c.get("W")}
    for (reply, arm, voice, rep), c in by.items():
        if arm != "N" or (reply, "L", voice, rep) not in by:
            continue
        cl = by[(reply, "L", voice, rep)]
        half = "A" if voice in HALF_A else "B"
        for i, key in enumerate(c["keys"]):
            pairs[key][half].append(float(c["W"][i]) - float(cl["W"][i]))
            occ[key].add((reply, i))
    types = {}
    for key, h in pairs.items():
        if len(occ[key]) < 3 or not h["A"] or not h["B"]:
            continue
        lab = lambda d: "N" if d >= 0.25 else "L" if d <= -0.25 else "tie"
        dA, dB = float(np.mean(h["A"])), float(np.mean(h["B"]))
        types[key] = {"n": len(occ[key]), "dA": round(dA, 3), "dB": round(dB, 3), "A": lab(dA), "B": lab(dB)}
    la, lb = [t["A"] for t in types.values()], [t["B"] for t in types.values()]
    agree = [t["A"] for t in types.values() if t["A"] == t["B"] and t["A"] != "tie"]
    minority = min(agree.count("N"), agree.count("L")) / len(agree) if agree else 0.0
    k = kappa(la, lb)
    return {"types_scored": len(types), "kappa": k, "agreed_decided": len(agree), "agreed_N": agree.count("N"), "agreed_L": agree.count("L"),
                "minority_share": round(minority, 3), "real": (k is not None and k >= 0.4 and minority >= 0.2), "types": types}


# ---------------------------------------------------------------------------------------------------------------- f1
def f1(a):
    from eval.experiments.written_form.codes import heard
    rows = {(r["reply"], r["arm"]): r for r in read_jsonl(HERE / "inputs" / "arms_f1.jsonl")}
    spans = {s["id"]: s for s in read_jsonl(HERE / "inputs" / "facts_f1.jsonl")}
    conf = {}
    for rid in a.conformer or []:
        for r in read_jsonl(RUNS / rid / "out" / "conformer.jsonl"):
            conf[(r["run"], r["id"])] = r["text"]
    clips = []
    for rid in a.runs:
        out = RUNS / rid / "out"
        tts = {r["id"]: r for r in read_jsonl(out / "tts.jsonl")}
        wh = {r["id"]: r["text"] for r in read_jsonl(out / "whisper.jsonl")}
        ec = {r["id"]: r["cos_prompt"] for r in read_jsonl(out / "ecapa.jsonl")}
        for q in read_jsonl(out / "requests.jsonl"):
            row = rows[(q["reply"], q["arm"])]
            t = tts.get(q["id"])
            ok = t is not None and t.get("error") is None
            clips.append({"span": q["reply"], "arm": q["arm"], "pair": q["pair"], "voice": voice_base(q["voice"]), "rep": q["rep"],
                              "code": row["code"], "shape": row["shape"], "failed": not ok,
                              "W": float(heard(row["code"], wh[q["id"]])) if ok and q["id"] in wh else None,
                              "C": float(heard(row["code"], conf[(rid, q["id"])])) if ok and (rid, q["id"]) in conf else None,
                              "ECAPA": ec.get(q["id"]), "whisper": wh.get(q["id"]), "conformer": conf.get((rid, q["id"]))})
    cell = defaultdict(list)
    for c in clips:
        cell[(c["span"], c["arm"])].append(c)
    h = {k: {m: mean([c[m] for c in v]) for m in ("W", "C", "ECAPA")} for k, v in cell.items()}
    hs = {k: {rep: mean([c["W"] for c in v if c["rep"] == rep]) for rep in (0, 1)} for k, v in cell.items()}
    arms_of = defaultdict(set)
    for (sp, arm) in cell:
        arms_of[sp].add(arm)
    report = {"runs": a.runs, "conformer": a.conformer, "clips": len(clips), "failed": sum(c["failed"] for c in clips), "classes": {}}
    for pair in ("hi-en", "ta-en"):
        for shape in ("mobile", "digits", "alnum"):
            sps = [sp for sp in spans if spans[sp]["pair"] == pair and spans[sp]["shape"] == shape and (sp, "en") in h]
            if not sps:
                continue
            cls = report["classes"][f"{pair}/{shape}"] = {"spans": len(sps), "arms": {}}
            for arm in sorted({x for sp in sps for x in arms_of[sp]}):
                sub = [sp for sp in sps if (sp, arm) in h]
                cls["arms"][arm] = {"n": len(sub), "W": mean([h[(sp, arm)]["W"] for sp in sub]), "C": mean([h[(sp, arm)]["C"] for sp in sub]),
                                        "W_en_same": mean([h[(sp, "en")]["W"] for sp in sub]),
                                        "C_en_same": mean([h[(sp, "en")]["C"] for sp in sub])}
                if arm != "en":
                    dW = boot_ci([h[(sp, arm)]["W"] - h[(sp, "en")]["W"] for sp in sub])
                    dC = boot_ci([(h[(sp, arm)]["C"] - h[(sp, "en")]["C"]) if h[(sp, arm)]["C"] is not None and h[(sp, "en")]["C"] is not None else None for sp in sub])
                    dE = boot_ci([(h[(sp, arm)]["ECAPA"] - h[(sp, "en")]["ECAPA"]) if h[(sp, arm)]["ECAPA"] is not None else None for sp in sub])
                    win_w = dW is not None and dW[0] >= 0.03 and dW[1] > 0
                    win_c = dC is not None and dC[1] > 0
                    cls["arms"][arm].update(dW=dW, dC=dC, dECAPA=dE,
                                            f1_i=bool(win_w and (win_c if a.conformer else True)),
                                            f1_iii=dE is None or dE[0] >= -0.01)
            cls["f1_ii"] = cross_fit(sps, arms_of, hs)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for k, v in report["classes"].items():
        print(k, v["spans"], json.dumps({arm: {"W": round(x["W"], 3) if x["W"] is not None else None, "C": round(x["C"], 3) if x["C"] is not None else None,
                                                   "dW": x.get("dW"), "dC": x.get("dC"), "i": x.get("f1_i")} for arm, x in v["arms"].items()}),
              "ii:", v["f1_ii"])
    lost = defaultdict(list)
    for (sp, arm) in cell:
        lost[sp].append(h[(sp, arm)]["W"])
    never = [sp for sp, v in lost.items() if max(x for x in v if x is not None) == 0]
    print("spans never heard by Whisper under any arm:", len(never), [spans[sp]["code"] for sp in never][:20])


def cross_fit(sps, arms_of, hs):
    """F1-ii: per-span choice on one seed scored on the other vs the best fixed arm chosen the same way."""
    common = sorted(set.intersection(*[arms_of[sp] for sp in sps])) if sps else []
    gains = []
    for fit, test in ((0, 1), (1, 0)):
        fixed = max(common, key=lambda arm: (mean([hs[(sp, arm)][fit] for sp in sps]) or 0, arm == "en"))
        for sp in sps:
            options = sorted(arms_of[sp])
            best = max(options, key=lambda arm: ((hs[(sp, arm)][fit] or 0), arm == fixed))
            gains.append((hs[(sp, best)][test] or 0) - (hs[(sp, fixed)][test] or 0))
    ci = boot_ci(gains)
    return {"common_arms": common, "gain": ci, "justifies_ranker": bool(ci and ci[0] >= 0.02 and ci[1] > 0)}


# ---------------------------------------------------------------------------------------------------------------- n1
def n1(a):
    rows = {(r["reply"], r["arm"]): r for r in read_jsonl(HERE / "inputs" / "arms_n1.jsonl")}
    gg = {}                                                   # (name, arm, voice) -> GOP of the gold spelling
    wh = {}
    for rid in a.runs:
        out = RUNS / rid / "out"
        whis = {r["id"]: r["text"] for r in read_jsonl(out / "whisper.jsonl")}
        mms = {r["id"]: r for r in read_jsonl(out / "mms.jsonl")}
        for q in read_jsonl(out / "requests.jsonl"):
            row = rows[(q["reply"], q["arm"])]
            m = mms.get(q["id"])
            t = (m or {}).get("targets") or [None]
            if t[0] is not None:
                gg[(q["reply"], q["arm"], voice_base(q["voice"]))] = t[0]["native"].get(row["gold"])
            if q["id"] in whis:
                toks = [native_key(PUNCT.sub("", x)) for x in whis[q["id"]].split() if NATIVE_RX.search(x)]
                wh[(q["reply"], q["arm"], voice_base(q["voice"]))] = any(similar(k, native_key(row["gold"]), 0.75) for k in toks)
    names = sorted({r for r, _ in rows})
    voices = sorted({v for _, _, v in gg})

    def like_gold(name, arm):
        votes = []
        for v in voices:
            g0, g1 = gg.get((name, "N", v)), gg.get((name, arm, v))
            if g0 is not None and g1 is not None:
                votes.append(g1 >= g0 - 0.25)
        return sum(votes) >= 2 if len(votes) >= 2 else None

    report = {"runs": a.runs, "voices": voices, "pairs": {}}
    for pair in ("hi-en", "ta-en"):
        ns = [n for n in names if rows[(n, "N")]["pair"] == pair]
        lg = {(n, arm): like_gold(n, arm) for n in ns for arm in ("X1", "X2", "X3", "L") if (n, arm) in rows}
        diff = [n for n in ns if not rows[(n, "N")]["x1_is_gold"]]
        a_ = [float(lg[(n, "X1")]) for n in diff if lg.get((n, "X1")) is not None]
        b_ = [float((not lg[(n, "X1")]) and bool(lg.get((n, "X2")) or lg.get((n, "X3")))) for n in ns if lg.get((n, "X1")) is not None]
        c_ = [float(lg[(n, "L")]) for n in ns if lg.get((n, "L")) is not None]
        ci = lambda xs: boot_ci(xs)
        whisper = {arm: mean([float(wh[(n, arm, v)]) for n in ns for v in voices if (n, arm, v) in wh]) for arm in ("N", "X1", "X2", "X3", "L")}
        rb = ci(b_)
        report["pairs"][pair] = {"names": len(ns), "x1_differs": len(diff), "n1_a_x1_spoken_like_gold_when_spelled_differently": ci(a_),
                                     "n1_b_headroom": rb, "n1_b_pass": bool(rb and rb[0] >= 0.10 and rb[1] > 0.05),
                                     "n1_c_latin_spoken_like_gold": ci(c_), "x1_spoken_like_gold_all": ci([float(lg[(n, "X1")]) for n in ns if lg.get((n, "X1")) is not None]),
                                     "whisper_gold_recovered": whisper,
                                     "mean_gold_gop": {arm: mean([gg.get((n, arm, v)) for n in ns for v in voices]) for arm in ("N", "X1", "X2", "X3", "L")}}
    out = Path(a.out)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------------------------------------------- c1
def c1(a):
    """C1: X - L on the test split (rule in README), plus the judge's English-word recovery (reporting only)."""
    spells = (HERE / "inputs" / "spell_c1.jsonl", HERE / "inputs" / "spell.jsonl")
    clips = load(a.runs, HERE / "inputs" / "arms_c1.jsonl", conformer_runs=a.conformer, spell_paths=spells)
    judge = {}
    for rid in a.judge:
        for r in read_jsonl(RUNS / rid / "out" / "judge.jsonl"):
            judge[r["id"]] = r["text"]
    table = {(r["reply"], r["arm"]): r for r in read_jsonl(HERE / "inputs" / "arms_c1.jsonl")}
    spell = defaultdict(dict)
    for path in spells:
        for s in read_jsonl(path):
            spell[s["pair"]].setdefault(s["key"], s)
    for c in clips:
        if c["id"] in judge:
            c["J"] = recovered(judge[c["id"]], table[(c["reply"], c["arm"])]["targets"], spell[c["pair"]])
    report = {"runs": a.runs, "judge": a.judge, "clips": len(clips), "failed": sum(c["failed"] for c in clips), "pairs": {}}
    for pair in ("hi-en", "ta-en"):
        cell = defaultdict(list)
        for c in clips:
            if c["pair"] == pair and c["voice"] in PART2_VOICES:
                s = clip_summary(c)
                s["J"] = mean([float(x) for x in c["J"]]) if c.get("J") else None
                cell[(c["reply"], c["arm"])].append(s)
        replies = sorted({r for r, _ in cell})
        ms = ("W", "G", "E", "C", "J", "NT", "ECAPA", "seconds", "failed")
        per = {k: {m: mean([x[m] for x in v]) for m in ms} for k, v in cell.items()}
        arms = {arm: {m: mean([per[(r, arm)][m] for r in replies if (r, arm) in per]) for m in ms} for arm in ("L", "X")}
        d = {m: boot_ci([(per[(r, "X")][m] - per[(r, "L")][m]) if (r, "X") in per and (r, "L") in per
                         and per[(r, "X")][m] is not None and per[(r, "L")][m] is not None else None for r in replies])
             for m in ms if m != "failed"}
        confirmed = bool(d["W"] and d["G"] and d["W"][1] > 0 and d["G"][1] > 0 and (d["NT"] is None or d["NT"][0] >= -0.05)
                         and (d["ECAPA"] is None or d["ECAPA"][0] >= -0.01) and (arms["X"]["failed"] or 0) <= (arms["L"]["failed"] or 0))
        report["pairs"][pair] = dict(replies=len(replies), arms=arms, **{"X-L": d}, c1_confirmed=confirmed if pair == "ta-en" else None)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("e1")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--table", default="arms_e1.jsonl")
    e.add_argument("--exclude-keys", nargs="*", default=[])
    e.add_argument("--conformer", nargs="*", default=[], help="IndicConformer runs over these clips (reported as C)")
    e.add_argument("--out", default=str(outputs_for("written_form") / "e1_report.json"))
    f = sub.add_parser("f1")
    f.add_argument("--runs", nargs="+", required=True)
    f.add_argument("--conformer", nargs="*", default=[])
    f.add_argument("--out", default=str(outputs_for("written_form") / "f1_report.json"))
    c = sub.add_parser("c1")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--judge", nargs="*", default=[])
    c.add_argument("--conformer", nargs="*", default=[])
    c.add_argument("--out", default=str(outputs_for("written_form") / "c1_report.json"))
    n = sub.add_parser("n1")
    n.add_argument("--runs", nargs="+", required=True)
    n.add_argument("--out", default=str(outputs_for("written_form") / "n1_report.json"))
    a = p.parse_args(argv)
    {"e1": e1, "f1": f1, "n1": n1, "c1": c1}[a.cmd](a)


if __name__ == "__main__":
    main()
