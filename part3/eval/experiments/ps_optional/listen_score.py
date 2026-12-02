"""Score find-the-edit listening answers (§4.1, the PS's "can blind listeners find the edit"), on CPU.

    python -m eval.experiments.ps_optional.listen_score ~/Downloads/answers_realslot_hi.json [more answer files]

Find-the-edit packs (L1) and the which-name pack (`sounds_ta`, L2: ``score_sounds``). Each answer file comes from a pack page (``pack.py``); its key (``outputs/ps_optional/packs/key_<pack>.json``) says what
each clip was. Per pack and listener, and pooled over listeners:
  - "changed" rate per kind: edited (our edits), untouched (never edited), codec (real packs: encoded and decoded, not
    edited), cut-paste (crude splices: positive controls)
  - d' of edited against untouched (and against codec): z(hit) - z(false alarm), rates log-linear corrected ((k+0.5)/(n+1))
  - localisation: among clips called changed, the share where the clicked word is the edited word
  - a bootstrap CI (over clips) of the edited - untouched difference in "changed" rate
"Not sure" counts as not changed for the rates and is reported separately.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

from eval.experiments.ps_optional.score import RUNS

PACKS = RUNS.parent / "packs"
Z = NormalDist().inv_cdf


def rate(k, n):
    return (k + 0.5) / (n + 1)


def score(answers, key):
    by = {k["code"]: k for k in key}
    rows = []
    for a in answers["answers"]:
        k = by.get(a["code"])
        if not k:
            continue
        target = k.get("name_word", k.get("word"))
        rows.append({"kind": k["kind"], "changed": a["changed"] == "yes", "unsure": a["changed"] == "unsure", "answered": a["changed"] is not None,
                         "right_word": a["word"] is not None and a["word"] == target, "plays": a.get("plays", 0)})
    out = {"listener": answers.get("who"), "native": answers.get("native"), "headphones": answers.get("phones"), "clips": len(rows),
               "unanswered": sum(not r["answered"] for r in rows), "kinds": {}}
    for kind in ("edited", "untouched", "codec", "cut-paste", "cut-paste-other", "cut-paste-same"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        ch = [r for r in rs if r["changed"]]
        out["kinds"][kind] = {"n": len(rs), "changed": round(len(ch) / len(rs), 3), "unsure": round(sum(r["unsure"] for r in rs) / len(rs), 3),
                                  "right_word_when_changed": round(sum(r["right_word"] for r in ch) / len(ch), 3) if ch else None,
                                  "mean_plays": round(float(np.mean([r["plays"] for r in rs])), 2)}
    K = out["kinds"]

    def dprime(a, b):
        if a not in K or b not in K:
            return None
        h = rate(K[a]["changed"] * K[a]["n"], K[a]["n"])
        f = rate(K[b]["changed"] * K[b]["n"], K[b]["n"])
        return round(Z(h) - Z(f), 3)

    out["dprime_edited_vs_untouched"] = dprime("edited", "untouched")
    out["dprime_edited_vs_codec"] = dprime("edited", "codec")
    out["dprime_cutpaste_vs_untouched"] = dprime("cut-paste", "untouched")
    out["dprime_cutpaste_other_vs_untouched"] = dprime("cut-paste-other", "untouched")
    out["dprime_cutpaste_same_vs_untouched"] = dprime("cut-paste-same", "untouched")
    e = np.array([r["changed"] for r in rows if r["kind"] == "edited"], dtype=float)
    u = np.array([r["changed"] for r in rows if r["kind"] == "untouched"], dtype=float)
    if e.size and u.size:
        rng = np.random.default_rng(4)
        b = [e[rng.integers(0, e.size, e.size)].mean() - u[rng.integers(0, u.size, u.size)].mean() for _ in range(10000)]
        out["edited_minus_untouched"] = {"diff": round(float(e.mean() - u.mean()), 3), "lo": round(float(np.percentile(b, 2.5)), 3),
                                             "hi": round(float(np.percentile(b, 97.5)), 3)}
    return out, rows


def boot_items(groups, n=10000, seed=4):
    """{item: [values]} -> (mean, lo, hi), items resampled."""
    keys = sorted(groups)
    if not keys:
        return None, None, None
    sums = np.array([sum(groups[k]) for k in keys], dtype=float)
    cnts = np.array([len(groups[k]) for k in keys], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(keys), size=(n, len(keys)))
    means = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1)
    return round(float(sums.sum() / cnts.sum()), 3), round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)


def score_sounds(answers, key):
    """L2 (README): which of two spellings was heard. "Can't tell" and no answer count as not picked."""
    by = {k["code"]: k for k in key}
    rows = []
    for a in answers["answers"]:
        k = by.get(a["code"])
        if not k:
            continue
        ch = a["choice"]
        pick = int(ch) if ch in ("0", "1") else None
        rows.append(dict(k, pick=pick, unsure=ch == "unsure", answered=ch is not None, plays=a.get("plays", 0)))
    out = {"listener": answers.get("who"), "native": answers.get("native"), "headphones": answers.get("phones"), "clips": len(rows),
               "unanswered": sum(not r["answered"] for r in rows)}

    def control(rs):
        g = defaultdict(list)
        for r in rs:
            g[r["item"]].append(float(r["pick"] is not None and r["pick"] == r["idx_written"]))
        m, lo, hi = boot_items(g)
        return {"rate": m, "lo": lo, "hi": hi, "n": sum(len(v) for v in g.values())}

    D = [r for r in rows if r["kind"] in ("D_a", "D_b")]
    out["l2a_control"] = control(D)
    out["l2a_by_kind"] = {k: control([r for r in D if r["kind"] == k]) for k in ("D_a", "D_b")}
    out["l2a_by_class"] = {c: control([r for r in D if r["cls"] == c]) for c in ("ASP", "VOI")}
    name = lambda r: float(r["pick"] is not None and r["pick"] == r["idx_name"])
    by_item = defaultdict(dict)
    for r in rows:
        by_item[r["item"]][r["kind"]] = r
    g = {i: [name(d["D_a"]) - name(d["T1"])] for i, d in by_item.items() if "D_a" in d and "T1" in d}
    m, lo, hi = boot_items(g)
    out["l2b_Da_minus_T1"] = {"diff": m, "lo": lo, "hi": hi, "names": len(g)}
    for c in ("ASP", "VOI"):
        gc = {i: v for i, v in g.items() if by_item[i]["T1"]["cls"] == c}
        m, lo, hi = boot_items(gc)
        out[f"l2b_{c}"] = {"diff": m, "lo": lo, "hi": hi, "names": len(gc)}
    out["p_name"] = {k: round(float(np.mean([name(r) for r in rows if r["kind"] == k])), 3) for k in ("T1", "D_a", "D_b")}
    out["unsure"] = {k: round(float(np.mean([r["unsure"] for r in rows if r["kind"] == k])), 3) for k in ("T1", "D_a", "D_b")}
    c = out["l2a_control"]
    out["verdict"] = {"l2a": bool(c["rate"] is not None and c["rate"] >= 0.75 and c["lo"] > 0.5),
                          "l2b": bool(out["l2b_Da_minus_T1"]["lo"] is not None and out["l2b_Da_minus_T1"]["lo"] > 0)}
    return out, rows


def score_rewrite(answers, key, run="r3c_main"):
    """R5 (README): native review of the student (`lora`) and teacher (`prompted`) rewrites."""
    from eval.experiments.ps_optional.rewriter_job import fact_runs
    out_dir = RUNS / run / "out"
    rj = lambda f: {r["id"]: r for r in (json.loads(l) for l in (out_dir / f).read_text(encoding="utf-8").splitlines() if l.strip())}
    test, texts = rj("test_agent.jsonl"), {"lora": rj("lora_agent.jsonl"), "prompted": rj("prompted_agent.jsonl")}
    json.loads((out_dir / "score.json").read_text(encoding="utf-8")) if (out_dir / "score.json").exists() else {}
    by = {k["code"]: k for k in key}
    rows = []
    for a in answers["answers"]:
        k = by.get(a["code"])
        if not k:
            continue
        for x in ("A", "B"):
            sysname, r = k[x], a.get(x) or {}
            nat = int(r["natural"]) if r.get("natural") else None
            auto_kept = set(fact_runs(test[k["id"]]["formal"])) <= set(fact_runs(texts[sysname][k["id"]]["output"]))
            rows.append({"id": k["id"], "system": sysname, "meaning": r.get("meaning"), "fact_changed": r.get("fact_changed"), "natural": nat,
                             "polite": r.get("polite"), "auto_facts_kept": auto_kept,
                             "accepted": r.get("meaning") == "yes" and r.get("fact_changed") == "no" and r.get("polite") == "yes" and (nat or 0) >= 3,
                             "prefer": None if a.get("prefer") in (None, "same") else (a["prefer"] == x)})
    out = {"listener": answers.get("who"), "native": answers.get("native"), "messages": len({r["id"] for r in rows}), "systems": {}}
    for sysname in ("lora", "prompted"):
        rs = [r for r in rows if r["system"] == sysname]
        g = defaultdict(list)
        for r in rs:
            g[r["id"]].append(float(r["accepted"]))
        m, lo, hi = boot_items(g)
        nat = [r["natural"] for r in rs if r["natural"]]
        out["systems"][sysname] = {"accepted": {"rate": m, "lo": lo, "hi": hi},
                                       "meaning_yes": round(float(np.mean([r["meaning"] == "yes" for r in rs])), 3),
                                       "fact_changed": round(float(np.mean([r["fact_changed"] == "yes" for r in rs])), 3),
                                       "polite": round(float(np.mean([r["polite"] == "yes" for r in rs])), 3),
                                       "natural_mean": round(float(np.mean(nat)), 2) if nat else None,
                                       "auto_facts_kept": round(float(np.mean([r["auto_facts_kept"] for r in rs])), 3),
                                       "unanswered": sum(r["meaning"] is None or r["natural"] is None for r in rs)}
    by_id = defaultdict(dict)
    for r in rows:
        by_id[r["id"]][r["system"]] = r
    g = {i: [float(d["lora"]["accepted"]) - float(d["prompted"]["accepted"])] for i, d in by_id.items() if len(d) == 2}
    m, lo, hi = boot_items(g)
    out["r5b_lora_minus_prompted_accepted"] = {"diff": m, "lo": lo, "hi": hi, "messages": len(g)}
    prefs = [d["lora"]["prefer"] for d in by_id.values() if "lora" in d and d["lora"]["prefer"] is not None]
    out["prefer_lora"] = {"share": round(float(np.mean(prefs)), 3) if prefs else None, "n": len(prefs),
                              "no_preference": sum(d["lora"]["prefer"] is None for d in by_id.values() if "lora" in d)}
    # the reviewer's "a fact changed" against the automatic fact check
    agree = [(r["fact_changed"] == "yes") == (not r["auto_facts_kept"]) for r in rows if r["fact_changed"] in ("yes", "no")]
    out["fact_agreement_with_auto"] = round(float(np.mean(agree)), 3) if agree else None
    out["verdict"] = {"r5a": bool(out["systems"]["lora"]["accepted"]["rate"] is not None and out["systems"]["lora"]["accepted"]["rate"] >= 0.85)}
    return out, rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("answers", nargs="+", type=Path)
    a = p.parse_args(argv)
    report = defaultdict(list)
    for path in a.answers:
        ans = json.loads(path.read_text(encoding="utf-8"))
        pack = ans["test"]
        key = json.loads((PACKS / f"key_{pack}.json").read_text(encoding="utf-8"))
        res, _ = (score_sounds(ans, key) if pack.startswith("sounds") else score_rewrite(ans, key) if pack.startswith("rewrite")
                  else score(ans, key))
        report[pack].append(res)
        print(json.dumps(dict(pack=pack, **res), ensure_ascii=False, indent=1))
    path = RUNS.parent / "listen_report.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for pack, lst in report.items():
        old.setdefault(pack, [])
        names = {x["listener"] for x in lst}
        old[pack] = [x for x in old[pack] if x["listener"] not in names] + lst
    path.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
