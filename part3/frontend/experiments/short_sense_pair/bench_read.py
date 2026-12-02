"""Phase 4-0 (README "Phase 4", declared 1 Dec ~15:15): the bench with the real tagger on the eval validation split, read.

    python -m frontend.experiments.short_sense_pair.bench_read     # -> outputs/short_sense_pair_p3/bench/{bench4.json,results4_bench.md}

Inputs: one bench folder per RIME_SENSE setting under ``outputs/short_sense_pair_p3/bench/`` (copied from the cluster
``$W/short_sense_pair/bench/``): ``pair``, ``l2r``, ``rules`` (RIME_SENSE=0). Each holds what holy.sh wrote for
``run:spans:decode+run:spans:e2e+score`` (trace_spans@{decode,e2e}.jsonl, rows/spans.csv, rows/replies.csv); the tag and xlit
files are the same in all three (copied from ``pair``).

(i) Per eval-validation form (``evalsets.evalv``, 99, the meaning the gold spoken text states): at each level, whether
    ``sense_mlm._target`` fires on the labels the bench used (decode: the gold labels on the reply as written; e2e: the
    tagger's, on the sanitized reply), and which meanings each setting's output says (``evalsets._spoken_senses``). A form
    is right when the output says its meaning at least as often as the reply's gold forms of that family have it.
(ii) Over the split: replies whose output differs between settings, the strict fact share and reply score per setting, and
    every fact / other-span verdict ``pair`` loses or gains against ``l2r`` and against ``rules``.
It measures; it does not choose.
"""
from __future__ import annotations

import collections
import csv
import difflib
import json

from frontend.planner.sense_mlm import _target
from shared import jsonl

from . import evalsets
from .report3 import ROOT3

BENCH = ROOT3 / "bench"
SETTINGS = ("pair", "l2r", "rules")
LEVELS = ("decode", "e2e")


def _traces(setting: str, level: str) -> dict[str, dict]:
    return {r["id"]: r for r in jsonl.read(BENCH / setting / f"trace_spans@{level}.jsonl")}


def _csv(setting: str, name: str) -> list[dict]:
    with open(BENCH / setting / "rows" / f"{name}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _index(words: list[str], seen: list[str], i: int) -> int | None:
    """word ``i`` of the reply as written -> its index in the words the bench read (the sanitizer may change words)"""
    if i < len(seen) and seen[i] == words[i]:
        return i
    for a, b, n in difflib.SequenceMatcher(a=words, b=seen, autojunk=False).get_matching_blocks():
        if a <= i < a + n:
            return b + i - a
    return None


def forms(tr: dict[str, dict[str, dict]]) -> list[dict]:
    """(i): one row per evalv form x level, with each setting's reading"""
    items = evalsets.evalv()
    gold = collections.defaultdict(collections.Counter)            # (row, key) -> the gold meanings of its evalv forms
    for it in items:
        gold[it["row"], it["key"]][it["sense"]] += 1
    out = []
    for it in items:
        for level in LEVELS:
            ref = tr["pair", level].get(it["row"])
            if ref is None:
                out.append(dict(id=it["id"], level=level, missing=True))
                continue
            seen = ref["input"].split()
            j = _index(it["words"], seen, it["i"])
            fires = j is not None and _target(seen, ref["labels"], j) is not None
            row = dict(id=it["id"], level=level, key=it["key"], gold=it["sense"], how=it["how"], word=it["words"][it["i"]], j=j,
                       moved=j != it["i"], fires=fires, label=ref["labels"][j] if j is not None else None)
            for s in SETTINGS:
                rec = tr[s, level][it["row"]]
                said = collections.Counter(evalsets._spoken_senses(rec["output"], it["key"]))
                pick = next((p for p in rec.get("sense") or () if p.get("i") == j), None)
                row[s] = dict(right=said[it["sense"]] >= gold[it["row"], it["key"]][it["sense"]], said=dict(said),
                              pick=pick and dict(sense=pick.get("sense"), margin=pick.get("margin"), rules=pick.get("rules")),
                              error=rec.get("error"))
            out.append(row)
    return out


def _mean(xs) -> float:
    xs = list(xs)
    return 100 * sum(xs) / len(xs) if xs else float("nan")


def split_scores() -> dict:
    """(ii): per setting and level the strict fact share and the reply score, overall and per pair"""
    out = {}
    for s in SETTINGS:
        sp, rp = _csv(s, "spans"), _csv(s, "replies")
        for level in LEVELS:
            sysn = f"spans@{level}"
            facts = [r for r in sp if r["system"] == sysn and r["group"] == "fact"]
            reps = [r for r in rp if r["system"] == sysn]
            e = dict(facts=_mean(r["text_ok"] == "True" for r in facts), n_facts=len(facts),
                     reply=sum(float(r["reply"]) for r in reps) / max(len(reps), 1) * 100, n_replies=len(reps))
            for pair in ("hi-en", "ta-en"):
                e[pair] = _mean(r["text_ok"] == "True" for r in facts if r["pair"] == pair)
            out[s, level] = e
    return out


def verdict_changes(a: str, b: str) -> list[dict]:
    """every fact or other span whose strict text verdict differs between settings ``a`` and ``b``"""
    def key(r):
        return r["system"], r["id"], r["group"], r["k"]
    A = {key(r): r for r in _csv(a, "spans") if r["system"].startswith("spans@") and r["group"] in ("fact", "other")}
    B = {key(r): r for r in _csv(b, "spans") if r["system"].startswith("spans@") and r["group"] in ("fact", "other")}
    out = []
    for k in sorted(A.keys() & B.keys()):
        x, y = A[k]["text_ok"] == "True", B[k]["text_ok"] == "True"
        if x != y:
            out.append(dict(system=k[0], id=k[1], group=k[2], k=k[3], cls=A[k]["cls"], surface=A[k]["surface"], **{a: x, b: y}))
    return out


def diffs(tr, a: str, b: str, level: str) -> list[dict]:
    A, B = tr[a, level], tr[b, level]
    return [dict(id=i, input=A[i]["input"], **{a: A[i]["output"], b: B[i]["output"]}, picks=A[i].get("sense") or B[i].get("sense"))
            for i in sorted(A.keys() & B.keys()) if A[i]["output"] != B[i]["output"]]


def main():
    tr = {(s, lv): _traces(s, lv) for s in SETTINGS for lv in LEVELS}
    for lv in LEVELS:                                               # the three runs read the same replies with the same labels
        ids = {s: set(tr[s, lv]) for s in SETTINGS}
        assert ids["pair"] == ids["l2r"] == ids["rules"], f"{lv}: the settings read different replies"
        assert all(tr[s, lv][i]["labels"] == tr["pair", lv][i]["labels"] for s in SETTINGS for i in ids["pair"]), f"{lv}: labels differ"
    F = forms(tr)
    sc = split_scores()
    ch = {f"pair_vs_{b}": verdict_changes("pair", b) for b in ("l2r", "rules")}
    df = {f"{a}_vs_{b}@{lv}": diffs(tr, a, b, lv) for a, b in (("pair", "l2r"), ("pair", "rules"), ("l2r", "rules")) for lv in LEVELS}
    meta = {(s, lv): json.loads((BENCH / s / f"meta_spans@{lv}.json").read_text(encoding="utf-8")) for s in SETTINGS for lv in LEVELS}

    L = ["# short_sense_pair phase 4-0: the bench on the eval validation split (real tagger), RIME_SENSE pair / l2r / 0", ""]
    L += ["## (i) eval-validation forms (the gold spoken text states the meaning)", "",
          "| level | forms | target fires | moved by the sanitizer | right: pair | l2r | rules |", "|---|---|---|---|---|---|---|"]
    for lv in LEVELS:
        rows = [r for r in F if r["level"] == lv and not r.get("missing")]
        L.append(f"| {lv} | {len(rows)} | {sum(r['fires'] for r in rows)} | {sum(r['moved'] for r in rows)} | "
                 + " | ".join(str(sum(r[s]["right"] for r in rows)) for s in SETTINGS) + " |")
    L += ["", "Forms some setting gets wrong (said = meanings counted in the output):", "",
          "| level | id | word | label | fires | gold | pair said | l2r said | rules said |", "|---|---|---|---|---|---|---|---|---|"]
    for r in F:
        if r.get("missing") or all(r[s]["right"] for s in SETTINGS):
            continue
        L.append(f"| {r['level']} | {r['id']} | {r['word']} | {r['label']} | {r['fires']} | {r['gold']} | "
                 + " | ".join(("✓ " if r[s]["right"] else "✗ ") + json.dumps(r[s]["said"], ensure_ascii=False) for s in SETTINGS) + " |")
    L += ["", "## (ii) the whole split", "", "| setting | level | facts strict % | hi-en | ta-en | reply score | replies | ms/reply | sense summary |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (s, lv), e in sc.items():
        m = meta[s, lv]
        L.append(f"| {s} | {lv} | {e['facts']:.2f} ({e['n_facts']}) | {e['hi-en']:.2f} | {e['ta-en']:.2f} | {e['reply']:.2f} | {e['n_replies']} | "
                 f"{m.get('ms_per_reply', 0):.1f} | {json.dumps(m.get('sense'), ensure_ascii=False)} |")
    L += ["", "Replies whose output differs: " + ", ".join(f"{k} {len(v)}" for k, v in df.items()), ""]
    for name, rows in ch.items():
        b = name.split("_vs_")[1]
        lost = [r for r in rows if not r["pair"]]
        L += [f"### span verdicts, pair vs {b}: pair loses {len(lost)}, gains {len(rows) - len(lost)}", "",
              f"| system | id | group | cls | surface | pair | {b} |", "|---|---|---|---|---|---|---|"]
        L += [f"| {r['system']} | {r['id']} | {r['group']} | {r['cls']} | {r['surface']} | {r['pair']} | {r[b]} |" for r in rows]
        L.append("")
    for name in ("pair_vs_l2r@e2e", "pair_vs_rules@e2e"):
        b = name.split("_vs_")[1].split("@")[0]
        L += [f"### replies that differ, {name}", ""]
        for d in df[name]:
            L += [f"- **{d['id']}** picks {json.dumps(d['picks'], ensure_ascii=False)}", f"  - in: {d['input']}",
                  f"  - pair: {d['pair']}", f"  - {b}: {d[b]}"]
        L.append("")
    rep = dict(forms=F, scores={f"{s}@{lv}": e for (s, lv), e in sc.items()}, verdict_changes=ch, diffs=df,
               meta={f"{s}@{lv}": m for (s, lv), m in meta.items()})
    (BENCH / "bench4.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (BENCH / "results4_bench.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
