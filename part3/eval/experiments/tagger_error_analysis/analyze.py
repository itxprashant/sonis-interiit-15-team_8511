"""Error analysis of the MuRIL tagger on a finished holy-bench run (no models, no GPU): README.md has the question.

    python -m eval.experiments.tagger_error_analysis.analyze                 # the last full run, rescored 15 Nov
    RUN=outputs/holy_v7_rules python -m eval.experiments.tagger_error_analysis.analyze

Reads ``items.json``, ``labels_tagger.json`` and ``rows/spans.csv`` of the run and writes ``tables.md`` and ``examples.json`` to
``outputs/tagger_error_analysis/``. ``HW`` names a hand-written run that has only ``rows/`` (default ``outputs/holy_v10_hw``).
"""
from __future__ import annotations

import collections as C
import csv
import json
import os
import re
from pathlib import Path

from shared.paths import OUTPUTS, ROOT, outputs_for

RUN = Path(os.environ.get("RUN") or OUTPUTS / "holy" / "v7_rules_judge_smoke")
HW = Path(os.environ.get("HW") or OUTPUTS / "holy_v10_hw")
OUT = Path(os.environ["OUT"]) if os.environ.get("OUT") else outputs_for("tagger_error_analysis")
NUMBER = {"MONEY", "RANGE", "MEASURE", "DATETIME", "CARDINAL", "ORDINAL", "FRACTION"}
JOIN_WORD = re.compile(r"(?i)^(se|to|से|முதல்)$")
TITLE = re.compile(r"(?i)^(mr|mrs|ms|dr|prof|smt|shri|sri|er|lt|col|श्री|श्रीमती|திரு|திருமதி)\.?$")
OUTCOMES = ("exact", "longer", "shorter", "split", "partly other class", "other class", "missed")


def typ(l): return "PLAIN" if l in ("HI", "EN", "TA") else l[2:].split(".")[0]
def lang(l): return l.lower() if l in ("HI", "EN", "TA") else l.split(".")[-1]
def ok(v): return v == "True"
def pct(a, b): return f"{100 * a / b:.1f}" if b else "—"


def runs(labels):
    out, i = [], 0
    while i < len(labels):
        if labels[i] in ("HI", "EN", "TA"): i += 1; continue
        j = i + 1
        while j < len(labels) and labels[j].startswith("I-") and labels[j][2:] == labels[i][2:]: j += 1
        out.append((i, j, typ(labels[i]), lang(labels[i]))); i = j
    return out


def word_idx(it, surface):
    """indices of the whitespace words a gold surface overlaps (first occurrence, as eval.runner.data.tag_types)"""
    text, at, pos, idx = it["text"], it["text"].find(surface), 0, []
    if at < 0: return idx
    for i, w in enumerate(it["words"]):
        s = text.find(w, pos); pos = s + len(w)
        if s < at + len(surface) and pos > at: idx.append(i)
    return idx


def same_class(cls, t): return t == cls or (cls in ("ID", "PHONE") and t in ("ID", "PHONE"))


def outcome(cls, s, e, pred_runs):
    ov = [r for r in pred_runs if r[0] < e and r[1] > s]
    if not ov: return "missed", ov
    if all(same_class(cls, r[2]) for r in ov):
        if len(ov) > 1: return "split", ov
        if (ov[0][0], ov[0][1]) == (s, e): return "exact", ov
        return ("longer" if ov[0][0] <= s and ov[0][1] >= e else "shorter"), ov
    return ("partly other class" if any(same_class(cls, r[2]) for r in ov) else "other class"), ov


def range_join(surface):
    toks = surface.split()
    if any(JOIN_WORD.match(t) for t in toks) or "லிருந்து" in surface: return "word (se / to / முதல் / -லிருந்து)"
    if re.search(r"[-–/]", surface): return "symbol (- or /)"
    return "juxtaposed (20 30 rupe)"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    items = {i["id"]: i for i in json.loads((RUN / "items.json").read_text(encoding="utf-8"))["items"]}
    lt = json.loads((RUN / "labels_tagger.json").read_text(encoding="utf-8"))
    L, CF = lt["labels"], lt["conf"]
    with open(RUN / "rows" / "spans.csv", encoding="utf-8") as _fh:
        rows = list(csv.DictReader(_fh))
    S = {s: {(r["id"], r["group"], r["k"]): r for r in rows if r["system"] == s} for s in ("regex@e2e", "regex@decode", "rules@e2e")}
    E, D, RU = S["regex@e2e"], S["regex@decode"], S["rules@e2e"]
    md, ex = [(f"# Tagger error analysis tables\n\nRun `{RUN.relative_to(ROOT) if RUN.is_relative_to(ROOT) else RUN}`: {len(items)} replies, "
              f"{sum(len(i['words']) for i in items.values())} words, model `{Path(lt['model']).name}`.\n")], C.defaultdict(list)

    # 1. net effect of the tagger: gold tags (decode) vs tagger tags (e2e), same readers
    t = []
    for g in ("fact", "name", "other"):
        ks = [k for k, r in E.items() if r["group"] == g]
        lost = sum(not ok(E[k]["text_ok"]) and ok(D[k]["text_ok"]) for k in ks); gain = sum(ok(E[k]["text_ok"]) and not ok(D[k]["text_ok"]) for k in ks)
        t.append((g, len(ks), pct(sum(ok(D[k]["text_ok"]) for k in ks), len(ks)), pct(sum(ok(E[k]["text_ok"]) for k in ks), len(ks)), lost, gain))
    md.append("## 1. What the tagger costs in text (gold tags vs tagger tags, same readers)\n\n" +
              table(["group", "n", "gold tags ok %", "tagger tags ok %", "lost with tagger tags", "gained with tagger tags"], t))

    # 2. strict span outcome x downstream
    st = C.defaultdict(C.Counter)
    for k, r in E.items():
        if r["cls"] == "PLAIN": continue
        it = items[r["id"]]; idx = word_idx(it, r["surface"])
        if not idx: continue
        o, ov = outcome(r["cls"], idx[0], idx[-1] + 1, runs(L[r["id"]]))
        lost = not ok(r["text_ok"]); clean = lost and ok(D[k]["text_ok"])
        for key in ((r["group"], r["cls"]), (r["group"], "all")):
            st[key][o] += 1; st[key][o + "|lost"] += lost; st[key][o + "|clean"] += clean
        if o != "exact":
            ex[f"span|{r['group']}|{r['cls']}|{o}"].append({
                "pair": r["pair"], "slice": r["slice"], "surface": r["surface"], "e2e_ok": ok(r["text_ok"]), "decode_ok": ok(D[k]["text_ok"]),
                "rules_ok": ok(RU[k]["text_ok"]) if k in RU else None, "pred": [f"{' '.join(it['words'][a:b])} = {ty}.{lg}" for a, b, ty, lg in ov],
                "conf": round(min(CF[r["id"]][idx[0]:idx[-1] + 1]), 2), "context": " ".join(it["words"][max(0, idx[0] - 4):idx[-1] + 5])})
    t = []
    for key in sorted(st, key=lambda k: (("fact", "name", "other").index(k[0]), k[1] != "all", k[1])):
        v = st[key]; n = sum(v[o] for o in OUTCOMES)
        t.append((key[0], key[1], n, pct(v["exact"], n)) + tuple(f"{v[o]} / {v[o + '|lost']} / {v[o + '|clean']}" for o in OUTCOMES))
    md.append("## 2. Strict span outcome, and what it costs\n\nOne predicted run with the gold extent and class = `exact`. Cells: spans / of them wrong in the "
              "`regex@e2e` text / of those right with gold tags (`regex@decode`), i.e. cleanly caused by the tags.\n\n" +
              table(["group", "class", "n", "exact %"] + list(OUTCOMES), t))

    # 3. RANGE by joiner
    rj = C.defaultdict(C.Counter)
    for k, r in E.items():
        if r["cls"] != "RANGE": continue
        j = range_join(r["surface"]); rj[j]["n"] += 1; rj[j]["tag"] += ok(r["tag_ok"]); rj[j]["e2e"] += ok(r["text_ok"]); rj[j]["dec"] += ok(D[k]["text_ok"])
        rj[j]["types:" + (r["tag_types"] or "PLAIN")] += 1
    md.append("## 3. RANGE by how the two ends are joined\n\n" + table(
        ["joiner", "n", "tagged RANGE", "e2e text ok", "gold-tag text ok", "tagger's labels instead"],
        [(j, v["n"], v["tag"], v["e2e"], v["dec"], ", ".join(f"{k[6:]} x{c}" for k, c in v.most_common() if k.startswith("types:") and k != "types:RANGE"))
         for j, v in sorted(rj.items(), key=lambda x: -x[1]["n"])]))

    facts = [r for r in E.values() if r["group"] == "fact"]
    rest = [r for r in facts if not (r["cls"] == "RANGE" and not range_join(r["surface"]).startswith("symbol"))]
    md.append(f"Facts given a run of their class: {sum(ok(r['tag_ok']) for r in facts)}/{len(facts)} = {pct(sum(ok(r['tag_ok']) for r in facts), len(facts))} %; "
              f"without the word-joined and juxtaposed ranges: {sum(ok(r['tag_ok']) for r in rest)}/{len(rest)} = {pct(sum(ok(r['tag_ok']) for r in rest), len(rest))} %.")

    # 4. ABBREVIATION: titles vs short forms
    ab = C.defaultdict(C.Counter)
    for k, r in E.items():
        if r["cls"] != "ABBREVIATION": continue
        j = "title before a name (Dr., Prof., Er.)" if all(TITLE.match(w) for w in r["surface"].split()) else "short form (Opp., A/c, Stn., w.e.f.)"
        ab[j]["n"] += 1; ab[j]["tag"] += ok(r["tag_ok"]); ab[j]["e2e"] += ok(r["text_ok"]); ab[j]["dec"] += ok(D[k]["text_ok"])
        ab[j]["types:" + (r["tag_types"] or "PLAIN")] += 1
    md.append("## 4. ABBREVIATION: titles vs short forms\n\n" + table(
        ["kind", "n", "tagged ABBREVIATION", "e2e text ok", "gold-tag text ok", "tagger's labels"],
        [(j, v["n"], v["tag"], v["e2e"], v["dec"], ", ".join(f"{k[6:]} x{c}" for k, c in v.most_common() if k.startswith("types:"))) for j, v in ab.items()]))

    # 5. names: gold names that sit inside an email / UPI address
    nm = C.Counter()
    for k, r in E.items():
        if r["group"] != "name": continue
        it = items[r["id"]]; idx = word_idx(it, r["surface"])
        inside = any("@" in it["words"][i] for i in idx)
        key = "inside an email / UPI address" if inside else "a name on its own"
        nm[key, "n"] += 1; nm[key, "tag"] += ok(r["tag_ok"]); nm[key, "e2e"] += ok(r["text_ok"]); nm[key, "dec"] += ok(D[k]["text_ok"])
        if not inside and not ok(r["tag_ok"]):
            ex["name|missed"].append({"pair": r["pair"], "slice": r["slice"], "surface": r["surface"], "e2e_ok": ok(r["text_ok"]),
                                          "conf": round(min(CF[r["id"]][i] for i in idx), 2), "context": " ".join(it["words"][max(0, idx[0] - 3):idx[-1] + 4])})
    md.append("## 5. Names\n\n" + table(["gold name is", "n", "tagged NAME", "e2e text ok", "gold-tag text ok"],
                                         [(k, nm[k, "n"], nm[k, "tag"], nm[k, "e2e"], nm[k, "dec"]) for k in ("a name on its own", "inside an email / UPI address")]))

    # 6. token confusion
    conf, tot, classes = C.Counter(), C.Counter(), set()
    for it in items.values():
        for a, b in zip(it["gold_labels"], L[it["id"]]):
            conf[typ(a), typ(b)] += 1; tot[typ(a)] += 1; classes |= {typ(a), typ(b)}
    classes = sorted(classes, key=lambda c: -tot[c])
    md.append("## 6. Token confusion (rows gold, columns tagger)\n\n" + table(
        ["gold \\ tagger"] + [c[:5] for c in classes] + ["n", "acc %"],
        [[a] + [conf[a, b] or "·" for b in classes] + [tot[a], pct(conf[a, a], tot[a])] for a in classes]))

    # 7. reading language of number spans (tagged with the right class)
    rl = C.defaultdict(C.Counter); loss = []
    for k, r in E.items():
        if r["cls"] not in NUMBER or not ok(r["tag_ok"]): continue
        it = items[r["id"]]; idx = word_idx(it, r["surface"])
        if not idx: continue
        g, p = lang(it["gold_labels"][idx[0]]), lang(L[r["id"]][idx[0]])
        key = (r["pair"], r["cls"]); rl[key]["n"] += 1; rl[key]["same"] += g == p; rl[key][f"{g}>{p}"] += g != p
        rl[key]["same_ok"] += g == p and ok(r["text_ok"]); rl[key]["diff_ok"] += g != p and ok(r["text_ok"])
        if g != p and not ok(r["text_ok"]) and ok(D[k]["text_ok"]):
            loss.append({"pair": r["pair"], "cls": r["cls"], "surface": r["surface"], "gold": g, "tagger": p, "conf": round(CF[r["id"]][idx[0]], 2)})
    ex["reading_language|lost"] = loss
    md.append("## 7. Reading language of number spans the tagger typed right\n\n`diff` = the tagger's reading language is not the gold one.\n\n" + table(
        ["pair", "class", "n", "same language %", "which way (gold>tagger)", "text ok when same", "text ok when diff"],
        [(k[0], k[1], v["n"], pct(v["same"], v["n"]), ", ".join(f"{a} x{c}" for a, c in v.items() if ">" in a and c) or "—",
          f"{v['same_ok']}/{v['same']}", f"{v['diff_ok']}/{v['n'] - v['same']}") for k, v in sorted(rl.items())]) +
              f"\n\nLost in text with the tagger's language but right with the gold language: {len(loss)} spans.")

    # 8. plain-word language
    pw = C.defaultdict(C.Counter)
    for it in items.values():
        for i, (w, a, b) in enumerate(zip(it["words"], it["gold_labels"], L[it["id"]])):
            if typ(a) != "PLAIN" or typ(b) != "PLAIN": continue
            letters = re.sub(r"[^A-Za-z]", "", w)
            kind = ("no letters (symbol)" if not re.search(r"\w", w) else "ALL CAPS Latin" if len(letters) >= 2 and letters.isupper()
                    else "Latin stem + Tamil suffix" if re.search(r"[A-Za-z]", w) and re.search(r"[஀-௿]", w) else "other")
            key = (it["pair"], kind); pw[key]["n"] += 1
            if lang(a) != lang(b):
                pw[key]["bad"] += 1
                ex[f"plain_lang|{it['pair']}|{kind}"].append({"word": w, "gold": lang(a), "tagger": lang(b), "conf": round(CF[it["id"]][i], 2)})
    md.append("## 8. Language of plain words\n\n" + table(["pair", "kind of word", "n", "disagree with gold", "%"],
                                                           [(k[0], k[1], v["n"], v["bad"], pct(v["bad"], v["n"])) for k, v in sorted(pw.items())]))

    # 9. the joiner "to" between numbers
    to = C.Counter()
    for it in items.values():
        w, p = it["words"], L[it["id"]]
        for i in range(1, len(w) - 1):
            if w[i].lower() == "to" and re.search(r"\d", w[i - 1]) and re.search(r"\d", w[i + 1]): to[it["pair"], p[i]] += 1
    md.append('## 9. The word "to" between two numbers\n\n' + table(["pair", "tagger label", "n"], [(k[0], k[1], c) for k, c in sorted(to.items())]))

    # 10. confidence
    good, bad = [], []
    for it in items.values():
        for a, b, c in zip(it["gold_labels"], L[it["id"]], CF[it["id"]]): (good if typ(a) == typ(b) else bad).append(c)
    t = [(f"< {th}", pct(sum(c < th for c in good + bad), len(good + bad)), pct(sum(c < th for c in bad), len(bad)),
          pct(sum(c < th for c in bad), sum(c < th for c in good + bad))) for th in (0.5, 0.7, 0.9, 0.95, 0.99)]
    md.append(f"## 10. Does the confidence find the type errors? ({len(bad)} wrong of {len(good) + len(bad)} words)\n\n" +
              table(["confidence", "words flagged %", "type errors caught %", "flagged words that are errors %"], t))

    # 11. tagger system vs the rules-only control on facts
    cr = C.Counter((ok(E[k]["text_ok"]), ok(RU[k]["text_ok"])) for k in E if E[k]["group"] == "fact" and k in RU)
    md.append("## 11. Facts: tagger pipeline vs rules-only control (text)\n\n" + table(
        ["", "rules ok", "rules wrong"], [("tagger ok", cr[True, True], cr[True, False]), ("tagger wrong", cr[False, True], cr[False, False])]))

    # 12. coverage of the run
    lens = [len(i["words"]) for i in items.values()]
    md.append(f"## 12. What the run does not exercise\n\nLongest reply: {max(lens)} words (the tagger windows at 60); replies over 60 words: "
              f"{sum(n > 60 for n in lens)}; words cut by the 192-subword limit (confidence 0): {sum(c == 0 for v in CF.values() for c in v)}.")

    # 13. hand-written run (rows only)
    if (HW / "rows" / "spans.csv").exists():
        with open(HW / "rows" / "spans.csv", encoding="utf-8") as _fh:
            hw = list(csv.DictReader(_fh))
        he = {(r["id"], r["group"], r["k"]): r for r in hw if r["system"] == "regex@e2e"}; hd = {(r["id"], r["group"], r["k"]): r for r in hw if r["system"] == "regex@decode"}
        h = C.defaultdict(C.Counter)
        for k, r in he.items():
            if r["cls"] == "PLAIN": continue
            v = h[r["group"]]; v["n"] += 1; v["tag"] += ok(r["tag_ok"]); lost = not ok(r["text_ok"]) and ok(hd[k]["text_ok"])
            v["lost_tagbad"] += lost and not ok(r["tag_ok"]); v["lost_tagok"] += lost and ok(r["tag_ok"])
            if not ok(r["tag_ok"]) or lost:
                ex[f"handwritten|{r['group']}"].append({"pair": r["pair"], "cls": r["cls"], "surface": r["surface"], "tagger": r["tag_types"] or "PLAIN",
                                                            "tag_ok": ok(r["tag_ok"]), "e2e_ok": ok(r["text_ok"]), "decode_ok": ok(hd[k]["text_ok"])})
        md.append(f"## 13. Hand-written set (`{HW.name}`, rows only)\n\n" + table(
            ["group", "n", "tag ok %", "lost with tagger tags, tag marked wrong", "lost with tagger tags, tag marked ok"],
            [(g, v["n"], pct(v["tag"], v["n"]), v["lost_tagbad"], v["lost_tagok"]) for g, v in h.items()]))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")
    (OUT / "examples.json").write_text(json.dumps(ex, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    print("\n\n".join(md)); print(f"\n-> {OUT / 'tables.md'}, {OUT / 'examples.json'}")


if __name__ == "__main__":
    main()
