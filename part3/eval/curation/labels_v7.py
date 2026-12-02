"""v7 gold labels (schema `shared/tags_v7.py`) for every eval set, as overlays that never edit the frozen sets.

  python -m eval.curation.labels_v7 render --set val --parts 4 --out DIR    # reading packs for the relabel (FACT lines + audit)
  python -m eval.curation.labels_v7 render --set test --parts 6 --out DIR --reads outputs/final_v7/labels   # + GEMMA / QWEN blind-read lines
  python -m eval.curation.labels_v7 check  --set val --file F.jsonl         # validate a decisions file (exit 1 on any error)
  python -m eval.curation.labels_v7 build                                   # every set -> eval/data/labels_v7/<set>.jsonl + stats
  python -m eval.curation.labels_v7 blind --out F.jsonl                     # {id, set, pair, tokens} of every set: the Gemma / Qwen blind read

Sets: `val` / `test` (eval/data/clean, by split), `devr` (eval/data/devr), `hw` (eval/data/handwritten, the mid-term 100).

Base labels: the set's own gold, made v16 (14-tag ABBREVIATION -> TITLE when a NAME span follows it, else SHORT), spans = maximal
runs, values unknown (`LEAF.*`). Decisions (`eval/data/labels_v7/<set>.decisions.jsonl`, one line per changed row; a later line for the
same id replaces an earlier one) replace a row's spans wholesale:

  {"id": ..., "spans": [[i, j, "LEAF", "value", "lang"], ...], "langs": {"<k>": "en", ...}, "why": "...", "by": "<who / which pass>"}

i, j: token slice [i, j); value: one of shared.tags_v7.allowed(LEAF, words, lang), `default` for a leaf without a subhead, or `*`
(unsure); lang: hi / ta / en, set on every token of the span. `langs` overrides tokens outside spans (optional).
Overlay row: {id, set, pair, tokens, tags (v16), langs, spans [{i, j, leaf, s}], labels_v7 (BIO strings), source: base | decision}.
"""
from __future__ import annotations

import argparse
import collections
import sys

from shared import jsonl
from shared import tags_v7 as T
from shared.paths import EVAL_DATA, LABELS_V7, OUTPUTS

SETS = {"val": (EVAL_DATA / "clean" / "final.jsonl", "validation"), "test": (EVAL_DATA / "clean" / "final.jsonl", "test"),
        "devr": (EVAL_DATA / "devr" / "final.jsonl", None), "hw": (EVAL_DATA / "handwritten" / "final.jsonl", None)}
AUDIT = OUTPUTS / "gold_audit"
LANGS = {"hi", "ta", "en"}


def rd(p):
    return jsonl.read(p)


def rows_of(name):
    path, split = SETS[name]
    return [r for r in rd(path) if split is None or r.get("split") == split]


def base(row):
    """v16 tags / langs / spans (values unknown) from the set's own gold"""
    tags, langs = list(row["tags"]), list(row["langs"])
    runs = T.row_spans({"tags": tags, "langs": langs})
    spans = []
    for n, (i, j, leaf, _lang, _s) in enumerate(runs):
        if leaf == "ABBREVIATION":
            nxt = runs[n + 1] if n + 1 < len(runs) else None
            leaf = "TITLE" if nxt and nxt[0] == j and nxt[2] == "NAME" else "SHORT"
            for k in range(i, j): tags[k] = leaf
        spans.append({"i": i, "j": j, "leaf": leaf, "s": f"{leaf}.*" if leaf in T.SUBHEADS else f"{leaf}.default"})
    return {"tags": tags, "langs": langs, "spans": spans}


def check_decision(row, d):
    """errors of one decision against its row ([] = valid)"""
    n, errs, last = len(row["tokens"]), [], 0
    langs = dict(d.get("langs") or {})
    for k, l in langs.items():
        if not str(k).isdigit() or not 0 <= int(k) < n: errs.append(f"langs key {k} out of range")
        if l not in LANGS: errs.append(f"langs[{k}] = {l!r}")
    for sp in sorted(d.get("spans", []), key=lambda s: s[0] if isinstance(s, list) and s else 0):
        if not (isinstance(sp, list) and len(sp) == 5):
            errs.append(f"span {sp!r} is not [i, j, LEAF, value, lang]"); continue
        i, j, leaf, value, lang = sp
        if not (isinstance(i, int) and isinstance(j, int) and 0 <= i < j <= n): errs.append(f"span {sp}: bad slice (n={n})"); continue
        if i < last: errs.append(f"span {sp} overlaps the previous span")
        last = max(last, j)
        if leaf not in T.PARENT: errs.append(f"span {sp}: unknown leaf {leaf!r}"); continue
        if lang not in LANGS: errs.append(f"span {sp}: lang {lang!r}")
        legal = T.allowed(leaf, row["tokens"][i:j], lang)
        if value == "*" and legal: continue
        if value not in (legal or ["default"]): errs.append(f"span {sp}: value {value!r} not in {legal or ['default']} for {row['tokens'][i:j]}")
    return errs


def apply(row, d):
    n = len(row["tokens"])
    tags, langs = ["PLAIN"] * n, list(row["langs"])
    for k, l in (d.get("langs") or {}).items(): langs[int(k)] = l
    spans = []
    for i, j, leaf, value, lang in sorted(d["spans"], key=lambda s: s[0]):
        for k in range(i, j): tags[k], langs[k] = leaf, lang
        spans.append({"i": i, "j": j, "leaf": leaf, "s": f"{leaf}.{value}" if leaf in T.SUBHEADS else f"{leaf}.default"})
    return {"tags": tags, "langs": langs, "spans": spans}


def decisions(name, file=None):
    p = file or LABELS_V7 / f"{name}.decisions.jsonl"
    return {d["id"]: d for d in rd(p)} if p.exists() else {}


def overlay(name, file=None, strict=True):
    rows, ds = rows_of(name), decisions(name, file)
    by = {r["id"]: r for r in rows}
    bad = {i: ["unknown id"] for i in ds if i not in by}
    out = []
    for r in rows:
        d = ds.get(r["id"])
        errs = check_decision(r, d) if d else []
        if errs: bad[r["id"]] = errs
        lab = apply(r, d) if d and not errs else base(r)
        o = dict(id=r["id"], set=name, pair=r["pair"], tokens=r["tokens"], **lab, source="decision" if d and not errs else "base")
        T.check_row(o)
        o["labels_v7"] = T.row_labels(o)
        out.append(o)
    if bad and strict:
        for i, e in list(bad.items())[:50]: print(f"  {i}: " + " | ".join(e[:4]), file=sys.stderr)
        sys.exit(f"{name}: {len(bad)} invalid decision rows")
    return out, bad


# ---------------------------------------------------------------------------------------------------------------- render
def fact_lines(r):
    out = []
    for f in (r.get("facts") or []):
        out.append(f"FACT {f.get('cls')}: {f.get('surface')!r} preferred={f.get('preferred')!r}")
    for o in (r.get("others") or []):
        out.append(f"OTHER {o.get('kind')}: {o.get('surface')!r} preferred={o.get('preferred')!r}")
    return out


def audit_of(name):
    pre = {"val": "val", "devr": "devr"}.get(name)
    got = collections.defaultdict(list)
    if not pre: return got
    for p in sorted(AUDIT.glob(f"{pre}[0-9]*.jsonl")):
        for f in rd(p): got[f["id"]].append(f)
    return got


def reads_of(name, d):
    """{model: {id: row}} from the blind-read files <d>/eval.<model>.jsonl (dataset_generation/data/final_v7/label.py output)"""
    if d is None: return {}
    out = {}
    for m in ("gemma", "qwen"):
        p = d / f"eval.{m}.jsonl"
        if p.exists(): out[m] = {x["id"]: x for x in rd(p) if x.get("set") == name and x.get("status") == "ok"}
    return out


def read_line(model, x):
    sp = " | ".join(f"{s['s']}/{x['langs'][s['i']]} [{s['i']},{s['j']}) {' '.join(x['tokens'][s['i']:s['j']])}" for s in x["spans"])
    return f"{model.upper()}: {sp or '(none)'}"


def render_row(r, aud, reads=None):
    b = base(r)
    toks = " ".join(f"{k}:{t}/{l}" for k, (t, l) in enumerate(zip(r["tokens"], b["langs"])))
    sp = " | ".join(f"{s['leaf']}/{b['langs'][s['i']]} [{s['i']},{s['j']}) {' '.join(r['tokens'][s['i']:s['j']])}" for s in b["spans"])
    lines = [f"## {r['id']}  pair={r['pair']}", f"TOKENS: {toks}", f"SPANS: {sp or '(none)'}"] + fact_lines(r)
    for f in aud:
        lines.append(f"AUDIT {f.get('kind')} ({f.get('confidence')}): {f.get('span')!r} gold={f.get('gold')!r} -> {f.get('proposed')!r} ({f.get('why')})")
    for m, got in (reads or {}).items():
        if r["id"] in got: lines.append(read_line(m, got[r["id"]]))
    return "\n".join(lines)


def render(name, parts, out, reads_dir=None):
    rows, aud, reads = rows_of(name), audit_of(name), reads_of(name, reads_dir)
    out.mkdir(parents=True, exist_ok=True)
    size = -(-len(rows) // parts)
    for p in range(parts):
        chunk = rows[p * size:(p + 1) * size]
        (out / f"{name}{p + 1}.txt").write_text("\n\n".join(render_row(r, aud.get(r["id"], []), reads) for r in chunk) + "\n", encoding="utf-8")
        print(f"{name}{p + 1}: {len(chunk)} rows")


# ----------------------------------------------------------------------------------------------------------------- build
def stats(rows):
    leaf, val = collections.Counter(), collections.Counter()
    for r in rows:
        for s in r["spans"]:
            leaf[s["leaf"]] += 1
            if s["leaf"] in T.SUBHEADS: val[s["s"]] += 1
    return leaf, val


def build():
    LABELS_V7.mkdir(parents=True, exist_ok=True)
    lines = ["# v7 eval gold: counts (written by `python -m eval.curation.labels_v7 build`)", ""]
    for name in SETS:
        rows, _ = overlay(name)
        jsonl.write(LABELS_V7 / f"{name}.jsonl", rows)
        leaf, val = stats(rows)
        src = collections.Counter(r["source"] for r in rows)
        lines += [f"## {name}: {len(rows)} rows ({src['decision']} relabelled, {src['base']} base)", "",
                  "spans: " + ", ".join(f"{k} {v}" for k, v in leaf.most_common()), "",
                  "values: " + ", ".join(f"{k} {v}" for k, v in sorted(val.items())), ""]
        print(f"{name}: {len(rows)} rows, {src['decision']} relabelled", file=sys.stderr)
    (LABELS_V7 / "stats.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "check", "build", "blind"])
    ap.add_argument("--set", choices=list(SETS)); ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--out", type=Path); ap.add_argument("--file", type=Path)
    ap.add_argument("--reads", type=Path, help="dir with eval.gemma.jsonl / eval.qwen.jsonl (blind reads) to show per row")
    a = ap.parse_args(argv)
    if a.cmd == "render": render(a.set, a.parts, a.out, a.reads)
    elif a.cmd == "blind":
        jsonl.write(a.out, ({"id": r["id"], "set": name, "pair": r["pair"], "tokens": r["tokens"]} for name in SETS for r in rows_of(name)))
    elif a.cmd == "check":
        rows = {r["id"]: r for r in rows_of(a.set)}
        bad, n = 0, 0
        for d in rd(a.file):
            n += 1
            errs = ["unknown id"] if d.get("id") not in rows else check_decision(rows[d["id"]], d)
            if errs: bad += 1; print(f"{d.get('id')}: " + " | ".join(errs))
        print(f"{n} decisions, {bad} invalid")
        sys.exit(1 if bad else 0)
    else: build()


if __name__ == "__main__":
    main()
