"""The tagger regression suite runner (docs/plans/endterm_tagger_renderer_fixes.md, Stage 3).

    python -m tagger.tests.regress.run --tagger <ckpt_N.pt | run dir | gold | plain> [--out DIR] [--frontend]
    python -m tagger.tests.regress.run --tagger new.pt --frontend --compare base/results.jsonl     # run, then gate against a baseline
    python -m tagger.tests.regress.run --results new/results.jsonl --compare base/results.jsonl    # gate two finished runs, no model

``--tagger gold`` returns the expected labels (every tagger check must pass) and ``plain`` returns no span at all (every target must
fail): both need no torch, so the dry run and the pytest tests work on a laptop. Loading follows the bench (``eval/runner/prep.py``):
a ``.pt`` -> ``tagger.v7.V7Tagger``; a run folder holding ``ckpt_<step>.pt`` -> the step with the best v5dev macro-F1 in
``train_log.txt`` (the pick.sh rule; else the highest step); a folder with an m_ind ``meta.json`` -> ``MindTagger``; any other folder
-> ``MurilTagger``. ``--frontend`` renders each reply with ``SpanFrontend`` (planner + renderer, sanitizer on) around the same tagger,
transliteration from ``$XLIT_DIR`` (+ ``$MLM``), the E4B fallback from ``$FB_LLM`` when set and ``RIME_FALLBACK`` is not off.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

from shared import tags_v7 as T

HERE = Path(__file__).parent
CASES = HERE / "cases.jsonl"
VOCAB = HERE / "heldout_vocab.json"
KINDS = ("target", "contrast", "heldout")
FAMILIES = ("mixed_fraction", "count_vs_id", "slash_fraction_unit", "bare_clock", "bho_and", "bho_words_not_name", "proper_nouns",
            "product_model", "homograph_lang", "spoken_lang", "unicode_math", "unit_shapes", "dotted_short", "title_in_name", "hrs_clock", "number_lang", "control")
CONTRAST_ONLY = ("dotted_short", "title_in_name", "hrs_clock", "number_lang", "control")     # guards of behaviours B_s4 already has: no target kind
LEAVES = set(T.LEAVES) | {"PLAIN"}
LANGS = ("hi", "en", "ta")
CODE_LEAVES = {"ID", "PHONE", "EMAIL", "LETTERS", "SHORT"}
PAIRS = {"hi-en": "HI", "ta-en": "TA"}
_LAB = re.compile(r"^([BI])-([A-Z_]+)(?:\.[A-Za-z]+)?(?:~.*)?$")
EDGE = ".,;:!?()'\"“”‘’"


def alts(leaf: str) -> list[str]:
    """`CARDINAL|ID` = either leaf is accepted (a row's span, or a forbidden set)"""
    return leaf.split("|")


# ---------------------------------------------------------------------------------------------------------------------- cases
def load_cases(path=CASES) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_vocab(path=VOCAB) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def vocab_hits(row: dict, vocab: dict[str, list[str]]) -> list[str]:
    """held-out words that occur as a whitespace token (punctuation stripped, case-insensitive) in the row's text"""
    toks = {t.strip(EDGE).lower() for t in row["text"].split()}
    return sorted({w for ws in vocab.values() for w in ws if w.lower() in toks})


MAX_TRAIN_HITS = 5                                  # a held-out word occurs in fewer rows than this in the training file


def train_hits(path, vocab: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    """{key: {word: rows of the jsonl whose `tokens` contain it}} (token lower-cased, stripped of .,!?;:())"""
    strip = ".,!?;:()"
    want = {w.lower(): w for ws in vocab.values() for w in ws}
    cnt = dict.fromkeys(want, 0)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            toks = {t.lower().strip(strip) for t in (r.get("tokens") or r.get("text", "").split())}
            for w in toks & want.keys(): cnt[w] += 1
    return {k: {w: cnt[w.lower()] for w in ws} for k, ws in vocab.items()}


def validate(cases: list[dict], vocab: dict | None = None) -> list[str]:
    """every problem found, as strings (empty = fine)"""
    bad, seen = [], set()
    for r in cases:
        rid = r.get("id")
        if rid in seen: bad.append(f"{rid}: duplicate id")
        seen.add(rid)
        if r.get("family") not in FAMILIES: bad.append(f"{rid}: family {r.get('family')}")
        if r.get("kind") not in KINDS: bad.append(f"{rid}: kind {r.get('kind')}")
        if r.get("pair") not in PAIRS: bad.append(f"{rid}: pair {r.get('pair')}")
        toks = r["text"].split()
        if r["text"] != " ".join(toks): bad.append(f"{rid}: text has odd whitespace")
        if len(toks) > 25: bad.append(f"{rid}: {len(toks)} words")
        if not r.get("expect") and not r.get("forbid") and not r.get("expect_lang"): bad.append(f"{rid}: no expect or forbid")
        for key in ("expect", "forbid"):
            for e in r.get(key, []):
                if not (0 <= e["i"] < e["j"] <= len(toks)): bad.append(f"{rid}: {key} {e} outside {len(toks)} tokens")
                if not set(alts(e["leaf"])) <= LEAVES: bad.append(f"{rid}: {key} leaf {e['leaf']}")
        for e in r.get("expect_lang", []):
            if not 0 <= e["i"] < len(toks): bad.append(f"{rid}: expect_lang {e} outside {len(toks)} tokens")
            if e["lang"] not in LANGS: bad.append(f"{rid}: expect_lang {e['lang']}")
        ex = sorted((e["i"], e["j"]) for e in r.get("expect", []))
        for a, b in itertools.pairwise(ex):
            if b[0] < a[1]: bad.append(f"{rid}: overlapping expect spans")
        if r.get("lang_actual") not in (None, "bho"): bad.append(f"{rid}: lang_actual")
        if r.get("lang_actual") and r["pair"] != "hi-en": bad.append(f"{rid}: bho rows use pair hi-en")
    if vocab is not None:
        for r in cases:
            hits = vocab_hits(r, vocab)
            if r["kind"] == "heldout" and not hits: bad.append(f"{r['id']}: heldout row uses no held-out word")
            if r["kind"] != "heldout" and hits: bad.append(f"{r['id']}: {r['kind']} row uses held-out {hits}")
    for f in FAMILIES:
        have = {r["kind"] for r in cases if r["family"] == f}
        need = {"contrast"} if f in CONTRAST_ONLY else set(KINDS)
        if need - have: bad.append(f"family {f}: missing kinds {sorted(need - have)}")
    return bad


# ----------------------------------------------------------------------------------------------------------------------- taggers
def _english_name(words) -> bool:
    """Latin-script name with no part in the Indian names table: read in English (a brand, a foreign person or place)"""
    from frontend.common import names
    parts = [w.strip(EDGE) for w in words]
    return all(re.fullmatch(r"[A-Za-z][A-Za-z'+&.-]*", w) for w in parts) and not any(names.by_latin().get(w.lower()) for w in parts)


def gold_labels(row: dict) -> list[str]:
    """the v16 label strings the expected spans spell (what V7Tagger.decode returns per word); everything else plain"""
    native = PAIRS[row["pair"]]
    labs = [native] * len(row["text"].split())
    toks = row["text"].split()
    for e in row["expect"]:
        if e["leaf"] == "PLAIN": continue
        e = dict(e, leaf=alts(e["leaf"])[0])
        english_cue = any(t.strip(EDGE).lower() in ("am", "pm", "hrs") for t in toks[e["i"]:e["j"]])
        lang = "en" if e["leaf"] in CODE_LEAVES or english_cue else native.lower()    # v7 reading-language rules 1-2, roughly
        if e["leaf"] == "NAME" and _english_name(toks[e["i"]:e["j"]]): lang = "en"      # a brand / foreign name (plan #9)
        for k in range(e["i"], e["j"]):
            labs[k] = f"{'B' if k == e['i'] else 'I'}-{e['leaf']}.{lang}"
    for e in row.get("expect_lang", []):                                                  # the key token's language wins
        k, m = e["i"], _LAB.match(labs[e["i"]])
        labs[k] = e["lang"].upper() if not m else labs[k].split(".")[0] + "." + e["lang"]
    return labs


class FakeTagger:
    """``gold``: the expected labels per row (found by whitespace tokens, so the text must be a case's text); ``plain``: no span"""
    def __init__(self, mode: str, cases: list[dict]):
        self.mode, self.name = mode, f"fake_{mode}"
        self.by_text = {(r["text"], r["pair"]): r for r in cases}

    def decode(self, replies, pairs, ids=None):
        out = []
        for w, p in zip(replies, pairs):
            if self.mode == "plain":
                labs = [PAIRS[p]] * len(w)
            else:
                labs = gold_labels(self.by_text[(" ".join(w), p)])
            out.append({"labels": labs, "attrs": [None] * len(w), "attr_p": [None] * len(w), "conf": [1.0] * len(w)})
        return out


def resolve_ckpt(path: Path) -> Path:
    """a run folder with ckpt_<step>.pt -> the pick.sh rule (best v5dev macro-F1 in train_log.txt, else the highest step)"""
    cks = {int(m.group(1)): p for p in path.glob("ckpt_*.pt") if (m := re.fullmatch(r"ckpt_(\d+)\.pt", p.name))}
    if not cks: raise SystemExit(f"{path}: no ckpt_<step>.pt")
    log, best = path / "train_log.txt", None
    if log.exists():
        for l in log.read_text(errors="replace").splitlines():
            m = re.match(r"dev step (\d+) macro_f1 ([\d.]+)", l)
            if m and int(m.group(1)) in cks and (best is None or float(m.group(2)) > best[1]): best = (int(m.group(1)), float(m.group(2)))
    return cks[best[0] if best else max(cks)]


def load_any(spec: str, cases: list[dict]):
    if spec in ("gold", "plain"):
        return FakeTagger(spec, cases)
    import tagger
    p, enc = Path(spec), os.environ.get("ENCODER") or None
    if spec.endswith((".pt", ".json")):                           # a final_v7 ckpt, or an ensemble spec (tagger/ensemble.py)
        return tagger.load(p, encoder=enc)
    if not p.is_dir(): raise SystemExit(f"--tagger {spec}: not a .pt, a folder, gold or plain")
    if list(p.glob("ckpt_*.pt")):
        ck = resolve_ckpt(p)
        print(f"run folder {p}: using {ck.name}", file=sys.stderr)
        return tagger.load(ck, encoder=enc)
    try:
        return tagger.load(p, encoder=enc)                       # an m_ind run
    except ValueError:
        from tagger.muril import (
            MurilTagger,  # an old V1 / V2 run: compared here, never shipped
        )
        return MurilTagger(p, encoder=enc)


def make_frontend(tagger):
    """the shipped SpanFrontend (planner + renderer, sanitizer on) around an already loaded tagger"""
    from frontend import settings
    from frontend.renderer.pipeline import SpanFrontend, xlit_args
    tl, reader = None, None
    mode_dir, mlm = xlit_args(os.environ.get("XLIT_DIR") or None, os.environ.get("MLM") or None)
    if mode_dir:
        from frontend.common.xlit_rerank import Transliterator
        tl = Transliterator(mode_dir, mlm=mlm)
    if settings.current().fallback and os.environ.get("FB_LLM"):
        from frontend.fallback.reader import build_reader
        reader = build_reader(os.environ["FB_LLM"])
    return SpanFrontend(tagger, tl, reader=reader)


# ------------------------------------------------------------------------------------------------------------------------ checks
def leaves_of(labels: list[str]) -> tuple[list[str], list[int]]:
    """per word leaf ('PLAIN' outside spans) and the index of the word that opened its span"""
    leaf, start = [], []
    for k, lab in enumerate(labels):
        m = _LAB.match(lab)
        if not m:
            leaf.append("PLAIN"); start.append(k); continue
        bio, lf = m.groups()
        if bio == "I" and k and leaf[-1] == lf:
            start.append(start[-1])
        else:
            start.append(k)
        leaf.append(lf)
    return leaf, start


def lang_of(label: str) -> str | None:
    """language of one v16 label: the `.hi/.en/.ta` suffix of a span label, the label itself for a plain word (HI / EN / TA)"""
    if _LAB.match(label):
        m = re.match(r"^[BI]-[A-Z_]+\.([A-Za-z]+)", label)
        return m.group(1).lower() if m else None
    return label.lower() if label.lower() in LANGS else None


def check_tags(row: dict, labels: list[str]) -> list[str]:
    """failure reasons ([] = pass): each expected span's words carry its leaf, as one span when it has several words;
    no `forbid` word carries the forbidden leaf"""
    n = len(row["text"].split())
    if len(labels) != n: return [f"{len(labels)} labels for {n} words"]
    leaf, start = leaves_of(labels)
    fails = []
    for e in row["expect"]:
        got, ok = leaf[e["i"]:e["j"]], alts(e["leaf"])
        if any(g not in ok for g in got):
            fails.append(f"{e['i']}:{e['j']} want {e['leaf']} got {'/'.join(got)}")
        elif e["leaf"] != "PLAIN" and len({start[k] for k in range(e["i"], e["j"])}) > 1:
            fails.append(f"{e['i']}:{e['j']} {e['leaf']} split in several spans")
    for e in row.get("forbid", []):
        if any(g in alts(e["leaf"]) for g in leaf[e["i"]:e["j"]]):
            fails.append(f"{e['i']}:{e['j']} must not be {e['leaf']}")
    fails += check_lang(row, labels)
    return fails


def check_lang(row: dict, labels: list[str]) -> list[str]:
    """failure reasons of the `expect_lang` checks (the key token's language label), [] = pass or none"""
    return [f"{e['i']} lang want {e['lang']} got {lang_of(labels[e['i']])}" for e in row.get("expect_lang", []) if lang_of(labels[e["i"]]) != e["lang"]]


def check_says(row: dict, output: str | None) -> list[str] | None:
    """None when the row has no spoken-form check"""
    if not row.get("says") and not row.get("not_says"): return None
    low = (output or "").lower()
    return ([f"missing {s!r}" for s in row.get("says", []) if s.lower() not in low]
            + [f"has {s!r}" for s in row.get("not_says", []) if s.lower() in low])


def run_cases(cases: list[dict], tagger, frontend=None) -> list[dict]:
    words = [r["text"].split() for r in cases]
    got = tagger.decode(words, [r["pair"] for r in cases])
    outs = [None] * len(cases)
    if frontend is not None:
        try:
            outs = frontend.batch([r["text"] for r in cases], [r["pair"] for r in cases])
        except Exception as e:                                  # one bad reply must not hide the rest  # noqa: BLE001 - the failure is recorded and the run goes on
            print(f"batch render failed ({e!r}); rendering one by one", file=sys.stderr)
            for k, r in enumerate(cases):
                try: outs[k] = frontend(r["text"], r["pair"])
                except Exception as e2: outs[k] = f"ERROR {e2!r}"  # noqa: BLE001 - the failure is recorded and the run goes on
    res = []
    for r, g, o in zip(cases, got, outs):
        res.append(score_row(r, g["labels"], o, frontend is not None))
    return res


def score_row(r: dict, labels: list[str], output: str | None, with_e2e: bool) -> dict:
    tf = check_tags(r, labels)
    sf = check_says(r, output) if with_e2e else None
    lf = check_lang(r, labels) if r.get("expect_lang") and len(labels) == len(r["text"].split()) else None
    return {"id": r["id"], "family": r["family"], "kind": r["kind"], "pair": r["pair"], "text": r["text"], "labels": labels, "tag_pass": not tf, "tag_fail": tf,
                "lang_pass": None if lf is None else not lf, "output": output, "e2e_pass": None if sf is None else not sf, "e2e_fail": sf}


def rescore(results: list[dict], cases: list[dict]) -> tuple[list[dict], list[str]]:
    """re-judge saved labels / outputs against the current cases (matched by text + pair, so a run made before the rows changed still
    counts where a row's text is unchanged). Returns (rows, ids of cases with no saved result: they need a fresh run)"""
    saved = {(x["text"], x.get("pair") or _pair_of(x["id"], cases)): x for x in results}
    out, missing = [], []
    for r in cases:
        x = saved.get((r["text"], r["pair"]))
        if x is None: missing.append(r["id"]); continue
        out.append(score_row(r, x["labels"], x.get("output"), x.get("output") is not None))
    return out, missing


def _pair_of(rid: str, cases: list[dict]) -> str | None:
    return next((c["pair"] for c in cases if c["id"] == rid), None)


# ----------------------------------------------------------------------------------------------------------------------- report
def table(res: list[dict]) -> dict:
    """{(family, kind): dict(n, tag, n_e2e, e2e)} (pass percentages)"""
    acc = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    for r in res:
        a = acc[(r["family"], r["kind"])]
        a[0] += 1; a[1] += r["tag_pass"]
        if r["e2e_pass"] is not None: a[2] += 1; a[3] += r["e2e_pass"]
        if r.get("lang_pass") is not None: a[4] += 1; a[5] += r["lang_pass"]
    return {k: {"n": a[0], "tag": 100 * a[1] / a[0], "n_e2e": a[2], "e2e": (100 * a[3] / a[2]) if a[2] else None,
                    "n_lang": a[4], "lang": (100 * a[5] / a[4]) if a[4] else None} for k, a in acc.items()}


def _pct(x): return "-" if x is None else f"{x:.0f}"


def report_md(res: list[dict], name: str, frontend: bool) -> str:
    t = table(res)
    out = [f"# Tagger regression: {name}", "", (f"{len(res)} rows. `tags` = key tokens carry the expected leaf; `lang` = the key token's "
           "language label equals `expect_lang` (rows with that check only; it is part of `tags`); `e2e` = spoken output has the "
           "`says` strings and none of `not_says` (rows with such checks only; needs --frontend)."), "",
           "| family | kind | n | tags % | lang n | lang % | e2e n | e2e % |", "|---|---|---|---|---|---|---|---|"]
    for f in FAMILIES:
        for k in KINDS:
            if (f, k) in t:
                x = t[(f, k)]
                out.append(f"| {f} | {k} | {x['n']} | {x['tag']:.0f} | {x['n_lang'] or '-'} | {_pct(x['lang'])} | {x['n_e2e'] if frontend else '-'} | {_pct(x['e2e']) if frontend else '-'} |")
    fails = [r for r in res if not r["tag_pass"]]
    out += ["", f"## Tag failures ({len(fails)})", ""]
    out += [f"- `{r['id']}` {r['text']}  ->  {'; '.join(r['tag_fail'])}" for r in fails]
    ef = [r for r in res if r["e2e_pass"] is False]
    if frontend:
        out += ["", f"## Spoken-form failures ({len(ef)})", ""]
        out += [f"- `{r['id']}` {r['text']}  ->  {r['output']}  ({'; '.join(r['e2e_fail'])})" for r in ef]
    return "\n".join(out) + "\n"


def need_gain(base: float) -> float:
    """target / heldout requirement (%): at least 90 and, when the baseline is below 90, at least half way from the baseline to 100
    (so 90 for a baseline <= 80, 92 for 84, 94.5 for 89). Never above 95: always reachable, and a baseline just under 90 still has to improve."""
    return 90.0 if base >= 90 else max(90.0, (base + 100) / 2)


def gate(new: list[dict], base: list[dict]) -> tuple[list[tuple], bool]:
    """per family: (family, kind, base %, new %, need, ok). target / heldout: new >= need_gain(base) (below); contrast: new >= base - 2.
    On tag checks."""
    tn, tb = table(new), table(base)
    rows, ok = [], True
    for (f, k), x in sorted(tn.items(), key=lambda kv: (FAMILIES.index(kv[0][0]), KINDS.index(kv[0][1]))):
        b = tb.get((f, k), {"tag": 0.0})["tag"]
        need = b - 2 if k == "contrast" else need_gain(b)
        good = x["tag"] >= need - 1e-9
        rows.append((f, k, b, x["tag"], need, good)); ok &= good
    return rows, ok


def compare_md(new, base) -> str:
    rows, ok = gate(new, base)
    out = ["| family | kind | base % | new % | delta | need >= | verdict |", "|---|---|---|---|---|---|---|"]
    out += [f"| {f} | {k} | {b:.0f} | {n:.0f} | {n - b:+.0f} | {need:.0f} | {'ok' if g else 'FAIL'} |" for f, k, b, n, need, g in rows]
    te, be = table(new), table(base)
    e2e = [(f, k) for (f, k), x in te.items() if x["e2e"] is not None and (be.get((f, k)) or {}).get("e2e") is not None]
    if e2e:
        out += ["", "e2e (information only):", "", "| family | kind | base % | new % | delta |", "|---|---|---|---|---|"]
        out += [f"| {f} | {k} | {be[(f, k)]['e2e']:.0f} | {te[(f, k)]['e2e']:.0f} | {te[(f, k)]['e2e'] - be[(f, k)]['e2e']:+.0f} |" for f, k in e2e]
    bad = sorted({f for f, k, *_r, g in rows if not g})
    out += ["", f"GATE: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" (families: {', '.join(bad)})")]
    return "\n".join(out) + "\n"


def _fam_counts(ids: list[str]) -> str:
    c = defaultdict(int)
    for i in ids: c[i.rsplit("-", 1)[0]] += 1
    return ", ".join(f"{f} {n}" for f, n in sorted(c.items())) or "none"


def read_results(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tagger.tests.regress.run", description=__doc__.split("\n")[0])
    ap.add_argument("--tagger", help="a final_v7 ckpt_<step>.pt, a run folder, or the dry modes gold / plain")
    ap.add_argument("--results", help="a finished results.jsonl (with --compare: gate without running a model)")
    ap.add_argument("--out", help="output folder (default regress_out/<tagger>)")
    ap.add_argument("--frontend", action="store_true", help="also run the shipped frontend and check says / not_says")
    ap.add_argument("--compare", help="a baseline results.jsonl (B_s4): per-family deltas and the plan's gate verdict")
    ap.add_argument("--allow-partial", action="store_true", help="compare a family x kind on the rows both runs have even if some rows are new")
    ap.add_argument("--cases", default=str(CASES))
    a = ap.parse_args(argv)
    if not a.tagger and not a.results: ap.error("give --tagger or --results")
    cases = load_cases(a.cases)
    bad = validate(cases)
    if bad: raise SystemExit("cases invalid:\n" + "\n".join(bad[:20]))
    if a.results:
        res, miss = rescore(read_results(a.results), cases)
        name, out = a.results, Path(a.out) if a.out else None
        print(f"{a.results}: re-judged against the current cases; {len(res)} rows, {len(miss)} without a saved result "
              f"({_fam_counts(miss)}): they need a fresh run")
    else:
        tg = load_any(a.tagger, cases)
        fe = make_frontend(tg) if a.frontend else None
        res = run_cases(cases, tg, fe)
        name = getattr(tg, "name", a.tagger)
        out = Path(a.out or Path("regress_out") / re.sub(r"[^\w.-]+", "_", str(name)))
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in res), encoding="utf-8")
        (out / "report.md").write_text(report_md(res, str(name), a.frontend), encoding="utf-8")
        print(report_md(res, str(name), a.frontend).split("## Tag failures")[0])
        print(f"-> {out}/report.md, results.jsonl")
    if a.compare:
        base, _miss_b = rescore(read_results(a.compare), cases)
        ids = {r["id"] for r in res} & {r["id"] for r in base}
        left = sorted({c["id"] for c in cases} - ids)
        if left and not a.allow_partial:                    # a family x kind judged on some of its rows only is not comparable: drop it whole
            part = {(c["family"], c["kind"]) for c in cases if c["id"] in set(left)}
            ids = {c["id"] for c in cases if c["id"] in ids and (c["family"], c["kind"]) not in part}
        left = sorted({c["id"] for c in cases} - ids)
        if left: print(f"compare on {len(ids)} rows; left out (no result in one run{'' if a.allow_partial else ', or the group is incomplete'}): {_fam_counts(left)}")
        md = compare_md([r for r in res if r["id"] in ids], [r for r in base if r["id"] in ids])
        print(md)
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / "compare.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
