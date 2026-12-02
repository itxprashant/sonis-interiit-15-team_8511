"""Homograph audit: words spelled the same in romanised Hindi / Tamil and in English, read in the wrong language.

    PYTHONPATH=. python -m eval.experiments.homograph_audit.audit [--skip-render]

Writes outputs/homograph_audit/{tagger_errors.json, collisions.json, summary.md}. See README.md.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from shared.paths import EVAL, FRONTEND_DATA, OUTPUTS

OUT = OUTPUTS / "homograph_audit"
SFA = Path("/tmp/sfa/runs")
TRAIN = Path("/tmp/bho/train_v7.jsonl")
EDGE = "\"'“”‘’()[]{}<>.,;:!?…|-_*/\\"
LATIN = re.compile(r"^[A-Za-z][A-Za-z'’]*$")
MIN_NATIVE = 5                      # a form counts as romanised Hindi / Tamil with this many train_v7 occurrences
HOMOGRAPH_MIN_NATIVE = 20


def form(tok: str) -> str:
    return tok.strip(EDGE).lower()


def is_latin_word(tok: str) -> bool:
    return bool(LATIN.match(tok.strip(EDGE)))


def abs_lang(label: str, pair: str) -> str | None:
    """EN / HI / TA plain label -> absolute lang; None for a span label."""
    return label.lower() if label in ("EN", "HI", "TA") else None


# ------------------------------------------------------------------------------------------------- vocabulary
def vocab(path: Path = TRAIN):
    """-> (native Counter, en Counter, native_all Counter, contexts) over Latin PLAIN tokens of train_v7.
    contexts[form][lang] = shortest all-PLAIN row (<= 12 words) holding the form as that lang: (tokens, langs, index, pair)."""
    nat, en = Counter(), Counter()
    ctx: dict[str, dict[str, tuple]] = defaultdict(dict)
    rows = 0
    with open(path, encoding="utf-8") as _fh:
        for line in _fh:
            r = json.loads(line)
            rows += 1
            allplain = all(t == "PLAIN" for t in r["tags"])
            for i, (tok, tag, lg) in enumerate(zip(r["tokens"], r["tags"], r["langs"])):
                if tag != "PLAIN" or not is_latin_word(tok):
                    continue
                f = form(tok)
                (en if lg == "en" else nat if lg in ("hi", "ta") else Counter())[f] += 1
                if allplain and len(r["tokens"]) <= 12 and tok.strip(EDGE) == tok:
                    key = "en" if lg == "en" else lg
                    old = ctx[f].get(key)
                    if old is None or len(r["tokens"]) < len(old[0]):
                        ctx[f][key] = (r["tokens"], r["langs"], i, r["pair"])
    return nat, en, ctx, rows


def en_words() -> set[str]:
    return {l.strip() for l in (FRONTEND_DATA / "en_words.txt").read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")}


# ------------------------------------------------------------------------------------------- 1. tagger errors
def tagger_errors(name: str, labels: dict, gold: dict, pairs: dict, nat: Counter, en: Counter, words_en: set):
    """Plain Latin words only: gold PLAIN and the tagger's label a plain one."""
    miss, false = Counter(), Counter()          # miss: gold native, said EN. false: gold EN, said native.
    ex_m, ex_f = {}, {}
    n_plain = n_native_plain = n_en_plain = skipped = 0
    bad_rows = set()
    true_h = {f for f in words_en if nat[f] >= 10 and en[f] >= 10}      # both readings common in train_v7
    th = Counter()
    for id_, g in gold.items():
        lab = labels.get(id_)
        if lab is None or len(lab) != len(g["tokens"]):
            skipped += 1
            continue
        for i, (tok, tag, lg) in enumerate(zip(g["tokens"], g["tags"], g["langs"])):
            if tag != "PLAIN" or not is_latin_word(tok):
                continue
            pl = abs_lang(lab[i], g["pair"])
            if pl is None:
                continue
            n_plain += 1
            f = form(tok)
            if f in true_h and lg in ("hi", "ta", "en"):
                th["gold_native" if lg != "en" else "gold_en"] += 1
                th["errors"] += int((lg == "en") != (pl == "en"))
                th["native_said_en" if lg != "en" and pl == "en" else "en_said_native" if lg == "en" and pl != "en" else "ok"] += 1
            if lg in ("hi", "ta"):
                n_native_plain += 1
                if pl == "en":
                    miss[f] += 1
                    bad_rows.add(id_)
                    ex_m.setdefault(f, (" ".join(g["tokens"]), i, lg))
            elif lg == "en":
                n_en_plain += 1
                if pl in ("hi", "ta"):
                    false[f] += 1
                    bad_rows.add(id_)
                    ex_f.setdefault(f, (" ".join(g["tokens"]), i, pl))
    def is_h(f):
        return f in words_en and nat[f] >= HOMOGRAPH_MIN_NATIVE

    from frontend.common import short_forms
    en_rows = {k for (k, lg) in short_forms.load()[0] if lg == "en"}

    def rows(c, ex):
        return [{"en_short_form_row": f in en_rows, "form": f, "n": n, "homograph": is_h(f), "train_native": nat[f], "train_en": en[f], "example": ex[f][0], "index": ex[f][1], "lang": ex[f][2]}
                for f, n in c.most_common()]
    m_rows, f_rows = rows(miss, ex_m), rows(false, ex_f)
    return {
        "true_homograph_forms": len(true_h), "true_homograph_tokens": dict(th), "set": name, "rows": len(gold), "rows_with_a_language_error": len(bad_rows), "skipped_rows": skipped, "latin_plain_words": n_plain, "gold_native": n_native_plain, "gold_en": n_en_plain,
        "native_said_en": sum(miss.values()), "en_said_native": sum(false.values()),
        "rate_native_said_en": sum(miss.values()) / max(n_native_plain, 1), "rate_en_said_native": sum(false.values()) / max(n_en_plain, 1),
        "rate_overall": (sum(miss.values()) + sum(false.values())) / max(n_plain, 1),
        "native_said_en_hits_en_short_form_row": sum(r["n"] for r in m_rows if r["en_short_form_row"]),
        "native_said_en_homographs": sum(r["n"] for r in m_rows if r["homograph"]),
        "en_said_native_homographs": sum(r["n"] for r in f_rows if r["homograph"]),
        "forms_native_said_en": m_rows, "forms_en_said_native": f_rows}


def load_gold(path: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def run_tagger(nat, en, words_en):
    res = {}
    with open(SFA / "fix_clean_val.labels_tagger.json") as _fh:
        val = json.load(_fh)["labels"]
    res["clean_validation"] = tagger_errors("clean_validation", val, load_gold(EVAL / "data/labels_v7/val.jsonl"), None, nat, en, words_en)
    with open(SFA / "fix_bho_val.labels_tagger.json") as _fh:
        bho = json.load(_fh)["labels"]
    g = {k: v for k, v in load_gold(EVAL / "data/bhojpuri/final.jsonl").items() if k in bho}
    res["bhojpuri_validation"] = tagger_errors("bhojpuri_validation", bho, g, None, nat, en, words_en)
    return res



# --------------------------------------------------------------------------------------- 2. table collisions
def _raw(name):
    """rows of a headerless table (acronyms, measure_units)"""
    return [l.split("\t") for l in (FRONTEND_DATA / f"{name}.tsv").read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def table_keys() -> dict[str, dict[str, list[str]]]:
    """table -> {lower-case surface: [row summaries]} for every table the renderer can apply to a Latin word."""
    from frontend.common import short_forms
    from frontend.common.reading import tables
    T: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    exact, family = short_forms.load()
    for (k, lg), (exp, when, kind, *_) in exact.items():
        if re.fullmatch(r"[a-z]+", k.removeprefix("cs:").strip(".").lower()):
            T[f"short_forms[{lg}]"][k.removeprefix("cs:").strip(".").lower()].append(f"{k}\t{lg}\t{exp}\t{when}\t{kind}")
    for rx, lg, exp, when, kind, *_ in family:
        T[f"short_forms_re[{lg}]"][rx.pattern].append(f"re:{rx.pattern}\t{lg}\t{exp}\t{when}\t{kind}")
    for cells in _raw("acronyms"):
        T["acronyms.tsv"][cells[0].lower()].append("\t".join(cells[:4]))
    for r in tables.rows("acronym_caps"):
        T["acronym_caps.tsv"][r["token"].lower()].append(f"keep_caps={r['keep_caps']} common_abbr={r['common_abbr']}")
    for name in ("units", "unit_words"):
        for r in tables.rows(name):
            T[f"{name}.tsv"][r["written"].lower().strip(".")].append(f"{r['written']} -> hi {r['hi']} / en {r['en_singular']} / ta {r['ta']}")
    for cells in _raw("measure_units"):
        for sfc in cells[1].split(","):
            sfc = sfc.strip("~").strip().lower().strip(".")
            if re.fullmatch(r"[a-z]+", sfc):
                T["measure_units.tsv"][sfc].append(f"{cells[0]}: {sfc}")
    for r in tables.rows("name_titles"):
        T["name_titles.tsv"][r["short"].lower()].append(f"{r['short']}\t{r['lang']}\t{r['spoken']}\t{r['mode']}\tdot_cue={r['dot_cue']}")
    exp, title = tables.titles()
    for k, (lg, w) in {**exp, **title}.items():
        if re.fullmatch(r"[A-Za-z]+", k):
            T["titles.tsv"][k.lower()].append(f"{k}\t{lg}\t{w}")
    for r in tables.rows("symbol_words"):
        if r["symbol"].isalpha():
            T["symbol_words.tsv"][r["symbol"].lower()].append(r["symbol"])
    # lexicons defined in rule files and applied to plain words regardless of language
    for k in ("dt", "dt.", "min", "min.", "dr", "dr.", "st", "st.", "cc"):
        T["rules/en/language.star short_sense (via PLAIN.star untagged any_word)"][k.strip(".")].append(k)
    _, _, wd = tables.weekdays()
    for k in wd:
        if re.fullmatch(r"[A-Za-z]+", k):
            T["weekdays (PLAIN.star untagged: Mon|Tue|...|Sun)"][k.lower()] .append(k)
    return T


def collisions(nat: Counter, en: Counter):
    T = table_keys()
    out = []
    for table, keys in T.items():
        for k, rows in keys.items():
            if table.startswith("short_forms_re"):
                rx = re.compile(k, re.IGNORECASE)
                hits = [(f, c) for f, c in nat.items() if c >= MIN_NATIVE and rx.match(f)]
                for f, c in hits:
                    out.append({"table": table, "key": f, "rows": rows, "native": c, "en": en[f]})
            elif nat[k] >= MIN_NATIVE:
                out.append({"table": table, "key": k, "rows": rows, "native": nat[k], "en": en[k]})
    return out


def _ctx_for(f, ctx, nat_lang_hint):
    """-> [(kind, tokens, langs, index, pair, gold lang of the target)] test contexts for a form."""
    got = []
    c = ctx.get(f, {})
    for lg in ("hi", "ta"):
        if lg in c:
            toks, langs, i, pair = c[lg]
            got.append(("real", toks, langs, i, pair, lg))
    if not got:
        lg = nat_lang_hint
        toks = ["aap", f, "dekhiye"] if lg == "hi" else ["neenga", f, "paarunga"]
        got.append(("synthetic", toks, [lg] * 3, 1, f"{lg}-en", lg))
    if "en" in c:
        toks, langs, i, pair = c["en"]
        got.append(("real_en", toks, langs, i, pair, "en"))
    return got


def render_probe(ctxs, render):
    """Render each context with the target tagged hi/ta and tagged en. ``changed``: the output differs from the input words;
    ``baseline_clean``: the same context with the target replaced by a dummy word comes out unchanged (so a change is the
    target's). A target tagged Hindi / Tamil that changes with a clean baseline is a language bypass."""
    res = []
    for kind, toks, langs, i, pair, tl in ctxs:
        for tag_as in dict.fromkeys([tl, pair[:2], "en"]):
            lab = [x.upper() for x in langs]
            lab[i] = tag_as.upper()
            text = " ".join(toks)
            dummy = list(toks)
            dummy[i] = "zqxj"
            try:
                out = render(text, lab, pair, None, None)
                dout = render(" ".join(dummy), lab, pair, None, None)
            except Exception as e:                                  # pragma: no cover  # noqa: BLE001 - broad catch kept as in the run
                out, dout = f"ERROR {e}", " ".join(dummy)
            res.append({"kind": kind, "pair": pair, "text": text, "index": i, "tagged": tag_as, "out": out,
                            "changed": _norm(out) != _norm(text), "baseline_clean": _norm(dout) == _norm(" ".join(dummy)),
                            "target_gold": tl})
    return res


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()

def run_collisions(nat, en, ctx):
    from frontend.planner import render as plan_render
    from frontend.renderer.render import render as span_render
    cols = collisions(nat, en)
    byform: dict[str, list[dict]] = defaultdict(list)
    for c in cols:
        byform[c["key"]].append(c)
    out = []
    for f, cs in sorted(byform.items(), key=lambda kv: -max(c["native"] for c in kv[1])):
        n = max(c["native"] for c in cs)
        hint = native_lang_of(f)
        ctxs = _ctx_for(f, ctx, hint)
        ctxs.append(("synthetic_cap", [f.capitalize(), "aap" if hint == "hi" else "neenga", "dekhiye" if hint == "hi" else "paarunga"],
                     [hint] * 3, 0, f"{hint}-en", hint))
        probe = render_probe(ctxs, span_render)
        probe_plan = render_probe(ctxs, plan_render)
        # a row keyed to the target's own language (short_forms[hi] yr -> yaar) is by design; any other change is a bypass
        own_row = any(c["table"] in ("short_forms[hi]", "short_forms[ta]") for c in cs)
        bypass = [] if own_row else [p for p in probe if p["target_gold"] != "en" and p["tagged"] != "en" and p["changed"] and p["baseline_clean"]]
        bypass_plan = [] if own_row else [p for p in probe_plan if p["target_gold"] != "en" and p["tagged"] != "en" and p["changed"] and p["baseline_clean"]]
        en_row = any(c["table"] == "short_forms[en]" for c in cs)
        wrong_if_en = [p for p in probe if p["target_gold"] != "en" and p["tagged"] == "en" and p["changed"] and p["baseline_clean"]]
        out.append({"form": f, "native": n, "en": en[f], "in_en_words": f in WORDS_EN, "tables": [{"table": c["table"], "rows": c["rows"]} for c in cs],
                        "lang_bypass": bool(bypass or bypass_plan), "own_language_row": own_row,
                        "en_row_fires_when_tagged_en": bool(en_row and wrong_if_en), "probes": probe, "probes_planner": [p for p in probe_plan if p["changed"]]})
    return out


NATIVE_SPLIT: dict[str, Counter] = {}
WORDS_EN: set[str] = set()


def native_lang_of(f):
    c = NATIVE_SPLIT.get(f)
    return "ta" if c and c["ta"] > c["hi"] else "hi"


def native_split(path=TRAIN):
    d: dict[str, Counter] = defaultdict(Counter)
    with open(path, encoding="utf-8") as _fh:
        for line in _fh:
            r = json.loads(line)
            for tok, tag, lg in zip(r["tokens"], r["tags"], r["langs"]):
                if tag == "PLAIN" and lg in ("hi", "ta") and is_latin_word(tok):
                    d[form(tok)][lg] += 1
    return d


def bypass_prevalence():
    """Exact-case Latin PLAIN tokens read by a language-blind renderer path (weekday abbreviations, short_sense keys) while their gold
    language is hi / ta: train_v7 and the clean validation gold."""
    keys = {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Dt.", "Dt", "Min", "min", "Min.", "min.", "Dr", "St", "St.", "Cc", "cc", "CC"}
    res = {}
    for name, path in (("train_v7", TRAIN), ("clean_validation", EVAL / "data/labels_v7/val.jsonl")):
        c, ex = Counter(), {}
        with open(path, encoding="utf-8") as _fh:
            for line in _fh:
                r = json.loads(line)
                for _i, (tok, tag, lg) in enumerate(zip(r["tokens"], r["tags"], r["langs"])):
                    core = tok.strip(EDGE.replace(".", ""))
                    if tag == "PLAIN" and lg in ("hi", "ta") and core in keys:
                        c[core] += 1
                        ex.setdefault(core, " ".join(r["tokens"]))
        res[name] = {"counts": dict(c), "examples": ex}
    return res


def span_probes():
    """Spans the tagger marks (SHORT, TITLE): does the renderer honour the span's language? (frontend/renderer/render.py _link_resolver
    retries the short-form table in English when the span's own language has no row.)"""
    from frontend.renderer.render import render
    out = []
    for text, labs, pair in (("Tab tak aap", ["B-SHORT.hi", "HI", "HI"], "hi-en"), ("Tab tak aap", ["B-SHORT.en", "HI", "HI"], "hi-en"),
                             ("Tab tak aap", ["HI", "HI", "HI"], "hi-en"), ("tab tak aap", ["EN", "HI", "HI"], "hi-en"),
                             ("Ur neenga paarunga", ["B-SHORT.ta", "TA", "TA"], "ta-en"), ("Num neenga paarunga", ["B-SHORT.ta", "TA", "TA"], "ta-en"),
                             ("Sun lijiye ji", ["HI", "HI", "HI"], "hi-en"), ("Sat Sri Akal ji", ["HI", "HI", "HI", "HI"], "hi-en")):
        out.append({"text": text, "labels": labs, "pair": pair, "out": render(text, labs, pair, None, None)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-render", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    nat, en, ctx, rows = vocab()
    NATIVE_SPLIT.update(native_split())
    WORDS_EN.update(en_words())
    t = run_tagger(nat, en, WORDS_EN)
    (OUT / "tagger_errors.json").write_text(json.dumps(t, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    (OUT / "bypass_prevalence.json").write_text(json.dumps(bypass_prevalence(), ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    probes = span_probes()
    (OUT / "span_probes.json").write_text(json.dumps(probes, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    homographs = sorted((f for f in nat if f in WORDS_EN and nat[f] >= HOMOGRAPH_MIN_NATIVE), key=lambda f: -nat[f])
    (OUT / "homographs.json").write_text(json.dumps(
        [{"form": f, "train_native": nat[f], "train_en": en[f], "native_share": nat[f] / (nat[f] + en[f])} for f in homographs],
        ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    lines = [f"train_v7 rows: {rows}; Latin plain forms: native {len(nat)}, en {len(en)}; homograph forms (in en_words, native >= {HOMOGRAPH_MIN_NATIVE}): {len(homographs)}", ""]
    for k, v in t.items():
        lines.append(f"## {k}")
        lines.append(", ".join(f"{x}={y:.4f}" if isinstance(y, float) else f"{x}={y}" for x, y in v.items() if not x.startswith("forms")))
        for title, key in (("gold hi/ta, tagger EN", "forms_native_said_en"), ("gold EN, tagger hi/ta", "forms_en_said_native")):
            lines += ["", f"top 60, {title}", "form | n | homograph | train native/en | example"]
            for r in v[key][:60]:
                lines.append(f"{r['form']} | {r['n']} | {'H' if r['homograph'] else ''} | {r['train_native']}/{r['train_en']} | {r['example']} [{r['index']}]")
        lines.append("")
    lines += ["## span / plain probes (frontend.renderer.render.render)"] + [f"{p['labels']} {p['text']!r} -> {p['out']!r}" for p in probes] + [""]
    if not a.skip_render:
        col = run_collisions(nat, en, ctx)
        (OUT / "collisions.json").write_text(json.dumps(col, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
        lines.append(f"## table collisions: {len(col)} forms (native >= {MIN_NATIVE}); lang bypass: {sum(c['lang_bypass'] for c in col)}")
        for c in col:
            ch = [p for p in c["probes"] if p["changed"] and p["baseline_clean"]]
            lines.append(f"{c['form']} (native {c['native']}, en {c['en']}) {'BYPASS ' if c['lang_bypass'] else ''}"
                         f"{'EN-ROW-FIRES-IF-TAGGED-EN ' if c['en_row_fires_when_tagged_en'] else ''}{'own-lang-row ' if c['own_language_row'] else ''}"
                         f"tables: {'; '.join(sorted({t['table'] for t in c['tables']}))}")
            for p in ch[:4]:
                lines.append(f"    tagged {p['tagged']:>2} gold {p['target_gold']}: {p['text']}  ->  {p['out']}")
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
