"""Part 3 rows of the mid-term `results.csv` (PS 8.1, guidelines 1.2) and Table 5 of the report, from one scored holy-bench run.

    python -m eval.runner.results_csv OUT.csv RUN_DIR [--tex OUT.tex] [--tex-detail OUT_DETAIL.tex] [--tex-classes OUT_CLASSES.tex]

The 511-reply test split of eval/data/clean only (264 hi-en + 247 ta-en). RUN_DIR is a bench run folder after `bench score` (rows from `rows/replies.csv`).
Columns: track, part, language, system, measure, value, n_items; values are fractions (0-1). `language` is hi-en, ta-en, or all (both pairs pooled over replies; the guidelines list only the two pairs).

Rows (15): only what the PS scores, `facts_and_names` (the heard reply score, strict verdict: per reply the share of its facts and
names right in the ASR transcript of the TTS audio, averaged over replies), for baseline, current and three controls (system
`control_*`): rules_only (no trained tagger), gold_tags (readers given the gold tags), gold_text (gold spoken text through the same
TTS and ASR). Mixed-language reading rows come from listeners (eval/experiments/mixed_reading_midterm/finalize.py); a rerun here keeps them.
No CI rows: the guidelines' format has no interval column. The CIs of the tables are the PS Appendix A bootstrap (`eval.scoring.appendix_a`, seed `CI_SEED`).

--tex writes the whole Table 5 (caption included) from OUT.csv itself, so the two cannot disagree: every cell is a CSV value
(Both = the `all` row). The caption's 95 % CIs (Appendix A bootstrap over replies, seed `CI_SEED`, default 4) are computed here from the same strict rows.

--tex-detail writes Table 6, the breakdown behind the PS measure, straight from RUN_DIR's rows (both pairs pooled): facts right in
the text sent to the TTS, facts and names right in the ASR transcript, and the reply score again for reference.

--tex-classes writes Table 7: per class (facts, names, then the unscored classes around them), the share our tagger types right,
and the share read right in text and heard, for ours and Sarvam-M.
"""
from __future__ import annotations

import csv
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

from eval.scoring import appendix_a

from .config import CI_SEED
from .systems import BASELINE_E2E, FINAL_E2E, RESULTS_ROWS

SYSTEMS = RESULTS_ROWS
REPLY = "reply_core_native"
PAIRS = ("hi-en", "ta-en", "all")      # all: both pairs pooled (mean over all replies), asked for beside the guidelines' two values


def _ci(x, measure, seed=CI_SEED):
    """(lo, hi): the Appendix A 95 % CI (eval.scoring.appendix_a) of the mean of x = {reply id: value}, NaNs dropped"""
    x = {i: float(v) for i, v in x.items() if pd.notna(v)}
    _, lo, hi = appendix_a.ci(seed, measure, x)
    return lo, hi


def _load(run: Path):
    return pd.read_csv(run / "rows" / "spans.csv"), pd.read_csv(run / "rows" / "replies.csv")


def _mean(v):
    v = pd.Series(v).dropna().astype(float)
    return (v.mean(), len(v)) if len(v) else None


def build(strict: Path):
    """-> (rows, ci) with ci[(system, pair)] = (low, high) of the strict heard reply score, for baseline and current"""
    _, R = _load(strict)
    ps, controls, ci = [], [], {}

    def put(dest, lang, system, measure, res):
        if res is not None: dest.append({"language": lang, "system": system, "measure": measure, "value": res[0], "n_items": res[1]})

    for sysname, label in SYSTEMS.items():
        main = label in ("baseline", "current")
        for lang in PAIRS:
            r = R[(R.system == sysname) & ((R.pair == lang) if lang != "all" else R.pair.isin(PAIRS[:2]))]
            put(ps if main else controls, lang, label, "facts_and_names", _mean(r[REPLY]))
            if main: ci[(label, lang)] = _ci(dict(zip(r.id, r[REPLY])), f"facts_and_names/{label}/{lang}")
    return ps + controls, ci


def write_csv(rows, out: Path):
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["track", "part", "language", "system", "measure", "value", "n_items"])
        for r in rows:
            w.writerow([1, 3, r["language"], r["system"], r["measure"], f"{r['value']:.4f}", r["n_items"]])


TEX_ROWS = [("baseline", "Sarvam-M (baseline)", False), ("current", "\\oursrow Ours", False), None,
            ("control_rules_only", "Rules only (no tagger)", True), ("control_gold_tags", "Gold tags", True),
            ("control_gold_text", "Ceiling (gold text)", True)]
TEX_COLS = [("facts_and_names", "hi-en"), ("facts_and_names", "ta-en"), ("facts_and_names", "all")]


def write_tex(csv_path: Path, ci: dict, out: Path):
    d = pd.read_csv(csv_path)

    def cell(system, measure, lang):
        x = d[(d.system == system) & (d.measure == measure)]
        if lang: x = x[x.language == lang]
        return 100 * (x.value * x.n_items).sum() / x.n_items.sum() if len(x) else None

    val = {(row[0], i): cell(row[0], m, l) for row in TEX_ROWS if row for i, (m, l) in enumerate(TEX_COLS)}
    c = {k: f"{100 * lo:.1f}--{100 * hi:.1f}" for k, (lo, hi) in ci.items()}
    caption = ("Part~3 facts and names (the PS measure) on the 519 test replies, \\%: per reply, the share of its facts and names "
               f"right in the ASR transcript of the TTS audio. Below the line, controls. 95\\% bootstrap CI over replies, Hi and Ta: ours {c[('current', 'hi-en')]} and {c[('current', 'ta-en')]}, "
               f"Sarvam-M {c[('baseline', 'hi-en')]} and {c[('baseline', 'ta-en')]}.")
    lines = ["% GENERATED by `python -m eval.runner.results_csv ... --tex` from docs/archive/midterm/results_part3.csv. Do not edit by hand.",
             "\\begin{table}[t]", "\\centering\\footnotesize\\tabstyle", "\\setlength{\\tabcolsep}{3pt}",
             f"\\caption{{{caption}}}", "\\label{tab:p3}", "\\begin{tabular}{lccc}", "\\toprule",
             "\\headrow \\hd{System} & \\hd{Hi--En} & \\hd{Ta--En} & \\hd{Both} \\\\", "\\midrule"]
    for row in TEX_ROWS:
        if row is None: lines.append("\\midrule"); continue
        sysname, label, grey = row
        cells = []
        for i in range(len(TEX_COLS)):
            v = val[(sysname, i)]
            t = "--" if v is None else str(Decimal(f"{v:.6f}").quantize(Decimal("0.1"), ROUND_HALF_UP))   # half-up: 0.9115 -> 91.2
            if not grey and v is not None and v == max(val[(s, i)] for s in ("baseline", "current")): t = f"\\textbf{{{t}}}"
            cells.append(f"\\color{{black!60}}{t}" if grey else t)
        lines.append(("\\color{black!60}" if grey else "") + label + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


DETAIL_COLS = [("Facts", "fact", "text_ok"), ("Facts", "fact", "heard_core_native"), ("Names", "name", "heard_core_native")]


def write_tex_detail(run: Path, out: Path):
    S, R = _load(run)
    S, R = S[S.pair.isin(PAIRS[:2])], R[R.pair.isin(PAIRS[:2])]
    val = {}
    for sysname, label in SYSTEMS.items():
        s, r = S[S.system == sysname], R[R.system == sysname]
        cols = [s[s.group == g][c].dropna().astype(float) for _, g, c in DETAIL_COLS] + [r[REPLY].dropna().astype(float)]
        val[label] = [100 * c.mean() if len(c) else None for c in cols]
    n_f = int(((S.system == FINAL_E2E) & (S.group == "fact")).sum()); n_n = int(((S.system == FINAL_E2E) & (S.group == "name")).sum())
    caption = (f"Part~3 breakdown on the same 519 test replies ({n_f} facts, {n_n} names), both pairs, \\%. Text: facts right in the text the "
               "frontend sends to the TTS. Heard: facts and names right in the ASR transcript of the TTS reading it. Reply: the PS measure "
               "of Table~\\ref{tab:p3}. Below the line, controls.")
    lines = ["% GENERATED by `python -m eval.runner.results_csv ... --tex-detail` from the scored run's rows. Do not edit by hand.",
             "\\begin{table}[t]", "\\centering\\footnotesize\\tabstyle", "\\setlength{\\tabcolsep}{4pt}",
             f"\\caption{{{caption}}}", "\\label{tab:p3-detail}", "\\begin{tabular}{lcccc}", "\\toprule",
             "\\headrow & \\hd{Text} & \\multicolumn{3}{c}{\\hd{Heard (TTS, then ASR)}} \\\\",
             "\\cmidrule(lr){2-2}\\cmidrule(l){3-5}",
             "\\headrow \\hd{System} & \\hd{Facts} & \\hd{Facts} & \\hd{Names} & \\hd{Reply} \\\\", "\\midrule"]
    for row in TEX_ROWS:
        if row is None: lines.append("\\midrule"); continue
        label, name, grey = row
        cells = []
        for i, v in enumerate(val[label]):
            t = "--" if v is None else str(Decimal(f"{v:.6f}").quantize(Decimal("0.1"), ROUND_HALF_UP))
            if not grey and v is not None and v == max(val[s][i] for s in ("baseline", "current")): t = f"\\textbf{{{t}}}"
            cells.append(f"\\color{{black!60}}{t}" if grey else t)
        lines.append(("\\color{black!60}" if grey else "") + name + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


CLASS_ROWS = [("fact", "MONEY", "Amount"), ("fact", "DATETIME", "Date, time"), ("fact", "RANGE", "Range"), ("fact", "PHONE", "Phone"),
              ("fact", "ID", "ID"), ("fact", "EMAIL", "Email, UPI"), ("name", "NAME", "Name"), None,
              ("other", "MEASURE", "Measure"), ("other", "ORDINAL", "Ordinal"), ("other", "FRACTION", "Fraction"),
              ("other", "ABBREVIATION", "Abbreviation")]


def write_tex_classes(run: Path, out: Path):
    S, _ = _load(run)
    S = S[S.pair.isin(PAIRS[:2])]
    f = lambda x, c: "--" if x[c].dropna().empty else str(Decimal(f"{100 * x[c].dropna().astype(float).mean():.6f}").quantize(Decimal("0.1"), ROUND_HALF_UP))
    lines = ["% GENERATED by `python -m eval.runner.results_csv ... --tex-classes` from the scored run's rows. Do not edit by hand.",
             "\\begin{table}[t]", "\\centering\\footnotesize\\tabstyle", "\\setlength{\\tabcolsep}{3.2pt}",
             ("\\caption{Part~3 per class on the 519 test replies, both pairs, \\%. Tag: our tagger gives the span its gold type. Text and "
             "heard as in Table~\\ref{tab:p3-detail}. Below the line, classes outside the PS facts, read but not scored by the PS.}"),
             "\\label{tab:p3-classes}", "\\begin{tabular}{lrcccccc}", "\\toprule",
             "\\headrow & & \\multicolumn{3}{c}{\\hd{Ours}} & \\multicolumn{2}{c}{\\hd{Sarvam-M}} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(l){6-7}",
             "\\headrow \\hd{Class} & \\hd{n} & \\hd{Tag} & \\hd{Text} & \\hd{Heard} & \\hd{Text} & \\hd{Heard} \\\\", "\\midrule"]
    for row in CLASS_ROWS:
        if row is None: lines.append("\\midrule"); continue
        g, c, name = row
        o = S[(S.system == FINAL_E2E) & (S.group == g) & (S.cls == c)]
        b = S[(S.system == BASELINE_E2E) & (S.group == g) & (S.cls == c)]
        lines.append(f"{name} & {len(o)} & {f(o, 'tag_ok')} & {f(o, 'text_ok')} & {f(o, 'heard_core_native')} & {f(b, 'text_ok')} & {f(b, 'heard_core_native')} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv):
    tex = detail = classes = None
    if "--tex-classes" in argv:
        i = argv.index("--tex-classes"); classes = Path(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    if "--tex-detail" in argv:
        i = argv.index("--tex-detail"); detail = Path(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    if "--tex" in argv:
        i = argv.index("--tex"); tex = Path(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    if len(argv) != 2: sys.exit(__doc__)
    rows, ci = build(Path(argv[1]))
    out = Path(argv[0])
    keep = [l for l in out.read_bytes().decode("utf-8").splitlines() if ",mixed_language_reading," in l] if out.exists() else []
    write_csv(rows, out)
    if keep:   # listener rows come from eval/experiments/mixed_reading_midterm, not from a bench run: keep them
        with open(out, "a", newline="", encoding="utf-8") as fh: fh.write("\r\n".join(keep) + "\r\n")
        print(f"kept {len(keep)} mixed_language_reading rows; rerun `python -m eval.experiments.mixed_reading_midterm.finalize` "
              "to put them back in their place and in the --tex table")
    print(f"{len(rows)} rows -> {argv[0]}")
    if tex: write_tex(Path(argv[0]), ci, tex); print(f"table -> {tex}")
    if detail: write_tex_detail(Path(argv[1]), detail); print(f"detail table -> {detail}")
    if classes: write_tex_classes(Path(argv[1]), classes); print(f"class table -> {classes}")


if __name__ == "__main__":
    main(sys.argv[1:])
