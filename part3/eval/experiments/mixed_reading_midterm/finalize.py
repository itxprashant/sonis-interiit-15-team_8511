"""Score the listener files and put the result into the mid-term deliverables. Safe to rerun as more files arrive.

    python -m eval.experiments.mixed_reading_midterm.finalize [ANSWERS_DIR] [--csv PATH] [--tex PATH] [--dry]

1. scored.json (next to this file): values, Appendix A CIs, listeners, per-question yes rates, skipped files.
2. docs/archive/midterm/results_part3.csv: drops any `mixed_language_reading` rows and inserts the new ones after the main
   `facts_and_names` rows (baseline, current). The other rows are kept byte for byte. `all` rows only when both pairs have listeners.
3. docs/archive/midterm/sections/tab-p3.tex (Table 5): adds a block label above the facts rows, a mixed-reading block below the controls,
   and one caption sentence. Every added line ends in `% mlr`, and the caption sentence starts with "Last block:", so a rerun
   replaces them. The generated facts part is not touched. If `eval.runner.results_csv --tex` regenerates the table, rerun this.
"""
from __future__ import annotations

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from shared.paths import ROOT

from .score import ANSWERS, HERE, MEASURE, compute, report, rows

CSV = ROOT / "docs" / "midterm" / "results_part3.csv"
TEX = ROOT / "docs" / "midterm" / "sections" / "tab-p3.tex"
TAG = " % mlr"
CAP = " Last block:"


def pct(x):
    return str(Decimal(f"{100 * x:.6f}").quantize(Decimal("0.1"), ROUND_HALF_UP))


def patch_csv(text, new_rows):
    nl = "\r\n" if "\r\n" in text else "\n"          # results_csv writes with the csv module: CRLF
    lines = [l for l in text.splitlines() if f",{MEASURE}," not in l]
    at = max(i for i, l in enumerate(lines) if ",current,facts_and_names," in l) + 1
    return nl.join(lines[:at] + new_rows + lines[at:]) + nl


def listeners_text(res):
    parts = []
    for p, name in (("hi-en", "Hi--En"), ("ta-en", "Ta--En")):
        if p in res["pairs"]:
            lo, hi = res["pairs"][p]["listeners_per_reply"]
            parts.append(f"{lo if lo == hi else f'{lo}--{hi}'} {name}")
    return " and ".join(parts)


def patch_tex(text, res):
    lines = [l for l in text.splitlines() if not l.endswith(TAG)]
    P = res["pairs"]
    both = "all" in P and "hi-en" in P and "ta-en" in P
    cols = [("hi-en", P.get("hi-en")), ("ta-en", P.get("ta-en")), ("all", P.get("all") if both else None)]

    def row(system, label):
        cells = []
        for _, r in cols:
            if r is None: cells.append("--"); continue
            v = r["systems"][system]["value"]
            t = pct(v)
            cells.append(f"\\textbf{{{t}}}" if v == max(r["systems"][s]["value"] for s in ("baseline", "current")) else t)
        return f"{label} & " + " & ".join(cells) + " \\\\" + TAG

    # 1. caption sentence
    i = next(k for k, l in enumerate(lines) if l.startswith("\\caption{"))
    cap = lines[i]
    if CAP in cap: cap = cap[:cap.index(CAP)] + "}"
    ref = P["all"] if both else next(iter(P.values()))
    c = {s: f"{100 * ref['systems'][s]['ci'][0]:.1f}--{100 * ref['systems'][s]['ci'][1]:.1f}" for s in ("current", "baseline")}
    n_rep = " + ".join(str(P[p]["n_items"]) for p in ("hi-en", "ta-en") if p in P)
    plural = "" if all(P[p]["listeners_per_reply"] == [1, 1] for p in ("hi-en", "ta-en") if p in P) else "s"
    sent = (f"{CAP} mixed-language reading (the PS measure): the share of listeners who pass a reply (right language, same person and "
            f"natural all yes), on {n_rep} test replies chosen for genuine language switching, {listeners_text(res)} listener{plural} per reply "
            f"(team members). 95\\% CI (PS Appendix~A bootstrap){', both pairs' if both else ''}: ours {c['current']}, Sarvam-M {c['baseline']}.")
    lines[i] = cap[:-1] + sent + "}"
    # 2. block label above the facts rows (first \midrule after the header row)
    h = next(k for k, l in enumerate(lines) if l.startswith("\\headrow"))
    lines.insert(h + 2, "\\multicolumn{4}{l}{\\textit{Facts and names (heard by ASR), 519 replies}} \\\\" + TAG)
    # 3. mixed-reading block before \bottomrule
    b = next(k for k, l in enumerate(lines) if l.startswith("\\bottomrule"))
    lines[b:b] = ["\\midrule" + TAG,
                  f"\\multicolumn{{4}}{{l}}{{\\textit{{Mixed-language reading (listeners), {n_rep} replies}}}} \\\\" + TAG,
                  row("baseline", "Sarvam-M (baseline)"), row("current", "\\oursrow Ours")]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", nargs="?", default=ANSWERS)
    ap.add_argument("--csv", default=CSV); ap.add_argument("--tex", default=TEX); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    res = compute(a.answers)
    report(res)
    if not res["pairs"]: raise SystemExit("no scorable listener files: nothing written")
    new = [r for r in rows(res) if ",all," not in r]   # submission CSV: the two pairs only (12 Nov)
    csv_out = patch_csv(Path(a.csv).read_bytes().decode("utf-8"), new)
    tex_out = patch_tex(Path(a.tex).read_text(encoding="utf-8"), res)
    if a.dry:
        print("\n--- csv ---\n" + csv_out + "--- tex ---\n" + tex_out); return
    (HERE / "scored.json").write_text(json.dumps(res, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    Path(a.csv).write_bytes(csv_out.encode("utf-8"))
    Path(a.tex).write_text(tex_out, encoding="utf-8")
    print(f"\nwrote {HERE / 'scored.json'}, {a.csv} ({len(new)} {MEASURE} rows), {a.tex}")


if __name__ == "__main__":
    main()
