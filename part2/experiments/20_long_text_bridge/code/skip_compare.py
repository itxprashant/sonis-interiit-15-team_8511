"""Do the long-text fixes reduce skipped words? v1 (one call) vs v2 (phrase chunks) vs v3 (chunks + code floor), on the
gold-sentence listening set (2026-11-29; inference outputs only, Whisper-large-v3 = the PS's ASR).

  python train/pilots/skip_compare.py score   (GPU, SCORE_PART/SCORE_PARTS)  -> results/gold_listen/parts/
  python train/pilots/skip_compare.py report  (CPU)                          -> results/gold_listen/skip_compare.md

Clips: the NORMALISED-text outputs whose text has at least one code-heavy chunk (where skips concentrate).
Digit recall = min(1, heard / expected): expected = spelled digit words in the text (zero/oh ... nine, English, as the
normaliser writes digit strings); heard = digits Whisper wrote as numerals + digit words it wrote out. Whisper turns
"seven nine one" into "791", so CER over-counts errors on these clips; digit recall does not. CER (Whisper, PS
normalisation) is reported beside it. Paired PS bootstrap (Appendix A) of v3 - v2 and v3 - v1.
"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from common import ROOT, cer, safe  # noqa: E402

OUT = ROOT / "outputs" / "gold_listen"
RES = ROOT / "results" / "gold_listen"
VERS = {"v1_one_call": "gen_dev24", "v2_chunks": "gen_dev24_lf", "v3_chunks_codefloor": "gen_dev24_lf2",
        "v4_chunks_6s": "gen_dev24_lf_6s", "v4_chunks_4s": "gen_dev24_lf_4s"}   # v4: shorter chunks (2026-11-29 23:10)
# Round 3 (2026-11-30): SKIP_TAG=<tag> SKIP_VERS="name=dir,name=dir" scores those versions (plus v2, the frozen
# reference) into results/gold_listen/parts_<tag>/ and reports to skip_compare_<tag>.md.
TAG = os.environ.get("SKIP_TAG", "")
if TAG:
    VERS = {"v2_chunks": "gen_dev24_lf"} | dict(x.split("=", 1) for x in os.environ.get("SKIP_VERS", "").replace(",", "+").split("+") if x)   # "+": the job launcher's -v splits on ","
PARTS_DIR = RES / (f"parts_{TAG}" if TAG else "parts")
REPORT = RES / (f"skip_compare_{TAG}.md" if TAG else "skip_compare.md")
DIG = {"zero": 1, "oh": 1, "one": 1, "two": 1, "three": 1, "four": 1, "five": 1, "six": 1, "seven": 1, "eight": 1,
       "nine": 1}


def expected_digits(text):
    return sum(1 for w in re.findall(r"[A-Za-z]+", text) if w.lower() in DIG)


def heard_digits(hyp):
    return len(re.findall(r"[0-9]", hyp)) + expected_digits(hyp)


def clips():
    from train.pilots.longform import chunk_speed, split_text
    its = json.loads((OUT / "items.json").read_text())
    from train.pilots.longform import code_frac, SPW
    out = []
    for it in its:      # digit set: a code-heavy chunk + spelled digits; long set: every "longest" sentence
        dig = any(code_frac(t) >= 0.25 for t, _ in split_text(it["norm"])) and expected_digits(it["norm"]) > 0
        if dig or it["group"] == "longest":
            out.append({**it, "in_digit_set": dig})
    return out


def stage_score():
    from scoring.models import Whisper
    part, parts = int(os.environ.get("SCORE_PART", 0)), int(os.environ.get("SCORE_PARTS", 1))
    asr = Whisper()
    rows = []
    for it in clips()[part::parts]:
        for v, d in VERS.items():
            p = OUT / d / f"{safe(it['key'])}__norm.wav"
            if not p.exists():
                continue
            h = asr(p, it["tgt"])
            e = expected_digits(it["norm"])
            rows.append({"key": it["key"], "tgt": it["tgt"], "group": it["group"], "version": v, "hyp": h,
                         "in_digit_set": it["in_digit_set"],
                         "cer": cer(it["norm"], h), "exp_digits": e, "heard_digits": heard_digits(h),
                         "digit_recall": min(1.0, heard_digits(h) / e) if e else float("nan")})
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS_DIR / f"skip_{part}of{parts}.csv", index=False)


def stage_report():
    from train.eval.eval_cbt import ps_bootstrap
    d = pd.concat([pd.read_csv(f) for f in sorted(PARTS_DIR.glob("skip_*of*.csv"))])
    d.to_csv(PARTS_DIR.parent / (f"skip_compare_details_{TAG}.csv" if TAG else "skip_compare_details.csv"), index=False)
    vers = [v for v in VERS if v in set(d.version)]
    dg, lg = d[d.in_digit_set.astype(bool)], d[d.group == "longest"]
    md = ["# Long-text inference: skipped words on the gold sentences (normalised text)", "",
          "Whisper-large-v3 transcripts; predicted measures, no listening test. Digit set = clips with a code-heavy "
          "chunk and spelled digits; digit recall = spelled digits heard / in the text (numerals counted). Long set = "
          "every 'longest' sentence x 4 enrollees; CER there (PS normalisation; inflated by numerals, so compare "
          "versions, not absolute values).", "",
          "| version | digit recall (digit set) | all digits heard | CER (digit set) | CER (long set) | n digit / n long |",
          "|---|---|---|---|---|---|"]
    for v in vers:
        x, y = dg[dg.version == v], lg[lg.version == v]
        md.append(f"| {v} | {x.digit_recall.mean():.3f} | {(x.digit_recall >= 1).mean():.3f} | {x.cer.mean():.3f} | "
                  f"{y.cer.mean():.3f} | {len(x)} / {len(y)} |")
    md += ["", "Paired differences vs v2 (the frozen setting) and v1 (PS bootstrap, 95% CI):", ""]
    for a in vers:
        for b in ("v2_chunks", "v1_one_call"):
            if a == b or (a == "v2_chunks" and b == "v2_chunks"):
                continue
            for setname, sub, m in (("digit set", dg, "digit_recall"), ("long set", lg, "cer")):
                piv = sub.pivot_table(index="key", columns="version", values=m)
                if a not in piv or b not in piv:
                    continue
                x = (piv[a] - piv[b]).dropna()
                mean, lo, hi, n = ps_bootstrap(x.to_dict(), f"{a}-{b}-{m}-{setname}")
                md.append(f"- {a} minus {b}, {m} ({setname}): {mean:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={n})")
    md += ["", "Digit recall per language and group (digit set):", "",
           dg.pivot_table(index=["tgt", "group"], columns="version", values="digit_recall").round(3).to_markdown(),
           "", "CER per language (long set):", "",
           lg.pivot_table(index="tgt", columns="version", values="cer").round(3).to_markdown()]
    REPORT.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    {"score": stage_score, "report": stage_report}[sys.argv[1]]()
