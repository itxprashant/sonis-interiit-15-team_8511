"""Pick the best of several runs (a learning-rate sweep) by dev macro-F1 and expose it as one folder.

    python -m tagger.experiments.final_v7.select_lr --runs RUN_A RUN_B ... --out RUN_BEST

Reads each run's dev.jsonl (one line per checkpoint step), takes the (run, step) with the highest macro_f1 whose ckpt_<step>.pt exists,
and makes RUN_BEST/ with ckpt_best.pt, meta.json and the tokenizer files linked to that run (V7Tagger loads it as any checkpoint) and
selection.json (every run's best step and score). Ensembles: --fits DIR_A DIR_B ... picks the fit.json with the highest `linear`
dev accuracy and links its vote.json / linear.json / combiner.pt instead. Dev only: the eval sets are never read here.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def link(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink(): dst.unlink()
    os.symlink(src.resolve(), dst)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[]); ap.add_argument("--fits", nargs="*", default=[])
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    table = {}
    if a.fits:
        for f in map(Path, a.fits):
            p = f / "fit.json"
            if p.exists(): table[str(f)] = json.load(open(p))
        if not table: raise SystemExit("no fit.json found")
        best = max(table, key=lambda k: table[k]["linear"])
        for name in ("vote.json", "linear.json", "combiner.pt", "fit.json"):
            link(Path(best) / name, a.out / name)
        json.dump({"picked": best, "by": "dev token accuracy of the linear combiner", "fits": table}, open(a.out / "selection.json", "w"), indent=1)
        print("picked", best, table[best]); return
    best = None
    for r in map(Path, a.runs):
        p = r / "dev.jsonl"
        if not p.exists(): table[str(r)] = None; continue
        rows = [json.loads(l) for l in open(p) if l.strip()]
        rows = [x for x in rows if (r / f"ckpt_{x['step']}.pt").exists()]
        if not rows: table[str(r)] = None; continue
        top = max(rows, key=lambda x: x["macro_f1"])
        table[str(r)] = {"step": top["step"], "macro_f1": top["macro_f1"], "last_macro_f1": rows[-1]["macro_f1"]}
        if best is None or top["macro_f1"] > best[2]: best = (r, top["step"], top["macro_f1"])
    if best is None: raise SystemExit("no run has a dev score and a checkpoint")
    r, step, _ = best
    link(r / f"ckpt_{step}.pt", a.out / "ckpt_best.pt")
    for f in r.iterdir():
        if f.name == "meta.json" or f.name.startswith(("tokenizer", "special_tokens", "vocab", "spm", "sentencepiece")): link(f, a.out / f.name)
    json.dump({"picked": str(r), "step": step, "by": "dev macro_f1 (v5dev)", "runs": table}, open(a.out / "selection.json", "w"), indent=1)
    print("picked", r, step, table[str(r)])


if __name__ == "__main__":
    main()
