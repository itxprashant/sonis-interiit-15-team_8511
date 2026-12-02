"""Rerun an ablation table on eval validation from a finished bench dir (no GPU): python -m
frontend.experiments.plain_fixes_ablation.run_table --base outputs/holy/v5_val_base --labels PATH_TO/labels_tagger.json
Each arm = env flags -> a re-render of regex@decode (gold tags) and regex@e2e (the given tagger labels) -> score.
--arms plain|source|all picks the table; prints markdown (facts / names / others / reply score, then per class)."""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ARMS = {"plain": [("old route (RIME_PLAIN_FIXES=0)", {"RIME_PLAIN_FIXES": "0"}),
                  ("plain fixes, no plain short forms (RIME_PLAIN_SHORT=0)", {"RIME_PLAIN_SHORT": "0"}),
                  ("current: plain short forms + unit guard", {})],
        "source": [("source_reader off", {}), ("source_reader on", {"RIME_SOURCE_READER": "1"})]}
FILES = ["items.json", "xlit_decode.json", "xlit_e2e.json"]


def run(args, env):
    subprocess.run([sys.executable, "-m", "eval.runner.bench", *args], env=env, check=True, stdout=subprocess.DEVNULL)


def parse(report):
    t = Path(report).read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"^\| (regex@(?:decode|e2e)) \| ([\d.]+) \| [^|]* \| ([\d.]+) \| ([\d.]+ \([\d.–]+\)) \| ([\d.]+) \|", t, re.MULTILINE):
        out[m[1]] = (m[2], m[3], m[5], m[4])
    cls = {}
    for m in re.finditer(r"^\| (fact|other|name) \| (\S+) \| (\d+) \| \S+ \| ([\d.]+) \| ([\d.]+) \|", t, re.MULTILINE):
        cls[(m[1], m[2])] = (m[3], m[4], m[5])
    return out, cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="outputs/holy/v5_val_base")
    ap.add_argument("--labels", default=None, help="labels_tagger.json (default: the one in --base)")
    ap.add_argument("--arms", default="all", choices=["plain", "source", "all"])
    ap.add_argument("--keep", default=None, help="keep the arm folders under this directory")
    a = ap.parse_args()
    base = Path(a.base)
    labels = Path(a.labels) if a.labels else base / "labels_tagger.json"
    which = ["plain", "source"] if a.arms == "all" else [a.arms]
    root = Path(a.keep or tempfile.mkdtemp(prefix="ablation_"))
    for w in which:
        res = []
        for name, flags in ARMS[w]:
            d = root / f"{w}_{len(res)}"
            d.mkdir(parents=True, exist_ok=True)
            for f in FILES:
                shutil.copy(base / f, d / f)
            shutil.copy(labels, d / "labels_tagger.json")
            env = dict(os.environ, OUT_DIR=str(d), SPLIT="validation", **flags)
            for lv in ("decode", "e2e"):
                run(["run", "regex", lv], env)
            run(["score"], env)
            res.append((name, *parse(d / "REPORT.md")))
        print(f"\n### {w}: facts / names / others / reply score (validation)\n")
        print("| arm | decode facts | names | others | reply | e2e facts | names | others | reply |\n|---|---|---|---|---|---|---|---|---|")
        for name, s, _ in res:
            print(f"| {name} | " + " | ".join(s["regex@decode"]) + " | " + " | ".join(s["regex@e2e"]) + " |")
        print("\nPer class where it moved (decode a -> b | e2e a -> b):\n")
        for k in res[0][2]:
            x, y = res[0][2][k], res[1][2].get(k)
            if y and x != y:
                print(f"- {k[0]} {k[1]} (n={x[0]}): decode {x[1]} -> {y[1]} | e2e {x[2]} -> {y[2]}")


if __name__ == "__main__":
    main()
