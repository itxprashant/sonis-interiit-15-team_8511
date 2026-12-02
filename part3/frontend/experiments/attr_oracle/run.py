"""Attribute oracle (tagger v6, goal 2): how much does the renderer gain when it knows the gold v6 subclass context?

  python -m frontend.experiments.attr_oracle.run [--base outputs/holy/v5_val_base] [--gold outputs/tagger_v6/gold_attrs.json]
         [--labels LABELS_TAGGER_JSON ...]  [--keep DIR]

Arms (regex renderer, eval validation, e2e level with the given labels standing in for the tagger; xlit cache of --base):
  gold16            gold labels moved to v16 (tagger.experiments.attr_v6.gold_attrs), no attributes
  gold16+attrs      the same + gold attributes (RIME_ATTRS=1)
  each --labels F   a tagger's labels_tagger.json as is; if it has "attrs", also with RIME_ATTRS=1
Prints facts / names / others / reply and the per-class rows that moved. No GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from frontend.experiments.plain_fixes_ablation.run_table import FILES, parse, run


def arm(root, name, labels, base, attrs_on):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copy(base / f, d / f)
    with open(d / "labels_tagger.json", "w", encoding="utf-8") as _fh1:
        json.dump(labels, _fh1, ensure_ascii=False)
    env = dict(os.environ, OUT_DIR=str(d), SPLIT="validation", RIME_ATTRS="1" if attrs_on else "0")
    run(["run", "regex", "e2e"], env)
    run(["score"], env)
    return parse(d / "REPORT.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="outputs/holy/v5_val_base"); ap.add_argument("--gold", default="outputs/tagger_v6/gold_attrs.json")
    ap.add_argument("--labels", nargs="*", default=[]); ap.add_argument("--keep", default=None)
    a = ap.parse_args()
    base, root = Path(a.base), Path(a.keep or tempfile.mkdtemp(prefix="attr_oracle_"))
    with open(a.gold, encoding="utf-8") as _fh:
        g = json.load(_fh)
    arms = [("gold16", {"labels": {k: v["labels16"] for k, v in g.items()}}, False),
            ("gold16+attrs", {"labels": {k: v["labels16"] for k, v in g.items()}, "attrs": {k: v["attrs"] for k, v in g.items()}}, True)]
    for f in a.labels:
        lab = json.load(open(f, encoding="utf-8")); nm = Path(f).parent.name  # noqa: SIM115 - the handle is kept open or the call shares its statement
        arms.append((nm, lab, False))
        if lab.get("attrs"): arms.append((nm + "+attrs", lab, True))
    res = [(nm, *arm(root, nm.replace("+", "_"), lab, base, on)) for nm, lab, on in arms]
    print("| labels | e2e facts | names | others | reply |\n|---|---|---|---|---|")
    for nm, s, _ in res:
        print(f"| {nm} | " + " | ".join(s["regex@e2e"]) + " |")
    print("\nPer class where it moved vs the first arm (e2e):\n")
    for nm, _, cls in res[1:]:
        for k, x in res[0][2].items():
            y = cls.get(k)
            if y and x[2] != y[2]: print(f"- {nm}: {k[0]} {k[1]} (n={x[0]}): {x[2]} -> {y[2]}")
    print(f"\narm folders: {root}")


if __name__ == "__main__":
    main()
