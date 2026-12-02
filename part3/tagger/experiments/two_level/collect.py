"""Results table from the train.sh logs (one block per arm: `arm ...`, `dev span F1 {...}`, then the REPORT rows `| tagger |` and
`| regex@e2e |`). Reads logs on stdin (cat them over ssh), prints a markdown table, one row per arm in log order.

  ssh cluster 'cat W/tagger_v5/logs/tr_*.out' | python -m tagger.experiments.two_level.collect [--seeds]

--seeds also prints mean / min / max over arms that differ only by a `_s<N>` suffix (seed 4 = the arm without the suffix).
"""
from __future__ import annotations

import collections
import json
import re
import sys


def parse(text):
    arms, cur = [], None
    for line in text.splitlines():
        if line.startswith("arm "):
            m = re.match(r"arm (\S+) scheme (\S+) train (\d+) dev (\d+) labels \d+ steps (\d+) bs \d+ alpha (\S+)", line)
            if not m: continue
            cur = {"arm": m[1], "scheme": m[2], "n": int(m[3]), "steps": int(m[5]), "alpha": m[6]}; arms.append(cur)
        elif cur and line.startswith("dev span F1 "):
            f1 = json.loads(line[len("dev span F1 "):])
            cur["dev"] = 100 * sum(f1.values()) / len(f1)
        elif cur and line.startswith("| tagger |"):
            c = [x.strip() for x in line.strip("|").split("|")]
            cur["tag"] = (c[1], c[3], c[5])
        elif cur and line.startswith("| regex@e2e |"):
            c = [x.strip() for x in line.strip("|").split("|")]
            cur["e2e"] = (c[1], c[3], c[5], c[4].split()[0])
    return [a for a in arms if "e2e" in a]


def main():
    arms = parse(sys.stdin.read())
    print("| arm | scheme | train rows | steps | alpha | dev macro F1 | tag_ok facts / names / others | e2e facts | names | others | reply |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for a in arms:
        print(f"| {a['arm']} | {a['scheme']} | {a['n']:,} | {a['steps']} | {a['alpha']} | {a.get('dev', 0):.1f} | {' / '.join(a.get('tag', ('',) * 3))} | "
              + " | ".join(a["e2e"]) + " |")
    if "--seeds" in sys.argv:
        g = collections.defaultdict(list)
        for a in arms:
            g[re.sub(r"_s\d+$", "", a["arm"]).replace("e3_", "").replace("e1_", "").replace("e2_", "").replace("v5_plus_v1", "v5v1")].append(a)
        print("\n| arms (seeds) | n | e2e facts mean (min-max) | names | others |\n|---|---|---|---|---|")
        for k, v in g.items():
            if len(v) < 2: continue
            cols = []
            for i in range(3):
                xs = [float(a["e2e"][i]) for a in v]
                cols.append(f"{sum(xs) / len(xs):.1f} ({min(xs):.1f}-{max(xs):.1f})")
            print(f"| {k} | {len(v)} | " + " | ".join(cols) + " |")


if __name__ == "__main__":
    main()
