"""Comparison table for the codebook systems on v4 (CPU, seconds): python table.py [--name base]

Per target language every metric with n; enrollment x target grids of WavLM-SV, ECAPA, CER and MMS-LID; paired
differences (95 % percentile bootstrap, 2000 resamples, over items) of each codebook system against the random-bank
control (cb_rand) and against the IndicTTS donor (mix), on all items, on the hi + ta targets and per target language.
Writes results/eval_v4/<name>/{table.md, means.csv, paired.csv} from the details_*.csv files (the per-item source).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from paths import RES  # noqa: E402
from common import boot  # noqa: E402

SYSTEMS = [("IndicTTS donor (current)", "mix"), ("codebook: random donor", "cb_rand"),
           ("codebook: nearest donor", "cb_nn_mixed"), ("codebook: best of top-5 after conversion", "cb_top5_mixed"),
           ("codebook: nearest under the EER guard", "cb_nn"), ("codebook: top-5 under the EER guard", "cb_top5")]
M = ["sim", "ecapa", "cer", "lid_tgt", "ecapa_nat", "ecapa_nat_x", "sim_nat_x"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base")
    a = ap.parse_args()
    R = RES / "eval_v4" / a.name
    d = pd.concat([pd.read_csv(p) for p in sorted(R.glob("details_*.csv"))])
    have = [(lab, p) for lab, p in SYSTEMS if p in set(d.prompt)]
    lab = dict(have)
    md, rows = [f"# Codebook donors on v4 ({a.name} OmniVoice, base Seed-VC)", ""], []
    for tl in ["hi", "ta", "en", "hi+ta", "all"]:
        sel = d if tl == "all" else d[d.tgt.isin(tl.split("+"))]
        t = sel.groupby("prompt")[M + ["donor_score", "conv_score"]].mean()
        t.insert(0, "n", sel.groupby("prompt").size())
        t = t.reindex([p for _, p in have])
        t.index = [k for k, _ in have]
        rows.append(t.assign(target=tl))
        md += [f"## Target {tl}: means", t.round(4).to_markdown(), ""]
    pd.concat(rows).to_csv(R / "means.csv")
    for m, name in [("sim", "WavLM-SV to enrollment"), ("ecapa", "ECAPA to enrollment"), ("cer", "CER"),
                    ("lid_tgt", "MMS-LID p(target)")]:
        md.append(f"## {name}: enrollment (rows) x target (columns), n = 40 per cell")
        for k, p in have:
            g = d[d.prompt == p].pivot_table(index="src", columns="tgt", values=m, aggfunc="mean")
            md += [f"**{k}**", g.reindex(index=["hi", "ta", "en"], columns=["hi", "ta", "en"]).round(4).to_markdown(),
                   ""]
    w = {m: d.pivot_table(index="key", columns="prompt", values=m) for m in M}
    tgt = d.drop_duplicates("key").set_index("key").tgt
    out = []
    for ref in ["cb_rand", "mix"]:
        if ref not in lab.values():
            continue
        for k, p in have:
            if p == ref or p == "mix":
                continue
            for sl in ["all", "hi+ta", "hi", "ta", "en"]:
                keys = tgt.index if sl == "all" else tgt.index[tgt.isin(sl.split("+"))]
                r = {"system": k, "vs": next(x for x, y in have if y == ref), "slice": sl}
                for m in M:
                    x = (w[m][p] - w[m][ref]).reindex(keys).dropna().values
                    mu, lo, hi = boot(x, n=2000)
                    r["n"] = len(x)
                    r[m] = f"{mu:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                out.append(r)
    paired = pd.DataFrame(out)
    paired.to_csv(R / "paired.csv", index=False)
    if len(paired):
        md += ["## Paired differences (system minus reference), mean [95 % CI]", paired.to_markdown(index=False), ""]
    (R / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
