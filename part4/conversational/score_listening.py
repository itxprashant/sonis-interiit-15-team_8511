"""Agreement of native listeners with the prompt style and with the metric.

    python score_listening.py --pack <tts folder> --answers answers_*.csv --model wavlm+timing
"""
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--answers", nargs="+", required=True)
    ap.add_argument("--model", default="wavlm+timing")
    a = ap.parse_args()
    key = pd.read_csv(a.pack + "/listen_key.csv")
    s = pd.read_csv(a.pack + "/scores.csv")
    x = pd.concat([pd.read_csv(f) for f in a.answers]).merge(key, on="pair")
    p = {k: v for k, v in zip(s.key, s["p_" + a.model])}
    x["lang"] = x.pair.str[:2]
    x = x[x.answer.isin(["A", "B"])].copy()
    x["human_picked_extempore"] = [r[r.answer] == "Extempore" for _, r in x.iterrows()]
    x["model_choice"] = ["A" if p.get(f"{r.pair}_{r.A}", 0) > p.get(f"{r.pair}_{r.B}", 0) else "B" for r in x.itertuples()]
    x["model_agrees"] = x.model_choice == x.answer
    print(x.groupby("lang")[["human_picked_extempore", "model_agrees"]].mean().round(3))
    print("per rater"); print(x.groupby(["lang", "rater"])[["human_picked_extempore", "model_agrees"]].agg(["mean", "size"]).round(3))


if __name__ == "__main__":
    main()
