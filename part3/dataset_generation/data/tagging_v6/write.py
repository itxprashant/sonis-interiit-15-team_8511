"""Gemma writes the v6 synthetic replies (D2 attribute cells + D3 look-alikes): the tagging_v5 writer with the v6 catalogue.

  python -m dataset_generation.data.tagging_v6.write --n N --out synth6_raw.jsonl --url URL [--workers 256] [--dry]

Every brief: 1-2 D2 targets + 1 D3 look-alike (v5 used a confuser in half the briefs). RNG "tagging_v6_synth"; brief ids v6s:...
Rows: `python -m dataset_generation.data.tagging_v5.rows synth --raw synth6_raw.jsonl --out rows_synth6.jsonl`.
"""
from dataset_generation.data.tagging_v5 import write as W
from shared.rng import rng_for

from .targets import TARGETS


def briefs(n):
    rng = rng_for("tagging_v6_synth", "briefs")
    main_all = sorted(k for k in TARGETS if TARGETS[k][0] != "confuser")
    mains = {p: [k for k in main_all if p == "hi-en" or not k.endswith("_hi")] for p in ("hi-en", "ta-en")}   # *_hi cells: hi-en only
    conf = sorted(k for k in TARGETS if TARGETS[k][0] == "confuser"); cw = [TARGETS[k][1] for k in conf]
    out = []
    for i in range(n):
        pair = "hi-en" if i % 2 == 0 else "ta-en"
        main = mains[pair]; mw = [TARGETS[k][1] for k in main]
        t = list(dict.fromkeys(rng.choices(main, weights=mw, k=rng.choice([1, 2])) + rng.choices(conf, weights=cw, k=1)))
        sc = W.SCRIPTS[pair]; s = rng.choices(sc, weights=[x[1] for x in sc])[0]
        out.append({"brief_id": f"v6s:{pair}:{i:06d}", "pair": pair, "domain": rng.choice(W.DOMAINS), "register": rng.choice(W.REGISTERS),
                        "act": rng.choice(W.ACTS), "script": s[0], "script_text": s[2], "targets": t, "n_words": rng.choice([10, 15, 20, 25, 30, 38])})
    return out


W.TARGETS = TARGETS
W.briefs = briefs

if __name__ == "__main__":
    W.main()
