"""Load the trained adapter through ranker.FreqRanker and score a test file; must match the training run's final.json.
    python -m spelling_ranker.freq_large.check <run_dir> <base_enc> <test.jsonl> [--n 0]"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranker import FreqRanker  # noqa: E402
from keys import eq2  # noqa: E402  (train/ is on the path via ranker)

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("base"); ap.add_argument("test"); ap.add_argument("--n", type=int, default=0)
a = ap.parse_args()
rk = FreqRanker.load(a.run, a.base)
rows = [json.loads(l) for l in open(a.test, encoding="utf-8")]
rows = rows[:a.n] if a.n else rows
tot, ok, fb, fb_wrong = {}, {}, {}, {}
for L in ("hi", "ta"):
    R = [r for r in rows if r["lang"] == L]
    out = []
    for s in range(0, len(R), 256):
        part = R[s:s + 256]
        for r in part:
            ctx = r["left"] + [r["orig"]] + r["right"]
            out += rk.rank(L, ctx, [(len(r["left"]), r["orig"], list(zip(r["cands"], r["feat"])))])
    tot[L] = len(R); right = [eq2(L, o["pick"]) == eq2(L, r["gold"]) for o, r in zip(out, R)]; ok[L] = sum(right)
    fb[L] = sum(o["fallback"] for o in out); fb_wrong[L] = sum(o["fallback"] and not g for o, g in zip(out, right))
    print(L, f"n {tot[L]}  ranker right {100 * ok[L] / max(1, tot[L]):.2f}%  sent to fallback {100 * fb[L] / max(1, tot[L]):.1f}%"
             f"  (of the ranker's errors, sent: {100 * fb_wrong[L] / max(1, tot[L] - ok[L]):.0f}%)", flush=True)
fin = Path(a.run) / "final.json"
if fin.exists():
    f = json.load(open(fin)); n = Path(a.test).stem
    if n in f: print("training run's final.json", n, {L: f[n][L]["ok"] for L in ("hi", "ta") if L in f[n]})
