import glob
import json

LAB = {"HI","TA","EN","NAME","ABBR","O","ID","UPI"} | {f"{t}.{l}" for t in ("AMT","DATE","TIME","NUM","PCT") for l in ("hi","en")}
with open("real_selected.json", encoding="utf-8") as opened:
    S = {c["id"]: c for c in json.load(opened)}
for f in sorted(glob.glob("gold_out/*.jsonl")):
    bad = 0; n = 0
    with open(f, encoding="utf-8") as handle:
        for l in handle:
            if not l.strip(): continue
            r = json.loads(l); n += 1; c = S[r["id"]]
            if len(r["labels"]) != len(c["tokens"]) or any(x not in LAB for x in r["labels"]) or \
               (c["pair"] == "ta-en" and any(x.endswith(".hi") for x in r["labels"])):
                bad += 1; print("BAD", f, r["id"], len(r["labels"]), len(c["tokens"]), [x for x in r["labels"] if x not in LAB][:5])
    print(f, n, "rows", bad, "bad")
