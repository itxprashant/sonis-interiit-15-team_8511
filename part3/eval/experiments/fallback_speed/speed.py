"""Time one fallback reading at a time under one decode setup, and save the readings.

    MODE=base|fast|loop[+jump][+tail][+static][+compiled][+bg]  ESC_ATTN=eager|sdpa  python -m eval.experiments.fallback_speed.speed <out.json> <requests.jsonl> [more ...]
    python -m eval.experiments.fallback_speed.speed table <base.json> <other.json> ...

Each span goes through ``Escalator.read`` alone (ESC_BATCH=1 for ``base``), so the time is what a caller waits for one
span: options made by code, prompt, model, checks. ``N`` caps the spans (default 60). ``base`` is ``HFProposer``,
``fast`` is ``FastProposer`` as shipped, ``loop+...`` switches its parts on one by one. ``table`` prints the comparison and how many readings match the first file.
"""
import json
import os
import statistics
import sys
import time


def table(paths):
    runs = [json.load(open(p, encoding="utf-8")) for p in paths]  # noqa: SIM115 - handle kept open or lazy (frozen study)
    base = runs[0]["readings"]
    keys = ["render", "tokenise", "compile", "first pass", "model", "grammar"]
    print("| setup | median ms | p90 ms | mean ms | passes | new tokens | " + " | ".join(k + " ms" for k in keys) + " | same reading as first |")
    print("|---|---|---|---|---|---|" + "---|" * len(keys) + "---|")
    for r in runs:
        w = sorted(r["wall"]); t = r["times"]
        mean = lambda k: (f"{statistics.mean(x[k] for x in t if k in x):.1f}" if any(k in x for x in t) else "-")  # noqa: B023 - closure left as written (frozen study)
        ms = lambda k: (f"{1000 * statistics.mean(x.get(k, 0) for x in t):.1f}" if any(k in x for x in t) else "-")  # noqa: B023 - closure left as written (frozen study)
        same = sum(a == b for a, b in zip(base, r["readings"]))
        print(f"| {r['name']} | {1000 * statistics.median(w):.0f} | {1000 * w[int(0.9 * (len(w) - 1))]:.0f} | {1000 * statistics.mean(w):.0f} | "
              f"{mean('passes')} | {mean('new tokens')} | " + " | ".join(ms(k) for k in keys) + f" | {same}/{len(base)} |")
    for r in runs[1:]:
        for i, (a, b) in enumerate(zip(base, r["readings"])):
            if a != b:
                print(f"  differs [{r['name']}] {runs[0]['spans'][i]!r}: {a!r} -> {b!r}")


def main():
    if sys.argv[1] == "table":
        return table(sys.argv[2:])
    from eval.runner.config import env_path
    from frontend.fallback import Escalator
    mode, out = os.environ.get("MODE", "base"), sys.argv[1]
    shots, style = int(os.environ.get("ODD_SHOTS", "26")), os.environ.get("ODD_STYLE", "system")
    shots = None if shots < 0 else shots                                 # -1: the short ordinary prompt (a smoke test on a small machine)
    attn = os.environ.get("ESC_ATTN", "eager" if mode == "base" else "sdpa")
    name = os.environ.get("NAME") or f"{mode} {attn}"
    if mode == "base":
        from frontend.fallback.propose import HFProposer
        pr = HFProposer(env_path("FB_LLM"), k=1, n_shots=14, odd_shots=shots, odd_style=style, max_new=64, attn=attn)
    else:
        from frontend.fallback.fast import FastProposer
        f = set(mode.split("+"))                                         # fast, or loop [+jump] [+tail] [+static] [+compiled] [+bg]
        on = lambda x: "fast" in f or x in f
        pr = FastProposer(env_path("FB_LLM"), n_shots=14, odd_shots=shots, odd_style=style, max_new=64, record=True, attn=attn,
                          jump=on("jump"), tail=on("tail"), static=on("static") or on("compiled"), compiled=on("compiled"),
                          background=on("bg"))
    esc = Escalator(pr)
    rows = [json.loads(l) for p in sys.argv[2:] for l in open(p, encoding="utf-8")][:int(os.environ.get("N", "60"))]  # noqa: SIM115 - handle kept open or lazy (frozen study)
    reqs = [{"words": r["words"], "start": r["start"], "end": r["end"], "pair": r["pair"], "tag": r["tag"], "lang": r["lang"], "reason": "parse",
                 "hint": r["tag"], "lang_hint": r["lang"]} for r in rows]
    for pair in sorted({r["pair"] for r in reqs}):                       # warm up: model, prefix cache, grammar compiler
        for r in [x for x in reqs if x["pair"] == pair][:int(os.environ.get("WARM", "2"))]:
            esc.read([r])
    if mode != "base":
        print(f"warm: {pr.warm():.1f} s", flush=True)
        pr.times.clear()
    wall, readings = [], []
    for r in reqs:
        t0 = time.perf_counter(); d = esc.read([r])[0]; wall.append(time.perf_counter() - t0)
        readings.append(d["reading"])
    res = {"name": name, "wall": wall, "readings": readings, "times": getattr(pr, "times", []), "spans": [r["span"] for r in rows]}
    with open(out, "w", encoding="utf-8") as _fh:
        json.dump(res, _fh, ensure_ascii=False, sort_keys=True)
    w = sorted(wall)
    print(f"{name}: {len(reqs)} spans, median {1000 * statistics.median(w):.0f} ms, p90 {1000 * w[int(0.9 * (len(w) - 1))]:.0f} ms", flush=True)


if __name__ == "__main__":
    main()
