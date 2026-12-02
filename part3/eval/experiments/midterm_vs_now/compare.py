"""Tables for midterm_vs_now (README.md): every set x system, all from today's scorer's rows (rows/spans.csv, rows/replies.csv).

    python -m eval.experiments.midterm_vs_now.compare outputs/mid_vs_now [--out outputs/mid_vs_now/COMPARE.md]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from shared.rng import rng_for

# (label, run folder, system in that folder)
TEXT = [("mid-term, gold tags", "mid_s", "regex@decode"), ("now regex, gold tags", "now", "regex@decode"),
        ("now planner, gold tags", "now", "plan@decode"),
        ("mid-term (V2 + regex)", "mid_s", "regex@e2e"), ("V2 + today's renderer", "now_v2", "regex@e2e"),
        ("now (B0+attrs + regex)", "now", "regex@e2e"), ("now + planner P1", "now", "plan@e2e"),
        ("sarvam-m baseline", "mid_s", "baseline@e2e")]
HEARD = [("mid-term (V2 + regex)", "mid_s", "regex@e2e"), ("now (B0+attrs + regex)", "now", "regex@e2e"),
         ("now + planner P1", "now", "plan@e2e"), ("sarvam-m baseline", "mid_s", "baseline@e2e"), ("gold text (TTS/ASR ceiling)", "mid_s", "oracle")]
HEARD_COL = "core_native"


def load(d):
    p = d / "rows"
    if not (p / "spans.csv").exists(): return None, None
    return pd.read_csv(p / "spans.csv", low_memory=False), pd.read_csv(p / "replies.csv", low_memory=False)


def pct(x):
    x = pd.Series(x).dropna().astype(float)
    return f"{100 * x.mean():.1f}" if len(x) else "-"


def boot(a, b, iters=2000):
    """paired bootstrap over replies of mean(a - b), 95% interval"""
    rng = rng_for("mid_vs_now", "bootstrap"); d = (a - b).dropna().tolist(); n = len(d)
    if not n: return None
    m = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return 100 * sum(d) / n, 100 * m[int(.025 * iters)], 100 * m[int(.975 * iters)]


def set_tables(root, name):
    S = root / name
    runs = {k: load(S / k) for k in ("mid_s", "now", "now_v2")}
    L = [f"## {name}", ""]
    n = None
    for (_sp, rp) in runs.values():
        if rp is not None: n = rp[rp.system == rp.system.iloc[0]].groupby("pair").size().to_dict(); break
    L += [f"replies: {n}", "", "Text (strict Appendix B verdict), all / hi-en / ta-en:", "",
          "| system | facts | names | others | reply score |", "|---|---|---|---|---|"]
    for lab, run, sysn in TEXT:
        sp, rp = runs.get(run, (None, None))
        if sp is None or sysn not in set(sp.system): continue
        s, r = sp[sp.system == sysn], rp[rp.system == sysn]
        cell = lambda g: " / ".join(pct(x[x.group == g].text_ok) for x in (s, s[s.pair == "hi-en"], s[s.pair == "ta-en"]))  # noqa: B023 - closure left as written (frozen study)
        rep = " / ".join(pct(x.reply) for x in (r, r[r.pair == "hi-en"], r[r.pair == "ta-en"]))
        L.append(f"| {lab} | {cell('fact')} | {cell('name')} | {cell('other')} | {rep} |")
    sp, rp = runs["mid_s"]
    hc = f"heard_{HEARD_COL}"
    if sp is not None and hc in sp.columns and sp[hc].notna().any():
        L += ["", f"Heard (TTS -> ASR {HEARD_COL}); the mid-term headline 'facts and names' = heard reply score; all / hi-en / ta-en:", "",
              "| system | facts heard | names heard | reply score heard |", "|---|---|---|---|"]
        for lab, run, sysn in HEARD:
            sp, rp = runs.get(run, (None, None))
            if sp is None or sysn not in set(sp.system) or hc not in sp.columns: continue
            s, r = sp[sp.system == sysn], rp[rp.system == sysn]
            cell = lambda g: " / ".join(pct(x[x.group == g][hc]) for x in (s, s[s.pair == "hi-en"], s[s.pair == "ta-en"]))  # noqa: B023 - closure left as written (frozen study)
            rc = f"reply_{HEARD_COL}"
            rep = " / ".join(pct(x[rc]) for x in (r, r[r.pair == "hi-en"], r[r.pair == "ta-en"])) if rc in r.columns else "-"
            L.append(f"| {lab} | {cell('fact')} | {cell('name')} | {rep} |")
    # paired differences, reply score, vs the mid-term system
    mid = runs["mid_s"][1]; now = runs["now"][1]
    if mid is not None and now is not None:
        L += ["", "Paired difference vs the mid-term system (reply score, bootstrap 95% over replies):", ""]
        base = mid[mid.system == "regex@e2e"].set_index("id")
        for lab, sysn, col in (("now regex, text", "regex@e2e", "reply"), ("now + planner, text", "plan@e2e", "reply"),
                               ("now regex, heard", "regex@e2e", f"reply_{HEARD_COL}"), ("now + planner, heard", "plan@e2e", f"reply_{HEARD_COL}")):
            if col not in now.columns or col not in base.columns: continue
            x = now[now.system == sysn].set_index("id")[col]
            b = boot(x, base[col].reindex(x.index))
            if b: L.append(f"- {lab}: {b[0]:+.1f} [{b[1]:+.1f}, {b[2]:+.1f}]")
    if name.startswith("devr"):
        from eval.scoring import devr_meaning
        _, res = devr_meaning.report([str(S / k) for k in ("mid_s", "now", "now_v2") if (S / k).exists()])
        m = lambda v: f"{100 * sum(x[4] for x in v) / len(v):.1f}" if v else "-"
        L += ["", "dev-R meaning verdict (the planted item came out with the right meaning), all / hi-en / ta-en:", "",
              "| system | meaning verdict |", "|---|---|"]
        for lab, run, sysn in TEXT[:-1] + [("gold text (verdict control)", "mid_s", "oracle")]:
            v = res.get(f"{run}:{sysn}")
            if v: L.append(f"| {lab} | {' / '.join(m([x for x in v if p in x[0]]) for p in ('', 'hi-en', 'ta-en'))} |")
    return L + [""]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    order = ["clean_test", "handwritten_all", "devr_hold", "clean_validation", "devr_tune"]
    L = ["# Mid-term (12 Nov) vs now: every existing set", "", "Same scorer for every system (today's). Exposure of each set: README.md.", ""]
    for name in order:
        if (root / name).exists(): L += set_tables(root, name)
    text = "\n".join(L) + "\n"
    print(text)
    if a.out: Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
