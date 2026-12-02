"""Short-form sense bench: the span renderer's rules vs MuRIL fill-in-the-middle vs both, on dev-S gold rows (README.md).

    python -m frontend.experiments.short_sense_rerank.bench --out outputs/short_sense_rerank          # score every row
    python -m frontend.experiments.short_sense_rerank.bench --out outputs/short_sense_rerank --report  # tables from rows.jsonl

Per row: the rules' reading (target labelled B-SHORT.en, the rest by the rules-only tagger: ``rules``; every label from the
rules-only tagger: ``rules_rt``) and MuRIL's log-probability of every expansion put in place of the form (variants below).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import time
from pathlib import Path

from shared.paths import EVAL_DATA, OUTPUTS
from shared.rng import rng_for

FAMILIES = {
    "F_dr": {"doctor": ["doctor"], "debit": ["debit"], "drive": ["drive"], "dear": ["dear"]},
    "F_st": {"saint": ["saint"], "street": ["street"], "station": ["station"]},
    "F_dt": {"dated": ["dated"], "district": ["district"]},
    "F_cr": {"credit": ["credit"], "crore": ["crore"]},
    "F_sec": {"second": ["second", "seconds"], "secretary": ["secretary"], "section": ["section"], "sector": ["sector"]},
    "F_pt": {"pandit": ["pandit"], "patient": ["patient"], "point": ["point"]},
    "F_col": {"colonel": ["colonel"], "colony": ["colony"], "column": ["column"]},
    "F_sr": {"senior": ["senior"], "serial": ["serial"]},
    "F_min": {"minimum": ["minimum"], "minutes": ["minute", "minutes"]},
}
RULES_LACK = {"dear", "station", "patient", "colony", "serial"}       # senses no rule of the renderer says (README)
WORD_SENSE = {v: s for fam in FAMILIES.values() for s, vs in fam.items() for v in vs}
VARIANTS = ("pll_sum", "pll_mean", "l2r_sum", "l2r_mean", "all_sum", "all_mean")
TAUS = {"sum": [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8], "mean": [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]}
WINDOW = 40                                                             # words of context on each side of the form
_PUNCT = ".,!?;:()\"'“”‘’-"


# ------------------------------------------------------------------------------------------------------------------ rows
def load_rows():
    rows = [json.loads(l) for l in (EVAL_DATA / "senses_probe" / "rows.jsonl").open(encoding="utf-8")]
    return [r for r in rows if r["family"] in FAMILIES and r["end"] - r["start"] == 1]


def _sense_of_text(text: str, written: str):
    """the family sense a rendered span says; None: said as written; 'other': said, but as no sense (letters, secondary)"""
    for w in text.split():
        s = WORD_SENSE.get(w.strip(_PUNCT).lower())
        if s:
            return s
    norm = lambda s: re.sub(r"[^\w]", "", s.lower())
    return None if norm(text) == norm(written) or not text.strip() else "other"


# ----------------------------------------------------------------------------------------------------------------- rules
def rules_reading(words: list[str], i: int, pair: str, force_short: bool) -> dict:
    """-> dict(sense, how): the planner (D13) then the span renderer, the target's reading read off the trace"""
    from frontend.planner.plan import plan
    from frontend.renderer.render import render as span_render
    from tagger.rule_tagger import rule_labels
    labels = rule_labels(list(words), pair)
    if force_short:
        labels[i] = "B-SHORT.en"
        if i + 1 < len(labels) and labels[i + 1].startswith("I-"):  # the span the target began goes on as its own span
            labels[i + 1] = "B-" + labels[i + 1][2:]
    p = plan(list(words), labels, pair)
    for d in p.decisions:
        if d.get("at") == i:
            m = d.get("meaning")
            return {"sense": WORD_SENSE.get(str(m).lower(), "other") if m else "other", "how": f"plan:{d.get('decision')}"}
    if i not in p.src:
        return {"sense": "other", "how": "plan:moved"}
    j = p.src.index(i)
    tr: dict = {}
    span_render(" ".join(p.words), p.labels, pair, trace=tr, v14=any("ABBREVIATION" in l for l in p.labels))
    for rec in tr.get("rendered", []):
        if rec["i"] <= j < rec["j"]:
            text = rec.get("text") or ""
            return {"sense": _sense_of_text(text, rec.get("written", words[i])), "how": f"span:{rec['leaf']}", "text": text}
    return {"sense": None, "how": "plain"}


# ------------------------------------------------------------------------------------------------------------------- MLM
class Scorer:
    """MuRIL log-probability of a candidate's subwords in the sentence (fill in the middle)."""

    def __init__(self, name: str = "google/muril-base-cased"):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForMaskedLM.from_pretrained(name).eval()

    def _encode(self, text: str, cs: int, ce: int):
        enc = self.tok(text, return_offsets_mapping=True, truncation=True, max_length=320)
        idx = [k for k, (a, b) in enumerate(enc["offset_mapping"]) if b > a and a < ce and b > cs]
        return enc["input_ids"], idx

    def _logp(self, seqs: list[tuple[list[int], list[int]]]) -> list[list[float]]:
        """seqs: (input_ids with masks, positions to read) -> the log p of the original id at each position"""
        if not seqs:
            return []
        torch = self.torch
        n = max(len(s[0]) for s in seqs)
        ids = torch.full((len(seqs), n), self.tok.pad_token_id)
        att = torch.zeros((len(seqs), n), dtype=torch.long)
        for b, (x, _) in enumerate(seqs):
            ids[b, : len(x)] = torch.tensor(x)
            att[b, : len(x)] = 1
        with torch.inference_mode():
            lp = torch.log_softmax(self.model(input_ids=ids, attention_mask=att).logits, -1)
        return [[float(lp[b, pos, tgt]) for pos, tgt in reads] for b, (_, reads) in enumerate(seqs)]

    def score(self, texts: list[tuple[str, int, int]]) -> tuple[list[dict], dict]:
        """texts: (sentence with the candidate, candidate start, end) -> per candidate {variant: score}, ms per group"""
        mask = self.tok.mask_token_id
        enc = [self._encode(*t) for t in texts]
        groups = {"pll": [], "l2r": [], "all": []}
        for c, (ids, idx) in enumerate(enc):
            for k in idx:                                            # PLL: one subword masked at a time
                x = list(ids); x[k] = mask
                groups["pll"].append((c, x, [(k, ids[k])]))
            for t, k in enumerate(idx):                              # l2r: the subword and the ones after it masked
                x = list(ids)
                for kk in idx[t:]:
                    x[kk] = mask
                groups["l2r"].append((c, x, [(k, ids[k])]))
            x = list(ids)                                            # all: every subword masked, one pass
            for k in idx:
                x[k] = mask
            groups["all"].append((c, x, [(k, ids[k]) for k in idx]))
        out = [collections.defaultdict(list) for _ in texts]
        ms = {}
        for g, items in groups.items():
            t0 = time.perf_counter()
            got = self._logp([(x, reads) for _, x, reads in items])
            ms[g] = (time.perf_counter() - t0) * 1000
            for (c, _, _), lps in zip(items, got):
                out[c][g] += lps
        scores = []
        for c in range(len(texts)):
            d = {}
            for g in groups:
                lps = out[c][g]
                d[f"{g}_sum"] = sum(lps) if lps else -1e9
                d[f"{g}_mean"] = sum(lps) / len(lps) if lps else -1e9
            d["n_sub"] = len(enc[c][1])
            scores.append(d)
        return scores, ms


def _shape(cand: str, surface: str) -> str:
    return cand[:1].upper() + cand[1:] if surface[:1].isupper() else cand


def candidates(r: dict) -> list[tuple[str, str, str, int, int]]:
    """-> (sense, candidate word, sentence, start, end) for every expansion of the row's family, put in place of the form"""
    words = r["text"].split()
    i = r["start"]
    lo, hi = max(0, i - WINDOW), min(len(words), i + WINDOW + 1)
    tok = words[i]
    core = r["surface"].rstrip(".")
    m = re.search(re.escape(core) + r"(s(?![A-Za-z]))?\.?", tok) or re.search(re.escape(core) + r"(s(?![A-Za-z]))?\.?", tok, re.IGNORECASE)
    assert m, (r["id"], tok, core)
    head = " ".join(words[lo:i]) + (" " if i > lo else "") + tok[: m.start()]
    tail = tok[m.end():] + (" " if i + 1 < hi else "") + " ".join(words[i + 1: hi])
    out = []
    for sense, forms in FAMILIES[r["family"]].items():
        for f in forms:
            c = _shape(f, core)
            out.append((sense, c, head + c + tail, len(head), len(head) + len(c)))
    return out


# ------------------------------------------------------------------------------------------------------------------- run
def run(out_dir: Path, limit: int | None):
    rows = load_rows()
    if limit:
        rows = rows[:limit]
    scorer = Scorer()
    done = set()
    path = out_dir / "rows.jsonl"
    if path.exists():
        done = {json.loads(l)["id"] for l in path.open(encoding="utf-8")}
    with path.open("a", encoding="utf-8") as fh:
        for n, r in enumerate(rows):
            if r["id"] in done:
                continue
            words = r["text"].split()
            t0 = time.perf_counter()
            rs = rules_reading(words, r["start"], r["pair"], force_short=True)
            rules_ms = (time.perf_counter() - t0) * 1000
            rt = rules_reading(words, r["start"], r["pair"], force_short=False)
            cands = candidates(r)
            scores, ms = scorer.score([(s, a, b) for _, _, s, a, b in cands])
            mlm = {}
            for (sense, cand, _, _, _), sc in zip(cands, scores):
                for v in VARIANTS:                                   # a sense's score: its best written variant (second / seconds)
                    mlm.setdefault(v, {})
                    mlm[v][sense] = max(mlm[v].get(sense, -1e9), sc[v])
            rec = {"id": r["id"], "family": r["family"], "sense": r["sense"], "status": r["status"], "pair": r["pair"], "script": r["script"],
                       "surface": r["surface"], "rules": rs["sense"], "rules_how": rs["how"], "rules_text": rs.get("text"),
                       "rules_rt": rt["sense"], "rules_rt_how": rt["how"], "mlm": mlm, "n_sub": {c: sc["n_sub"] for (_, c, *_), sc in zip(cands, scores)},
                       "ms": dict(rules=rules_ms, **ms)}
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            fh.flush()
            if n % 100 == 0:
                print(n, len(rows), r["family"], r["sense"], rs["sense"], max(mlm["pll_sum"], key=mlm["pll_sum"].get), flush=True)


# ---------------------------------------------------------------------------------------------------------------- report
def _pick(scores: dict) -> tuple[str, float]:
    top = sorted(scores.items(), key=lambda kv: -kv[1])
    return top[0][0], (top[0][1] - top[1][1]) if len(top) > 1 else math.inf


def _systems(rows, extra_taus=True):
    """-> {system: [answer per row]} (None = said as written)"""
    sys = {"rules": [r["rules"] for r in rows], "rules_rt": [r["rules_rt"] for r in rows]}
    for v in VARIANTS:
        picks = [_pick(r["mlm"][v]) for r in rows]
        sys[f"mlm_{v}"] = [p[0] for p in picks]
        sys[f"hyb_rules[{v}]"] = [r["rules"] if r["rules"] is not None else p[0] for r, p in zip(rows, picks)]
        if extra_taus:
            for tau in TAUS[v.split("_")[1]]:
                sys[f"hyb_mlm[{v},{tau}]"] = [p[0] if p[1] >= tau else r["rules"] for r, p in zip(rows, picks)]
                sys[f"mlm_only[{v},{tau}]"] = [p[0] if p[1] >= tau else None for r, p in zip(rows, picks)]
    return sys


def _acc(rows, ans, keep=lambda r: True):
    by = collections.defaultdict(lambda: [0, 0])
    for r, a in zip(rows, ans):
        if keep(r):
            by[r["family"]][0] += a == r["sense"]
            by[r["family"]][1] += 1
    fam = {f: 100 * c / n for f, (c, n) in by.items() if n}
    macro = sum(fam.values()) / len(fam) if fam else float("nan")
    micro = 100 * sum(c for c, _ in by.values()) / max(1, sum(n for _, n in by.values()))
    return fam, macro, micro


def _cov_prec(rows, ans):
    said = [(r, a) for r, a in zip(rows, ans) if a is not None]
    cov = 100 * len(said) / max(1, len(rows))
    prec = 100 * sum(a == r["sense"] for r, a in said) / max(1, len(said))
    return cov, prec


def _boot_macro_diff(rows, a, b, n=1000):
    """paired bootstrap over rows within family: 95% interval of macro(a) - macro(b)"""
    rng = rng_for("short_sense_rerank", "boot")
    fams = collections.defaultdict(list)
    for k, r in enumerate(rows):
        fams[r["family"]].append(k)
    diffs = []
    for _ in range(n):
        d = 0.0
        for ks in fams.values():
            s = [ks[rng.randrange(len(ks))] for _ in ks]
            d += (sum(a[k] == rows[k]["sense"] for k in s) - sum(b[k] == rows[k]["sense"] for k in s)) / len(s)
        diffs.append(100 * d / len(fams))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def report(out_dir: Path):
    allrows = [json.loads(l) for l in (out_dir / "rows.jsonl").open(encoding="utf-8")]
    rows = [r for r in allrows if r["status"] == "gold"]
    cont = [r for r in allrows if r["status"] == "contested"]
    sysd = _systems(rows)
    inv = lambda r: r["sense"] not in RULES_LACK
    table = {}
    for name, ans in sysd.items():
        fam, macro, micro = _acc(rows, ans)
        _, macro_inv, _ = _acc(rows, ans, inv)
        cov, prec = _cov_prec(rows, ans)
        table[name] = {"fam": fam, "macro": macro, "micro": micro, "macro_inv": macro_inv, "coverage": cov, "precision": prec}
    major = {}
    for f in FAMILIES:
        c = collections.Counter(r["sense"] for r in rows if r["family"] == f)
        major[f] = c.most_common(1)[0][0] if c else None
    fam, macro, micro = _acc(rows, [major[r["family"]] for r in rows])
    _, macro_inv, _ = _acc(rows, [major[r["family"]] for r in rows], inv)
    table["majority (reference)"] = {"fam": fam, "macro": macro, "micro": micro, "macro_inv": macro_inv, "coverage": 100, "precision": micro}
    ms = {k: sum(r["ms"][k] for r in rows) / len(rows) for k in ("rules", "pll", "l2r", "all")}
    # the hybrid closest to Member A's choice: best tau per variant, reported as a curve; the bootstrap compares the best
    # pure MLM and the best hybrid against the rules
    best = lambda pre: max((k for k in table if k.startswith(pre)), key=lambda k: table[k]["macro"])
    pairs = {}
    for k in (best("mlm_pll"), best("mlm_l2r"), best("mlm_all"), best("hyb_mlm"), best("hyb_rules")):
        pairs[k] = _boot_macro_diff(rows, sysd[k], sysd["rules"])
    cont_sys = _systems(cont, extra_taus=False)
    cont_acc = {k: 100 * sum(a == r["sense"] for r, a in zip(cont, v)) / max(1, len(cont)) for k, v in cont_sys.items()}
    how = collections.Counter((r["family"], r["rules_how"], r["rules"] == r["sense"]) for r in rows)
    json.dump({"table": table, "ms": ms, "boot_vs_rules": pairs, "contested": cont_acc, "n_gold": len(rows), "n_contested": len(cont),
                   "majority": major, "rules_how": {"|".join(map(str, k)): v for k, v in how.items()}},
              (out_dir / "summary.json").open("w", encoding="utf-8"), ensure_ascii=False, sort_keys=True, indent=1)
    _write_md(out_dir, rows, table, ms, pairs, cont_acc, len(cont))


def _write_md(out_dir, rows, table, ms, pairs, cont_acc, n_cont):
    fams = list(FAMILIES)
    n = collections.Counter(r["family"] for r in rows)
    head = "| system | " + " | ".join(f"{f[2:]} ({n[f]})" for f in fams) + " | macro | macro, rules' senses | coverage | precision |"
    sep = "|" + "---|" * (len(fams) + 5)
    line = lambda k: (f"| {k} | " + " | ".join(f"{table[k]['fam'].get(f, float('nan')):.1f}" for f in fams)
                      + f" | **{table[k]['macro']:.1f}** | {table[k]['macro_inv']:.1f} | {table[k]['coverage']:.1f} | {table[k]['precision']:.1f} |")
    main = ["rules", "rules_rt", "majority (reference)"] + [f"mlm_{v}" for v in VARIANTS] + [f"hyb_rules[{v}]" for v in VARIANTS]
    out = [f"# short_sense_rerank results (dev-S gold, {len(rows)} rows; contested {n_cont} apart)", "",
           "Accuracy (%) per family; a form said as written counts wrong. macro = mean of the 9 families.", "", head, sep]
    out += [line(k) for k in main]
    out += ["", "## MLM above tau, else the rules (`hyb_mlm`), and MLM alone above tau (`mlm_only`: coverage / precision)", "",
            "| variant | tau | hyb macro | hyb macro, rules' senses | MLM decides (%) | mlm_only precision |", "|---|---|---|---|---|---|"]
    for v in VARIANTS:
        for tau in TAUS[v.split("_")[1]]:
            h, o = table[f"hyb_mlm[{v},{tau}]"], table[f"mlm_only[{v},{tau}]"]
            out.append(f"| {v} | {tau} | {h['macro']:.1f} | {h['macro_inv']:.1f} | {o['coverage']:.1f} | {o['precision']:.1f} |")
    out += ["", "## Paired bootstrap, macro difference against `rules` (95%, 1,000 draws within family)", ""]
    out += [f"- {k}: {table[k]['macro'] - table['rules']['macro']:+.1f} [{lo:+.1f}, {hi:+.1f}]" for k, (lo, hi) in pairs.items()]
    out += ["", f"## Time per span on CPU (ms, mean): rules {ms['rules']:.1f}; MLM PLL {ms['pll']:.0f}, l2r {ms['l2r']:.0f}, all-masked {ms['all']:.0f}",
            "", "## Contested rows (gold disputed; accuracy against the row's label)", ""]
    out += [f"- {k}: {v:.1f}" for k, v in cont_acc.items() if not k.startswith("hyb_rules")]
    (out_dir / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUTPUTS / "short_sense_rerank"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.report:
        run(out, a.limit)
    report(out)


if __name__ == "__main__":
    main()
