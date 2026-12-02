"""Bhojpuri post-ASR pipeline: 3a spelling conventions -> ByT5 corrector -> change cap -> (optional) English in Latin.

  python pipeline.py prep     data.csv          fit 3a + English lexicon on train; write ByT5 training data -> work/
  python train_byt5.py --work work              train ByT5 on a GPU -> work/byt5_best/, work/byt5_pred.csv
  python pipeline.py evaluate data.csv          pick the cap on dev, score dev + test -> work/report.md
  python pipeline.py apply    IN.csv OUT.csv    run the trained pipeline on any ASR output

data.csv: one row per clip with columns split (train / validation or dev / test), reference (raw Vaani transcript,
with its <tags>, [tags] and "word {english}" annotations), hypothesis (ASR output). Optional: key (clip id; made from
the row number if missing) and group (speaker id: 3a only learns spellings used by >= 2 speakers; with no group
column each clip counts as its own speaker). Fitting uses train only; choices are made on dev; test is only scored.

Scoring: references get the baseline cleaning (clips with [unintelligible] / [inaudible] / UNKNOWN_SEGMENT dropped,
tags and {annotations} removed). Both sides then get the same normalisation: raw = NFC + whitespace;
light = NFC, punctuation and । removed, digits unified (headline); fold = also spelling-blind (vowel length, nasals,
nukta). Corpus-level WER / CER (jiwer).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import jiwer
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from normalize import norm_aggressive, norm_fold, norm_light  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
MAX_PAIR_CER, N_DEV_PAIRS = 0.5, 600        # ByT5 pairs: drop label/ASR CER > 0.5; dev pairs for early stopping
TAUS = (0.05, 0.10, 0.15, 0.20, 0.30, 1.0)  # ByT5 change caps tried on dev


def raw(s):
    return " ".join(unicodedata.normalize("NFC", s or "").split())


def clean_reference(text):
    """Baseline cleaning. None = clip has no usable reference."""
    if not isinstance(text, str) or not text.strip():
        return None
    if any(t in text.lower() for t in ("[unintelligible]", "[inaudible]", "unknown_segment")):
        return None
    t = re.sub(r"<[^>]*>|\[[^\]]*\]", "", text)
    t = re.sub(r"\{[^}]*\}", "", t).replace("--", "")
    return " ".join(t.split()) or None


def load(path):
    d = pd.read_csv(path, keep_default_na=False, dtype={"key": str, "group": str})
    d["split"] = d.split.replace({"validation": "dev"})
    if "key" not in d:
        d["key"] = [f"row{i}" for i in range(len(d))]
    if "group" not in d:
        d["group"] = d.key
    d["reference_clean"] = d.reference.map(clean_reference)
    d = d[d.reference_clean.notna()].reset_index(drop=True)
    d["hypothesis"] = d.hypothesis.astype(str).map(raw)
    return d


# ---------------------------------------------------------------------------------------------- scoring
VIEWS = {"raw": raw, "light": norm_light, "fold": norm_fold}


def score(refs, hyps, view):
    f = VIEWS[view]
    R, H = [f(r) for r in refs], [f(h) or "<empty>" for h in hyps]
    k = [i for i, r in enumerate(R) if r]
    R, H = [R[i] for i in k], [H[i] for i in k]
    return jiwer.wer(R, H), jiwer.cer(R, H), float(np.mean([r == h for r, h in zip(R, H)]))


def clip_errors(refs, hyps):
    R, H = [norm_light(r) for r in refs], [norm_light(h) or "<empty>" for h in hyps]
    e = np.array([jiwer.process_words(r, h).wer * len(r.split()) if r else 0.0 for r, h in zip(R, H)])
    return e, np.array([len(r.split()) for r in R])


def bootstrap(refs, a, b, groups, B=2000, seed=0):
    """light dWER(b - a) with a 95% CI that resamples whole speakers; clips b made better / worse."""
    ea, n = clip_errors(refs, a)
    eb, _ = clip_errors(refs, b)
    g = pd.factorize(pd.Series(list(groups)))[0]
    S = g.max() + 1
    A, Bs, N = (np.bincount(g, w, S) for w in (ea, eb, n))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(B):
        c = np.bincount(rng.integers(0, S, S), minlength=S)
        d.append(((Bs - A) * c).sum() / (N * c).sum())
    return (eb.sum() - ea.sum()) / n.sum(), np.percentile(d, 2.5), np.percentile(d, 97.5), int((eb < ea).sum()), \
        int((eb > ea).sum())


# ---------------------------------------------------------------------------------------------- 3a conventions
class Conventions:
    """Rewrite each ASR word into the spelling the train references use most for its variant class.
    key(word) = norm_aggressive (nukta, chandrabindu, candra vowels unified) or norm_fold (also vowel length, nasals).
    A spelling is used only if seen >= 3 times by >= 2 speakers. The level is chosen on dev."""

    def __init__(self, level="fold", min_count=3, min_speakers=2):
        self.level, self.min_count, self.min_speakers = level, min_count, min_speakers
        self.map, self.final_danda = {}, ""

    @property
    def key(self):
        return {"aggressive": norm_aggressive, "fold": norm_fold}[self.level]

    def fit(self, refs, speakers):
        cnt, spk = defaultdict(Counter), defaultdict(set)
        for r, s in zip(refs, speakers):
            for w in norm_light(r).split():
                k = self.key(w)
                cnt[k][w] += 1
                spk[(k, w)].add(s)
        for k, c in cnt.items():
            w, n = c.most_common(1)[0]
            if n >= self.min_count and len(spk[(k, w)]) >= self.min_speakers:
                self.map[k] = w
        ends = Counter(raw(r)[-1:] for r in refs if raw(r))      # add a final । if most references end with one
        mark, n = ends.most_common(1)[0]
        self.final_danda = mark if mark in "।.?!" and n / sum(ends.values()) >= 0.5 else ""
        return self

    def apply(self, h):
        out = " ".join(self.map.get(self.key(w), w) for w in norm_light(h).split())
        return out + self.final_danda if out and self.final_danda else out

    def save(self, path):
        json.dump({"level": self.level, "final_danda": self.final_danda, "map": self.map},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False)

    @classmethod
    def load(cls, path):
        d = json.load(open(path, encoding="utf-8"))
        c = cls(d["level"]); c.map, c.final_danda = d["map"], d["final_danda"]
        return c


# ---------------------------------------------------------------------------------------------- ByT5 change cap
def char_dist(a, b):
    a, b = norm_light(a), norm_light(b)
    return jiwer.cer(a, b) if a else (0.0 if not b else 1.0)


def gate(inp, out, tau):
    """Keep ByT5's correction only if it changes at most tau of the characters; tau None = ByT5 off."""
    return out if tau is not None and out and char_dist(inp, out) <= tau else inp


# ---------------------------------------------------------------------------------------------- stage 4: English
def build_lexicon(refs_raw):
    """'फंक्शन {function}' annotations -> फंक्शन: function. Kept only if seen >= 3 times, >= 60% agreement on the Latin
    form, annotated in >= half of the word's occurrences (so बस 'only' is not turned into 'bus'), and no homograph
    (a runner-up with >= 10% share must be a spelling variant like colour, not another word like पेंट paint/pant)."""
    cnt = defaultdict(Counter)
    for r in refs_raw:
        r = unicodedata.normalize("NFC", re.sub(r"<[^>]*>|\[[^\]]*\]", " ", r))
        for m in re.finditer(r"\{([^}]*)\}", r):
            lat = m.group(1).strip().split()
            dev = norm_light(r[:m.start()]).split()
            if lat and len(dev) >= len(lat) and all(re.fullmatch(r"[A-Za-z][A-Za-z'.-]*", x) for x in lat):
                for d, l in zip(dev[-len(lat):], lat):
                    cnt[d][l.lower()] += 1
    occ = Counter(" ".join(norm_light(clean_reference(r) or "") for r in refs_raw).split())
    lex = {}
    for d, c in cnt.items():
        top, n = c.most_common(2), sum(c.values())
        lat, agree = top[0][0], top[0][1] / n
        second, s2 = (top[1][0], top[1][1] / n) if len(top) > 1 else ("", 0.0)
        homograph = s2 >= 0.1 and SequenceMatcher(None, lat, re.split(r"[ -]", second)[-1]).ratio() < 0.9
        if n >= 3 and agree >= 0.6 and n / max(occ.get(d, n), 1) >= 0.5 and re.fullmatch(r"[a-z]+", lat) \
                and not homograph:
            lex[d] = lat
    return lex


def latinize(text, lex):
    out = []
    for w in raw(text).split():
        k, tail = norm_light(w), w[len(w.rstrip("।.?!,")):]
        out.append(lex[k] + tail if k in lex else w)
    return " ".join(out)


def latin_reference(ref_raw):
    """Reference with every annotated English word replaced by its {annotation} (for scoring stage 4)."""
    r = unicodedata.normalize("NFC", ref_raw)
    r = re.sub(r"<[^>]*>|\[[^\]]*\]", " ", r).replace("--", " ")
    out = []
    for t in re.findall(r"\{[^}]*\}|[^\s{]+", r):
        if t.startswith("{"):
            lat = t[1:-1].split()
            if lat and len(out) >= len(lat):
                out[len(out) - len(lat):] = [x.lower() for x in lat]
        else:
            out.append(t)
    return " ".join(out)


# ---------------------------------------------------------------------------------------------- ByT5 inference
def byt5_correct(texts, model_dir, batch=32, maxlen=768):
    import torch
    from transformers import ByT5Tokenizer, T5ForConditionalGeneration
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = ByT5Tokenizer()
    model = T5ForConditionalGeneration.from_pretrained(model_dir).to(dev).eval()
    res = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for n, i in enumerate(range(0, len(order), batch)):
        idx = order[i:i + batch]
        x = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=maxlen).to(dev)
        with torch.no_grad():
            y = model.generate(**x, max_new_tokens=int(x["input_ids"].shape[1] * 1.3) + 16, num_beams=1)
        for j, t in zip(idx, tok.batch_decode(y, skip_special_tokens=True)):
            res[j] = t
        if n % 20 == 0:
            print(f"  ByT5 {i}/{len(texts)} on {dev}", flush=True)
    return res


# ---------------------------------------------------------------------------------------------- commands
def prep(a):
    d = load(a.data)
    os.makedirs(a.work, exist_ok=True)
    tr, dv = d[d.split == "train"], d[d.split == "dev"]
    refs = list(dv.reference_clean)
    log = [f"clips with a usable reference: {d.split.value_counts().to_dict()}",
           f"dev light WER, ASR output: {score(refs, dv.hypothesis, 'light')[0]:.4f}"]
    best = None
    for level in ("aggressive", "fold"):
        conv = Conventions(level).fit(tr.reference_clean, tr.group)
        w = score(refs, [conv.apply(h) for h in dv.hypothesis], "light")[0]
        log.append(f"  3a {level:10s} {len(conv.map)} rules, dev light WER {w:.4f}")
        if best is None or w < best[0] - 1e-9:
            best = (w, conv)
    conv = best[1]
    conv.save(os.path.join(a.work, "conv3a.json"))
    d["src3a"] = [conv.apply(h) for h in d.hypothesis]
    pair_cer = [jiwer.cer(norm_light(r), norm_light(h) or "x") if norm_light(r) else 1.0
                for r, h in zip(d.reference_clean, d.hypothesis)]
    ok = pd.Series(pair_cer) <= MAX_PAIR_CER
    tp = d[(d.split == "train") & ok]
    dp = d[(d.split == "dev") & ok]
    dp = dp.loc[sorted(dp.index, key=lambda i: hashlib.sha256(dp.key[i].encode()).hexdigest())[:N_DEV_PAIRS]]
    pd.concat([pd.DataFrame({"key": tp.key, "split": "train", "source": tp.src3a, "target": tp.reference_clean}),
               pd.DataFrame({"key": dp.key, "split": "dev", "source": dp.src3a, "target": dp.reference_clean})]
              ).to_csv(os.path.join(a.work, "byt5_pairs.csv"), index=False, encoding="utf-8")
    d[d.split != "train"][["key", "split", "src3a"]].to_csv(os.path.join(a.work, "lb_clips.csv"), index=False,
                                                            encoding="utf-8")
    lex = build_lexicon(tr.reference)
    json.dump(lex, open(os.path.join(a.work, "lexicon.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    log += [f"3a level chosen on dev: {conv.level}, final mark '{conv.final_danda}'",
            f"ByT5 pairs: train {len(tp)} (dropped {int(((d.split == 'train') & ~ok).sum())} with label/ASR CER > "
            f"{MAX_PAIR_CER}), dev {len(dp)} (early stopping only)",
            f"clips for ByT5 to correct (dev + test): {int((d.split != 'train').sum())}",
            f"English lexicon (train annotations): {len(lex)} entries",
            f"-> {a.work}/ conv3a.json, lexicon.json, byt5_pairs.csv, lb_clips.csv. Next: train_byt5.py --work {a.work}"]
    print("\n".join(log))


def evaluate(a):
    d = load(a.data)
    conv = Conventions.load(os.path.join(a.work, "conv3a.json"))
    lex = json.load(open(os.path.join(a.work, "lexicon.json"), encoding="utf-8"))
    clips = pd.read_csv(os.path.join(a.work, "lb_clips.csv"), keep_default_na=False, dtype={"key": str})
    pred = pd.read_csv(a.pred or os.path.join(a.work, "byt5_pred.csv"), keep_default_na=False, dtype={"key": str})
    assert list(pred.key) == list(clips.key), "byt5_pred.csv rows must be in lb_clips.csv order"
    x = d[d.split != "train"].reset_index(drop=True)
    assert list(x.key) == list(clips.key), "data.csv changed since prep"
    x["src3a"], x["byt5"] = [conv.apply(h) for h in x.hypothesis], list(pred.byt5)

    dv = x[x.split == "dev"]
    tau, best = None, score(dv.reference_clean, dv.src3a, "light")[0]
    md = ["# Post-ASR results\n", f"3a level `{conv.level}`; English lexicon {len(lex)} entries.\n",
          "ByT5 change cap, chosen on dev (light WER): " +
          f"no ByT5 {best:.4f}"]
    for t in TAUS:
        w = score(dv.reference_clean, [gate(i, o, t) for i, o in zip(dv.src3a, dv.byt5)], "light")[0]
        md[-1] += f", τ={t} {w:.4f}"
        if w < best - 1e-9:
            tau, best = t, w
    md[-1] += f" → **τ = {tau}**" + (" (ByT5 never helped on dev, so it is off)" if tau is None else "")
    json.dump({"tau": tau}, open(os.path.join(a.work, "cap.json"), "w"))

    for split in ("dev", "test"):
        s = x[x.split == split]
        refs = list(s.reference_clean)
        final = [gate(i, o, tau) for i, o in zip(s.src3a, s.byt5)]
        steps = {"ASR output": list(s.hypothesis), "+ 3a": list(s.src3a),
                 "+ 3a + ByT5, no cap": [o or i for i, o in zip(s.src3a, s.byt5)],
                 f"+ 3a + ByT5, cap τ={tau} (final)": final}
        md += [f"\n## {split} ({len(s)} clips)\n",
               "| system | raw WER | raw CER | light WER | light CER | fold WER | fold CER | exact |",
               "|---|---|---|---|---|---|---|---|"]
        for k, v in steps.items():
            (rw, rc, _), (lw, lc, ex), (fw, fc, _) = (score(refs, v, m) for m in ("raw", "light", "fold"))
            md.append(f"| {k} | {rw:.4f} | {rc:.4f} | {lw:.4f} | {lc:.4f} | {fw:.4f} | {fc:.4f} | {ex:.3f} |")
        md += ["\n| vs. ASR output (light) | dWER | 95% CI (speaker bootstrap) | clips better / worse |",
               "|---|---|---|---|"]
        for k, v in list(steps.items())[1:]:
            dw, lo, hi, b, w = bootstrap(refs, steps["ASR output"], v, s.group)
            md.append(f"| {k} | {dw:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {b} / {w} |")
        if split == "test":
            lat_refs = [latin_reference(r) for r in s.reference]
            fm = [latinize(t, lex) for t in final]
            md += ["\n## Stage 4: English words in Latin (test, scored against references with annotated English "
                   "words in Latin)\n", "| output | light WER | light CER |", "|---|---|---|"]
            for name, h in (("final, Devanagari only", final), ("final + English in Latin", fm)):
                w, c, _ = score(lat_refs, h, "light")
                md.append(f"| {name} | {w:.4f} | {c:.4f} |")
            pd.DataFrame({"key": s.key, "reference": s.reference_clean, "asr": s.hypothesis, "postasr": final,
                          "postasr_english_latin": fm}).to_csv(os.path.join(a.work, "test_outputs.csv"), index=False,
                                                               encoding="utf-8-sig")
    md = "\n".join(md) + "\n"
    open(os.path.join(a.work, "report.md"), "w", encoding="utf-8").write(md)
    print(md)


def apply(a):
    df = pd.read_csv(a.inp, keep_default_na=False, dtype={"key": str})
    conv = Conventions.load(os.path.join(a.work, "conv3a.json"))
    cap = os.path.join(a.work, "cap.json")
    tau = a.tau if a.tau is not None else (json.load(open(cap))["tau"] if os.path.exists(cap) else 0.2)
    src = [conv.apply(str(h)) for h in df[a.col]]
    bt = src if a.no_byt5 else byt5_correct(src, a.model or os.path.join(a.work, "byt5_best"), a.batch)
    final = [gate(i, o, tau) for i, o in zip(src, bt)]
    df = df.assign(postasr_3a=src, postasr_byt5=bt, postasr_final=final)
    if a.english:
        lex = json.load(open(os.path.join(a.work, "lexicon.json"), encoding="utf-8"))
        df["postasr_final_english_latin"] = [latinize(t, lex) for t in final]
    df.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"{len(df)} rows -> {a.out} (cap τ={tau}); use column postasr_final"
          + (" or postasr_final_english_latin" if a.english else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep"); p.add_argument("data")
    p = sub.add_parser("evaluate"); p.add_argument("data"); p.add_argument("--pred")
    p = sub.add_parser("apply"); p.add_argument("inp"); p.add_argument("out")
    p.add_argument("--col", default="hypothesis", help="column with the ASR output")
    p.add_argument("--model", help="ByT5 folder (default work/byt5_best)")
    p.add_argument("--tau", type=float, help="change cap (default: the one chosen on dev, else 0.2)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--no-byt5", action="store_true", help="3a only")
    p.add_argument("--english", action="store_true", help="also write English words in Latin script")
    for p in sub.choices.values():
        p.add_argument("--work", default=os.path.join(HERE, "work"))
    a = ap.parse_args()
    {"prep": prep, "evaluate": evaluate, "apply": apply}[a.cmd](a)
