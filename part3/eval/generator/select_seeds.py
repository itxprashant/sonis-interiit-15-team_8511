"""Seed rows for the two slices that start from existing text: `real` (gemma_v1 held-out rows) and `legacy` (the 500
LLM-written replies). Density only; nothing here looks at any model's predictions.

Output row: {id, slice, pair, source, gemma_split, text, n_facts, fact_classes, script}
"""
import collections
import gzip
import json
import re

from shared.paths import HANDWRITTEN_EVAL
from shared.rng import rng_for

from .const import (
    FACT_CLASSES,
    HELD_OUT,
    MAX_WORDS,
    OFF_POLICY_SCRIPT,
    OFF_POLICY_SHARE,
    REAL_FALLBACK,
    REAL_QUOTA,
    SEED,
    SLICES,
)

CLASS_WEIGHT = {"MONEY": 2.0, "PHONE": 3.0, "EMAIL": 3.0, "ID": 1.5, "DATETIME": 1.0, "RANGE": 1.5, "NAME": 0.5}
SOCIAL = re.compile(r"^[(\"']*[#@]\w")        # hashtag or @handle: not an email / UPI ID, not agent text
DEV_PENALTY = 1.0                              # gemma_v1 dev rows go to our dev split, so prefer its test rows


def spans(tags):
    out, i = [], 0
    while i < len(tags):
        if tags[i] == "PLAIN": i += 1; continue
        j = i
        while j + 1 < len(tags) and tags[j + 1] == tags[i]: j += 1
        out.append((tags[i], i, j)); i = j + 1
    return out


def script(text):
    if any("஀" <= ch <= "௿" for ch in text): return "tamil"
    if any("ऀ" <= ch <= "ॿ" for ch in text): return "devanagari"
    return "latin"


def trigrams(text):
    w = text.lower().split(); return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def load_real(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as opened:
        for line in opened:
            r = json.loads(line); toks = r["tokens"]
            if r["split"] not in HELD_OUT or len(toks) > MAX_WORDS or sum(bool(SOCIAL.match(t)) for t in toks) >= 2: continue
            sp = [(t, s, e) for t, s, e in spans(r["tags"]) if not SOCIAL.match(toks[s])]
            facts = [t for t, _, _ in sp if t in FACT_CLASSES]
            if not facts and not any(t == "NAME" for t, _, _ in sp): continue
            score = sum(CLASS_WEIGHT.get(t, 0) for t, _, _ in sp) + len(set(facts)) - (DEV_PENALTY if r["split"] == "dev" else 0)
            text = " ".join(toks)
            rows.append({"id": r["id"], "pair": r["pair"], "source": r["source"], "gemma_split": r["split"], "text": text,
                             "n_facts": len(facts), "fact_classes": sorted(set(facts)), "script": script(text), "_score": score})
    return rows


MARK = [(re.compile(r"\{([^{}|]*)\|[a-z.]+\}"), r"\1"), (re.compile(r"<([^<>|]*)\|[^<>]*>"), r"\1"),
        (re.compile(r"\[([^\[\]]*)\]"), r"\1"), (re.compile(r"\^([^^]*)\^"), r"\1")]     # obsolete p3 markup -> raw
LEGACY_RARE = {"collision:the", "collision:main", "collision:to", "collision:hi", "collision:par", "collision:is",
               "caps", "sms", "no-punct", "24h-time", "western-commas", "masked-account", "vehicle", "upi", "email",
               "crore", "lakh", "decimal", "ta-suffix", "name-variant", "title"}


def load_legacy():
    rows = []
    with open(HANDWRITTEN_EVAL / "eval_all.jsonl", encoding="utf-8") as opened:
        for k, line in enumerate(opened):
            r = json.loads(line); text = r["markup"]
            off = [m.split(".")[0] for m in re.findall(r"\{[^{}|]*\|([a-z.]+)\}", text) if m.split(".")[0] in ("amt", "date", "time", "id", "upi")]
            names = len(re.findall(r"<[^<>]+>", text))
            for rx, rep in MARK: text = rx.sub(rep, text)
            text = re.sub(r"\s+", " ", text).strip()
            if len(off) < 2 or len(text.split()) > MAX_WORDS: continue
            score = len(off) + 1.5 * len(set(off)) + 0.5 * min(names, 2) + 0.5 * len(set(r["tags"]) & LEGACY_RARE)
            rows.append({"id": f"legacy:{k:03d}", "pair": r["pair"], "source": "handwritten_eval", "gemma_split": None, "text": text,
                             "n_facts": len(off), "fact_classes": sorted(set(off)), "script": script(text), "_score": score})
    return rows


def ordered(rows, *key):
    rows = sorted(rows, key=lambda r: r["id"]); rng_for("eval_set", *key, seed=SEED).shuffle(rows)
    return sorted(rows, key=lambda r: -r["_score"])


def greedy(cands, quota, fallback, total):
    out, per, grams = [], collections.Counter(), []
    off_cap = int(OFF_POLICY_SHARE * total)
    def take(r):
        g = trigrams(r["text"])
        if any(jaccard(g, o) >= 0.5 for o in grams): return
        if r["source"] != "handwritten_eval" and r["script"] == OFF_POLICY_SCRIPT[r["pair"]] and \
                sum(o["script"] == OFF_POLICY_SCRIPT[o["pair"]] for o in out) >= off_cap: return
        out.append(r); grams.append(g); per[r["source"]] += 1
    for r in cands:
        if len(out) >= total: break
        if per[r["source"]] < quota.get(r["source"], 0) and r not in out: take(r)
    for src in fallback:
        for r in cands:
            if len(out) >= total: break
            if r["source"] == src and r not in out: take(r)
    return out


STYLE_SOURCES = {"hi-en": ("handwritten_eval", "cucom_agent", "cucom_user", "setu", "hinglish_top"),
                 "ta-en": ("handwritten_eval", "civicdex", "massive_ta")}     # Tamil news sources: wrong register for tone
STYLE_PER_PAIR = 300


def style_pool(gemma_path, chosen_ids):
    """Seed examples for the WRITE prompt: real agent-like replies that are NOT in the eval set (unselected legacy rows,
    unselected held-out real rows from agent-like sources, PS script only). Shown to Gemma for tone, never copied."""
    import os
    real = load_real(gemma_path) if gemma_path and os.path.exists(gemma_path) else []
    pool = [r for r in real + load_legacy() if r["id"] not in chosen_ids and r["source"] in STYLE_SOURCES[r["pair"]]
            and r["script"] != OFF_POLICY_SCRIPT[r["pair"]] and len(r["text"].split()) >= 8]
    out = []
    for pair in ("hi-en", "ta-en"):
        rs = sorted((r for r in pool if r["pair"] == pair), key=lambda r: r["id"]); rng_for("eval_set", "style", pair, seed=SEED).shuffle(rs)
        legacy_first = sorted(rs, key=lambda r: r["source"] != "handwritten_eval")      # PS-format agent replies first
        out += [{"id": r["id"], "pair": pair, "source": r["source"], "text": r["text"]} for r in legacy_first[:STYLE_PER_PAIR]]
    return out


def select(gemma_path):
    """-> list of seed rows (real + legacy). Real is skipped with a warning if gemma_v1 is missing."""
    import os
    real = load_real(gemma_path) if gemma_path and os.path.exists(gemma_path) else []
    if not real: print(f"WARNING: no gemma_v1 at {gemma_path}: the real slice is empty", flush=True)
    legacy = load_legacy(); out = []
    for col, pair in enumerate(("hi-en", "ta-en")):
        picks = [("real", greedy(ordered([r for r in real if r["pair"] == pair], "real", pair), REAL_QUOTA[pair], REAL_FALLBACK[pair], SLICES["real"][col])),
                 ("legacy", greedy(ordered([r for r in legacy if r["pair"] == pair], "legacy", pair), {"handwritten_eval": 10 ** 6}, [], SLICES["legacy"][col]))]
        for name, rows in picks:
            out += [dict({k: v for k, v in r.items() if k != "_score"}, slice=name) for r in rows]
    return out
