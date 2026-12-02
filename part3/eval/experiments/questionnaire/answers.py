"""Answers of a run, parsed and checked (no gold used except where a function says so).

    load(run_dir, model) -> list of answer dicts: the record fields (set, fmt, family, pair, lang, item, surface) plus
        raw, obj, kind, meaning (normalised fact or None), spoken, samples [(kind, meaning, spoken)], and checks:
        parsed, kind_ok, fact_ok, digits_ok, aligned (no unexplained number word), align_cost
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

from eval.experiments.questionnaire import prompts as P
from eval.experiments.questionnaire.items import records
from frontend.questionnaire import spoken as S
from frontend.questionnaire import written as W
from frontend.questionnaire.core import derived, normalise_fact

KIND = {"time": ("time",), "amount": ("money",)}
SCRIPT_RE = {"hi": r"[ऀ-ॿ]", "ta": r"[஀-௿]", "en": r"[A-Za-z]", "te": r"[ఀ-౿]"}


def script_share(lang, spoken):
    letters = [c for c in spoken or "" if c.isalpha()]
    return sum(bool(re.match(SCRIPT_RE[lang], c)) for c in letters) / len(letters) if letters else 0.0


def check(family, lang, surface, text):
    obj = P.parse(text)
    kind, m, spoken = P.meaning(family, obj) if obj else (None, None, None)
    out = {"obj": obj, "kind": kind, "spoken": spoken, "parsed": bool(obj) and bool(spoken and spoken.strip())}
    out["kind_ok"] = kind in KIND[family]
    out["script_ok"] = script_share(lang, spoken) >= 0.8
    fact = normalise_fact(family, m) if m else None
    out["meaning"] = fact
    out["fact_ok"] = fact is not None
    out["digits_ok"] = out["aligned"] = False
    out["align_cost"] = None
    if fact is not None:
        d = derived(family, fact)
        shape, fact2 = W.shape_of(family, surface, fact, d)
        out["digits_ok"] = shape is not None
        if shape is not None and out["parsed"]:
            out["meaning"] = fact2
            ww = [s for (k, _), s in zip([x for x in shape.skeleton if x[0] != "slot"], shape.surfaces) if k == "word"]
            paths, cost, unexplained = S.alignments(family, lang, derived(family, fact2), ww, spoken)
            out["aligned"] = bool(paths) and not unexplained
            out["align_cost"] = cost
    return out


def load(run_dir: Path, model: str, sets=None):
    recs = {r["key"]: r for r in records()}
    path = Path(run_dir) / model / "answers.jsonl"
    greedy, sampled = {}, {}
    with open(path, encoding="utf-8") as _fh:
        for line in _fh:
            x = json.loads(line)
            (sampled if x["key"].endswith("|s") else greedy)[x["key"].removesuffix("|s")] = x["texts"]
    out = []
    for key, texts in greedy.items():
        r = recs[key]
        if sets and r["set"] not in sets:
            continue
        a = {k: r[k] for k in ("set", "fmt", "family", "pair", "lang", "item", "surface")}
        a.update(model=model, key=key, raw=texts[0])
        a.update(check(r["family"], r["lang"], r["surface"], texts[0]))
        a["samples"] = []
        for t in sampled.get(key, []):
            c = check(r["family"], r["lang"], r["surface"], t)
            a["samples"].append((c["kind"], c["meaning"], c["spoken"]))
        from frontend.questionnaire.spoken import words
        ss = [sp for _, _, sp in a["samples"] if sp]
        a["self"] = (sum(words(sp) == words(a["spoken"] or "") for sp in ss) / len(ss)) if ss else None
        # majority vote over the greedy answer and its samples (ties: the greedy answer)
        votes = collections.Counter()
        first = {}
        for kind, m, sp in [(a["kind"], a["meaning"], a["spoken"])] + a["samples"]:
            if sp and sp.strip():
                k = " ".join(words(sp))
                votes[k] += 1
                first.setdefault(k, (kind, m, sp))
        if votes:
            top = max(votes.items(), key=lambda kv: (kv[1], kv[0] == " ".join(words(a["spoken"] or ""))))
            a["vote"] = first[top[0]][2]
            a["vote_share"] = top[1] / sum(votes.values())
        else:
            a["vote"], a["vote_share"] = None, 0.0
        out.append(a)
    return out


BASE = ("parsed", "kind_ok", "fact_ok", "digits_ok")


def as_pack_answers(answers, require=BASE, self_min=None, vote=False):
    """Answers that pass the given checks (and, if set, whose 5 samples agree with them at least ``self_min``), as
    Pack.build input."""
    out = []
    for a in answers:
        if self_min is not None and a.get("self") is not None and a["self"] < self_min:
            continue
        if all(a[c] for c in require):
            out.append({"id": f"{a['model']}:{a['key']}", "family": a["family"], "lang": a["lang"], "written": a["surface"],
                            "meaning": {k: (str(v) if k == "v" else v) for k, v in a["meaning"].items()},
                            "spoken": (a.get("vote") or a["spoken"]) if vote else a["spoken"]})
    return out
