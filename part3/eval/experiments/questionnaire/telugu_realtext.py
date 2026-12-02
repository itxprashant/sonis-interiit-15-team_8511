"""Telugu round 5: what the answers to real text (rounds 3-4) say about word forms, without the core-alignment check.

    python -m eval.experiments.questionnaire.telugu_realtext --models sarvam,gemma4_e4b,qwen27b [--write]

Round 4 showed the approval check `aligned` (a reading's number words must match the generated number core) blocks the
evidence the core lacks: no plural crore form exists in the core, so every reading that says one fails. Here an answer
counts as evidence for word forms when it parses, gives the asked kind, its digits and meaning match the written form,
its script is Telugu, and at least two models give the same meaning for that form ("meaning-agreed"). The reading is
used only for what it says around the number, never for a new number word.

Evidence collected (each a count over meaning-agreed answers; a decision needs >= 2 forms and a majority):
    keeps     does the reading say the written Telugu currency word as written (with its ending), or replace it?
    scale     the scale words a reading uses after the number, by scale, count (one / many) and position (final: the
              last word; comb: another word follows) -> forms the number core lacks
    multiplier  before a scale word, does a multiplier ending in hundred / thousand (400 crore, 9,000 crore) end in the
              combining form (వందల) or the final form (వందలు) of the core?
    stem      the currency stem: longest common prefix of the agreed currency words (sheet answers and table words)
"""
from __future__ import annotations

import argparse
import collections
import json
import re

from eval.experiments.questionnaire.answers import check
from eval.experiments.questionnaire.telugu import ROUND3, ROUND4, norm, te_answers  # noqa: F401

TE_WORD = re.compile(r"[ఀ-౿]+")
SCALE_SIZE = {"thousand": 1000, "lakh": 10 ** 5, "crore": 10 ** 7}


def real_questions(all_rounds=False):
    """item -> question for rounds 3-4 (real text); ``all_rounds`` adds the probes (round 1) and round 2."""
    from eval.experiments.questionnaire.telugu import ROUND2, records
    qs = {}
    for path in ((ROUND2, ROUND3, ROUND4) if all_rounds else (ROUND3, ROUND4)):
        if path.exists():
            with open(path, encoding="utf-8") as _fh:
                for q in (json.loads(l) for l in _fh):
                    qs[q["item"]] = q
    if all_rounds:
        for r in records():
            if r["fmt"] == "P":
                qs[r["item"]] = {"item": r["item"], "family": r["family"], "surface": r["surface"]}
    return qs


def meaning_agreed(models, run, all_rounds=False):
    """item -> (question, agreed meaning, {model: reading}) for forms two models agree on the meaning of."""
    qs = real_questions(all_rounds)
    sets = ("te|P|", "te2|", "te3|", "te4|") if all_rounds else ("te3|", "te4|")
    per = collections.defaultdict(dict)
    for m in models:
        with open(f"{run}/{m}/answers.jsonl", encoding="utf-8") as _fh:
            for line in _fh:
                x = json.loads(line)
                k = x["key"]
                if not k.startswith(sets) or k.endswith("|s"):
                    continue
                q = qs.get(k.split("|")[2])
                if q is None:
                    continue
                c = check(q["family"], "te", q["surface"], x["texts"][0])
                if all(c.get(f) for f in ("parsed", "kind_ok", "fact_ok", "digits_ok", "script_ok")) and c.get("spoken"):
                    per[q["item"]][m] = c
    out = {}
    for item, ms in per.items():
        votes = collections.Counter(json.dumps({k: str(v) for k, v in c["meaning"].items()}, sort_keys=True)
                                    for c in ms.values())
        top, n = votes.most_common(1)[0]
        if n >= 2:
            agreed = {m: c["spoken"] for m, c in ms.items()
                      if json.dumps({k: str(v) for k, v in c["meaning"].items()}, sort_keys=True) == top}
            out[item] = (qs[item], json.loads(top), agreed)
    return out


def currency_words(models, run):
    from eval.experiments.questionnaire.telugu_rules import sheet_answers, table_words
    sh = sheet_answers(models, run)
    agreed, offered = sh.get("currency_major", (None, []))
    words = {w for w in [agreed] + list(offered) if w}
    data = __import__("pathlib").Path(__file__).resolve().parents[3] / "frontend" / "data" / "native_cue_words.tsv"
    with open(data, encoding="utf-8") as _fh:
        for line in _fh:
            f = line.rstrip("\n").split("\t")
            if len(f) >= 2 and f[1] == "currency" and TE_WORD.fullmatch(f[0]):
                words.add(f[0])
    del table_words
    return sorted(words)


def common_prefix(words):
    if not words:
        return ""
    p = words[0]
    for w in words[1:]:
        while not w.startswith(p):
            p = p[:-1]
    return p


def evidence(models, run):
    from frontend.common.reading.verbalisers import telugu as T
    agreed = meaning_agreed(models, run)
    cur_words = currency_words(models, run)
    stem = common_prefix(cur_words)
    stem = stem if len(stem) >= 3 else ""
    keeps = collections.Counter()
    scale_forms = collections.defaultdict(collections.Counter)      # (scale, count, pos) -> word -> forms
    mult = collections.Counter()
    comb = {v: k for k, v in T.FORMS.items()}
    for item, (q, mean, readings) in agreed.items():
        written = q["surface"]
        wcur = [w for w in TE_WORD.findall(written) if stem and w.startswith(stem)]
        scale = mean.get("scale")
        v = mean.get("v")
        for sp in readings.values():
            toks = norm(sp).split()
            if wcur and q["family"] == "amount":
                keeps["as written" if wcur[0] in toks else "replaced"] += 1
            if scale in SCALE_SIZE and v not in (None, "None"):
                # the scale word of the reading: the word sharing a stem (3 letters) with the scale word written in the form
                wsc = [w for w in TE_WORD.findall(written) if not (stem and w.startswith(stem))]
                if not wsc:
                    continue
                st = wsc[0][:3]
                idx = [i for i, t in enumerate(toks) if t.startswith(st)]
                if not idx:
                    continue
                i = idx[0]
                count = "one" if str(v) in ("1", "1.0") else "many"
                pos = "final" if i == len(toks) - 1 else "comb"
                scale_forms[(scale, count, pos)][(toks[i], item)] += 1
                if i > 0 and count == "many" and re.fullmatch(r"\d+", str(v)) and int(v) >= 100 and int(v) % 100 == 0:
                    prev = toks[i - 1]
                    key = comb.get(prev)
                    if key and key[0] in ("hundred", "thousand"):
                        mult[key[2]] += 1
    # all rounds: (1) where the rupee word goes when the form writes none in Telugu (₹500, Rs 500): before or after the
    # number words; (2) the form of the number word right before a rupee word (ఐదు వందల రూపాయలు: combining or final)
    order, before_cur = collections.Counter(), collections.Counter()
    num_words = {w for w in T.NUM.values()} | set(T.FORMS.values()) | {w for f in T.FORMS.values() for w in f.split()}
    for item, (q, _mean, readings) in meaning_agreed(models, run, all_rounds=True).items():
        if q["family"] != "amount":
            continue
        wrote_te_cur = any(stem and w.startswith(stem) for w in TE_WORD.findall(q["surface"]))
        for sp in readings.values():
            toks = norm(sp).split()
            ci = [i for i, t in enumerate(toks) if stem and t.startswith(stem)]
            ni = [i for i, t in enumerate(toks) if t in num_words]
            if not ci or not ni:
                continue
            if not wrote_te_cur:
                order[(item, "after" if ci[0] > ni[0] else "before")] += 1
            if ci[0] > 0 and toks[ci[0] - 1] in comb:
                before_cur[(item, comb[toks[ci[0] - 1]][2])] += 1
    # am / pm with minutes: does the reading say the number words first and the am / pm word after them (suffix), or
    # the am / pm word first (prefix)? One vote per form and side.
    ap_pos = collections.Counter()
    for item, (q, mean, readings) in meaning_agreed(models, run, all_rounds=True).items():
        if q["family"] != "time" or mean.get("ap") in (None, "None") or str(mean.get("m")) in ("0", "None"):
            continue
        for sp in readings.values():
            toks = norm(sp).split()
            if not toks:
                continue
            first_num = toks[0] in num_words
            last_num = toks[-1] in num_words
            if first_num and not last_num:
                ap_pos[(item, "suffix")] += 1
            elif not first_num and last_num:
                ap_pos[(item, "prefix")] += 1
    order_votes = collections.Counter(k[1] for k in order)              # one vote per form and side
    cur_pos = collections.Counter(k[1] for k in before_cur)
    forms = {}
    for key, c in scale_forms.items():
        by_word = collections.Counter()
        for (w, _item) in c:
            by_word[w] += 1                    # one vote per form (item), not per model
        top = by_word.most_common(1)[0]
        forms[key] = (top[0], top[1], dict(by_word))
    return {"agreed": len(agreed), "stem": stem, "currency_words": cur_words, "keeps": dict(keeps), "forms": forms, "mult": dict(mult),
                "order": dict(order_votes), "before_currency": dict(cur_pos),
                "ap_position": dict(collections.Counter(k[1] for k in ap_pos))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="outputs/questionnaire/answers")
    p.add_argument("--models", required=True)
    a = p.parse_args()
    e = evidence(a.models.split(","), a.run)
    print(f"meaning-agreed real-text forms: {e['agreed']}")
    print(f"currency words {e['currency_words']} -> stem {e['stem']!r}")
    print(f"written currency word in readings: {e['keeps']}")
    print("scale forms (scale, count, position) -> majority word, forms, all:")
    for k, v in sorted(e["forms"].items()):
        print("   ", k, v)
    print(f"multiplier before a scale word ends in: {e['mult']}")
    print(f"rupee word when the form writes none in Telugu (forms per side): {e['order']}")
    print(f"number word right before a rupee word is a scale form in position: {e['before_currency']}")
    print(f"am / pm word with minutes (forms per side): {e['ap_position']}")


if __name__ == "__main__":
    main()
