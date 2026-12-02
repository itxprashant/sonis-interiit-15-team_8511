"""The questionnaire loop against the rulebook: find the written words the renderer leaves unread in corpus forms, ask
about them, and turn approved answers into rulebook additions.

    python -m eval.experiments.questionnaire.rulebook_gaps find      # -> inputs/rulebook_gap_questions.jsonl (commit it)
    (GPU cluster) job answer --only rbgap
    python -m eval.experiments.questionnaire.rulebook_gaps apply --models sarvam,gemma4_e4b,qwen27b

``find`` renders every train-corpus TIME / MONEY form (``corpus_surfaces.jsonl``) with gold-style labels; a written word
(two or more letters) is unread when no parsed fact of the render trace consumed it (a word left as a plain word inside a
fact span, or in a fact that did not parse). Words left verbatim are ranked by the
corpus spans they occur in; for each of the top words, up to three forms (most frequent first) become questions.

``apply`` approves an answer when it passes the checks, agrees with at least 2 of its 3 samples and its stated meaning
agrees with the other models' answers to the same form (majority). A word's role comes from the approved meanings of its
forms: an amount word that sets a scale -> a ``scale_words.tsv`` row; one that does not -> the language's currency_tail
(after the number) or currency_head (before it); a time word after the hour -> clock_word. It writes the additions as a
plan (JSON) and, with ``--write``, into the rule files, for the parity check.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from shared.paths import OUTPUTS

HERE = Path(__file__).parent
QUESTIONS = HERE / "inputs" / "rulebook_gap_questions.jsonl"
WORD = re.compile(r"[^\W\d_][\wऀ-ॿ஀-௿]*|[ऀ-ॿ஀-௿]+")


def unread_words(surface, trace, out=""):
    """Written words (two or more letters) that no parsed fact consumed, from the renderer's trace; and whether any
    fact of the span failed to parse."""
    consumed = set()
    failed = False
    for x in (trace or {}).get("rendered", []):
        if x.get("spec") is None:
            failed = True
            continue
        consumed.update(WORD.findall((x.get("raw") or "").lower()))
    words = [w for w in WORD.findall(surface.lower()) if len(w) >= 2]
    toks = WORD.findall((out or "").lower())
    # a native ending the language's hook glues back on (ஒரு மணிக்கு for 1:00-க்கு) is read, not left over
    glued = {w for w in words if not w.isascii() and any(t.endswith(w) and t != w for t in toks)}
    return [w for w in words if w not in consumed and w not in glued], failed


def find(a):
    from frontend.common.reading import render as R
    with open(OUTPUTS / "questionnaire" / "corpus_surfaces.jsonl", encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh]
    count = collections.Counter()
    forms = collections.defaultdict(list)
    unread = collections.Counter()
    total = collections.Counter()
    for r in rows:
        tag = "DATETIME" if r["family"] == "time" else "MONEY"
        lang = r["lang"] if r["lang"] in ("hi", "ta", "en") else "en"
        labels = [f"{'B' if i == 0 else 'I'}-{tag}.{lang}" for i in range(len(r["surface"].split()))]
        t = {}
        try:
            out_text = R.render(r["surface"], labels, r["pair"], trace=t)
        except Exception:  # noqa: BLE001 - broad catch kept as in the run
            t, out_text = {}, ""
        left, digits = unread_words(r["surface"], t, out_text)
        total[(r["pair"], r["family"])] += r["count"]
        if left or digits:
            unread[(r["pair"], r["family"])] += r["count"]
        for w in left:
            count[(r["pair"], r["family"], w)] += r["count"]
            forms[(r["pair"], r["family"], w)].append(r)
    for k in sorted(total):
        print(f"{k}: {unread[k]} of {total[k]} spans have an unread word or an unparsed fact ({100 * unread[k] / total[k]:.1f}%)")
    out, qn = [], 0
    for (pair, fam, w), n in count.most_common():
        if len(out) >= a.top * 3:
            break
        if n < a.min_spans:
            break
        seen = set()
        for r in sorted(forms[(pair, fam, w)], key=lambda r: -r["count"]):
            if r["surface"].lower() in seen:
                continue
            seen.add(r["surface"].lower())
            qn += 1
            out.append({"qid": f"rbgap.{qn:04d}", "pair": pair, "family": fam, "word": w, "word_spans": n, "surface": r["surface"],
                            "lang": r["lang"] if r["lang"] in ("hi", "ta", "en") else "en", "text": r["text"]})
            if len(seen) >= 3:
                break
    QUESTIONS.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in out), encoding="utf-8")
    words = collections.OrderedDict()
    for q in out:
        words.setdefault((q["pair"], q["family"], q["word"]), q["word_spans"])
    print(f"{len(out)} questions about {len(words)} words -> {QUESTIONS}")
    for (pair, fam, w), n in words.items():
        print(f"   {pair} {fam:6s} {w:14s} {n:5d} spans")


def records():
    """Prompt records for job.py (set rbgap): seeded written-only questions (I5), greedy + 3 samples."""
    if not QUESTIONS.exists():
        return []
    from eval.experiments.questionnaire import prompts as P
    from eval.experiments.questionnaire.items import seed_answers, seeds_for
    seeds = seed_answers()
    out = []
    with open(QUESTIONS, encoding="utf-8") as _fh:
        for q in (json.loads(l) for l in _fh):
            sd = seeds_for(seeds, q["pair"], q["family"], q["lang"], None)
            prompt = P.instance("I5", q["family"], q["pair"], q["lang"], q["surface"], q["text"], seeds=sd)
            base = {"set": "rbgap", "fmt": "I5", "family": q["family"], "pair": q["pair"], "lang": q["lang"], "item": q["qid"],
                        "surface": q["surface"], "prompt": prompt, "max_tokens": 256}
            out.append(dict(base, key=f"rbgap|I5|{q['qid']}", n=1, temperature=0.0))
            out.append(dict(base, key=f"rbgap|I5|{q['qid']}|s", n=3, temperature=0.8))
    return out


def apply(a):
    from eval.experiments.questionnaire.answers import load
    qs = {q["qid"]: q for q in (json.loads(l) for l in open(QUESTIONS, encoding="utf-8"))}  # noqa: SIM115 - handle kept open or lazy (frozen study)
    by_item = collections.defaultdict(dict)
    for m in a.models.split(","):
        for x in load(a.run, m, sets={"rbgap"}):
            by_item[x["item"]][m] = x
    words = collections.defaultdict(list)
    for item, ms in by_item.items():
        q = qs[item]
        good = [x for x in ms.values() if x["parsed"] and x["kind_ok"] and x["fact_ok"] and x["digits_ok"]
                and x["script_ok"] and (x.get("self") or 0) >= 2 / 3]
        if not good:
            continue
        mean = collections.Counter(json.dumps({k: str(v) for k, v in x["meaning"].items()}, sort_keys=True) for x in good)
        top, n = mean.most_common(1)[0]
        if n < 2 and len(ms) > 1:              # the models must agree on the meaning
            continue
        words[(q["pair"], q["family"], q["word"])].append({"surface": q["surface"], "meaning": json.loads(top), "votes": n})
    plan = []
    for (pair, fam, w), forms in words.items():
        roles = collections.Counter()
        for f in forms:
            m, s = f["meaning"], f["surface"].lower()
            pos = s.find(w)
            digit = re.search(r"\d", s)
            before = digit is not None and pos < digit.start()
            if fam == "amount":
                roles["scale:" + m["scale"] if m.get("scale") not in (None, "None") and w not in ("rs",) else
                      ("currency_head" if before else "currency_tail")] += 1
            else:
                roles["clock_word"] += 1
        role, n = roles.most_common(1)[0]
        if n >= 2 or len(forms) == 1:
            plan.append({"pair": pair, "family": fam, "word": w, "role": role, "forms": forms})
    path = OUTPUTS / "questionnaire" / "rulebook_gap_plan.json"
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(plan)} additions -> {path}")
    for p in plan:
        print(f"   {p['pair']} {p['family']:6s} {p['word']:14s} -> {p['role']:18s} e.g. {p['forms'][0]['surface']!r} "
              f"{p['forms'][0]['meaning']}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("--top", type=int, default=30, help="words to ask about")
    f.add_argument("--min-spans", type=int, default=5)
    ap = sub.add_parser("apply")
    ap.add_argument("--models", required=True)
    ap.add_argument("--run", default=str(OUTPUTS / "questionnaire" / "answers"))
    a = p.parse_args()
    {"find": find, "apply": apply}[a.cmd](a)


if __name__ == "__main__":
    main()
