"""Round 17: written-word gaps the final system's tagger finds in real Telugu text, settled by the models.

The tagger (m_ind) marks number spans in Telugu sentences; the span renderer's Telugu grammar reads them with the written
words the questionnaire agreed (the joiner నుండి, the rupee words, the clock word ...). Real text also writes other forms
of those words, which the grammar does not know, so the span falls back to a weaker reading. This round finds such words
in the DEV sentences (round 3's asked half; the held-out sentences stay unseen) and asks the models what each one is.
A word joins a lexicon (as a written form only: what is said does not change) when the vote is decided.

    python -m eval.experiments.questionnaire.telugu_gaps build --labels DIR/labels.jsonl   # writes inputs/telugu_round17.jsonl
    python -m eval.experiments.questionnaire.telugu_gaps decide --models ...                # the decided words (report)

Dev sentences that contain any held-out form are left out (188 of 295 remain). Candidates: Telugu-script words inside tagger spans that the grammar did not read whole (link trim or baseline), not a
number word of the core and not already in a Telugu lexicon, seen in at least two spans.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

INPUTS = Path(__file__).with_name("inputs")
DEV = INPUTS / "telugu_tagger_dev_sentences.jsonl"
ROUND17 = INPUTS / "telugu_round17.jsonl"
_TE = re.compile(r"[ఀ-౿]")
OPTIONS = "ABCDEFGH"
# A-E name a lexicon of the span renderer; D (a scale word) would need its scale, F (a unit) and G (a letter name) are
# read as written already, so they are recorded and not used; H is an ordinary word
MEANING = {"A": "range_joiner", "B": "range_close", "C": "currency", "D": None, "E": "clock_word", "F": None, "G": None,
           "H": None}
LABEL = {"A": "range from", "B": "range up to", "C": "rupees", "D": "scale word", "E": "hours / clock", "F": "unit",
         "G": "letter name", "H": "none"}


def _known():
    """Telugu written words the span renderer's Telugu already reads: lexicon rows and stems, the number core."""
    from frontend.common.reading.verbalisers import telugu as T
    from frontend.renderer.engine import engine
    E = engine()
    words, stems = set(), []
    for (rows, st) in E.lexicons.values():
        words |= {w for w in rows if _TE.search(w)}
        stems += [s for s in st if _TE.search(s)]
    words |= set(T.NUM.values()) | {w for f in T.FORMS.values() for w in f.split()}
    return words, stems


def candidates(labels_path, inputs_path=DEV, min_spans=2):
    from frontend.common.reading.tokens import split_punct
    from frontend.renderer.render import render
    with open(inputs_path, encoding="utf-8") as _fh:
        rows = {json.loads(l)["id"]: json.loads(l) for l in _fh if l.strip()}
    # a dev sentence that holds any held-out form is left out (the same news sentence gave forms to both halves), so
    # neither the gap words nor the questions' examples come from text the held-out score reads
    with open(INPUTS / "telugu_tagger_sentences.jsonl", encoding="utf-8") as _fh:
        held = {json.loads(l)["surface"] for l in _fh if l.strip()}
    rows = {k: r for k, r in rows.items() if not any(h in r["text"] for h in held)}
    known, stems = _known()
    seen = collections.defaultdict(list)                   # word -> [(span text, sentence)]
    with open(labels_path, encoding="utf-8") as _fh:
        for l in _fh:
            t = json.loads(l)
            r = rows.get(t["id"])
            if not r:
                continue
            tr = {}
            try:
                render(r["text"], t["labels"], "te-en", trace=tr, attr_p=t.get("attr_p"))
            except Exception:  # noqa: BLE001, S112 - broad catch kept as in the run; error skipped as in the run
                continue
            words = r["text"].split()
            for rec in tr.get("rendered", []):
                if rec.get("link") not in ("trim", "baseline"):
                    continue
                span = " ".join(words[rec["i"]:rec["j"]])
                for w in words[rec["i"]:rec["j"]]:
                    _, core, _ = split_punct(w)
                    if not core or not _TE.search(core) or re.search(r"\d", core) or core in known \
                            or any(core.startswith(s) for s in stems):
                        continue
                    seen[core].append((span, r["text"]))
    return {w: v for w, v in seen.items() if len({s for s, _ in v}) >= min_spans}


def prompt(word, span, sentence, d):
    window = sentence if len(sentence) <= 220 else sentence[max(0, sentence.find(span) - 80):][:220]
    return ("You are helping build the speech front end of a Telugu-English voice agent.\n"
            f'In Telugu text, the word "{word}" appears inside a written number expression, for example "{span}" in: '
            f'"{window}"\n'
            f'What is "{word}" there? Choose the best option:\n'
            f'A. the word for "from" in a range, the same as {d["range_to"]}\n'
            f'B. the word that closes a range ("up to"), the same as {d["range_close"]}\n'
            f'C. a form of the word for rupees, the same as {d["currency_major"]}\n'
            "D. a word for hundred, thousand, lakh or crore\n"
            f'E. a form of the word for hours or o\'clock, the same as {d["clock"]}\n'
            "F. a unit of measurement or percent (litre, metre, kilogram, minutes, per cent ...)\n"
            "G. the name of a Latin letter written in Telugu script (as in an abbreviation or a code)\n"
            "H. none of these (an ordinary word of the sentence)\n"
            'Answer with one JSON object only: {"answer": "<letter>"}')


def build(a):
    import frontend.common.reading.rules.te.context as C
    from frontend.common.reading.rulebook import rulebook
    words = rulebook().languages["te"]["words"]
    d = {"range_to": words["range_to"], "range_close": words["range_close"], "currency_major": words["currency_major"], "clock": C._CLOCK}
    cand = candidates(a.labels)
    qs = []
    for k, (w, ex) in enumerate(sorted(cand.items(), key=lambda kv: -len(kv[1]))[:a.max]):
        span, sent = ex[0]
        qs.append({"fmt": "G", "family": "gap", "item": f"te17.G.{k:03d}", "surface": w, "spans": len(ex), "prompt": prompt(w, span, sent, d)})
    ROUND17.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    print(f"round 17: {len(qs)} gap words from the dev sentences ->", ROUND17)
    for q in qs:
        print(f"   {q['surface']:16s} in {q['spans']} spans")


def letter(text):
    m = re.search(r'"answer"\s*:\s*"?\s*([A-H])\b', text or "")
    if m:
        return m.group(1)
    m = re.fullmatch(r"\s*([A-H])[.)]?\s*", text or "")
    return m.group(1) if m else None


def votes(models, run="outputs/questionnaire/answers"):
    """word -> Counter(letter: models), one vote per model: its most common letter over the greedy answer and the samples"""
    with open(ROUND17, encoding="utf-8") as _fh:
        qs = [json.loads(l) for l in _fh] if ROUND17.exists() else []
    by_item = {q["item"]: q for q in qs}
    out = collections.defaultdict(collections.Counter)
    for m in models:
        p = Path(run) / m / "answers.jsonl"
        if not p.exists():
            continue
        per = collections.defaultdict(collections.Counter)
        with open(p, encoding="utf-8") as _fh:
            for l in _fh:
                x = json.loads(l)
                if not x["key"].startswith("te17|"):
                    continue
                item = x["key"].split("|")[2]
                for t in x["texts"]:
                    if (c := letter(t)):
                        per[item][c] += 1
        for item, c in per.items():
            if item in by_item and c:
                out[by_item[item]["surface"]][c.most_common(1)[0][0]] += 1
    return out


def decided(c):
    """the study's rule: at least 2 votes and at least twice the runner-up"""
    top = c.most_common(2)
    if not top:
        return None
    first, n = top[0]
    second = top[1][1] if len(top) > 1 else 0
    return first if n >= 2 and n >= 2 * second else None


def decisions(models, run="outputs/questionnaire/answers"):
    """lexicon name -> [words] the vote decided (D, a scale word, is not mapped: it would need its scale)"""
    out = collections.defaultdict(list)
    for w, c in votes(models, run).items():
        k = decided(c)
        if k and MEANING.get(k):
            out[MEANING[k]].append(w)
    return {k: sorted(v) for k, v in out.items()}


def decide(a):
    v = votes(a.models.split(","), a.run)
    for w, c in sorted(v.items(), key=lambda kv: -sum(kv[1].values())):
        k = decided(c)
        print(f"   {w:16s} {dict(sorted(c.items()))}  -> {LABEL[k] + (' (lexicon ' + MEANING[k] + ')' if MEANING.get(k) else '') if k else 'not decided'}")
    print("decided:", decisions(a.models.split(","), a.run))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--labels", required=True)
    b.add_argument("--max", type=int, default=40)
    d = sub.add_parser("decide")
    d.add_argument("--models", required=True)
    d.add_argument("--run", default="outputs/questionnaire/answers")
    a = p.parse_args()
    {"build": build, "decide": decide}[a.cmd](a)


if __name__ == "__main__":
    main()
