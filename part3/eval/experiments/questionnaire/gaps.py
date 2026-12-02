"""Written-word gaps for Hindi-English and Tamil-English, settled by the models (round 18): the method of round 17
(``telugu_gaps.py``) on the two scored pairs.

The final system's tagger (m_ind) marks the fact spans of real replies; the span renderer reads them with the written
words its rule book knows. A word inside a span that no lexicon knows makes the span fall back (trim, baseline) and is
often a written variant of a known word (a misspelt rupee word, a romanised clock word). This round finds such words in
the dev-R tune replies (the renderer's development set; validation and test are never mined) and asks the five models
what each is. A word joins a lexicon of its language when the vote is decided (at least 2 votes and twice the
runner-up), as a written form only: what is said does not change.

    python -m eval.experiments.questionnaire.gaps build --labels DIR/labels.jsonl     # inputs/gaps_round18.jsonl
    python -m eval.experiments.questionnaire.gaps decide --models ...                  # votes per word
    python -m eval.experiments.questionnaire.gaps write --models ...                   # rules/<hi|ta>/questionnaire.star

``write`` also carries the cue words the questionnaire found on 28 Nov for the removed regex renderer's rule book
(``rulebook_cues.py``: ten romanised rupee spellings and two clock words for Hindi, two rupee forms for Tamil), which the
span renderer did not have.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from shared.paths import ROOT

INPUTS = Path(__file__).with_name("inputs")
DEVR = INPUTS / "devr_tune_rows.jsonl"
ROUND18 = INPUTS / "gaps_round18.jsonl"
RULES = ROOT / "frontend" / "renderer" / "rules"
PAIRS = {"hi-en": ("hi", "Hindi-English"), "ta-en": ("ta", "Tamil-English")}
OPTIONS = "ABCDEFGHIJ"
# A-G name a lexicon row the span renderer reads; H (a unit) and I (a letter name) are read as written already; J none
MEANING = {"A": ("range_joiner", None), "B": ("range_close", None), "C": ("currency", {"cur": "INR"}),
           "D": ("scale_word", {"scale": "thousand"}), "E": ("scale_word", {"scale": "lakh"}),
           "F": ("scale_word", {"scale": "crore"}), "G": ("clock_word", None), "H": None, "I": None, "J": None}
LABEL = dict(zip(OPTIONS, ["range from", "range up to", "rupees", "thousand", "lakh", "crore", "clock", "unit",
                           "letter name", "none"]))
# found by the questionnaire on 28 Nov (rulebook_cues.py, decided from the models' corpus answers) for the regex renderer's
# rule book; the span renderer, written afresh, did not carry them
CARRIED = {"hi": {"currency": ["rupya", "rupe", "rupess", "rupey", "rupayes", "rupayees", "rupayee", "roopaye",
                               "ruppes", "rupye"],                                    # the last two: second round
                  "clock_word": ["bajhe", "baj"]},
           "ta": {"currency": ["rupa", "rps"]}}
_NATIVE = {"hi": re.compile(r"[ऀ-ॿ]"), "ta": re.compile(r"[஀-௿]")}


def _words(lang):
    """the spoken words each option names, from the span renderer's own book (terms, lexicons, the verbaliser)"""
    from frontend.renderer import lexicons as LX
    from frontend.renderer.engine import engine
    E = engine()
    first = lambda name: next((w for w in E.lexicons.get(name, ({}, {}))[0] if _NATIVE[lang].search(w)), None) or \
        next((s for s in E.lexicons.get(name, ({}, {}))[1] if _NATIVE[lang].search(s)), "")
    import importlib
    V = importlib.import_module(f"frontend.common.reading.verbalisers.{ {'hi': 'hindi', 'ta': 'tamil'}[lang] }")
    return {"to": E.term(lang, "to"), "close": first("range_close"), "rupees": E.term(lang, "rupees"), "clock": first("clock_word"),
                "thousand": V.cardinal(1000).split()[-1], "lakh": LX.scale_word("lakh", lang),   # the scale table has no thousand row
                "crore": LX.scale_word("crore", lang)}


def _known(lang):
    import importlib

    from frontend.renderer.engine import engine
    E = engine()
    words, stems = set(), []
    for (rows, st) in E.lexicons.values():
        words |= {w.lower() for w in rows}
        stems += list(st)
    V = importlib.import_module(f"frontend.common.reading.verbalisers.{ {'hi': 'hindi', 'ta': 'tamil'}[lang] }")
    for n in list(range(101)) + [1000, 10 ** 5, 10 ** 7]:
        try:
            words |= set(V.cardinal(n).split())
        except Exception:  # noqa: BLE001, S110 - broad catch kept as in the run; error ignored as in the run
            pass
    return words, stems


def candidates(labels_path, pair, min_spans=2):
    from frontend.common.reading.tokens import split_punct
    from frontend.renderer.render import render
    lang = PAIRS[pair][0]
    with open(DEVR, encoding="utf-8") as _fh:
        rows = {json.loads(l)["id"]: json.loads(l) for l in _fh if l.strip()}
    known, stems = _known(lang)
    seen = collections.defaultdict(list)
    with open(labels_path, encoding="utf-8") as _fh:
        for l in _fh:
            t = json.loads(l)
            r = rows.get(t["id"])
            if not r or r["pair"] != pair:
                continue
            tr = {}
            attrs = t.get("attrs") or [None] * len(t["labels"])
            lab = [f"{x}~{y}" if y and "-" in x else x for x, y in zip(t["labels"], attrs)]
            try:
                render(r["text"], lab, pair, trace=tr, attr_p=t.get("attr_p"))
            except Exception:  # noqa: BLE001, S112 - broad catch kept as in the run; error skipped as in the run
                continue
            words = r["text"].split()
            for rec in tr.get("rendered", []):
                if rec.get("link") not in ("trim", "baseline"):
                    continue
                span = " ".join(words[rec["i"]:rec["j"]])
                for w in words[rec["i"]:rec["j"]]:
                    _, core, _ = split_punct(w)
                    if not core or re.search(r"\d", core) or core.lower() in known or any(core.startswith(s) for s in stems):
                        continue
                    native = _NATIVE[lang].search(core)
                    if not native and not re.fullmatch(r"[a-z][a-z.']+", core):      # Latin: lower-case words only (no codes)
                        continue
                    seen[core].append((span, r["text"]))
    return {w: v for w, v in seen.items() if len({s for s, _ in v}) >= min_spans}


def prompt(word, span, sentence, pair, d):
    name = PAIRS[pair][1]
    window = sentence if len(sentence) <= 220 else sentence[max(0, sentence.find(span) - 80):][:220]
    return (f"You are helping build the speech front end of a {name} voice agent.\n"
            f'In a {name} message, the word "{word}" appears inside a written number expression, for example "{span}" in: '
            f'"{window}"\n'
            f'What is "{word}" there? Choose the best option:\n'
            f'A. the word for "from" in a range, the same as {d["to"]}\n'
            f'B. the word that closes a range ("up to"), the same as {d["close"]}\n'
            f'C. a spelling or form of the word for rupees, the same as {d["rupees"]}\n'
            f'D. a form of the word for thousand, the same as {d["thousand"]}\n'
            f'E. a form of the word for lakh, the same as {d["lakh"]}\n'
            f'F. a form of the word for crore, the same as {d["crore"]}\n'
            f'G. a spelling or form of the word for o\'clock or hours, the same as {d["clock"]}\n'
            "H. a unit of measurement or percent (litre, metre, kilogram, minutes, per cent ...)\n"
            "I. the name of a Latin letter (as in an abbreviation or a code)\n"
            "J. none of these (an ordinary word of the message)\n"
            'Answer with one JSON object only: {"answer": "<letter>"}')


def build(a):
    qs = []
    for pair, (lang, _) in PAIRS.items():
        d = _words(lang)
        cand = candidates(a.labels, pair)
        for k, (w, ex) in enumerate(sorted(cand.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:a.max]):
            span, sent = ex[0]
            qs.append({"fmt": "G", "family": "gap", "pair": pair, "item": f"g18.{lang}.{k:03d}", "surface": w, "spans": len(ex),
                           "prompt": prompt(w, span, sent, pair, d)})
        print(f"{pair}: {len(cand)} gap words (top {a.max} asked): " +
              ", ".join(f"{w} ({len(v)})" for w, v in sorted(cand.items(), key=lambda kv: -len(kv[1]))[:a.max]))
    ROUND18.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    print("round 18:", len(qs), "questions ->", ROUND18)


def records():
    """the round's records for job.py / openrouter_gen.py (set g18): greedy plus three samples, as every round"""
    if not ROUND18.exists():
        return []
    out = []
    with open(ROUND18, encoding="utf-8") as _fh:
        for q in map(json.loads, _fh):
            lang = PAIRS[q["pair"]][0]
            base = {"set": "g18", "fmt": q["fmt"], "family": q["family"], "pair": q["pair"], "lang": lang, "item": q["item"],
                        "surface": q["surface"], "prompt": q["prompt"], "max_tokens": 256}
            out.append(dict(base, key=f"g18|{q['fmt']}|{q['item']}", n=1, temperature=0.0))
            out.append(dict(base, key=f"g18|{q['fmt']}|{q['item']}|s", n=3, temperature=0.8))
    return out


def letter(text):
    m = re.search(r'"answer"\s*:\s*"?\s*([A-J])\b', text or "")
    if m:
        return m.group(1)
    m = re.fullmatch(r"\s*([A-J])[.)]?\s*", text or "")
    return m.group(1) if m else None


def votes(models, run="outputs/questionnaire/answers"):
    """(lang, word) -> Counter(option: models): one vote per model, its most common option over greedy + samples"""
    with open(ROUND18, encoding="utf-8") as _fh:
        by_item = {q["item"]: q for q in map(json.loads, _fh)} if ROUND18.exists() else {}
    out = collections.defaultdict(collections.Counter)
    for m in models:
        p = Path(run) / m / "answers.jsonl"
        if not p.exists():
            continue
        per = collections.defaultdict(collections.Counter)
        with open(p, encoding="utf-8") as _fh:
            for l in _fh:
                x = json.loads(l)
                if x["key"].startswith("g18|"):
                    for t in x["texts"]:
                        if (c := letter(t)):
                            per[x["key"].split("|")[2]][c] += 1
        for item, c in per.items():
            q = by_item.get(item)
            if q and c:
                out[(PAIRS[q["pair"]][0], q["surface"])][c.most_common(1)[0][0]] += 1
    return out


def decided(c):
    top = c.most_common(2)
    if not top:
        return None
    first, n = top[0]
    second = top[1][1] if len(top) > 1 else 0
    return first if n >= 2 and n >= 2 * second else None


def decide(a):
    for (lang, w), c in sorted(votes(a.models.split(","), a.run).items(), key=lambda kv: (kv[0][0], -sum(kv[1].values()))):
        k = decided(c)
        print(f"   {lang} {w:16s} {dict(sorted(c.items()))}  -> {LABEL[k] if k else 'not decided'}")


def write(a):
    v = votes(a.models.split(","), a.run)
    for lang in ("hi", "ta"):
        rows = collections.defaultdict(dict)                  # lexicon -> {word: value or None}
        why = {}
        for name, ws in CARRIED.get(lang, {}).items():
            for w in ws:
                rows[name][w] = {"cur": "INR"} if name == "currency" else None
                why[w] = "28 Nov (rulebook_cues)"
        for (lg, w), c in v.items():
            k = decided(c)
            if lg == lang and k and MEANING.get(k):
                name, val = MEANING[k]
                rows[name][w] = val
                why[w] = f"round 18 {dict(sorted(c.items()))}"
        lines = [f"# {PAIRS[[p for p in PAIRS if PAIRS[p][0] == lang][0]][1]}: written forms the questionnaire decided. GENERATED by",  # noqa: RUF015 - empty input keeps raising IndexError
                 "# eval/experiments/questionnaire/gaps.py; do not edit by hand. Each word is recognised as the lexicon's word; what is",
                 "# said does not change. Provenance per word: the 28 Nov cue decisions (rulebook_cues.py) or round 18's votes",
                 "# (five open models, options A-J; at least 2 votes and twice the runner-up)."]
        for name in sorted(rows):
            ws = rows[name]
            note = "; ".join(f"{w}: {why[w]}" for w in sorted(ws))
            if all(x is None for x in ws.values()):
                lines.append(f"lexicon({json.dumps(name)}, {json.dumps(sorted(ws), ensure_ascii=False)})   # {note}")
            else:
                lines.append(f"lexicon({json.dumps(name)}, {json.dumps(dict(sorted(ws.items())), ensure_ascii=False)})   # {note}")
        (RULES / lang / "questionnaire.star").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(lang, {n: sorted(ws) for n, ws in rows.items()})


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--labels", required=True)
    b.add_argument("--max", type=int, default=30)
    for name in ("decide", "write"):
        d = sub.add_parser(name)
        d.add_argument("--models", default="sarvam,gemma4_e4b,qwen27b,gemma4_31b,deepseek_v32")
        d.add_argument("--run", default="outputs/questionnaire/answers")
    a = p.parse_args()
    {"build": build, "decide": decide, "write": write}[a.cmd](a)


if __name__ == "__main__":
    main()
