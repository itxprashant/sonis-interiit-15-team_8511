"""End to end for Telugu: the final system's tagger (m_ind, trained on Hindi-English and Tamil-English replies) on real
Telugu sentences, its spans read by the span renderer with the questionnaire's Telugu rules.

    # on the cluster (GPU job): the tagger over the sentences
    python -m eval.experiments.questionnaire.tagger_te tag --run $W/tagger_v6/runs/m_ind --out DIR
    # locally: render and score
    python -m eval.experiments.questionnaire.tagger_te score --labels DIR/labels.jsonl

Inputs: ``inputs/telugu_tagger_sentences.jsonl`` (default), the 300 held-out real-text forms the study scores (296 with a sentence
in Naamapadam), each with its sentence; ``inputs/telugu_tagger_dev_sentences.jsonl``, 295 dev forms' sentences (round 3's
asked half, never scored), from which the gap round takes its words. The tagger is given the pair ta-en (its only Dravidian pair: it masks Hindi), so a
native span is labelled .ta; the Telugu rules read a native label in a Telugu reply as Telugu (no tagger knows Telugu).

Scores, per form: the tagger covered it (some word of the form is in a span); the rendered sentence says the form as the
rules say it on its own (the study's whole-span render, ``te_render``), exactly; the value is kept (the form's numbers read
back from the spans that hold it, telugu_eval's checker); no digit is left in the sentence.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

INPUTS = Path(__file__).with_name("inputs") / "telugu_tagger_sentences.jsonl"


def rows(path=None):
    return [json.loads(l) for l in open(path or INPUTS, encoding="utf-8") if l.strip()]


def tag(a):
    from tagger.mind import MindTagger
    rs = rows(a.inputs)
    tg = MindTagger(a.run)
    words = [r["text"].split() for r in rs]
    labels, attrs, attr_p = tg.tag(words, [r.get("pair") or "ta-en" for r in rs])   # Telugu sentences: ta-en (no pair field)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": r["id"], "labels": l, "attrs": at, "attr_p": ap}, ensure_ascii=False) + "\n" for r, l, at, ap in zip(rs, labels, attrs, attr_p))
    (out / "meta.json").write_text(json.dumps({"run": str(a.run), "n": len(rs), "device": tg.device, "tagger_meta": tg.meta.get("variant")},
                                              indent=2), encoding="utf-8")
    print("tagged", len(rs), "sentences on", tg.device)


def form_words(text, surface):
    """word indices of the form inside the sentence (its first occurrence, by words)"""
    w, f = text.split(), surface.split()
    for i in range(len(w) - len(f) + 1):
        if w[i:i + len(f)] == f:
            return list(range(i, i + len(f)))
    return []


def value_kept(family, surface, reading, inv, point):
    """the form's values, in order, are read back (contiguously) from the reading of the spans that hold it
    (telugu_eval's checker: written_values, read_value; rupees and paise as two numbers)"""
    from decimal import Decimal

    from eval.experiments.questionnaire.telugu_eval import read_value, written_values
    want, got = written_values(family, surface), read_value(reading, inv, point)
    if not want:
        return False
    alts = [want]
    if len(want) == 1 and want[0] != int(want[0]) and family == "amount":
        r_, p_ = divmod(want[0] * 100, 100)
        alts.append([Decimal(int(r_)), Decimal(int(p_))])
    return any(any(got[i:i + len(w)] == w for i in range(len(got) - len(w) + 1)) for w in alts)


def score(a):
    from eval.experiments.questionnaire.te_render import render
    from eval.experiments.questionnaire.telugu_eval import inverse
    from frontend.renderer.render import _sweep_span, detag
    from frontend.renderer.render import render as span_render
    inv, point = inverse()
    with open(a.labels, encoding="utf-8") as _fh:
        lab = {json.loads(l)["id"]: json.loads(l) for l in _fh if l.strip()}
    st = collections.defaultdict(collections.Counter)
    classes = collections.Counter()
    out_rows = []
    for r in rows(a.inputs):
        t = lab.get(r["id"])
        if not t:
            continue
        fam = r["family"]
        idx = form_words(r["text"], r["surface"])
        tag = "DATETIME" if fam == "time" else "MONEY"
        alone = render(r["surface"], [f"{'B' if i == 0 else 'I'}-{tag}.te" for i in range(len(r["surface"].split()))])
        labels = t["labels"]
        covered = any(re.match(r"[BI]-", labels[i]) for i in idx)
        for i in idx:
            if re.match(r"[BI]-", labels[i]):
                classes[labels[i][2:].split(".")[0].split("~")[0]] += 1
        attrs = t.get("attrs") or [None] * len(labels)
        lab2 = [f"{l}~{x}" if x and "-" in l else l for l, x in zip(labels, attrs)]
        tr = {}
        try:
            said = detag(span_render(r["text"], lab2, "te-en", trace=tr, attr_p=t.get("attr_p"), v14=False))
            err = None
        except Exception as e:  # noqa: BLE001 - broad catch kept as in the run
            said, err = r["text"], f"{type(e).__name__}: {e}"
        # the span records' readings, after the sweep that reads digits a span left (as the composed text does)
        held = " ".join(_sweep_span(x.get("text") or "", x.get("lang") or "te") for x in tr.get("rendered", [])
                        if any(x["i"] <= i < x["j"] for i in idx))
        vk = value_kept(fam, r["surface"], held, inv, point) if held else False
        c = st[fam]
        c["n"] += 1
        c["covered"] += covered
        c["said as alone"] += alone in said
        c["value kept"] += vk
        c["no digit"] += not re.search(r"[0-9౦-౯]", said)
        c["error"] += err is not None
        out_rows.append({"id": r["id"], "family": fam, "surface": r["surface"], "covered": covered, "alone": alone, "ok": alone in said, "value_kept": vk,
                             "said": said, "labels": [labels[i] for i in idx], "error": err})
    for fam, c in sorted(st.items()):
        n = c["n"]
        print(f"{fam:6s} n={n:3d}  tagger covers the form {100 * c['covered'] / n:5.1f}%  said as the rules say it alone "
              f"{100 * c['said as alone'] / n:5.1f}%  value kept {100 * c['value kept'] / n:5.1f}%  no digit left {100 * c['no digit'] / n:5.1f}%  errors {c['error']}")
    print("classes the tagger gave the forms' words:", dict(classes.most_common()))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out_rows)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tag")
    t.add_argument("--run", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--inputs", default=None, help="sentences (default: the held-out file); the dev file feeds the gap round")
    s = sub.add_parser("score")
    s.add_argument("--labels", required=True)
    s.add_argument("--out", default=None)
    s.add_argument("--inputs", default=None)
    a = p.parse_args()
    {"tag": tag, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
