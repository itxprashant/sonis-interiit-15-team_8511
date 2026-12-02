"""Local stand-in run (no GPU, no m_ind): the rule chunker marks the facts, the span renderer reads them with the Hindi rules.

    python -m eval.experiments.bhojpuri.local_run

The chunker only stands in for the tagger (it is the tagger's tier-1 and knows Hindi/Tamil shapes, not Bhojpuri). The renderer has no
Bhojpuri rules yet: Lang.BHO starts from Hindi (shared.semiotic.verbalizer_base), so spans are read as hi-en. Output:
outputs/bhojpuri/local_run.jsonl and a count summary. Not a score: there is no gold.
"""
from __future__ import annotations

import json
import re

from frontend.renderer.render import render
from shared.paths import outputs_for
from tagger.rule_chunker import chunk_facts

LEAF = {"UPI": "EMAIL", "ID": "ID", "SPACED": "ID", "TIME": "DATETIME", "DATE": "DATETIME", "AMT": "MONEY", "PCT": "MEASURE", "NUM": "CARDINAL"}


def labels_for(text: str):
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    labels = ["HI"] * len(words)
    for ch in chunk_facts(text):
        inside = [k for k, (s, e) in enumerate(words) if s < ch["end"] and e > ch["start"]]
        for n, k in enumerate(inside):
            labels[k] = f"{'B' if n == 0 else 'I'}-{LEAF.get(ch['type'], 'CARDINAL')}.hi"
    return text.split(), labels


def main() -> None:
    d = outputs_for("bhojpuri")
    with open(d / "sentences.jsonl", encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh]
    n_fact = n_changed = n_err = 0
    with open(d / "local_run.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            _words, labels = labels_for(r["text"])
            fact = any(l != "HI" for l in labels)
            try:
                spoken = render(r["text"], labels, "hi-en")
            except Exception as e:  # keep going; report at the end  # noqa: BLE001 - broad catch kept as in the run
                spoken, n_err = r["text"], n_err + 1
                r["error"] = repr(e)
            n_fact += fact
            n_changed += spoken != r["text"]
            f.write(json.dumps(dict(r, labels=labels, spoken=spoken), ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{len(rows)} rows, {n_fact} with a fact span, {n_changed} changed by the renderer, {n_err} errors -> {d / 'local_run.jsonl'}")


if __name__ == "__main__":
    main()
