"""outputs/bhojpuri/synth.jsonl -> eval/data/bhojpuri/final.jsonl, the clean-row schema the holy bench reads (SET=bhojpuri).

    python -m eval.experiments.bhojpuri.to_bench

PROVISIONAL gold. The bench has no `bho` pair, so every row is `pair: hi-en` (Bhojpuri read as the Hindi proxy: tagger, renderer,
transliteration, TTS voice and ASR all run unchanged). The accepted / preferred readings come from the OLD regex reading library
(`frontend/common/reading`, Hindi words), which is independent of the span renderer. They are Hindi readings: a Bhojpuri speaker must
replace the ones that differ (बाईस vs the Bhojpuri form) before any number is quoted. Rows whose fact the library cannot parse are
dropped and counted. Regenerate with the synth step first; the file is rebuilt, never hand-edited (same rule as eval/data/clean).
"""
from __future__ import annotations

import collections
import json
import re
import sys

from frontend.common.reading.parse import parse_fact
from frontend.common.reading.readings import accepted, canonical
from shared.paths import EVAL_DATA, outputs_for

KINDS = {"CARDINAL": ["NUM"], "YEAR": ["DATE", "NUM"], "DATE": ["DATE"], "TIME": ["TIME"], "MONEY": ["AMT"], "MEASURE": ["NUM", "PCT"], "FRACTION": ["NUM"],
             "ORDINAL": ["NUM"], "RANGE": ["NUM", "DATE"], "PHONE": ["ID"], "ID": ["ID"], "EMAIL": ["UPI"]}
BENCH_CLASS = {"YEAR": "DATETIME", "DATE": "DATETIME", "TIME": "DATETIME", "MONEY": "MONEY", "PHONE": "PHONE", "ID": "ID", "EMAIL": "EMAIL", "RANGE": "RANGE"}
OTHER = {"CARDINAL": "CARDINAL", "MEASURE": "MEASURE", "FRACTION": "FRACTION", "ORDINAL": "ORDINAL", "LETTERS": "LETTERS"}
LATIN = re.compile(r"[A-Za-z]")


UNITS = {"किलो": "किलो", "लीटर": "लीटर", "ग्राम": "ग्राम", "किमी": "किलोमीटर"}


def read_measure(surface: str):
    """'5 किलो' -> number words (library) + the unit word; the library does not know Devanagari units"""
    num, _, unit = surface.rpartition(" ")
    if unit not in UNITS or not num:
        return None
    got = read_fact("CARDINAL", num)
    if got is None:
        return None
    spec, pref, reads = got
    return dict(spec, unit=UNITS[unit]), f"{pref} {UNITS[unit]}", [f"{x} {UNITS[unit]}" for x in reads]


def read_fact(cls: str, surface: str):
    """-> (spec, preferred, readings) or None"""
    if cls == "MEASURE" and surface.rpartition(" ")[2] in UNITS:
        return read_measure(surface)
    for k in KINDS[cls]:
        try:
            spec = parse_fact(k, surface)
        except Exception:  # noqa: BLE001 - broad catch kept as in the run
            spec = None
        if not spec:
            continue
        for lang in ("hi", "en"):  # IDs / phones are read in English
            try:
                pref = canonical(spec, lang)
                break
            except Exception:  # noqa: BLE001 - broad catch kept as in the run
                pref = None
        if not pref:
            continue
        try:
            reads = list(dict.fromkeys([pref] + accepted(spec)))
        except Exception:  # noqa: BLE001 - broad catch kept as in the run
            reads = [pref]
        # '+' said in the reply's script (main d16a772b: numbers in the reply's language): "plus नौ एक" -> also "प्लस नौ एक"
        reads = list(dict.fromkeys(reads + [r.replace("plus ", "प्लस ") for r in reads if "plus " in r and re.search("[ऀ-ॿ]", r)]))
        return spec, pref, reads
    return None


def convert(r: dict):
    facts, others, names, text, oracle = [], [], [], r["text"], r["text"]
    tags = ["PLAIN"] * len(r["tokens"])
    for f in r["facts"]:
        cls, surf = f["cls"], f["surface"]
        s, e = f["token_span"]
        if cls == "NAME":
            names.append({"native": surf, "ref_wav": None, "surface": surf})
            for i in range(s, e): tags[i] = "NAME"
            continue
        if cls == "LETTERS":
            pref = " ".join(surf)
            others.append({"kind": "LETTERS", "surface": surf, "preferred": pref, "readings": [pref, " ".join(surf.lower())], "forbidden": [], "note": ""})
            for i in range(s, e): tags[i] = "LETTERS"
            oracle = oracle.replace(surf, pref, 1)
            continue
        got = read_fact(cls, surf)
        if got is None:
            return None
        spec, pref, reads = got
        oracle = oracle.replace(surf, pref, 1)
        if cls in BENCH_CLASS:
            facts.append({"cls": BENCH_CLASS[cls], "surface": surf, "preferred": pref, "readings": reads, "forbidden": [], "dropped": [], "suggested": [], "verdicts": [], "note": "", "value": spec})
            for i in range(s, e): tags[i] = BENCH_CLASS[cls]
        else:
            others.append({"kind": OTHER[cls], "surface": surf, "preferred": pref, "readings": reads, "forbidden": [], "note": ""})
            for i in range(s, e): tags[i] = OTHER[cls]
    langs = ["en" if LATIN.search(w) else "hi" for w in r["tokens"]]
    return {"errors": [], "facts": facts, "flags": [], "human": None, "id": r["id"], "langs": langs, "names": names, "normalised": oracle, "notes": ["bho_proxy:hindi_readings_provisional"],
                "others": others, "pair": "hi-en", "slice": "bho_synth", "source": "bhojpuri_template_code", "split": r["split"], "status": "ok", "tags": tags, "text": text,
                "tokens": r["tokens"], "trap": None, "lang_actual": "bho"}


def main() -> None:
    with open(outputs_for("bhojpuri") / "synth.jsonl", encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh]
    out, dropped = [], collections.Counter()
    for r in rows:
        c = convert(r)
        if c is None:
            dropped[r["cls"]] += 1
        else:
            out.append(c)
    d = EVAL_DATA / "bhojpuri"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "final.jsonl", "w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{len(out)} rows -> {d / 'final.jsonl'}; split {dict(collections.Counter(c['split'] for c in out))}; dropped (unparsed) {dict(dropped)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
