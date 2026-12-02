"""Build the fallback's retrieval bank from the langgen questionnaire answers (``fallback_bank_answers/``), per language.

    python -m fallback_retrieval.build_bank            # -> fallback_retrieval/data/bank_<code>.jsonl, report on stdout

The bank is what the autonomous langgen pipeline already makes for any language: its questions and the cluster models'
answers. Two kinds of row, each kept when at least two models give the same reading (langgen's own ``answers.load`` +
``majority``: one vote per model, a reading must be parsed, digit-free and in the language's script):
- ``form``: a written-form question ("A reply in Hindi contains the written form "₹12.45 crore", which is an amount of
  money. How does the agent say it aloud?"); written = that form;
- ``word``: a unit, currency, scale, part-of-day, weekday or month word ("In Hindi, what is the word for kilometres (as in
  5 km)?"); written = the English names in the question (``kilometres``, ``km``), one row each. Most spans the fallback gets
  are such words left over beside a fact (``minute``, ``per month``, ``days``).
Nothing here is written by hand: no reading, no row, no rule. Left out:
- number words alone, sheet words (the decimal point word ...), cue-word questions (their answers are option letters);
- ``code`` questions (PIN, PNR, OTP): the fallback never receives PHONE or ID spans;
- every key outside ``lg.<code>|`` (``gold|``, ``held|``, ``pool|`` ask about eval-set rows and must not reach a prompt).
Several runs may answer one key: the first run in name order keeps it (as ``merge_in`` keeps what is already there).
"""
from __future__ import annotations

import collections
import json
import re
import sys
import tempfile
from pathlib import Path

from eval.experiments.questionnaire.langgen.answers import load, majority
from eval.experiments.questionnaire.langgen.spec import LANGS
from shared.paths import EVAL, ROOT
from fallback_retrieval.quality import clean, surface

ANSWERS = ROOT / "fallback_bank_answers"
INPUTS = EVAL / "experiments" / "questionnaire" / "inputs"
OUT = ROOT / "fallback_retrieval" / "data"
CODES = ("hi", "ta")
DROP_FAMILIES = {"code"}                 # PHONE / ID: never sent to the fallback (frontend/fallback/escalator.py NEVER)
WORD_FAMILIES = {"unit", "currency", "scale", "part", "weekday", "month"}    # "the word for kilometres (as in 5 km)"
TAG = {"amount": "MONEY", "date": "DATETIME", "time": "DATETIME", "year": "DATETIME", "duration": "MEASURE",
       "measure": "MEASURE", "percent": "MEASURE", "range": "RANGE", "ordinal": "ORDINAL", "model": None,
       "unit": "MEASURE", "currency": "MONEY", "scale": "MONEY", "part": "DATETIME", "weekday": "DATETIME", "month": "DATETIME"}
NAMES = (re.compile(r"word for (?:the )?([A-Za-z ]+?) \(as in [^)]*?([A-Za-z%°]+)\)"),   # unit: kilometres, km
         re.compile(r"(?:currency|number) word '([^']+)'"),                             # currency, scale: dollars, hundred
         re.compile(r"name of the (?:day|month) ([A-Z][a-z]+)"))                         # weekday, month: Monday, January


def written_forms(q: dict) -> list[str]:
    """The written forms a question is about: its surface for a written-form question; for a word question the English
    names in its text (``kilometres``, ``km``), or the key's last part (``part.afternoon`` -> ``afternoon``)."""
    if q["family"] not in WORD_FAMILIES:
        return [q["surface"]]
    line = q["prompt"].split("\n")[1] if "\n" in q["prompt"] else q["prompt"]
    names = [g.strip() for p in NAMES if (m := p.search(line)) for g in m.groups() if g and g.strip()]
    if q["family"] == "part":
        names.append(q["surface"].split(".", 1)[1])
    return list(dict.fromkeys(names))


def questions(code: str) -> dict:
    """{item: question row} of one language: its written-form questions and its word questions (greedy keys only;
    ``|s`` are the samples)."""
    out = {}
    for f in sorted(INPUTS.glob("lg*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                key = r.get("key", "")
                if not key.startswith(f"lg.{code}|") or key.endswith("|s") or r.get("family") in DROP_FAMILIES:
                    continue
                if "written form" not in r.get("prompt", "") and r.get("family") not in WORD_FAMILIES:
                    continue
                out.setdefault(key.split("|")[2], r)
    return out


def merged(code: str, folder: Path) -> list[str]:
    """Write <folder>/<model>/answers.jsonl: every run's lg.<code> rows, the first run (name order) keeping a key. -> models"""
    seen = collections.defaultdict(set)
    rows = collections.defaultdict(list)
    for f in sorted(ANSWERS.glob("*/*/answers.jsonl")):
        model = f.parent.name
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                x = json.loads(line)
                if x["key"].startswith(f"lg.{code}|") and x["key"] not in seen[model]:
                    seen[model].add(x["key"])
                    rows[model].append(line if line.endswith("\n") else line + "\n")
    for model, lines in rows.items():
        (folder / model).mkdir(parents=True, exist_ok=True)
        (folder / model / "answers.jsonl").write_text("".join(lines), encoding="utf-8")
    return sorted(rows)


def build(code: str) -> tuple[list[dict], collections.Counter]:
    lg, qs, stats = LANGS[code], questions(code), collections.Counter()
    with tempfile.TemporaryDirectory() as tmp:
        models = merged(code, Path(tmp))
        votes = load(code, models=models, run=tmp)
    rows = []
    for item, q in sorted(qs.items()):
        vs = votes.get(item, [])
        stats["questions"] += 1
        stats[f"answered by {len(vs)}"] += 1
        reading, n, usable = majority(vs, lg) if vs else (None, 0, 0)
        if reading is None or n < 2:
            stats["no two models agree"] += 1
            continue
        winners = [v for v in vs if v.ok(lg) and v.main == reading]
        also = sorted({a for v in winners for a in v.alts if a != reading and lg.share(a) >= 0.8 and not any(c.isdigit() for c in a)})
        kind = "word" if q["family"] in WORD_FAMILIES else "form"
        for j, written in enumerate(written_forms(q)):
            rows.append({"id": f"{code}:{item}" + (f".{j}" if j else ""), "pair": lg.pair, "lang": code, "kind": kind,
                         "family": q["family"], "tag": TAG.get(q["family"]), "written": written, "meaning": q.get("meaning"),
                         "reading": reading, "also_ok": also, "votes": n, "usable": usable,
                         "models": {v.model: v.main for v in vs}, "key": q["key"]})
        stats[f"kept {kind}"] += 1
    return [dict(r, source="langgen") for r in rows], stats


GOLDEN_TAGS = {"MONEY", "MEASURE", "DATETIME", "RANGE", "CARDINAL", "ORDINAL", "FRACTION", "SCORE"}   # what the fallback can get


def golden(code: str, path: Path) -> tuple[list[dict], collections.Counter]:
    """Rows of our golden bank (the bank-filling harness's export, ``golden_bank.jsonl``: hi and ta only), one per reading
    language (hi / ta / en: the en readings serve spans read in English). Only the fact tags the fallback can receive."""
    stats, rows = collections.Counter(), []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            stats["rows"] += 1
            if r.get("status") not in (None, "ok"):
                stats["upstream not approved"] += 1
                continue
            if r.get("tag") not in GOLDEN_TAGS:
                stats[f"dropped tag {r.get('tag')}"] += 1
                continue
            for lang, reading in sorted((r.get("reading") or {}).items()):
                if lang not in (code, "en") or not reading or re.search(r"\d", reading):
                    continue
                also = [a for a in ((r.get("also_ok") or {}).get(lang) or []) if a and not re.search(r"\d", a)]
                rows.append({"id": f"golden.{code}:{r['id']}.{lang}", "pair": f"{code}-en", "lang": lang, "source": "golden",
                             "kind": "form" if re.search(r"\d", r["raw"]) else "word", "family": r["tag"].lower(), "tag": r["tag"],
                             "written": r["raw"], "meaning": r.get("meaning"), "reading": reading, "also_ok": also})
                stats[f"kept {lang}"] += 1
    return rows, stats


def eval_surfaces() -> set[str]:
    """Normalized surfaces, not readings, of facts/others/names across the local eval sets."""
    out = set()
    for f in sorted((EVAL / "data").glob("*/final.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                for field in ("facts", "others", "names"):
                    out.update(surface(x.get("surface", "")) for x in row.get(field) or [])
    out.discard("")
    if not out:
        raise ValueError("No eval surfaces found; refusing to build an unscreened bank")
    return out


def write(rows: list[dict], path: Path, seen: set[str]) -> int:
    kept, counts = clean(rows, seen)
    print(f"{path.name}: {len(kept)} kept; exclusions {dict(counts)}", file=sys.stderr)
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in kept)
    return len(rows) - len(kept)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", action="append", default=[], help="code=path of a golden_bank.jsonl export (hi=..., ta=...)")
    ap.add_argument("--audit-existing", action="store_true", help="re-screen all checked-in bank files in place")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seen = eval_surfaces()
    if a.audit_existing:
        for path in sorted([*OUT.glob('bank_*.jsonl'), *OUT.glob('golden_*.jsonl')]):
            write([json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()], path, seen)
        return
    for code in CODES:
        rows, stats = build(code)
        dropped = write(rows, OUT / f"bank_{code}.jsonl", seen)
        fam = collections.Counter(r["family"] for r in rows)
        print(f"{code} langgen: {dict(stats)}; by family {dict(fam.most_common())}; {dropped} excluded", file=sys.stderr)
    for spec in a.golden:
        code, path = spec.split("=", 1)
        rows, stats = golden(code, Path(path))
        dropped = write(rows, OUT / f"golden_{code}.jsonl", seen)
        print(f"{code} golden: {dict(stats)}; {dropped} excluded", file=sys.stderr)


if __name__ == "__main__":
    main()
