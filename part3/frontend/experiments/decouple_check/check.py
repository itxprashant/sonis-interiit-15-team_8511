"""Identity gate for the engine / rules decoupling (docs/plans/rules_decoupling.md): render every set the same way before
and after a move and compare the text row by row. A pure refactor changes nothing.

    python -m frontend.experiments.decouple_check.check snapshot OUT.jsonl      # render everything, write {set, id, text, sha}
    python -m frontend.experiments.decouple_check.check compare BASE.jsonl      # render again, list every row that differs
    python -m frontend.experiments.decouple_check.check snapshot-decisions OUT.jsonl   # G5: Plan.decisions of every row
    python -m frontend.experiments.decouple_check.check compare-decisions BASE.jsonl   # exit 1 on any moved decision
    python -m frontend.experiments.decouple_check.check snapshot-tests OUT.txt         # G7: the failing pytest ids
    python -m frontend.experiments.decouple_check.check compare-tests BASE.txt         # exit 1 on a new failure

Sets: eval/data/labels_v7/{val,test,devr,hw} with gold labels (eval.runner.data.v7_tags), eval/data/bhojpuri validation with its
gold tags (eval.runner.data.gold_labels), and clean validation with the shipped tagger's labels (B_s4, a copy in
outputs/decouple_check/inputs/). The full shipped path: planner + span renderer (frontend.planner.render), no transliteration,
default settings.
"""
from __future__ import annotations

import hashlib
import json
import sys

from eval.runner.data import gold_labels, v7_tags
from frontend.planner import render
from shared.paths import EVAL_DATA, ROOT

INPUTS = ROOT / "outputs" / "decouple_check" / "inputs"


def rows():
    for name in ("val", "test", "devr", "hw"):
        with open(EVAL_DATA / "labels_v7" / f"{name}.jsonl", encoding="utf-8") as _fh7:
            for line in _fh7:
                r = json.loads(line)
                yield f"{name}/gold", r["id"], r["tokens"], v7_tags(r)["labels"], r["pair"]
    with open(EVAL_DATA / "bhojpuri" / "final.jsonl", encoding="utf-8") as _fh6:
        for line in _fh6:
            r = json.loads(line)
            if r["split"] == "validation":
                yield "bhojpuri/gold", r["id"], r["text"].split(), gold_labels(r), r["pair"]
    with open(INPUTS / "fix_clean_val.items.json", encoding="utf-8") as _fh5:
        items = json.load(_fh5)["items"]
    with open(INPUTS / "fix_clean_val.labels_tagger.json", encoding="utf-8") as _fh4:
        labels = json.load(_fh4)["labels"]
    for it in items:
        lab = labels.get(it["id"])
        if lab and len(lab) == len(it["words"]):
            yield "val/B_s4", it["id"], it["words"], lab, it["pair"]


def render_all():
    for s, rid, words, labels, pair in rows():
        try:
            text = render(" ".join(words), list(labels), pair, None, None)
        except Exception as e:  # noqa: BLE001 - a failing item is recorded, the run goes on (an error is an output too: it must not appear or vanish)
            text = f"!!ERROR {type(e).__name__}: {e}"[:300]
        yield {"set": s, "id": rid, "text": text, "sha": hashlib.sha1(text.encode()).hexdigest()[:12]}


def decisions_all():
    """G5: the planner's decisions per row (decision id, position, form, meaning, why, score), as plain JSON."""
    from frontend.planner import plan
    for s, rid, words, labels, pair in rows():
        try:
            dec = plan(list(words), list(labels), pair).decisions
        except Exception as e:  # noqa: BLE001 - a failing item is recorded, the run goes on
            dec = [f"!!ERROR {type(e).__name__}: {e}"[:300]]
        blob = json.dumps(dec, ensure_ascii=False, sort_keys=True, default=str)
        yield {"set": s, "id": rid, "decisions": json.loads(blob), "sha": hashlib.sha1(blob.encode()).hexdigest()[:12]}


TEST_ARGS = ["frontend", "shared", "--ignore=frontend/renderer/tests/test_xlit_modes.py"]


def failing_tests():
    """G7: the ids of the pytest failures and errors (the list is the baseline, not zero: main has known failures)."""
    import subprocess
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", *TEST_ARGS],
                         capture_output=True, text=True, check=False).stdout
    return sorted({l.split(" ", 1)[1].split(" - ")[0] for l in out.splitlines() if l.startswith(("FAILED ", "ERROR "))})


def _compare(items, path, key, show):
    with open(path, encoding="utf-8") as _fh3:
        base = {(r["set"], r["id"]): r for r in map(json.loads, _fh3)}
    diff, seen = [], set()
    for r in items:
        k = (r["set"], r["id"]); seen.add(k)
        b = base.get(k)
        if b is None or b["sha"] != r["sha"]:
            diff.append((k, b[key] if b else None, r[key]))
    missing = [k for k in base if k not in seen]
    for k, old, new in diff[:40]:
        print(f"{k[0]} {k[1]}\n  - {show(old)}\n  + {show(new)}")
    print(f"{len(seen)} rows rendered, {len(diff)} differ, {len(missing)} missing from this run")
    sys.exit(1 if diff or missing else 0)


def main():
    mode, path = sys.argv[1], sys.argv[2]
    if mode == "snapshot-decisions":
        n = 0
        with open(path, "w", encoding="utf-8") as f:
            for r in decisions_all():
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"); n += 1
        print(f"{n} rows -> {path}")
        return
    if mode == "compare-decisions":
        return _compare(decisions_all(), path, "decisions", lambda d: json.dumps(d, ensure_ascii=False))
    if mode == "snapshot-tests":
        ids = failing_tests()
        with open(path, "w", encoding="utf-8") as _fh2:
            _fh2.write("".join(i + "\n" for i in ids))
        print(f"{len(ids)} failing -> {path}")
        return
    if mode == "compare-tests":
        with open(path, encoding="utf-8") as _fh1:
            base = set(_fh1.read().split())
        now = set(failing_tests())
        new, fixed = sorted(now - base), sorted(base - now)
        print(f"{len(now)} failing, {len(new)} new, {len(fixed)} fixed" + "".join(f"\n  new: {i}" for i in new))
        sys.exit(1 if new else 0)
    if mode == "snapshot":
        n = 0
        with open(path, "w", encoding="utf-8") as f:
            for r in render_all():
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"); n += 1
        print(f"{n} rows -> {path}")
        return
    with open(path, encoding="utf-8") as _fh:
        base = {(r["set"], r["id"]): r for r in map(json.loads, _fh)}
    diff, seen = [], set()
    for r in render_all():
        k = (r["set"], r["id"]); seen.add(k)
        b = base.get(k)
        if b is None or b["sha"] != r["sha"]:
            diff.append((k, b["text"] if b else None, r["text"]))
    missing = [k for k in base if k not in seen]
    for k, old, new in diff[:40]:
        print(f"{k[0]} {k[1]}\n  - {old}\n  + {new}")
    print(f"{len(seen)} rows rendered, {len(diff)} differ, {len(missing)} missing from this run")
    sys.exit(1 if diff or missing else 0)


if __name__ == "__main__":
    main()
