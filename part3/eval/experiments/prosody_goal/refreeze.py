"""Study reply sets re-frozen under this branch's renderer (v5), for A1 (and later A4) and the next block's probes N1-N4.

    python -m eval.experiments.prosody_goal.refreeze a1                 # writes cases_ta_a1.jsonl, cases_hi_a1.jsonl, a1_refreeze.json
    python -m eval.experiments.prosody_goal.refreeze n                  # writes cases_<lang>_n1.jsonl, _n2, (ta) _n3, _n4 and n_refreeze.json

The study froze each reply's plain handoff (``expected``) under renderer v1; sets v1-v16 (Tamil) and some Hindi no
longer re-render to it, so ``prosody_research.cases.handoff`` refuses them. Here every case is rebuilt with the current
renderer (``frontend.handoff.sidecar.build``), ``expected`` becomes the new text, and a case is kept only when every fact
still has an accepted reading in that text (the study's own check: ``cases.facts_said``, the benchmark's Judge). A kept
case is renamed ``<source set>:<id>`` (``v1:ta05``) and carries ``source_set``, ``frozen_expected`` (the study's text) and
``text_changed``. Nothing about a reply (raw text, labels, facts, final) is edited; only the rendering moves.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from frontend.handoff import build

from eval.experiments.prosody_goal import n_ops as N
from eval.experiments.prosody_research import cases as C

HERE = Path(__file__).parent
A1_SETS = ("v1", "v2", "v3", "v4")           # development, then the earlier held-out sets, in this order
A1_KINDS = ("fact", "control")               # single replies
A1_SIZE = 60


def out_path(lang: str, tag: str) -> Path:
    return HERE / f"cases_{lang}_{tag}.jsonl"


def refreeze(case: dict, source_set: str) -> tuple[dict | None, str]:
    """-> (the re-frozen case, "") or (None, why it is dropped)."""
    try:
        h = build(case["text"], case["labels"], case["pair"], case.get("word_native"))
        new = h.text("current")
    except Exception as e:                                         # the renderer no longer reads this reply  # noqa: BLE001 - a failure is handled or skipped as before
        return None, f"renderer: {type(e).__name__}: {e}"
    row = dict(case, id=f"{source_set}:{case['id']}", source_set=source_set, expected=new, frozen_expected=case["expected"],
               text_changed=new != case["expected"])
    if case.get("control_of"):
        row["control_of"] = f"{source_set}:{case['control_of']}"
    missed = [f["surface"] for f, ok in zip(case["facts"], C.facts_said(row, new)) if not ok]
    if missed:
        return None, f"no accepted reading in the new text for: {', '.join(missed)}"
    return row, ""


def pick(lang: str, sets=A1_SETS, kinds=A1_KINDS, size=A1_SIZE, load=C.load) -> tuple[list[dict], list[dict]]:
    """The first ``size`` kept single replies of ``sets`` in file order, and every reply dropped on the way."""
    kept, dropped = [], []
    for s in sets:
        for case in load(f"{lang}_{s}"):
            if case["kind"] not in kinds:
                continue
            if len(kept) >= size:
                return kept, dropped
            row, why = refreeze(case, s)
            if row is None:
                dropped.append({"id": f"{s}:{case['id']}", "kind": case["kind"], "why": why})
            else:
                kept.append(row)
    return kept, dropped


def write(rows, path: Path) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


# ------------------------------------------------------------------------------------------------------ next block (N1-N4)
# README "Next block", Amendment N-1: the study's sets v5-v14 first, then v1-v4 where v5-v14 hold too few (never v15 or later, never this run's own sets), each a v5 copy.
#   n1  question replies (fact, control, medium) with their statement twins (``n_ops.statement_twin``: the same words, final ? written .; ``twin_of`` / ``control_of``)
#   n2  fact replies holding a spelled code with a doubled digit; Tamil also replies holding a long compound number word (>= 15 characters, splittable)
#   n3  Tamil fact replies with at least two commas in the handoff
#   n4  the first 30 fact replies of the A1 copies, and 6 medium replies (messages) of v1-v4 (the A1 copies hold no message)
N_SETS = tuple(f"v{k}" for k in (*range(5, 15), 1, 2, 3, 4))
N_SIZE = {"n1": 20, "n2": 24, "n3": 24, "n4": 30}
N4_MESSAGES = 6


def n_pick(lang: str, keep, kinds=("fact",), size=24, sets=N_SETS, load=C.load, rows=None) -> tuple[list[dict], list[dict]]:
    """The first ``size`` kept replies of ``sets`` (in ``sets`` order, file order inside a set) of ``kinds`` that ``keep(row)`` accepts, each text once."""
    kept, dropped, seen = [], [], set()
    for s in sets:
        for case in load(f"{lang}_{s}"):
            if len(kept) >= size:
                return kept, dropped
            if case["kind"] not in kinds or case["text"] in seen:
                continue
            row, why = refreeze(case, s)
            if row is None:
                dropped.append({"id": f"{s}:{case['id']}", "kind": case["kind"], "why": why})
            elif keep(row):
                seen.add(case["text"])
                kept.append(row)
    return kept, dropped


def spoken_handoff(row: dict):
    return build(row["text"], row["labels"], row["pair"], row.get("word_native"))


def has_double(row: dict) -> bool:
    return bool(N.doubled_digit_pairs(spoken_handoff(row)))


def has_long_compound(row: dict) -> bool:
    h = spoken_handoff(row)
    return bool(N.long_compounds([h.tokens[i].core for i in h.words()]))


def n1_rows(lang: str, size: int = N_SIZE["n1"], load=C.load) -> tuple[list[dict], list[dict]]:
    """Each question reply followed by its statement twin; a question whose twin loses a fact reading is dropped (reported)."""
    out, dropped = [], []
    qs, dropped = n_pick(lang, lambda r: N.is_question(r["expected"]) and r["final"] == "question", ("fact", "control", "medium"), size=size * 2, load=load)
    for q in qs:
        if len(out) >= 2 * size:
            break
        twin = N.statement_twin(q)
        missed = [f["surface"] for f, ok in zip(twin["facts"], C.facts_said(twin, twin["expected"])) if not ok]
        if missed:
            dropped.append({"id": q["id"], "kind": q["kind"], "why": f"twin: no accepted reading for {', '.join(missed)}"})
            continue
        out += [q, twin]
    return out, dropped


def n2_rows(lang: str, size: int = N_SIZE["n2"], load=C.load) -> tuple[list[dict], list[dict]]:
    """Doubled-code replies first (up to half the set for Tamil, all of it for Hindi), then, Tamil only, replies with a long compound number word."""
    if lang == "hi":
        return n_pick(lang, has_double, size=size, load=load)
    codes, dropped = n_pick(lang, has_double, size=size // 2, load=load)
    taken = {r["text"] for r in codes}
    words, more = n_pick(lang, lambda r: has_long_compound(r) and r["text"] not in taken, size=size - len(codes), load=load)
    return codes + words, dropped + more


def n3_rows(lang: str, size: int = N_SIZE["n3"], load=C.load) -> tuple[list[dict], list[dict]]:
    return n_pick(lang, lambda r: r["expected"].count(",") >= 2, size=size, load=load)


def n4_rows(lang: str, load=C.load) -> tuple[list[dict], list[dict]]:
    facts = [r for r in (json.loads(l) for l in out_path(lang, "a1").read_text(encoding="utf-8").splitlines()) if r["kind"] == "fact"][:N_SIZE["n4"]]
    msgs, dropped = n_pick(lang, lambda r: True, ("medium",), size=N4_MESSAGES, sets=A1_SETS, load=load)
    return facts + msgs, dropped


def main_n():
    report = {}
    for lang in ("hi", "ta"):
        for tag, make in (("n1", n1_rows), ("n2", n2_rows), ("n3", n3_rows), ("n4", n4_rows)):
            if tag == "n3" and lang == "hi":
                continue
            kept, dropped = make(lang)
            write(kept, out_path(lang, tag))
            report[f"{lang}_{tag}"] = {"kept": len(kept), "ids": [r["id"] for r in kept], "dropped": dropped}
            print(f"{lang} {tag}: kept {len(kept)}; dropped {len(dropped)}")
    (HERE / "n_refreeze.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main(tag="a1"):
    if tag == "n":
        return main_n()
    if tag != "a1":
        raise SystemExit("only the A1 and N selections are defined (A4 adds its own)")
    report = {}
    for lang in ("ta", "hi"):
        kept, dropped = pick(lang)
        write(kept, out_path(lang, tag))
        by_set = {s: sum(1 for r in kept if r["source_set"] == s) for s in A1_SETS}
        report[lang] = {"kept": len(kept), "per_set": by_set, "text_changed": sum(r["text_changed"] for r in kept), "dropped": dropped}
        print(f"{lang}: kept {len(kept)} ({by_set}); text moved in {report[lang]['text_changed']}; dropped {len(dropped)}")
        for d in dropped:
            print(f"  dropped {d['id']} ({d['kind']}): {d['why']}")
        if len(kept) < A1_SIZE:
            print(f"  WARNING: only {len(kept)} of {A1_SIZE}")
    (HERE / f"{tag}_refreeze.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:2])
