"""Audit the written keypad aliases among the otherwise unlabeled natural role sites."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.common.reading.verbalisers import tamil as ta
from frontend.experiments.pronunciation_editor.tamil_reader_support import fit_support
from frontend.experiments.pronunciation_editor.tamil_reader_union import render
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_case_registry import register
from .tamil_context_report import ARMS, LEDGER
from .tamil_policy_actual import NAT
from .tamil_reader_report import (
    FROZEN_MODEL,
    bind,
    integer_forms,
    locate_output,
    surface,
    verdict,
)


def _item_kind(r):
    """Reader type of a trace record: ``typ`` (or the language for a word) in the renderer's ``boundary_trace`` records,
    ``kind`` in the older ``item_trace`` records and in records this module builds."""
    return (r.get("typ") or r.get("lang")) if "typ" in r else r["kind"]

KEYPAD = str.maketrans({letter: str(n) for n, letters in enumerate(
    ("", "", "ABC", "DEF", "GHI", "JKL", "MNO", "PQRS", "TUV", "WXYZ")) for letter in letters})
PHONE = re.compile(r"(?<![\w-])(?:[0-9]{1,4}-){2,}([A-Z]{4})\s*\($")


def keypad_alias_at(text, a, b):
    m = PHONE.search(text[:a])
    return m[1] if m and text[b:b+1] == ")" and m[1].translate(KEYPAD) == text[a:b] else None


def alias_verdict(text, output, target, word):
    """The renderer sometimes drops the opening parenthesis or merges a phoneword."""
    status, got = verdict(text, output, target)
    if status != "unresolved_alignment":
        return status, got
    a, b = target["bounds"]
    items = [i for i in output["items"] if i["start"] < b and i["end"] > a]
    if len(items) != 1:
        return status, None
    item = items[0]
    l, h = item["start"], item["end"]
    if l > a or h < b or text[b:h] != ")":
        return status, None
    # Some grouped ID items still contain literal digits before finalization.
    # In that case the finalizer can re-read them; inspect the final plain text.
    piece = locate_output(text, output, [l, h])
    digits = target["digits"]
    if text[l:a] == "(" and piece and piece.endswith(")"):
        got = piece[:-1].removeprefix("(")
    elif (PHONE.search(text[l:a]) and _item_kind(item) == "ID" and
          item["part"][1].endswith(" ".join(word) + " " + digits + ")")):
        stem = " ".join(word)
        left_mark = r"(?<!\w)" + re.escape(stem) + r"(?!\w)"
        if len(re.findall(left_mark, output["plain"])) != 1:
            return status, None
        bound = re.search(left_mark + r"\s+([^()]{1,140}?)\s*\)", output["plain"])
        if not bound:
            return status, None
        got = bound[1].strip()
    else:
        return status, None
    forms = integer_forms(digits)
    if surface(got) in forms["ID"]:
        return "proved", got
    if surface(got) in forms["Q"]:
        return "opposite_role", got
    return ("literal_digits_left" if got == digits else "unverified"), got


def run(root, baseline_only):
    camp = root / "outputs/retrieval_research"
    diag = camp / "diagnostics"
    actual, out = diag / "tamil_context_actual_v1", diag / "tamil_context_natural_alias_v1"
    pack, fit = diag / "tamil_context_pack_v1", diag / "tamil_reader_fit_v1/model.json"
    if sha(pack / "ledger.jsonl") != LEDGER or sha(fit) != FROZEN_MODEL:
        raise ValueError("natural context packet or character model changed")
    source, bases, rr = bind(camp / "runs/tamil_practical_natural_roles_01",
                             diag / "tamil_natural_role_pack_v1/sources.jsonl", NAT)
    members = []
    natural = [s for s in read(pack / "ledger.jsonl") if s["group"] == "natural"]
    for site in natural:
        idx = site["id"]
        text = source[idx]
        a, b = site["span"]
        word = keypad_alias_at(text, a, b)
        if word:
            members.append((idx, a, b, word))
    if len(natural) != 104 or len(members) != 3 or len(set(members)) != 3:
        raise ValueError("natural input no longer has the three checked source aliases")
    m = json.loads(fit.read_text())
    m["support"] = fit_support(root / "dataset_generation/data/pronunciation_editor/out/tamil_reader_roles_v1/train.jsonl", m["phrases"])
    whole, choices, report_sha = {}, {}, None
    if not baseline_only:
        r = json.loads((actual / "report.json").read_text())
        for f in ("source_choices.jsonl", "whole_replies.jsonl"):
            if sha(actual / f) != r["files"][f]:
                raise ValueError("published predictions changed")
        whole = {row["id"]: row["arms"] for row in read(actual / "whole_replies.jsonl") if row["cohort"] == "natural"}
        choices = {row["site"]: row["choices"] for row in read(actual / "source_choices.jsonl") if row["cohort"] == "natural"}
        report_sha = sha(actual / "report.json")
    counts, records, groups = defaultdict(Counter), [], defaultdict(dict)
    for idx, a, b, word in members:
        text, base = source[idx], bases[idx]
        target = {"role": "ID", "digits": text[a:b], "bounds": [a,b]}
        for arm in (("incumbent",) if baseline_only else ("incumbent", "money") + ARMS):
            if arm == "incumbent":
                output = base
            elif arm == "money":
                output = render(text, base, arm, m)
            else:
                output = render(text, base, "date_licensed", m, context_selector=lambda _, l, h: (choices[f"{idx}:{l}"][arm], None))  # noqa: B023 - closure left as written (frozen study)
            if not baseline_only and output["plain"] != whole[idx][arm]["plain"]:
                raise ValueError("natural complete output did not replay")
            status, got = alias_verdict(text, output, target, word)
            counts[arm][status] += 1
            records.append({"id": idx, "span": [a,b], "word": word, "digits": text[a:b], "arm": arm, "status": status, "got": got})
            if status == "opposite_role":
                groups[text,got,ta.digits(text[a:b])][f"natural-keypad:{arm}:{idx}:{a}"] = "ID"
    file = out / ("baseline.json" if baseline_only else "report.json")
    write_json(file, {"natural_sites_scanned": len(natural), "eligible": len(members), "unique_words": len({r[3] for r in members}),
                          "job": rr["job_id"], "input_sha": NAT, "model_report_sha": report_sha,
                          "counts": counts, "sites": records, "general_natural_accuracy": False})
    if not baseline_only and groups:
        register(camp, root / "docs/wrong_cases.md", out / "case_map.json", groups, {"alias_score_sha": sha(file)},
                 title="Tamil source-verified telephone keypad aliases", date="2026-11-19",
                 role_origin="Natural, keypad-verified")
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--baseline-only", action="store_true")
    a = p.parse_args()
    print(dict(run(a.root.resolve(), a.baseline_only)))
