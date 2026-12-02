"""Index only demonstrable opposite-role outputs of the practical Tamil study."""
from __future__ import annotations

import argparse
import fcntl
import json
import re
from collections import defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from eval.experiments.pronunciation_editor.tamil_reader_report import (
    integer_forms,
    surface,
)
from frontend.common.reading.verbalisers import tamil as ta
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha


def register(result, pack, root):
    camp = root / "outputs/retrieval_research"
    registry, lock = root / "docs/wrong_cases.md", camp / "cycles/editor_source_v1/logbook.lock"
    path = result / "proven_case_map.json"
    report = json.loads((result / "report.json").read_text())
    decisions = result / "decisions.jsonl"
    if sha(decisions) != report["decisions_sha"] or report["job"] != "190713.cluster":
        raise ValueError("expected audited full role decision file")
    gold = {r["id"]: r for k in ("development", "guards") for r in read(pack / (k + ".jsonl"))}
    groups = defaultdict(list)
    for r in read(decisions):
        g = gold[r["id"]]
        for arm, scored in r["arms"].items():
            for site, t in zip(scored["sites"], g["targets"], strict=True):
                if site["bounds"] != t["bounds"] or site["role"] != t["role"]:
                    raise ValueError("site order drift")
                if site["status"] != "opposite_role":
                    continue
                d, role = t["digits"], t["role"]
                got = site["got"]
                want = ta.digits(d) if role == "ID" else ta.cardinal(int(d))
                forms = integer_forms(d)
                opposite = "ID" if role == "Q" else "Q"
                if surface(got) not in forms[opposite] or surface(got) in forms[role] or surface(want) not in forms[role]:
                    raise ValueError("unproved error must not enter registry")
                key = (g["text"], got, want)
                groups[key].append((arm, r["id"], site["bounds"][0], role))
    marker = "<!-- tamil-practical-role:190713 -->"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        doc = registry.read_text()
        if path.exists():
            saved = json.loads(path.read_text())
            if (saved["decisions_sha"] != sha(decisions) or len(groups) != saved["unique"]
                    or not all("| " + c + " |" in doc for c in set(saved["bindings"].values()))):
                raise ValueError("registry receipt mismatch")
            return saved
        previous = {}
        for line in doc.splitlines():
            if line.startswith("| WC-"):
                cells = [s.strip() for s in line.strip("|").split("|")]
                if len(cells) == 7:
                    previous[tuple(cells[3:6])] = cells[0]
        index = max(map(int, re.findall(r"^\| WC-(\d+) ", doc, re.MULTILINE)))
        added, bindings = [], {}
        for key, appearances in sorted(groups.items()):
            case = previous.get(key)
            if case is None:
                index += 1
                case = "WC-" + str(index)
                roles = {e[3] for e in appearances}
                if len(roles) != 1:
                    raise ValueError("conflicting gold")
                role = next(iter(roles))
                cause = ("Identifier read as a quantity" if role == "ID" else "Quantity read digit by digit")
                row = (case, "2026-11-18", "ta", *key, cause + "; targeted span in an authored Tamil reply.")
                if any("\n" in s or "|" in s for s in row):
                    raise ValueError("table delimiter in case")
                added.append("| " + " | ".join(row) + " |")
            for arm, i, offset, _ in appearances:
                bindings[f"{arm}:{i}:{offset}"] = case
        if added:
            if marker in doc:
                raise ValueError("unexpected existing entry without receipt")
            with registry.open("a", encoding="utf-8") as out:
                out.write("\n## Full-reply Tamil reader selection, 190713.cluster\n\n" + marker + "\n\n"
                          "Only source-grounded spans proved to express the opposite role. Got and Want are the spoken span; "
                          "Want is one valid Tamil form. Policies can share an error; all memberships are in the result receipt. "
                          "Unverified spans and abstentions do not enter this table.\n\n"
                          "| ID | Date | Language | Input | Got | Want | Cause |\n|---|---|---|---|---|---|---|\n"
                          + "\n".join(added) + "\n")
        saved = {"decisions_sha": sha(decisions), "unique": len(groups), "added": len(added), "occurrences": len(bindings), "bindings": bindings}
        write_json(path, saved)
        return saved


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("result", "pack", "root"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    r = register(a.result, a.pack, a.root.resolve())
    print({k:v for k,v in r.items() if k != "bindings"})
