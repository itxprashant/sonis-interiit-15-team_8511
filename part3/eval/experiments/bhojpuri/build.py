"""xlsx of Bhojpuri sentences -> outputs/bhojpuri/sentences.jsonl (stdlib only; one id, one text per row).

    python -m eval.experiments.bhojpuri.build "<path to the xlsx>"
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from xml.etree import ElementTree as ET

from shared.paths import outputs_for

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_xlsx_rows(path: str) -> list[list[str]]:
    z = zipfile.ZipFile(path)
    shared = [("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
              for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)]
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{{{NS['m']}}}row"):
        cells = []
        for c in row.findall("m:c", NS):
            v = c.find("m:v", NS)
            cells.append("" if v is None else shared[int(v.text)] if c.get("t") == "s" else v.text)
        rows.append(cells)
    return rows


def main(path: str) -> None:
    rows = [r for r in read_xlsx_rows(path) if any(r)]
    out_dir = outputs_for("bhojpuri")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sentences.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            text = " ".join(r).strip()
            f.write(json.dumps({"id": f"bho{i:04d}", "text": text, "has_digit": bool(re.search(r"\d", text)), "lang": "bho"},
                               ensure_ascii=False, sort_keys=True) + "\n")
    print(len(rows), "rows ->", out_dir / "sentences.jsonl")


if __name__ == "__main__":
    main(sys.argv[1])
