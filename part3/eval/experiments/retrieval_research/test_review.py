import csv
import json

import pytest

from .review import pack


def test_review_pack_blinds_models_and_omits_machine_verdicts(tmp_path):
    rows = [{"id": "x", "pair": "hi-en", "tag": "CARDINAL", "level": "new_value", "lang": "hi",
                 "orig": "3", "words": ["Pay", "3"], "cands": ["तीन", "चार"], "acceptable": [0]}]
    out = tmp_path / "review"
    manifest = pack(rows, {"evidence": [{"id": "x", "pick": 0}], "no_evidence": [{"id": "x", "pick": 1}]}, out)
    forms = list(csv.DictReader((out/"review_hi-en.csv").open(encoding="utf-8-sig")))
    assert manifest["options"] == 2
    assert all(r["faithful"] == "" for r in forms)
    assert all("acceptable" not in r and "systems" not in r for r in forms)
    assert not list(out.glob("*private*"))
    mapping = json.loads((tmp_path/"review_private_key.json").read_text())
    assert len(mapping) == 2
    with pytest.raises(ValueError, match="overwrite"):
        pack(rows, {}, out)
