"""GOLD=v7: the decode level reads the v7 gold overlay in the form the final tagger gives at e2e; GOLD=v14 is unchanged."""
import json
import os
import subprocess
import sys

import pytest

from eval.runner import data
from shared import jsonl
from shared import tags_v7 as T
from shared.paths import LABELS_V7

VAL = jsonl.read(LABELS_V7 / "val.jsonl")
WITH_VALUE = [r for r in VAL if any(T.value_of(s["s"]) not in ("default", "*") and "|" not in T.value_of(s["s"]) for s in r["spans"])]


def item(r):
    return {"id": r["id"], "pair": r["pair"], "words": r["tokens"], "gold_labels": ["V14"] * len(r["tokens"])}


@pytest.mark.parametrize("r", WITH_VALUE[:5] + VAL[:5])
def test_v7_tags_match_the_overlay(r):
    t = data.v7_tags(r)
    n = len(r["tokens"])
    assert [T.to_v16(l) for l in r["labels_v7"]] == [l.split("-", 1)[1].split(".")[0] if "-" in l else "PLAIN" for l in t["labels"]]
    assert all(len(t[k]) == n for k in ("labels", "attrs", "attr_p", "conf")) and t["conf"] == [1.0] * n
    for sp in r["spans"]:
        v = T.value_of(sp["s"])
        for k in range(sp["i"], sp["j"]):
            assert t["labels"][k] == f"{'B' if k == sp['i'] else 'I'}-{sp['leaf']}.{r['langs'][k]}"
            want = None if v in ("default", "*") or "|" in v else v
            assert t["attrs"][k] == want and t["attr_p"][k] == (1.0 if want else None)
    outside = set(range(n)) - {k for sp in r["spans"] for k in range(sp["i"], sp["j"])}
    assert all(t["labels"][k] == r["langs"][k].upper() and t["attrs"][k] is None for k in outside)


def test_a_value_reaches_the_attrs():
    assert WITH_VALUE, "the val overlay has no span with a value"
    assert any(a for r in WITH_VALUE[:5] for a in data.v7_tags(r)["attrs"])


def test_gold_tags_v7_and_v14(monkeypatch):
    rows = VAL[:4]
    monkeypatch.setattr(data, "items", lambda level=None: [item(r) for r in rows])
    monkeypatch.setattr(data, "SET", "clean")
    monkeypatch.setattr(data, "SPLIT", "validation")
    monkeypatch.setattr(data, "GOLD", "v7")
    g = data.gold_tags()
    assert g["gold"] == "v7" and g["labels"][rows[0]["id"]] == data.v7_tags(rows[0])["labels"]
    assert data.labels_for("decode") == g["labels"]
    monkeypatch.setattr(data, "GOLD", "v14")
    g = data.gold_tags()
    assert g["gold"] == "v14" and g["attrs"] is None
    assert data.labels_for("decode")[rows[0]["id"]] == ["V14"] * len(rows[0]["tokens"])


def test_v7_misaligned_words_name_the_row(monkeypatch):
    r = VAL[0]
    monkeypatch.setattr(data, "items", lambda level=None: [dict(item(r), words=r["tokens"][:-1])])
    monkeypatch.setattr(data, "SET", "clean")
    monkeypatch.setattr(data, "SPLIT", "validation")
    monkeypatch.setattr(data, "GOLD", "v7")
    with pytest.raises(AssertionError, match=r["id"]):
        data.gold_tags()


def test_v7_set_files(monkeypatch):
    for sset, split, name in [("clean", "validation", "val"), ("clean", "test", "test"), ("devr", "test", "devr"), ("handwritten", "test", "hw")]:
        monkeypatch.setattr(data, "SET", sset)
        monkeypatch.setattr(data, "SPLIT", split)
        assert data.v7_file().name == f"{name}.jsonl"
    monkeypatch.setattr(data, "SET", "clean")
    monkeypatch.setattr(data, "SPLIT", "all")
    with pytest.raises(SystemExit, match="clean-all"):
        data.v7_file()


def test_fake_bench_with_gold_v7(tmp_path):
    env = dict(os.environ, FAKE="1", N_ITEMS="2", OUT_DIR=str(tmp_path), PYTHONPATH=".", GOLD="v7", SET="clean", SPLIT="validation")
    for st in ("items", "xlit decode", "run spans decode"):
        p = subprocess.run([sys.executable, "-m", "eval.runner.bench", *st.split()], env=env, capture_output=True, text=True, timeout=300, check=False)
        assert p.returncode == 0, p.stderr
    assert json.loads((tmp_path / "labels_decode.json").read_text())["gold"] == "v7"
    meta = json.loads((tmp_path / "meta_spans@decode.json").read_text())
    assert meta["gold"] == "v7" and meta["errors"] == 0
    p = subprocess.run([sys.executable, "-m", "eval.runner.bench", "run", "spans", "decode"], env=dict(env, GOLD="v14"),
                       capture_output=True, text=True, timeout=300, check=False)
    assert p.returncode != 0 and "GOLD=v7" in (p.stderr + p.stdout)


def test_v7n_overlay_follows_the_name_convention(monkeypatch):
    """GOLD=v7n reads eval/data/labels_v7n; it differs from v7 only by tokens that were PLAIN and became NAME; v7 is untouched"""
    from shared.paths import LABELS_V7N
    N = jsonl.read(LABELS_V7N / "val.jsonl")
    assert [r["id"] for r in N] == [r["id"] for r in VAL] and all(a["tokens"] == b["tokens"] for a, b in zip(N, VAL))
    n_new = 0
    for a, b in zip(VAL, N):
        for ta, tb in zip(a["tags"], b["tags"]):
            assert ta == tb or (ta == "PLAIN" and tb == "NAME")
            n_new += ta != tb
        assert [T.to_v16(l) for l in b["labels_v7"]] == [l if l != "PLAIN" else "PLAIN" for l in b["tags"]]
    assert n_new > 0
    monkeypatch.setattr(data, "GOLD", "v7n")
    monkeypatch.setattr(data, "SET", "clean"); monkeypatch.setattr(data, "SPLIT", "validation")
    assert data.v7_file() == LABELS_V7N / "val.jsonl"
    changed = next(b for a, b in zip(VAL, N) if a["tags"] != b["tags"])
    assert "B-NAME.en" in data.v7_tags(changed)["labels"] or any(l.split("-", 1)[-1].startswith("NAME") for l in data.v7_tags(changed)["labels"])
