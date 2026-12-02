import json

from eval.curation import overlap as O

TEXT = "Aapka order 76729 kal shaam 5 baje tak deliver ho jayega, OTP 58656 hai"


def row(i, text, facts=()):
    return {"id": i, "text": text, "facts": list(facts)}


def setup(tmp_path, monkeypatch, train_rows):
    data = tmp_path / "data"
    (data / "clean").mkdir(parents=True)
    (data / "clean" / "final.jsonl").write_text(json.dumps(row("e1", TEXT, [{"cls": "ID", "surface": "76729"},
                                                                         {"cls": "ID", "surface": "order 76729"}])) + "\n"
                                                + json.dumps(row("e2", "short line")) + "\n")
    (data / "clean" / "splits.json").write_text(json.dumps({"e1": "validation", "e2": "test"}))
    monkeypatch.setattr(O, "EVAL_DATA", data)
    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps(r) + "\n" for r in train_rows))
    return train


def test_raw_norm_and_value_hits(tmp_path, monkeypatch):
    train = setup(tmp_path, monkeypatch, [
        {"id": "t1", "text": "PREFIX " + TEXT + " and more"},                      # raw and norm 8-grams
        {"id": "t2", "tokens": TEXT.lower().replace(",", "").split()},           # norm only (case, comma)
        {"id": "t3", "text": "nothing shared at all with any eval reply here"},
        {"id": "claude_synth_x", "text": TEXT},                                   # skipped like every loader
    ])
    hits, n = O.check([train], ["clean"])
    assert n == 3
    tests = {(h[2], h[3]) for h in hits}
    assert ("e1", "raw8") in tests and ("e1", "norm8") in tests
    assert all(h[1] == "validation" for h in hits) and not any(h[2] == "e2" for h in hits)
    raw = [h for h in hits if h[3] == "raw8"][0]
    assert raw[4] == 1.0 and raw[5].startswith("t1 (")


def test_value_only_and_cli(tmp_path, monkeypatch, capsys):
    train = setup(tmp_path, monkeypatch, [{"id": "t9", "text": "different words but the order 76729 again", "split": "train"},
                                          {"id": "t8", "text": TEXT, "split": "test"}])
    out = tmp_path / "hits.tsv"
    assert O.main(["--train", str(train), "--split", "train", "--sets", "clean", "--out", str(out)]) == 0
    assert "1 eval rows hit (value 1)" in capsys.readouterr().out
    lines = out.read_text().splitlines()
    assert lines[0].startswith("set\tsplit") and lines[1].split("\t")[:4] == ["clean", "validation", "e1", "value"]
