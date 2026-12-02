"""select_lr: the best (run, step) of a learning-rate sweep by dev macro-F1, linked as one checkpoint folder."""
import json

from tagger.experiments.final_v7 import select_lr


def test_select_lr(tmp_path):
    for name, scores in (("a", [0.90, 0.93]), ("b", [0.95, 0.94])):
        r = tmp_path / name; r.mkdir()
        with open(r / "dev.jsonl", "w") as f:
            for k, s in enumerate(scores):
                f.write(json.dumps({"step": 1000 * (k + 1), "macro_f1": s}) + "\n"); (r / f"ckpt_{1000 * (k + 1)}.pt").write_text(name)
        (r / "meta.json").write_text("{}"); (r / "tokenizer.json").write_text("{}")
    select_lr.main(["--runs", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(tmp_path / "best")])
    sel = json.load(open(tmp_path / "best" / "selection.json"))
    assert sel["picked"].endswith("/b") and sel["step"] == 1000
    assert (tmp_path / "best" / "ckpt_best.pt").read_text() == "b" and (tmp_path / "best" / "meta.json").exists()


def test_select_fits(tmp_path):
    for name, acc in (("x", 0.91), ("y", 0.93)):
        f = tmp_path / name; f.mkdir()
        json.dump({"linear": acc}, open(f / "fit.json", "w"))
        for n in ("vote.json", "linear.json", "combiner.pt"): (f / n).write_text(name)
    select_lr.main(["--fits", str(tmp_path / "x"), str(tmp_path / "y"), "--out", str(tmp_path / "best")])
    assert (tmp_path / "best" / "linear.json").read_text() == "y"
