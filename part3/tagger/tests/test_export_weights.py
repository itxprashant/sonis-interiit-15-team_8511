"""export_weights: weights only, V7Tagger loads the export unchanged and tags like the source (tiny random BERT)."""
import json

import pytest
import torch

from tagger import export_weights as E
from tagger import v7 as R
from tagger.experiments.final_v7.tests.test_train import make_enc, make_tok

LINES = [(["aapka", "emi", "5", "tarikh", "ko", "2,500", "hai"], "hi-en"), (["call", "9876543210", "at", "4:30", "pm,", "3rd", "floor"], "ta-en")]


@pytest.mark.parametrize("variant", ["A", "B"])
def test_export_round_trip(tmp_path, monkeypatch, variant):
    src, out = tmp_path / "run", tmp_path / "out"
    src.mkdir()
    tok, nv = make_tok(tmp_path)
    torch.manual_seed(1)
    net = R.Net(make_enc(nv), variant, len(R.label_set(variant)))
    with torch.no_grad():
        for p in net.parameters(): p.add_(torch.randn_like(p) * 0.5)                  # spans and values, not all O
    sd = net.state_dict()
    torch.save(sd, src / "ckpt_10.pt")
    (src / "meta.json").write_text(json.dumps({"variant": variant, "encoder": "/some/training/box/muril", "lr": 1e-4}))
    pt = E.export(src / "ckpt_10.pt", out, "tagger_v7_x")
    assert pt.name == "tagger_v7_x.pt" and sorted(p.name for p in out.iterdir()) == ["meta.json", "tagger_v7_x.pt"]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["variant"] == variant and meta["encoder"] == "google/muril-base-cased" and meta["labels"] == R.label_set(variant)
    assert "lr" not in meta and "/some/" not in json.dumps(meta)
    exp = torch.load(pt, map_location="cpu", weights_only=True)
    assert exp.keys() == sd.keys() and all(isinstance(v, torch.Tensor) and torch.equal(v, sd[k]) for k, v in exp.items())

    from transformers import AutoConfig, AutoModel, AutoTokenizer
    monkeypatch.setattr(AutoConfig, "from_pretrained", staticmethod(lambda *_a, **_k: make_enc(nv).config))
    monkeypatch.setattr(AutoModel, "from_config", staticmethod(lambda cfg: make_enc(nv)))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", staticmethod(lambda *_a, **_k: tok))
    import tagger
    a, b = tagger.load(src / "ckpt_10.pt", device="cpu"), tagger.load(pt, device="cpu")
    words, pairs = [w for w, _ in LINES], [p for _, p in LINES]
    la, lb = a.tag(words, pairs), b.tag(words, pairs)
    assert la == lb and any(l not in ("HI", "EN", "TA") for row in la for l in row)
    E.verify(src / "ckpt_10.pt", pt, "unused")


def test_export_copies_the_runs_tokenizer(tmp_path):
    src, out = tmp_path / "run", tmp_path / "out"
    src.mkdir()
    torch.save({"w": torch.zeros(2)}, src / "ckpt_1.pt")
    (src / "meta.json").write_text(json.dumps({"variant": "B"}))
    E.export(src / "ckpt_1.pt", out, "t")
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "t.pt"]                 # no tokenizer saved: none copied
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.txt", "training_args.json"):
        (src / f).write_text(f)
    E.export(src / "ckpt_1.pt", out, "t")
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "t.pt", "tokenizer.json", "tokenizer_config.json", "vocab.txt"]
    assert (out / "tokenizer.json").read_text() == "tokenizer.json"


def test_an_adapter_keeps_its_lora_settings_and_nothing_else(tmp_path):
    src, out = tmp_path / "run", tmp_path / "out"
    src.mkdir()
    torch.save({"w": torch.zeros(2)}, src / "ckpt_adapter.pt")
    (src / "meta.json").write_text(json.dumps({"variant": "B", "encoder": "/box/muril", "adapter_of": "/box/run/ckpt.pt",
                                               "args": {"lora": 64, "lora_alpha": 128.0, "lora_train_norms": True, "train": "/box/data"}}))
    E.export(src / "ckpt_adapter.pt", out, "t")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["args"] == {"lora": 64, "lora_alpha": 128.0, "lora_train_norms": True} and "/box" not in json.dumps(meta)


def test_rejects_non_state_dict(tmp_path):
    torch.save({"step": 3, "lr": 0.1}, tmp_path / "c.pt")
    (tmp_path / "meta.json").write_text(json.dumps({"variant": "B"}))
    with pytest.raises(ValueError):
        E.export(tmp_path / "c.pt", tmp_path / "o")
