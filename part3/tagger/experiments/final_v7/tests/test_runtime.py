"""tagger/v7.py (run time) decodes exactly as the trainer's emit: same labels, attrs, attr_p for both variants (tiny random BERT)."""
import json

import pytest
import torch

from tagger import v7 as R
from tagger.experiments.final_v7 import train as X
from tagger.experiments.final_v7.tests.test_train import make_enc, make_tok

ITEMS = [{"id": "a", "pair": "hi-en", "words": ["aapka", "emi", "5", "tarikh", "ko", "2,500", "hai"]},
         {"id": "b", "pair": "ta-en", "words": ["call", "9876543210", "at", "4:30", "pm,", "3rd", "floor"]},
         {"id": "c", "pair": "hi-en", "words": (["word"] * 70) + ["5."] + ["x"] * 10}]            # longer than MAX_WORDS


@pytest.mark.parametrize("variant", ["A", "B"])
def test_runtime_matches_trainer(tmp_path, variant):
    tok, nv = make_tok(tmp_path)
    torch.manual_seed(1)
    net = X.Net(make_enc(nv), variant, len(X.label_set(variant))).eval()
    with torch.no_grad():
        for p in net.parameters(): p.add_(torch.randn_like(p) * 0.5)                   # spans and values, not all O
    X.emit(net, tok, ITEMS, tmp_path, "cpu", 0.5)
    want = json.loads((tmp_path / "labels_tagger.json").read_text())
    rnet = R.Net(make_enc(nv), variant, len(R.label_set(variant)))
    rnet.load_state_dict(net.state_dict()); rnet.eval()
    preds = R.predict_long(rnet, tok, [it["words"] for it in ITEMS], [it["pair"] for it in ITEMS], "cpu")
    assert any(p["spans"] for p in preds)
    for it, p in zip(ITEMS, preds):
        labs, av, ap_ = R.to_labels(p, len(it["words"]), it["pair"])
        assert labs == want["labels"][it["id"]] and av == want["attrs"][it["id"]] and ap_ == want["attr_p"][it["id"]]
        assert len(p["conf"]) == len(it["words"]) and all(0.0 <= c <= 1.0 + 1e-6 for c in p["conf"])


def test_load_tagger_reads_a_checkpoint(tmp_path, monkeypatch):
    tok, nv = make_tok(tmp_path)
    net = X.Net(make_enc(nv), "B", len(X.label_set("B")))
    torch.save(net.state_dict(), tmp_path / "ckpt_10.pt")
    (tmp_path / "meta.json").write_text(json.dumps({"variant": "B", "encoder": "google/muril-base-cased"}))
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    monkeypatch.setattr(AutoConfig, "from_pretrained", staticmethod(lambda *_a, **_k: make_enc(nv).config))
    monkeypatch.setattr(AutoModel, "from_config", staticmethod(lambda cfg: make_enc(nv)))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", staticmethod(lambda *_a, **_k: tok))
    import tagger
    tg = tagger.load(tmp_path / "ckpt_10.pt", device="cpu")
    assert isinstance(tg, R.V7Tagger) and tg.variant == "B"
    labs, conf = tg.tag([ITEMS[0]["words"]], ["hi-en"], conf=True)
    assert len(labs[0]) == len(ITEMS[0]["words"]) == len(conf[0])
    assert all(l in ("HI", "EN") or l[:2] in ("B-", "I-") for l in labs[0])
