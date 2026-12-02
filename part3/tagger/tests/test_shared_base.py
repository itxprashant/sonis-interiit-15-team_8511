"""Shared frozen base (shared/encoder_base.py) + tagger adapters (tagger/export_adapter.py): an adapter exported from a LoRA run that
also trained its LayerNorms / biases decodes exactly like the run's full checkpoint; two adapters share the base's tensors without
touching each other or the base; a batch decodes like its replies one by one."""
import json

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from shared import encoder_base
from tagger import export_adapter, v7

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "aap", "ka", "order", "500", "rs", "hai", "kal", "paneer", "naan"]
REPLIES = [["aap", "ka", "order", "500", "rs", "hai"], ["kal", "paneer", "naan"], ["aap", "ka", "kal"]]
PAIRS = ["hi-en", "hi-en", "ta-en"]


@pytest.fixture(autouse=True)
def _fresh_cache():
    encoder_base.clear(); yield; encoder_base.clear()


def _enc_dir(tmp_path):
    d = tmp_path / "enc"; d.mkdir()
    (d / "vocab.txt").write_text("\n".join(WORDS) + "\n")
    BertTokenizerFast(vocab_file=str(d / "vocab.txt")).save_pretrained(d)
    torch.manual_seed(1)
    BertModel(BertConfig(vocab_size=len(WORDS), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64)).save_pretrained(d)
    return d


def _norms_run(tmp_path, enc_dir, name, seed):
    """a LoRA + norms run as train.py saves it: the whole state (base matrices included) and meta args lora_train_norms"""
    torch.manual_seed(seed)
    net = v7.Net(BertModel.from_pretrained(enc_dir), "B", len(v7.label_set("B"))); v7.add_lora(net.enc, 4, 8.0)
    with torch.no_grad():
        for k, p in net.named_parameters():
            if "lora_B" in k or "LayerNorm" in k or k.endswith(".bias") or not k.startswith("enc."): p.add_(0.05 * torch.randn_like(p))
    d = tmp_path / name; d.mkdir()
    torch.save(net.state_dict(), d / "ckpt_10.pt")
    json.dump({"variant": "B", "encoder": str(enc_dir), "args": {"lora": 4, "lora_alpha": 8.0, "lora_train_norms": True}}, open(d / "meta.json", "w"))
    BertTokenizerFast.from_pretrained(enc_dir).save_pretrained(d)
    return d / "ckpt_10.pt"


def test_adapter_decodes_like_its_full_checkpoint_and_shares_the_base(tmp_path):
    enc_dir = _enc_dir(tmp_path)
    full_ck = _norms_run(tmp_path, enc_dir, "run_a", 2)
    export_adapter.main([str(full_ck), str(tmp_path / "ad_a")])
    keep = torch.load(tmp_path / "ad_a" / "ckpt_adapter.pt", weights_only=True)
    assert "enc.embeddings.word_embeddings.weight" not in keep and any("LayerNorm" in k for k in keep) and any("lora_A" in k for k in keep)

    full = v7.V7Tagger(full_ck, device="cpu")
    ad = v7.V7Tagger(tmp_path / "ad_a" / "ckpt_adapter.pt", device="cpu")
    assert not full.adapter and ad.adapter
    a, b = full.decode(REPLIES, PAIRS), ad.decode(REPLIES, PAIRS)
    assert [x["labels"] for x in a] == [x["labels"] for x in b]
    assert all(abs(p - q) < 1e-5 for x, y in zip(a, b) for p, q in zip(x["conf"], y["conf"]))

    # a second adapter on the same base: shares its matrices, keeps its own LayerNorms; the first adapter and the base are untouched
    export_adapter.main([str(_norms_run(tmp_path, enc_dir, "run_b", 3)), str(tmp_path / "ad_b")])
    ad2 = v7.V7Tagger(tmp_path / "ad_b" / "ckpt_adapter.pt", device="cpu")
    assert encoder_base.shares(ad.net.enc, ad2.net.enc) and len(encoder_base.loaded()) == 1
    assert [x["labels"] for x in ad.decode(REPLIES, PAIRS)] == [x["labels"] for x in b]
    base = encoder_base.base(enc_dir, "cpu"); fresh = BertModel.from_pretrained(enc_dir)
    for (k, p), (_, q) in zip(base.state_dict().items(), fresh.state_dict().items()):
        assert torch.equal(p, q), k


def test_batch_decodes_like_one_by_one(tmp_path):
    enc_dir = _enc_dir(tmp_path)
    export_adapter.main([str(_norms_run(tmp_path, enc_dir, "run", 4)), str(tmp_path / "ad")])
    for tg in (v7.V7Tagger(tmp_path / "run" / "ckpt_10.pt", device="cpu"), v7.V7Tagger(tmp_path / "ad" / "ckpt_adapter.pt", device="cpu")):
        batch = [x["labels"] for x in tg.decode(REPLIES, PAIRS)]
        assert batch == [tg.decode([r], [p])[0]["labels"] for r, p in zip(REPLIES, PAIRS)]


def test_tagger_load_opens_both_kinds(tmp_path):
    import tagger
    enc_dir = _enc_dir(tmp_path)
    ck = _norms_run(tmp_path, enc_dir, "run", 5)
    export_adapter.main([str(ck), str(tmp_path / "ad")])
    assert not tagger.load(ck, device="cpu").adapter and tagger.load(tmp_path / "ad" / "ckpt_adapter.pt", device="cpu").adapter
