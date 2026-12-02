"""Encoder-agnostic word alignment (1 Dec, encoder bake-off): a character encoder (CANINE, no fast tokenizer) is aligned by characters."""
from tagger import v7


class CharTok:                       # CANINE's ids: code points, CLS U+E000, SEP U+E001, PAD 0
    is_fast = False
    cls_token_id, sep_token_id, pad_token_id = 0xE000, 0xE001, 0


def test_char_alignment():
    ids, starts = v7._char_encode(CharTok(), ["Rs", "500", "दो"])
    assert ids[0] == 0xE000 and ids[-1] == 0xE001
    text = "".join(chr(i) for i in ids[1:-1])
    assert text == "Rs 500 दो" and starts == [1, 4, 8]
    assert [chr(ids[s]) for s in starts] == ["R", "5", "द"]


def test_char_batch_shapes():
    b = v7.batchify(CharTok(), [["a", "bc"], ["xyz"]], "cpu")
    assert b["input_ids"].shape[0] == 2 and b["nk"] == [2, 1]
    assert b["starts"][0].tolist()[:2] == [1, 3] and b["wmask"][1].tolist() == [True, False]


def test_lora_wraps_and_reloads(tmp_path):
    import torch
    from transformers import BertConfig, BertModel
    torch.manual_seed(0)
    enc = BertModel(BertConfig(vocab_size=50, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64))
    net = v7.Net(enc, "B", len(v7.label_set("B")))
    n = v7.add_lora(net.enc, 4, 8.0)
    assert n == 2 * 6                                                   # q, k, v, attention.output.dense, intermediate.dense, output.dense
    trained = {k for k, p in net.named_parameters() if p.requires_grad}
    assert all(("lora_" in k) or not k.startswith("enc.") for k in trained) and any("lora_A" in k for k in trained)
    x = torch.randint(0, 50, (1, 6)); m = torch.ones(1, 6, dtype=torch.long)
    net.eval(); before = net.enc(input_ids=x, attention_mask=m).last_hidden_state
    with torch.no_grad():
        for k, p in net.named_parameters():
            if "lora_B" in k: p.add_(0.01)
    after = net.enc(input_ids=x, attention_mask=m).last_hidden_state
    assert not torch.allclose(before, after)                            # the adapter changes the output
    torch.save(net.state_dict(), tmp_path / "ck.pt")
    net2 = v7.Net(BertModel(enc.config), "B", len(v7.label_set("B"))); v7.add_lora(net2.enc, 4, 8.0)
    net2.load_state_dict(torch.load(tmp_path / "ck.pt")); net2.eval()
    assert torch.allclose(net2.enc(input_ids=x, attention_mask=m).last_hidden_state, after, atol=1e-6)


def test_vote_labels():
    from tagger.ensemble import vote_labels
    labs, conf = vote_labels([["HI", "B-MONEY.hi", "I-MONEY.hi"], ["HI", "B-MONEY.hi", "I-MONEY.hi"], ["EN", "B-ID.en", "I-MONEY.hi"]])
    assert labs == ["HI", "B-MONEY.hi", "I-MONEY.hi"] and conf[0] == 2 / 3 and conf[2] == 1.0
    labs, _ = vote_labels([["HI", "I-ID.en"], ["HI", "I-ID.en"], ["HI", "B-ID.en"]])
    assert labs == ["HI", "B-ID.en"]                                  # an I- after a plain word opens the span


def test_ensemble_end_to_end(tmp_path):
    """two tiny members (one LoRA) -> vote.json and linear.json decode; the fit script runs on a fake dev file"""
    import json
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast
    from tagger.ensemble import EnsembleTagger
    from tagger.experiments.final_v7 import ensemble_fit
    enc_dir = tmp_path / "enc"; enc_dir.mkdir()
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "aap", "ka", "order", "500", "rs", "hai", "kal", "aayega"]
    (enc_dir / "vocab.txt").write_text("\n".join(words) + "\n")
    BertTokenizerFast(vocab_file=str(enc_dir / "vocab.txt")).save_pretrained(enc_dir)
    cfg = BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64); cfg.save_pretrained(enc_dir)
    paths = []
    for k, lora in enumerate((0, 4)):
        torch.manual_seed(k)
        net = v7.Net(BertModel(cfg), "B", len(v7.label_set("B")))
        if lora: v7.add_lora(net.enc, lora, 8.0)
        d = tmp_path / f"m{k}"; d.mkdir(); torch.save(net.state_dict(), d / "ckpt_1.pt")
        json.dump({"variant": "B", "encoder": str(enc_dir), "args": {"lora": lora, "lora_alpha": 8.0}}, open(d / "meta.json", "w"))
        paths.append(str(d / "ckpt_1.pt"))
    dev = tmp_path / "dev.jsonl"
    with open(dev, "w") as f:
        for _ in range(3):
            f.write(json.dumps({"id": "x", "pair": "hi-en", "tokens": ["aap", "ka", "order", "500", "rs"], "tags": ["PLAIN", "PLAIN", "PLAIN", "MONEY", "MONEY"],
                                "langs": ["hi", "hi", "en", "hi", "hi"], "spans": [{"i": 3, "j": 5, "leaf": "MONEY", "s": "MONEY.default"}], "split": "train"}) + "\n")
    out = tmp_path / "ens"
    ensemble_fit.main(["--members", ",".join(paths), "--dev", str(dev), "--out", str(out), "--steps", "5"])
    for spec in ("vote.json", "linear.json"):
        got = EnsembleTagger(out / spec, device="cpu").decode([["aap", "ka", "order", "500", "rs", "kal", "aayega"]], ["hi-en"])
        assert len(got[0]["labels"]) == 7 and len(got[0]["conf"]) == 7
    fit = json.load(open(out / "fit.json"))
    assert (fit["n_words_fit"], fit["n_words_scored"]) == (10, 5)               # row 0 held out, rows 1-2 fit


def test_lora_adapter_only_checkpoint(tmp_path):
    """a LoRA run saves only adapters + heads; V7Tagger rebuilds the frozen base from the encoder and decodes the same"""
    import argparse, json
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast
    from tagger.experiments.final_v7.train import save_state
    enc_dir = tmp_path / "enc"; enc_dir.mkdir()
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "aap", "ka", "order", "500", "rs", "hai"]
    (enc_dir / "vocab.txt").write_text("\n".join(words) + "\n")
    BertTokenizerFast(vocab_file=str(enc_dir / "vocab.txt")).save_pretrained(enc_dir)
    torch.manual_seed(1)
    BertModel(BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)).save_pretrained(enc_dir)
    net = v7.Net(BertModel.from_pretrained(enc_dir), "B", len(v7.label_set("B"))); v7.add_lora(net.enc, 4, 8.0)
    with torch.no_grad():
        for k, p in net.named_parameters():
            if "lora_B" in k: p.add_(0.05)
    st = save_state(net, argparse.Namespace(lora=4))
    assert any("lora_A" in k for k in st) and not any(k.startswith("enc.") and "lora_" not in k for k in st)
    full = save_state(net, argparse.Namespace(lora=4, init="B_s4/ckpt_30000.pt"))    # warm-started: the base is the init's encoder, kept whole
    assert any(k.startswith("enc.") and "lora_" not in k for k in full) and any("lora_A" in k for k in full)
    d = tmp_path / "run"; d.mkdir(); torch.save(st, d / "ckpt_1.pt")
    json.dump({"variant": "B", "encoder": str(enc_dir), "args": {"lora": 4, "lora_alpha": 8.0}}, open(d / "meta.json", "w"))
    tg = v7.V7Tagger(d / "ckpt_1.pt", device="cpu")
    net.eval(); x = torch.randint(0, len(words), (1, 5)); m = torch.ones(1, 5, dtype=torch.long)
    assert torch.allclose(tg.net.enc(input_ids=x, attention_mask=m).last_hidden_state, net.enc(input_ids=x, attention_mask=m).last_hidden_state, atol=1e-5)
