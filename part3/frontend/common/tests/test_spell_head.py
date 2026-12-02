"""frontend/common/spell_head.py: the spelling adapter on its own view of the shared base scores exactly as the trainer does
(spelling_ranker/train/train.py), merged-weight reference without peft; leaves the base untouched; the Transliterator's head
path picks its argmax; an adapter trained on a tagger refuses a tagger it does not fit."""
import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import BertConfig, BertModel, BertTokenizerFast

from frontend.common import spell_head
from shared import encoder_base

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "aap", "ka", "order", "kal", "paneer", "naan", "ka", "##l", "##a",
         "प", "##न", "##ी", "##र", "क", "##ल", "न", "##ा"]
R, ALPHA = 4, 8.0


@pytest.fixture(autouse=True)
def _fresh_cache():
    encoder_base.clear(); yield; encoder_base.clear()


def _enc_dir(tmp_path):
    d = tmp_path / "enc"; d.mkdir()
    (d / "vocab.txt").write_text("\n".join(dict.fromkeys(WORDS)) + "\n")
    BertTokenizerFast(vocab_file=str(d / "vocab.txt")).save_pretrained(d)
    torch.manual_seed(1)
    BertModel(BertConfig(vocab_size=len(dict.fromkeys(WORDS)), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=64), add_pooling_layer=False).save_pretrained(d)
    return d


def _head_dir(tmp_path, trained_on):
    """an adapter folder as train.py saves it (peft key names), random A / B"""
    d = tmp_path / "head"; (d / "adapter").mkdir(parents=True)
    g = torch.Generator().manual_seed(7); sd = {}
    for li in range(2):
        for m in ("query", "value"):
            k = f"base_model.model.encoder.layer.{li}.attention.self.{m}.lora_"
            sd[k + "A.weight"] = torch.randn(R, 32, generator=g) * 0.2; sd[k + "B.weight"] = torch.randn(32, R, generator=g) * 0.2
    save_file(sd, str(d / "adapter" / "adapter_model.safetensors"))
    (d / "adapter" / "adapter_config.json").write_text(json.dumps({"r": R, "lora_alpha": ALPHA, "target_modules": ["query", "value"]}))
    torch.save({"w": {"weight": torch.randn(1, 32, generator=g), "bias": torch.tensor([0.3])}, "a": torch.tensor(0.7)}, d / "head.pt")
    (d / "config.json").write_text(json.dumps({"tagger_dir": str(trained_on)}))
    return d, sd


def _reference(enc_dir, sd, ctx, jobs):
    """the trainer's row layout and score on a plain BertModel with the LoRA update merged into its weights"""
    tok = BertTokenizerFast.from_pretrained(enc_dir); m = BertModel.from_pretrained(enc_dir, add_pooling_layer=False).eval()
    with torch.no_grad():
        for li, layer in enumerate(m.encoder.layer):
            for name in ("query", "value"):
                k = f"base_model.model.encoder.layer.{li}.attention.self.{name}.lora_"
                getattr(layer.attention.self, name).weight += (ALPHA / R) * sd[k + "B.weight"] @ sd[k + "A.weight"]
    head = torch.load(enc_dir.parent / "head" / "head.pt", weights_only=True)
    ids_of = lambda ws: [x for w in ws for x in (tok.convert_tokens_to_ids(tok.tokenize(w)) or [tok.unk_token_id])]
    out = []
    for i, typed, cands in jobs:
        L, Rt, O = ids_of(ctx[max(0, i - 24):i])[-56:], ids_of(ctx[i + 1:i + 25])[:40], ids_of(typed.split())[:24]
        row = []
        for c, f in cands:
            C = ids_of(c.split())[:40]
            a = [tok.cls_token_id] + L; b = a + C + Rt + [tok.sep_token_id]; s = b + O + [tok.sep_token_id]
            tt = [0] * len(b) + [1] * (len(s) - len(b))
            with torch.no_grad():
                h = m(input_ids=torch.tensor([s]), token_type_ids=torch.tensor([tt])).last_hidden_state[0]
            pooled = h[len(a):len(a) + len(C)].mean(0)
            row.append(float(pooled @ head["w"]["weight"].view(-1) + head["w"]["bias"]) + float(head["a"]) * f)
        out.append(row)
    return out


CTX = ["aap", "ka", "पनीर", "order", "kal"]
JOBS = [(2, "paneer", [("पनीर", -0.1), ("पनिर", -0.9), ("पानीर", -2.0)]), (4, "kal", [("कल", -0.2), ("काल", -0.4)])]


def test_scores_match_the_trainer_and_leave_the_base_untouched(tmp_path, monkeypatch):
    enc_dir = _enc_dir(tmp_path)
    d, sd = _head_dir(tmp_path, enc_dir)
    head = spell_head.SpellHead.load(d, device="cpu")
    got, want = head.scores(CTX, JOBS), _reference(enc_dir, sd, CTX, JOBS)
    assert all(abs(p - q) < 1e-4 for g, w in zip(got, want) for p, q in zip(g, w)), (got, want)
    assert head.pick(CTX, JOBS) == [max(range(len(w)), key=w.__getitem__) for w in want]
    base, fresh = encoder_base.base(enc_dir, "cpu"), BertModel.from_pretrained(enc_dir, add_pooling_layer=False)
    for (k, p), (_, q) in zip(base.state_dict().items(), fresh.state_dict().items()):
        assert torch.equal(p, q), k
    assert encoder_base.shares(base, head.enc)
    monkeypatch.setenv("SPELL_HEAD", str(d))                     # the default folder comes from $SPELL_HEAD
    assert spell_head.check_dir() == d


def test_transliterator_head_path_takes_the_argmax(tmp_path):
    from frontend.common.xlit_rerank import Transliterator
    enc_dir = _enc_dir(tmp_path)
    d, _ = _head_dir(tmp_path, enc_dir)
    tl = Transliterator.__new__(Transliterator)
    tl.tamil_spelling_punctuation, tl.scorer, tl.head = False, None, spell_head.SpellHead.load(d, device="cpu")
    tl._cands = {("paneer", "hi"): JOBS[0][2], ("kal", "hi"): JOBS[1][2]}
    tl._lut = lambda c, lang: None; tl.candidates = lambda cs, lang: None
    words, need = ["aap", "ka", "paneer", "order", "kal"], [None, None, "hi", None, "hi"]
    ctx = ["aap", "ka", "पनीर", "order", "कल"]                     # the head sees the top-1 context
    picks = tl.head.pick(ctx, [(2, "paneer", JOBS[0][2]), (4, "kal", JOBS[1][2])])
    out = tl.reply(words, need)
    assert out[2] == JOBS[0][2][picks[0]][0] and out[4] == JOBS[1][2][picks[1]][0] and out[0] is None


def test_missing_folder_and_wrong_tagger_are_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        spell_head.check_dir(tmp_path / "nothing")
    enc_dir = _enc_dir(tmp_path)
    d, _ = _head_dir(tmp_path, "runs/C8L/ckpt_8000.pt")
    with pytest.raises(ValueError):
        spell_head.SpellHead.load(d, device="cpu")               # trained on a tagger: needs that tagger
    class _Adapter: adapter, base, device = True, str(enc_dir), "cpu"
    with pytest.raises(ValueError):
        spell_head.SpellHead.load(d, device="cpu", tagger=_Adapter())
