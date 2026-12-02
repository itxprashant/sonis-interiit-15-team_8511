"""tagger/mind.py is the trainer's decode, promoted: same parameter names (strict load) and the same output on a tiny random
encoder. Needs torch + transformers + tokenizers (skipped without them)."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from tagger import mind

WORDS = [["aapki", "4th", "kist", "₹2,500", "hai", "jo", "20th", "ko", "due", "hai", "."],
         ["Dr.", "Sneha", "Iyer", "ka", "number", "98765", "43210", "hai"],
         ["உங்கள்", "ticket", "PNR", "4521367890", "confirm", "ஆகிவிட்டது", "."] * 12]   # 84 words: two windows
PAIRS = ["hi-en", "hi-en", "ta-en"]


def _tiny():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]"] + sorted({w for ws in WORDS for w in ws}))}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]")
    torch.manual_seed(4)
    enc = BertModel(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                               intermediate_size=64, max_position_embeddings=256))
    return tok, enc


def test_same_weights_same_output_as_the_trainer():
    from tagger.experiments.attr_v6 import train as T
    from tagger.experiments.two_level.schemes import label_set, renderer_labels
    labels = label_set("two")
    tok, enc = _tiny()
    old = T.Net(enc, len(labels), "ind")
    with torch.no_grad():
        for p in old.parameters(): p.normal_(0, 0.5)
    old.eval()
    _, Net = mind._modules()
    new = Net(enc, len(labels))
    new.load_state_dict(old.state_dict(), strict=True)
    new.eval()

    tg = object.__new__(mind.MindTagger)
    tg.torch, tg.net, tg.labels, tg.tok, tg.device, tg.tau = torch, new, labels, tok, "cpu", mind.TAU
    got, (labs, attrs, _) = tg.predict(WORDS, PAIRS), tg.tag(WORDS, PAIRS)
    want = T.predict_long(old, tok, labels, WORDS, PAIRS, "cpu", False)   # last: it ends with net.train() on the shared encoder
    assert got == want
    assert labs == [renderer_labels(t, l, "v16") for t, l, _ in want]
    assert [len(a) for a in attrs] == [len(w) for w in WORDS]
