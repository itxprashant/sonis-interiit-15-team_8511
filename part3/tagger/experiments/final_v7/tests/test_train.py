"""final_v7 trainer: CPU, tiny random BERT, tiny offline WordPiece tokenizer (nothing is downloaded)."""
import json
import math
import string
import types

import pytest
import torch

from shared import tags_v7 as T
from tagger.experiments.final_v7 import plot as P
from tagger.experiments.final_v7 import train as X


# ------------------------------------------------------------------------------------------------------------ fixtures
def make_tok(tmp_path):
    from transformers import BertTokenizerFast
    chars = list(string.ascii_lowercase + string.digits + ".,/:@-_₹'")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    return BertTokenizerFast(str(tmp_path / "vocab.txt"), do_lower_case=True), len(vocab)


def make_enc(vocab_size):
    from transformers import BertConfig, BertModel
    torch.manual_seed(0)
    return BertModel(BertConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, vocab_size=vocab_size,
                                max_position_embeddings=256))


def row(i, tokens, spans, lang="hi", pair="hi-en", source="gemma_v5_synth", langs=None):
    tags = ["PLAIN"] * len(tokens)
    for sp in spans:
        for k in range(sp[0], sp[1]): tags[k] = sp[2]
    langs = langs or [lang] * len(tokens)
    return {"id": f"r{i}", "pair": pair, "tokens": tokens, "tags": tags, "langs": langs, "source": source, "split": "train",
                "spans": [{"i": a, "j": b, "leaf": c, "s": s} for a, b, c, s in spans]}


def corpus(n=60):
    rows = []
    for k in range(n):
        t = k % 8
        if t == 0: rows.append(row(k, ["aapki", "4th", "kist", "due", "hai"], [(1, 2, "ORDINAL", "ORDINAL.fem")]))
        elif t == 1: rows.append(row(k, ["25m", "walk", "kijiye"], [(0, 1, "MEASURE", "MEASURE.metre")], source="tanglish"))
        elif t == 2: rows.append(row(k, ["score", "187/4", "tha"], [(1, 2, "SCORE", "SCORE.for")], langs=["en", "en", "en"]))
        elif t == 3: rows.append(row(k, ["call", "9876543210", "now"], [(1, 2, "PHONE", "PHONE.default")], source="tanglish"))
        elif t == 4: rows.append(row(k, ["mail", "sneha.iyer@okaxis", "pe"], [(1, 2, "EMAIL", "EMAIL.person")]))
        elif t == 5: rows.append(row(k, ["5", "jan", "10", "am", "ko"], [(0, 2, "DATETIME", "DATETIME.default"), (2, 4, "DATETIME", "DATETIME.default")],
                                     langs=["en", "en", "en", "en", "hi"], source="tanglish"))
        elif t == 6: rows.append(row(k, ["dr.", "mehta", "ne", "5th", "bola"], [(0, 1, "TITLE", "TITLE.default"), (1, 2, "NAME", "NAME.default"),
                                                                              (3, 4, "ORDINAL", "ORDINAL.*")]))
        else: rows.append(row(k, ["kuch", "nahi", "hai"], []))
    return rows


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------- labels
def test_label_sets():
    assert len(X.label_set("A")) == 18 and len(X.label_set("B")) == 9
    assert "O.native" in X.label_set("A") and "I-NAME.en" in X.label_set("A") and "B-ABBR" in X.label_set("B")


def test_adjacent_spans_get_two_B():
    r = X.prepare_row(corpus()[5])
    assert X.crf_labels(r, "B") == ["B-NUM", "I-NUM", "B-NUM", "I-NUM", "O"]
    assert X.crf_labels(r, "A") == ["B-NUM.en", "I-NUM.en", "B-NUM.en", "I-NUM.en", "O.native"]
    r = X.prepare_row(corpus()[0])
    assert X.crf_labels(r, "A") == ["O.native", "B-NUM.native", "O.native", "O.native", "O.native"]


def test_prepare_targets_and_amb():
    r = X.prepare_row(corpus()[1])
    sp = r["spans"][0]
    assert sp["targets"] == ["metre"] and sp["amb"] and sp["legal"] == ["default", "metre", "minute"]
    r = X.prepare_row(corpus()[6])                       # ORDINAL.* = partial over the legal values
    assert r["spans"][2]["targets"] == r["spans"][2]["legal"] and len(r["spans"][2]["targets"]) == 4


def test_load_rows_filters(tmp_path):
    rows = corpus(8)
    bad = dict(rows[0], id="bad", tags=["PLAIN"] * 5)                       # spans disagree with tags
    rows += [bad, dict(rows[1], id="c", source="claude_synth_x"), dict(rows[1], id="s", status="bad"), dict(rows[1], id="n", tags=[None] * 3),
             dict(rows[1], id="l", langs=["xx"] * 3)]
    write_jsonl(tmp_path / "a.jsonl", rows)
    st = {}
    import collections
    st = collections.Counter()
    got = X.load_rows(str(tmp_path / "a.jsonl"), X.rng_for("t"), split="train", stats=st)
    assert len(got) == 8 and st["check_row"] == 1 and st["claude_synth"] == 1 and st["status"] == 1 and st["none_tags"] == 1 and st["bad_lang"] == 1
    assert len(X.load_rows(str(tmp_path / "a.jsonl") + ":3", X.rng_for("t"))) == 3


# ----------------------------------------------------------------------------------------------------------------- losses
def test_partial_loss_correct_and_nonnegative():
    lg = torch.tensor([[1.0, 2.0, 0.5, -1.0]])
    legal = torch.tensor([[True, True, True, False]])
    allowed = torch.tensor([[False, True, True, False]])
    got = X.ce_terms(lg, legal, allowed, torch.tensor([-1]), torch.ones(4), 0.05)
    want = -(torch.logsumexp(torch.tensor([2.0, 0.5]), 0) - torch.logsumexp(torch.tensor([1.0, 2.0, 0.5]), 0))
    assert math.isfinite(float(got)) and float(got) > 0 and abs(float(got) - float(want)) < 1e-5
    # allowing every legal value gives 0 loss
    assert abs(float(X.ce_terms(lg, legal, legal, torch.tensor([-1]), torch.ones(4), 0.05))) < 1e-6


def test_illegal_values_masked_and_smoothing_finite():
    lg = torch.tensor([[0.0, 0.0, 50.0]], requires_grad=True)       # the illegal value has the huge logit
    legal = torch.tensor([[True, True, False]])
    allowed = torch.tensor([[False, True, False]])
    loss = X.ce_terms(lg, legal, allowed, torch.tensor([1]), torch.ones(3), 0.05)
    loss.backward()
    assert math.isfinite(float(loss)) and abs(float(loss) - math.log(2)) < 1e-5 and float(lg.grad[0, 2]) == 0.0
    # weighting: amb weight multiplies the row
    l3 = X.ce_terms(lg, legal, allowed, torch.tensor([1]), torch.ones(3), 0.05, extra=torch.tensor([3.0]))
    assert abs(float(l3) - 3 * float(loss)) < 1e-5


def test_class_weights_range():
    w = X.sqrt_inv_weights([100, 1, 10000, 0])
    assert w[3] == 1.0 and all(0.2 <= x <= 5 for x in w) and w[1] > w[0] > w[2]


# ---------------------------------------------------------------------------------------------------------------- sampling
def test_sampling_cap_and_real_share():
    rows = [X.prepare_row(r) for r in corpus(80)]
    rows += [X.prepare_row(row(1000 + k, ["kuch", "hai"], [])) for k in range(2000)]          # very common plain rows
    rows += [X.prepare_row(row(5000, ["call", "9876543210"], [(1, 2, "PHONE", "PHONE.default")], source="gemma_v5_synth"))]
    w, _info = X.sampling_weights(rows, real_share=0.4)
    w0, _ = X.sampling_weights(rows, real_share=0.0)
    assert max(w0) <= 5 * min(w0) + 1e-12
    share = sum(x for x, r in zip(w, rows) if r["real"]) / sum(w)
    assert share >= 0.4 - 1e-9
    again = X.sampling_weights(rows, 0.4)[0]
    assert again == w
    # already above the share: untouched
    real_only = [r for r in rows if r["real"]]
    assert X.sampling_weights(real_only, 0.4)[1]["real_scale"] == 1.0
    sh, rs, _ps = X.effective_shares(rows, w)
    assert abs(sum(sh.values()) - 1) < 1e-3 and 0 < rs < 1


# ------------------------------------------------------------------------------------------------------- end to end (CPU)
@pytest.mark.parametrize("variant", ["A", "B"])
def test_train_ckpt_dev_decode_round_trip(tmp_path, variant):
    tok, nv = make_tok(tmp_path)
    write_jsonl(tmp_path / "train.jsonl", corpus(64)); write_jsonl(tmp_path / "dev.jsonl", corpus(24))
    out = tmp_path / f"run_{variant}"
    items = {"items": [{"id": "x1", "words": ["aapki", "4th", "kist", "25m", "walk"], "pair": "hi-en"},
                        {"id": "x2", "words": ["call", "9876543210", "now", "5", "jan", "10", "am"], "pair": "ta-en"},
                        {"id": "x3", "words": [f"w{k}" for k in range(130)], "pair": "hi-en"}]}      # long: split in pieces
    (tmp_path / "items.json").write_text(json.dumps(items), encoding="utf-8")
    a = X.get_parser().parse_args(["--variant", variant, "--train", str(tmp_path / "train.jsonl"), "--dev", str(tmp_path / "dev.jsonl"),
                                   "--out", str(out), "--steps", "5", "--ckpt-every", "5", "--log-every", "1", "--bs", "8",
                                   "--items", str(tmp_path / "items.json")])
    X.run(a, enc=make_enc(nv), tok=tok, device="cpu")
    for f in ("meta.json", "loss.jsonl", "dev.jsonl", "ckpt_5.pt", "labels_tagger.json", "pred_v7.json", "tokenizer_config.json"):
        assert (out / f).exists(), f
    meta = json.loads((out / "meta.json").read_text())
    assert meta["variant"] == variant and len(meta["labels"]) == (18 if variant == "A" else 9) and len(meta["schema_sha1"]) == 40
    L = [json.loads(l) for l in (out / "loss.jsonl").read_text().splitlines()]
    assert len(L) == 5 and all(math.isfinite(l["total"]) and math.isfinite(l["crf"]) for l in L)
    assert (L[0]["lang"] is not None) == (variant == "B") and any(l["sub"] for l in L) and all(k in L[0] for k in ("lr", "sec_per_step", "leaf"))
    D = [json.loads(l) for l in (out / "dev.jsonl").read_text().splitlines()]
    assert len(D) == 1 and D[0]["step"] == 5 and D[0]["n_dev"] == 24
    for k in ("span_f1", "macro_f1", "micro_f1", "parent_f1", "sub", "lang_acc_plain", "lang_acc_span"): assert k in D[0]
    assert set(D[0]["sub"]) == set(T.SUBHEADS) and all({"acc", "macro_f1", "n"} <= set(v) for v in D[0]["sub"].values())
    lt = json.loads((out / "labels_tagger.json").read_text())
    pv = json.loads((out / "pred_v7.json").read_text())
    for it in items["items"]:
        n = len(it["words"])
        assert len(lt["labels"][it["id"]]) == n == len(lt["attrs"][it["id"]]) == len(lt["attr_p"][it["id"]])
        assert len(pv[it["id"]]["labels_v7"]) == n == len(pv[it["id"]]["langs"])
        for lab in lt["labels"][it["id"]]: assert lab in ("HI", "EN", "TA") or lab[:2] in ("B-", "I-")
        for lab in pv[it["id"]]["labels_v7"]: T.parse_label(lab)
    assert set(lt["labels"]["x2"]) <= {"EN", "TA"} | {l for l in lt["labels"]["x2"] if l[:2] in ("B-", "I-")} and "HI" not in lt["labels"]["x2"]
    # decode-only path reproduces the labels from the checkpoint
    out2 = tmp_path / f"dec_{variant}"
    a2 = X.get_parser().parse_args(["--load", str(out / "ckpt_5.pt"), "--items", str(tmp_path / "items.json"), "--out", str(out2)])
    X.run(a2, enc=make_enc(nv), tok=tok, device="cpu")
    assert json.loads((out2 / "pred_v7.json").read_text()) == pv
    # plots + summary
    X_ = tmp_path / "png"
    import sys
    sys.argv = ["plot", str(out), "--out", str(X_)]
    P.main()
    for f in (f"run_{variant}_loss.png", f"run_{variant}_dev.png", "overlay.png", "summary.json"): assert (X_ / f).exists(), f
    s = json.loads((X_ / "summary.json").read_text())[f"run_{variant}"]
    assert s["best_step"] == 5 and s["variant"] == variant


def test_masked_decode_never_emits_illegal(tmp_path):
    tok, nv = make_tok(tmp_path)
    net = X.Net(make_enc(nv), "A", 18)
    with torch.no_grad():
        for head in net.sub.values():
            head[-1].bias.zero_(); head[-1].weight.zero_(); head[-1].bias[-1] = 100.0     # the LAST value always wins unmasked
        net.leaf["NUM"][-1].weight.zero_(); net.leaf["NUM"][-1].bias.zero_()
        net.leaf["NUM"][-1].bias[T.FAMILY_LEAVES["NUM"].index("ORDINAL")] = 100.0
        net.head.weight.zero_(); net.head.bias.zero_()
        net.head.bias[X.label_set("A").index("B-NUM.en")] = 50.0                           # every word one NUM span (en: ordinal gate = default only)
    got = X.predict(net, tok, [["4th"]], ["hi-en"], "cpu")[0]
    assert got["spans"] == [(0, 1, "ORDINAL", "default", 1.0, "en")]


def test_emit_puts_B_at_every_span_start(tmp_path, monkeypatch):
    spans = [(0, 2, "DATETIME", "default", None, "en"), (2, 4, "DATETIME", "default", None, "en"), (5, 6, "ORDINAL", "fem", 0.9, "native")]
    monkeypatch.setattr(X, "predict_long", lambda *a, **k: [{"spans": spans, "rel": ["en"] * 5 + ["native", "native"]}])
    X.emit(types.SimpleNamespace(variant='A'), None, [{"id": "q", "words": list("abcdefg"), "pair": "ta-en"}], tmp_path, "cpu", 0.5)
    lt = json.loads((tmp_path / "labels_tagger.json").read_text())
    assert lt["labels"]["q"] == ["B-DATETIME.en", "I-DATETIME.en", "B-DATETIME.en", "I-DATETIME.en", "EN", "B-ORDINAL.ta", "TA"]
    assert lt["attrs"]["q"][5] == "fem" and lt["attr_p"]["q"][5] == 0.9 and lt["attrs"]["q"][0] is None
    pv = json.loads((tmp_path / "pred_v7.json").read_text())["q"]
    assert pv["labels_v7"] == ["B-NUM.DATETIME", "I-NUM.DATETIME", "B-NUM.DATETIME", "I-NUM.DATETIME", "O", "B-NUM.ORDINAL.fem", "O"]
    assert pv["langs"][5] == "ta" and pv["spans"][2] == [5, 6, "ORDINAL", "fem", 0.9, "ta"]
    # tau-file raises the bar for one value
    X.emit(types.SimpleNamespace(variant='A'), None, [{"id": "q", "words": list("abcdefg"), "pair": "ta-en"}], tmp_path, "cpu", 0.5, {"ORDINAL.fem": 0.95})
    assert json.loads((tmp_path / "labels_tagger.json").read_text())["attrs"]["q"][5] is None


def test_distillation_from_a_teacher_checkpoint(tmp_path):
    """--teacher + --kd-weight: a LoRA student matches a saved tagger's word label distributions; the kd term is logged and finite"""
    tok, nv = make_tok(tmp_path)
    enc_dir = tmp_path / "enc"; make_enc(nv).save_pretrained(enc_dir); tok.save_pretrained(enc_dir)
    write_jsonl(tmp_path / "train.jsonl", corpus(48))
    t_out, s_out = tmp_path / "teacher", tmp_path / "student"
    X.run(X.get_parser().parse_args(["--variant", "B", "--train", str(tmp_path / "train.jsonl"), "--out", str(t_out), "--encoder", str(enc_dir),
                                     "--steps", "3", "--ckpt-every", "3", "--log-every", "1", "--bs", "8"]), enc=make_enc(nv), tok=tok, device="cpu")
    X.run(X.get_parser().parse_args(["--variant", "B", "--train", str(tmp_path / "train.jsonl"), "--out", str(s_out), "--encoder", str(enc_dir),
                                     "--steps", "3", "--ckpt-every", "3", "--log-every", "1", "--bs", "8", "--lora", "4",
                                     "--teacher", str(t_out / "ckpt_3.pt"), "--kd-weight", "1.0", "--kd-temp", "2.0"]),
          enc=make_enc(nv), tok=tok, device="cpu")
    L = [json.loads(l) for l in (s_out / "loss.jsonl").read_text().splitlines()]
    assert len(L) == 3 and all(l["kd"] is not None and math.isfinite(l["kd"]) and l["kd"] >= 0 for l in L)
