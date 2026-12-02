"""L3 on synthetic inputs: tag insertion and the data build, the adapter on a tiny random module, the eval's text side.

    VIRTUAL_ENV=$PWD/.venv-omnivoice uv run --active --no-project --with pytest --with pyarrow --with peft \
        python -m pytest eval/experiments/prosody_goal/test_l3.py

The torch tests need no checkpoint; the LoRA ones are skipped where peft is not installed. None of them shows that
OmniVoice accepts the tokens: that is the removal smoke on the cluster (``cluster_l3.sh`` MODE=removal).
"""
import io
import json
import tarfile
from types import SimpleNamespace

import pytest

from eval.experiments.prosody_goal import l3_data as D


# ------------------------------------------------------------------------------------------------------------ text
def test_tag_text_round_trip():
    pieces = ["गृह", "प्रवेश,", "list", "आएगी।"]
    text = D.tag_text(pieces, [0, 3, None])
    assert text == "गृह <|bnd_0|> प्रवेश, <|bnd_3|> list आएगी।"
    assert D.strip_tags(text) == " ".join(pieces)
    assert D.tags_in(text) == [0, 3]
    assert D.tag_text(["one"], []) == "one"
    with pytest.raises(ValueError):
        D.tag_text(pieces, [0, 1])
    with pytest.raises(ValueError):
        D.tag_text(["a", "b"], [5])
    with pytest.raises(ValueError):
        D.tag_text(["a b", "c"], [0])
    with pytest.raises(ValueError):
        D.tag_text(["a", "<|bnd_1|>"], [0])


def test_final_mark_and_marks():
    assert D.final_mark("उबल पड़ता हूँ।") == "।"
    assert D.final_mark('he said "go."') == "."
    assert D.final_mark("no mark") == ""
    assert D.clean_marks(',"—') == ","


def row(i, label=None, bin_a=0, bin_b=0, sure=True, mark="", switch=False, pause_a=None, pause_b=None, **more):
    pause_a = bin_a >= 3 if pause_a is None else pause_a
    pause_b = (None if bin_b is None else bin_b >= 3) if pause_b is None else pause_b
    return dict(index=i, utt="u", label=label, bin_a=bin_a, bin_b=bin_b, sure=sure, detector_ok=True, pause_a=pause_a, pause_b=pause_b,
                mark_chars=mark, switch=switch, **more)


def test_boundary_tags_policies():
    rows = [row(0, label=0), row(1, bin_a=0, bin_b=2), row(2, bin_a=3, bin_b=0), row(3, bin_a=4, bin_b=4, sure=False),
            row(4, bin_a=1, bin_b=None), row(5, label=4, bin_a=4, bin_b=4)]
    tags, counts = D.boundary_tags(rows)
    assert tags == [0, 0, None, None, None, 4]                 # agreed; same side of 150 ms -> A; across it; A unsure; no B; agreed
    assert counts == {"agreed": 2, "filled": 1, "hard": 3}
    assert D.boundary_tags(rows, "agreed")[0] == [0, None, None, None, None, 4]
    assert D.boundary_tags(rows, "a_bin")[0] == [0, 0, 3, None, 1, 4]
    assert D.boundary_tags(list(reversed(rows)))[0] == tags      # index order, not file order
    with pytest.raises(ValueError):
        D.boundary_tags(rows, "other")


def utterance(uid, n=6, speaker="iv:1", seconds=6.0, lang="hi", split="train", **more):
    words = [f"w{i}" for i in range(n)]
    u = {"id": uid, "corpus": "rasa", "lang": lang, "speaker": speaker, "split": split, "seconds": seconds, "words": words, "text": " ".join(words) + "।",
             "detector_ok": True, "snr_db": 35.0, "mms_cer": 0.05, "flags": {"unintelligible": 0, "noise_tags": [], "events": []},
             "times_a": [[i * 1.0, i * 1.0 + 0.8] for i in range(n)]}
    u.update(more)
    return u


def rows_for(uid, n=6, **more):
    return [dict(row(i, label=i % 5, bin_a=i % 5, bin_b=i % 5, mark="," if i == 1 else ""), utt=uid, **more) for i in range(n - 1)]


def test_sample_of_tags_every_boundary_and_keeps_marks():
    s, why = D.sample_of("rasa_hi", utterance("a", seconds=6.0), rows_for("a"), untagged_share=0.0, denoise_share=0.0)
    assert why is None and s["tagged"]
    assert s["text"] == "w0 <|bnd_0|> w1, <|bnd_1|> w2 <|bnd_2|> w3 <|bnd_3|> w4 <|bnd_4|> w5।"
    assert s["plain"] == "w0 w1, w2 w3 w4 w5।" == D.strip_tags(s["text"])
    assert s["id"] == "rasa_hi/a" and s["key"] == D.key_of("rasa_hi/a") and not set("./:") & set(s["key"])
    assert s["bins"] == [0, 1, 2, 3, 4] and s["sources"] == {"agreed": 5, "filled": 0, "hard": 0} and s["layout"] == "upstream"
    plain, _ = D.sample_of("rasa_hi", utterance("a"), rows_for("a"), untagged_share=1.0)
    assert not plain["tagged"] and plain["text"] == plain["plain"] and D.tags_in(plain["text"]) == []


def test_sample_of_refuses():
    hard = rows_for("a")
    hard[2] = dict(row(2, bin_a=3, bin_b=0), utt="a")
    assert D.sample_of("s", utterance("a"), hard)[1] == "a boundary cannot be tagged"
    kept, _ = D.sample_of("s", utterance("a"), hard, max_hard_share=0.25, untagged_share=0.0)
    assert kept["bins"][2] is None and D.tags_in(kept["text"]) == [0, 1, 3, 4]        # that one boundary carries no tag
    assert D.sample_of("s", utterance("a"), rows_for("a")[:-1])[1] == "boundary rows do not cover the utterance"
    for change, why in (({"error": "x"}, "error row"), ({"detector_ok": False}, "detector not usable"), ({"seconds": 25.0}, "length"),
                        ({"snr_db": None}, "snr"), ({"mms_cer": 0.5}, "transcript does not match the audio"),
                        ({"flags": {"unintelligible": 1}}, "noise or unintelligible tag")):
        assert D.sample_of("s", utterance("a", **change), rows_for("a"))[1] == why
    assert D.sample_of("s", utterance("a", n=3), rows_for("a", n=3))[1] == "few words"


def test_untagged_share_is_seeded_and_near_15_percent():
    flags = [D.sample_of("s", utterance(f"u{i}"), rows_for(f"u{i}"))[0]["tagged"] for i in range(2000)]
    again = [D.sample_of("s", utterance(f"u{i}"), rows_for(f"u{i}"))[0]["tagged"] for i in range(2000)]
    assert flags == again
    assert 0.12 < 1 - sum(flags) / len(flags) < 0.18


def test_denoise_layout_cuts_at_a_word_boundary():
    half = [D.sample_of("s", utterance(f"u{i}", n=12, seconds=12.0), rows_for(f"u{i}", n=12))[0]["layout"] for i in range(400)]
    assert 0.4 < half.count("denoise") / len(half) < 0.6                                # README L3-2 (d): half and half by default
    made = [D.sample_of("s", utterance(f"u{i}", n=12, seconds=12.0), rows_for(f"u{i}", n=12), denoise_share=1.0)[0] for i in range(50)]
    cut = [s for s in made if s["layout"] == "denoise"]
    assert cut and all(1.0 <= s["prompt_cut_s"] <= 6.0 and abs(s["prompt_cut_s"] - (s["prompt_words"] - 0.1)) < 1e-6 for s in cut)
    label = D.label_of(cut[0], frames=300)
    assert label["clean_start_token_idx"] == round(cut[0]["prompt_cut_s"] * D.FRAME_RATE) and label["id"] == cut[0]["key"]
    assert "clean_start_token_idx" not in D.label_of(made[0] | {"layout": "upstream"}, frames=300)


def write_labels(root, name, utterances, with_manifest=True):
    folder = root / "labels" / name
    folder.mkdir(parents=True)
    (folder / "shard_0000.utterances.jsonl").write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in utterances), encoding="utf-8")
    rows = [r for u in utterances for r in rows_for(u["id"], n=len(u["words"]), switch=u.get("_switch", False))]
    (folder / "shard_0000.boundaries.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if with_manifest:
        man = root / "manifest" / name
        man.mkdir(parents=True)
        (man / "shard_0000.jsonl").write_text("".join(json.dumps({"id": u["id"], "src": {"kind": "parquet", "file": "f", "row_group": 0, "row": i, "column": "audio"}}) + "\n"
                                                      for i, u in enumerate(utterances)), encoding="utf-8")


def build_args(tmp_path, **more):
    reserved = tmp_path / "reserved.json"
    reserved.write_text(json.dumps({"all": ["iv:9"]}), encoding="utf-8")
    base = {"labels": tmp_path / "labels", "manifest": tmp_path / "manifest", "reserved": reserved, "out": tmp_path / "out", "scale": 1.0, "quota": None, "policy": "fill",
                "max_hard_share": 0.0, "untagged_share": 0.15, "denoise_share": 0.0, "splits": "train", "speaker_seconds": 30.0}
    return SimpleNamespace(**dict(base, **more))


def test_build_is_deterministic_and_respects_reserved_splits_quota(tmp_path):
    rasa = [utterance(f"rasa_hi/r{i}", speaker="rasa:hi:F", seconds=10.0) for i in range(40)]
    iv = ([utterance(f"i{i}", speaker=f"iv:{i % 4}", seconds=10.0) for i in range(40)] + [utterance("res", speaker="iv:9")]
          + [utterance("dev", speaker="iv:2", split="dev")] + [utterance("sw", speaker="iv:3", seconds=10.0, _switch=True)])
    write_labels(tmp_path, "rasa_hi", rasa)
    write_labels(tmp_path, "indicvoices_hi", iv)
    write_labels(tmp_path, "vaani_hi", [utterance("v1")])                       # not an L3 set: never read
    a = build_args(tmp_path, quota=["rasa_hi=0.05", "indicvoices_hi=0.5"])
    one = D.build(a)
    first = (a.out / "samples.jsonl").read_text(encoding="utf-8")
    two = D.build(a)
    assert first == (a.out / "samples.jsonl").read_text(encoding="utf-8") and one["samples_sha256"] == two["samples_sha256"]
    samples = D.read_jsonl(a.out / "samples.jsonl")
    assert {s["set"] for s in samples} == {"rasa_hi", "indicvoices_hi"}
    assert all(s["speaker"] != "iv:9" and s["split"] == "train" and s["src"] for s in samples)
    by_set = one["sets"]
    assert by_set["rasa_hi"]["hours"] <= 0.05 and by_set["rasa_hi"]["utterances"] == 18            # 180 s of one studio voice: no speaker cap
    per = {}
    for s in samples:
        if s["set"] == "indicvoices_hi":
            per[s["speaker"]] = per.get(s["speaker"], 0.0) + s["seconds"]
    assert per and max(per.values()) <= 30.0                                                         # the per-speaker cap
    assert "indicvoices_hi/sw" in {s["id"] for s in samples}                                         # a change of script comes first
    assert by_set["indicvoices_hi"]["dropped"] == {"reserved speaker": 1, "split dev": 1}
    assert by_set["indicvoices_hi"]["short_hours"] > 0 and by_set["libritts_r_en"]["utterances"] == 0   # a set with no labels is reported short
    pilot = D.build(build_args(tmp_path, out=tmp_path / "pilot", scale=0.5, quota=["rasa_hi=0.05", "indicvoices_hi=0.5"]))
    assert pilot["sets"]["rasa_hi"]["utterances"] == 9


def test_build_without_manifest_source_drops(tmp_path):
    write_labels(tmp_path, "rasa_hi", [utterance("a", speaker="rasa:hi:F")], with_manifest=False)
    (tmp_path / "manifest").mkdir()
    got = D.build(build_args(tmp_path))
    assert got["utterances"] == 0 and got["sets"]["rasa_hi"]["dropped"] == {"no audio source in the manifest": 1}


def test_write_shards_upstream_layout(tmp_path):
    np = pytest.importorskip("numpy")
    samples = [D.sample_of("s", utterance(f"u{i}"), rows_for(f"u{i}"), untagged_share=0.0)[0] for i in range(7)]
    items = [(s, np.full((8, 150), i, dtype=np.int16)) for i, s in enumerate(samples)]
    report = D.write_shards(tmp_path, items, shards=3)
    assert report["samples"] == 7
    config = json.loads((tmp_path / "data_config.json").read_text())
    lines = (tmp_path / "data.lst").read_text().split("\n")[:-1]
    assert config["train"][0]["manifest_path"] == [str(tmp_path / "data.lst")] and sum(int(l.split()[2]) for l in lines) == 7
    seen = {}
    for line in lines:
        tar_path, label_path, n, seconds = line.split()
        labels = {r["id"]: r for r in D.read_jsonl(label_path)}
        with tarfile.open(tar_path) as tar:
            for member in tar:
                key = member.name.removesuffix(".npy")
                tokens = np.load(io.BytesIO(tar.extractfile(member).read()))
                assert tokens.shape == (8, 150) and tokens.dtype == np.int16 and key in labels
                seen[key] = labels[key]
        assert float(seconds) == pytest.approx(int(n) * 150 / D.FRAME_RATE)
    assert set(seen) == {s["key"] for s in samples}
    assert all(set(l) >= {"id", "text", "language_id"} and D.tags_in(l["text"]) for l in seen.values())
    again = tmp_path / "again"
    D.write_shards(again, reversed(items), shards=3)                                                 # order in, same shards out
    assert (again / "labels_000.jsonl").read_text() == (tmp_path / "labels_000.jsonl").read_text()


# --------------------------------------------------------------------------------------------------------- adapter
torch = pytest.importorskip("torch")
from torch import nn

from eval.experiments.prosody_goal import l3_train as L

VOCAB, HIDDEN = 40, 16


class TinyLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.q_proj, self.v_proj, self.other = nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, HIDDEN)

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, inputs_embeds):
        return self.other(torch.tanh(self.q_proj(inputs_embeds)) + self.v_proj(inputs_embeds))


class TinyVoice(nn.Module):
    """The two things OmniVoice does that matter here: it embeds text through ``llm.get_input_embeddings()`` and gives
    the LLM ``inputs_embeds``."""

    def __init__(self):
        super().__init__()
        self.llm, self.head, self.text_tokenizer = TinyLLM(), nn.Linear(HIDDEN, 4), None

    def forward(self, ids):
        return self.head(self.llm(inputs_embeds=self.llm.get_input_embeddings()(ids)))


class FakeTokenizer:
    """As many ids as the table has rows; ``extend_tokenizer`` is replaced in these tests (no real tokenizer offline)."""

    def __init__(self, n=VOCAB):
        self.n = n

    def __len__(self):
        return self.n


@pytest.fixture
def tiny(monkeypatch):
    torch.manual_seed(4)
    monkeypatch.setattr(L, "extend_tokenizer", lambda tok: (FakeTokenizer(len(tok) + 5), list(range(len(tok), len(tok) + 5))))
    return TinyVoice().eval(), FakeTokenizer()


TARGETS = dict(L.LORA, r=4, alpha=4, dropout=0.0, targets=["q_proj", "v_proj"])
OLD = torch.tensor([[1, 5, 7, 39, 0]])
NEW = torch.tensor([[1, 40, 7, 44, 0]])


def test_pause_embedding_reads_base_rows_untouched():
    torch.manual_seed(4)
    base = nn.Embedding(VOCAB, HIDDEN)
    rows = torch.randn(5, HIDDEN)
    emb = L.PauseEmbedding(base, rows)
    assert torch.equal(emb(OLD), base(OLD))                                         # no new id: the base table alone
    got = emb(NEW)
    assert torch.equal(got[0, 1], rows[0]) and torch.equal(got[0, 3], rows[4]) and torch.equal(got[0, [0, 2, 4]], base(NEW.clamp(max=39))[0, [0, 2, 4]])
    assert emb.weight is base.weight and emb.n_base == VOCAB
    got.sum().backward()
    assert emb.extra.grad is not None and emb.extra.grad[[0, 4]].abs().sum() > 0 and emb.extra.grad[[1, 2, 3]].abs().sum() == 0
    with pytest.raises(ValueError):
        L.PauseEmbedding(base, torch.zeros(5, HIDDEN + 1))
    half = L.PauseEmbedding(nn.Embedding(VOCAB, HIDDEN).half(), rows.half())         # the served model is float16
    assert half(NEW).dtype == torch.float16


def test_digests_cover_scalars_types_and_names():
    assert L.tensor_sha256(torch.tensor(3)) != L.tensor_sha256(torch.tensor(4))          # a scalar buffer (a step counter) hashes too
    assert L.tensor_sha256(torch.zeros(2, 2)) != L.tensor_sha256(torch.zeros(4)) != L.tensor_sha256(torch.zeros(4).half())
    bn = nn.BatchNorm1d(3)
    one = L.state_sha256(bn)
    bn.num_batches_tracked += 1
    assert L.state_sha256(bn) != one


def test_init_rows_mean_and_marks():
    table = torch.randn(VOCAB, HIDDEN)
    tok = lambda mark, add_special_tokens=False: SimpleNamespace(input_ids={",": [3], ".": [4, 5]}[mark])
    rows = L.init_rows(table, tok, "punct")
    assert torch.equal(rows[3], table[3]) and torch.allclose(rows[4], table.mean(0)) and torch.allclose(rows[0], table.mean(0))
    assert torch.allclose(L.init_rows(table, tok, "mean")[3], table.mean(0))


def test_rows_only_attach_detach_restores_exactly(tiny):
    model, tok = tiny
    before_state, before_out, table = L.state_sha256(model), model(OLD), model.llm.embed_tokens
    before_table = L.tensor_sha256(table.weight)
    handle = L.attach(model, tok, rows=torch.randn(5, HIDDEN))
    assert handle.ids == [40, 41, 42, 43, 44] and not handle.lora and handle.base_table_sha256 == before_table
    assert torch.equal(model(OLD), before_out)                                       # untagged input: the base path, bit for bit
    assert model(NEW).shape == (1, 5, 4)
    with pytest.raises(ValueError):
        L.attach(model, tok)                                                         # never two adapters on one model
    L.detach(handle)
    assert model.llm.embed_tokens is table and L.state_sha256(model) == before_state and L.tensor_sha256(table.weight) == before_table
    assert torch.equal(model(OLD), before_out)
    with pytest.raises(IndexError):
        model(NEW)                                                                   # the base model has no such ids


def test_detach_notices_a_changed_base_table(tiny):
    model, tok = tiny
    handle = L.attach(model, tok, rows=torch.zeros(5, HIDDEN))
    with torch.no_grad():
        handle.base_embedding.weight[0, 0] += 1.0
    with pytest.raises(RuntimeError):
        L.detach(handle)


def test_attach_refuses_a_tokenizer_of_another_size(tiny):
    model, _ = tiny
    with pytest.raises(ValueError):
        L.attach(model, FakeTokenizer(VOCAB + 1))


def test_lora_round_trip_and_removal(tiny, tmp_path):
    pytest.importorskip("peft")
    model, tok = tiny
    before_state, before_old = L.state_sha256(model), model(OLD)
    table_digest = L.tensor_sha256(model.llm.embed_tokens.weight)
    with pytest.raises(RuntimeError):
        L.trainable_parameters(L.attach(model, tok, rows=torch.zeros(5, HIDDEN), trainable=True))    # the base still asks for gradients
    L.detach(L.Handle(model, model.llm.embed_tokens.base, model.llm.embed_tokens, tok, tok, [], False, table_digest))
    model.requires_grad_(False)                                                      # as train() does before attaching
    handle = L.attach(model, tok, lora=TARGETS, trainable=True, init="mean")
    lora, rows = L.trainable_parameters(handle)
    assert lora and rows == [handle.rows] and handle.rows.requires_grad and not handle.base_embedding.weight.requires_grad
    assert torch.allclose(model(OLD), before_old, atol=1e-6)                         # LoRA starts as a no-op
    optimizer = torch.optim.AdamW([{"params": lora, "lr": 0.05}, {"params": rows, "lr": 0.05, "weight_decay": 0.0}])
    for _ in range(5):                                                               # a few real steps on tagged and untagged input
        loss = model(NEW).pow(2).mean() + (model(OLD) - 1).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert L.tensor_sha256(handle.base_embedding.weight) == table_digest             # weight decay and Adam never touched the base table
    trained_old, trained_new = model(OLD).detach(), model(NEW).detach()
    assert not torch.allclose(trained_old, before_old, atol=1e-4)
    manifest = L.save(tmp_path / "ad", handle, {"path": "base", "sha256": "abc"}, {"step": 5})
    assert manifest["merged"] is False and manifest["token_ids"] == [40, 41, 42, 43, 44] and manifest["base"]["text_table_sha256"] == table_digest
    assert (tmp_path / "ad" / L.ROWS_FILE).exists() and (tmp_path / "ad" / L.LORA_DIR / "adapter_config.json").exists()
    from safetensors.torch import load_file
    saved = load_file(str(next((tmp_path / "ad" / L.LORA_DIR).glob("*.safetensors"))))
    assert saved and all("lora_" in k for k in saved)                                # no base weight, no embedding table in the file
    L.detach(handle)
    assert L.state_sha256(model) == before_state and torch.equal(model(OLD), before_old)     # removal: the base, bit for bit
    assert not [n for n, _ in model.named_modules() if "lora" in n.lower()]

    again, info = L.load(model, tok, tmp_path / "ad", base_sha256="abc")              # the saved adapter on the same base
    assert info["step"] == 5 and again.lora
    assert torch.allclose(model(OLD), trained_old, atol=1e-6) and torch.allclose(model(NEW), trained_new, atol=1e-6)
    L.detach(again)
    assert L.state_sha256(model) == before_state and L.tensor_sha256(model.llm.embed_tokens.weight) == table_digest

    with pytest.raises(ValueError):
        L.load(model, tok, tmp_path / "ad", base_sha256="another checkpoint")
    other = TinyVoice().eval()                                                        # another base with the same shapes
    with pytest.raises(ValueError):
        L.load(other, tok, tmp_path / "ad", base_sha256="abc")
    rows_file = tmp_path / "ad" / L.ROWS_FILE
    rows_file.write_bytes(rows_file.read_bytes() + b" ")
    with pytest.raises(ValueError):
        L.load(model, tok, tmp_path / "ad", base_sha256="abc")
    assert L.state_sha256(model) == before_state                                      # a refused load leaves the model as it was


def test_real_tokenizer_if_present():
    """With the served tokenizer's files at hand (L3_TOKENIZER=<folder>), the tag form tokenises as designed."""
    import os
    folder = os.environ.get("L3_TOKENIZER")
    if not folder:
        pytest.skip("set L3_TOKENIZER to a folder with the served tokenizer.json")
    from transformers import AutoTokenizer
    base = AutoTokenizer.from_pretrained(folder)
    ext, ids = L.extend_tokenizer(base)
    texts = ["गृह <|bnd_0|> प्रवेश, <|bnd_3|> list <|bnd_2|> WhatsApp <|bnd_0|> पर <|bnd_4|> आएगी।",
             "நாளை <|bnd_1|> காலை, <|bnd_3|> meeting <|bnd_0|> இருக்கு.", "no tags here."]
    assert L.check_tokenizer(base, ext, ids, texts)["texts"] == 3 and len(base) + 5 == len(ext)


# ------------------------------------------------------------------------------------------- evaluation, text side
E = pytest.importorskip("eval.experiments.prosody_goal.l3_eval")


@pytest.fixture(scope="module")
def reply():
    case = dict(E.G.load("hi_v20")[0], _set="hi_v20")
    return case, E.handoff_of(case)


def test_tagged_handoff_keeps_the_text(reply):
    case, h = reply
    tags = E.rule_tags(h)
    text = E.tagged_handoff(h, tags)
    assert D.strip_tags(text) == h.text("current") == case["expected"]
    assert len(D.tags_in(text)) == len(h.boundaries()) and set(D.tags_in(text)) == {0, 3}
    assert "है, <|bnd_3|> पूजा" in text and "समय; <|bnd_3|> ज़रूरी" in text          # the tag follows the mark it belongs to
    assert set(tags) == E.placeable(h) == {b.index for b in h.boundaries()}
    assert E.tagged_handoff(h, {}) == h.text("current")
    assert E.tagged_handoff(h, E.stored(tags)) == text                                 # a request's stored form (string keys) writes the same text
    with pytest.raises(ValueError):
        E.tagged_handoff(h, {len(h.boundaries()): 0})                                  # no such boundary: refused, not skipped
    one = E.tagged_handoff(h, {2: 4})
    assert D.tags_in(one) == [4] and one.split(" <|bnd_4|> ")[0].count(" ") == 2      # before the fourth word


def test_plain_boundaries_and_probe(reply):
    case, h = reply
    plain = E.plain_boundaries(h)
    by = {b.index: b for b in h.boundaries()}
    assert plain and all(by[i].mark == "none" and not by[i].in_group and not by[i].switch and not by[i].group_edge for i in plain)
    probe = E.probe_tags(case["id"], plain)
    assert probe == E.probe_tags(case["id"], list(reversed(plain)))                    # seeded, order-free
    picked = probe["high"] + probe["zero"]
    assert len(set(picked)) == 4 and set(picked) <= set(plain)
    assert all(abs(i - j) >= 2 for i in picked for j in picked if i != j)
    assert [probe["bins"][str(i)] for i in probe["high"]] == [3, 4] and all(probe["bins"][str(i)] == 0 for i in probe["zero"])
    assert E.probe_tags(case["id"], plain[:3]) is None


def test_tags_for_is_a_hook(reply, tmp_path):
    case, h = reply
    E.TAG_SOURCE.update(how=None, rows={})
    with pytest.raises(NotImplementedError):
        E.tags_for(case, h)
    path = tmp_path / "tags.jsonl"
    n = len(h.boundaries())
    path.write_text(json.dumps({"id": case["id"], "tags": [1] * n}) + "\n", encoding="utf-8")
    E.load_tags(str(path))
    assert E.tags_for(case, h) == {i: 1 for i in range(n)}
    E.TAG_SOURCE["rows"][case["id"]] = [1] * (n - 1) + [None]                          # arm T takes no null
    with pytest.raises(ValueError):
        E.tags_for(case, h)
    E.TAG_SOURCE["rows"][case["id"]] = [0]
    with pytest.raises(ValueError):
        E.tags_for(case, h)
    E.load_tags("rule")
    assert E.tags_for(case, h) == E.rule_tags(h)
    E.TAG_SOURCE.update(how=None, rows={})


def test_request_tables():
    E.load_tags("rule")
    rows = E.eval_requests("hi", ["member_k_pvcmix_hi", "v3_gu_female_en_hi"], reps=2)
    E.TAG_SOURCE.update(how=None, rows={})
    assert len(rows) == 30 * 2 * 2 * 3 and len({r["id"] for r in rows}) == len(rows)
    by = {r["id"]: r for r in rows}
    a, u, t = (by[f"hu01.{arm}.member_k_pvcmix_hi.r1"] for arm in "AUT")
    assert a["seed"] == u["seed"] == t["seed"] and a["text"] == u["text"] == D.strip_tags(t["text"]) == t["l3"]["plain"]
    assert (a["l3"]["model"], u["l3"]["model"], t["l3"]["model"]) == ("base", "adapter", "adapter") and t["l3"]["prompt_tagged"]
    assert not D.tags_in(u["text"]) and D.tags_in(t["text"])
    assert all(r["gen"] == E.D.NO_CHUNK for r in rows)                                 # README L3-2 (e): no arm is chunked
    assert len(E.eval_requests.__defaults__) == 1 and E.eval_requests.__defaults__[0] == 1     # one seed by default
    for r in rows:
        if r["arm"] == "T":                                                            # the stored tags are the text's tags, by boundary index
            h = E.handoff_of(next(c for c in E.G.load("hi_v20") if c["id"] == r["case"]))
            assert E.tagged_handoff(h, r["l3"]["tags"]) == r["text"]
            assert set(map(int, r["l3"]["tags"])) | set(r["l3"]["untaggable"]) == {b.index for b in h.boundaries()}
    table = E.case_table(rows[:3])
    assert set(table) == {"hu01"} and len(table["hu01"]["boundaries"]) == len(table["hu01"]["words"]) - 1

    for lang in ("hi", "ta"):                                                          # Tamil's development sets were frozen under an older renderer
        pilot = E.pilot_requests(lang, [E.FAST[lang], E.D.PROMPT_PILOT[lang][0]], n=30)
        assert len(pilot) == 30 * 2 * 2 and {r["arm"] for r in pilot} == {"S", "F"} and all(r["cases"].split("_")[1] in E.PILOT_SETS for r in pilot)
        for r in pilot:
            probe, tags = r["l3"]["probe"], D.tags_in(r["text"])
            assert D.strip_tags(r["text"]) == r["l3"]["plain"]
            assert r["gen"] == E.D.NO_CHUNK and [r["l3"]["tags"][k] for k in sorted(r["l3"]["tags"], key=int)] == tags
            if r["arm"] == "S":
                assert sorted(tags) == [0, 0, 3, 4] and r["l3"]["tags"] == probe["bins"]
            else:
                assert len(tags) > 4
        assert pilot == E.pilot_requests(lang, [E.FAST[lang], E.D.PROMPT_PILOT[lang][0]], n=30)

    removal = E.removal_requests(20)
    assert len(removal) == 20 and {r["language"] for r in removal} == {"hi", "ta"} and all(not D.tags_in(r["text"]) for r in removal)


def align_row(n_words, pauses):
    """Words 0.3 s long, 0.02 s apart, with a silence of the given seconds after the listed words."""
    times, sil, t = [], [], 0.1
    for i in range(n_words):
        times.append([round(t, 3), round(t + 0.3, 3)])
        t += 0.3
        gap = pauses.get(i, 0.0)
        if gap:
            sil.append([round(t, 3), round(t + gap, 3)])
        t += gap + 0.02
    return {"silences": sil, "dual": {"times": times, "confidence": [0.9] * n_words}}


def test_token_effect_gate():
    def table(pause_at_high, n=30, voice="v", arm="S"):
        requests, align = [], {}
        for k in range(n):
            rid = f"c{k}.{arm}.{voice}.r0"
            requests.append({"id": rid, "case": f"c{k}", "language": "hi", "voice": voice, "arm": arm, "l3": {"probe": {"high": [1, 5], "zero": [3, 8]}}})
            align[rid] = align_row(12, {1: 0.3, 5: 0.3} if k < pause_at_high else {3: 0.0})
        return requests, align

    strong = E.token_effect(*table(30))
    cell = strong["cells"][0]
    assert cell["rate_high"] == 1.0 and cell["rate_zero"] == 0.0 and cell["difference"]["lo"] == 1.0 and cell["verdict"] == "pass" and cell["replies"] == 30
    assert strong["passed"] and strong["gate"] == [{"language": "hi", "voice": "v", "arm": "S", "replies": 30, "point": 1.0, "lower": 1.0, "verdict": "pass"}]
    middling = E.token_effect(*table(18))                                               # point 0.6, lower bound above 0.3
    assert middling["gate"][0]["point"] == 0.6 and middling["gate"][0]["lower"] >= 0.3 and middling["passed"]
    low_point = E.token_effect(*table(14))                                              # lower bound may hold, the point (0.47) does not reach 0.5
    assert low_point["gate"][0]["verdict"] == "fail" and not low_point["passed"]
    assert E.token_effect(*table(0))["gate"][0]["verdict"] == "fail"
    few = E.token_effect(*table(24, n=24))                                              # a perfect effect on 24 replies is not measurable
    assert few["gate"][0]["verdict"] == "not measurable" and not few["passed"]
    requests, align = table(30)
    align["c0.S.v.r0"]["dual"]["confidence"][1] = 0.01                                   # an unsure place is left out, the reply stays
    assert E.token_effect(requests, align)["cells"][0]["replies"] == 30
    del align["c1.S.v.r0"]
    assert E.token_effect(requests, align)["cells"][0]["replies"] == 29
    assert E.token_effect(requests, {})["gate"] == [{"language": "hi", "voice": "v", "arm": "S", "replies": 0, "point": None, "lower": None, "verdict": "not measurable"}]
    only_f = E.token_effect(*table(30, arm="F"))                                        # arm F is reported, never the gate
    assert only_f["cells"][0]["verdict"] == "pass" and only_f["gate"] == [] and not only_f["passed"]


def test_removal_verdict_branches():
    ok = E.removal_verdict([0.0] * 20, [0.0] * 20, True, True)
    assert ok["passed"] and ok["branch"] == "base is bit-identical with itself"
    assert not E.removal_verdict([0.0] * 20, [0.0] * 19 + [1e-6], True, True)["passed"]
    assert not E.removal_verdict([0.0] * 20, [0.0] * 20, False, True)["passed"]
    assert not E.removal_verdict([0.0] * 20, [0.0] * 20, True, False)["passed"]
    noisy = E.removal_verdict([0.0, 0.02], [0.01, 0.0], True, True)
    assert noisy["passed"] and noisy["branch"] == "base is not bit-identical with itself"
    assert not E.removal_verdict([0.0, 0.02], [0.03, 0.0], True, True)["passed"]
    assert not E.removal_verdict([0.0, 0.02], [0.01, 0.0], True, False)["passed"]
    inf = float("inf")                                                                  # trimmed lengths differ: the range is read on raw
    by_raw = E.removal_verdict([0.0, inf], [inf, 0.0], True, True, raw_base=[0.0, 0.02], raw_unloaded=[0.01, 0.0])
    assert by_raw["passed"] and by_raw["base_range"] == 0.02 and by_raw["unloaded_range"] == 0.01
    assert not E.removal_verdict([0.0, inf], [inf, 0.0], True, True, raw_base=[0.0, 0.02], raw_unloaded=[0.03, 0.0])["passed"]
    assert not E.removal_verdict([0.0, inf], [inf, 0.0], True, True, raw_base=[0.0, inf], raw_unloaded=[inf, 0.0])["passed"]     # inf is a fail
    assert not E.removal_verdict([0.0, inf], [inf, 0.0], True, True)["passed"]
    import numpy as np
    assert E.difference(np.ones(4), np.ones(4)) == 0.0 and E.difference(np.ones(4), np.ones(5)) == float("inf")


class GluedHandoff:
    """Three words, the third written onto the second with no space (a glued ending under a policy that keeps it)."""

    def pieces(self, policy="current"):
        return [(0, "", "aa"), (1, " ", "bb"), (2, "", "cc")]

    def boundaries(self):
        from types import SimpleNamespace as NS
        return [NS(left=0, right=1, index=0, mark="none"), NS(left=1, right=2, index=1, mark="none")]

    def text(self, policy="current"):
        return "aa bbcc"


def test_a_boundary_with_no_place_is_refused_not_skipped():
    h = GluedHandoff()
    assert E.placeable(h) == {0} and E.rule_tags(h) == {0: 0}
    assert E.tagged_handoff(h, {0: 3}) == "aa <|bnd_3|> bbcc"
    with pytest.raises(ValueError):
        E.tagged_handoff(h, {0: 0, 1: 0})                                               # the glued boundary: refused, never dropped silently
    E.TAG_SOURCE.update(how="file", rows={"g": [2, 4]})                                 # Track P's entry there is left out, by name
    assert E.tags_for({"id": "g"}, h) == {0: 2}
    E.TAG_SOURCE["rows"]["g"] = [None, 4]
    with pytest.raises(ValueError):
        E.tags_for({"id": "g"}, h)
    E.TAG_SOURCE.update(how=None, rows={})


def test_adapter_identity_and_removal_record(tmp_path):
    a, b = tmp_path / "runs" / "pilot" / "checkpoint-500", tmp_path / "runs" / "full" / "checkpoint-500"
    for folder, body in ((a, "one"), (b, "two")):
        folder.mkdir(parents=True)
        (folder / "l3_manifest.json").write_text(body)
    ia, ib = E.adapter_identity(a), E.adapter_identity(b)
    assert ia["name"].startswith("pilot_checkpoint-500_") and ib["name"].startswith("full_checkpoint-500_") and ia["name"] != ib["name"]
    assert E.adapter_identity(None)["name"] == "random"
    root = tmp_path / "removal"
    with pytest.raises(SystemExit):
        E.removal_passed(root, a)                                                       # never tested
    (root / ia["name"]).mkdir(parents=True)
    record = root / ia["name"] / "removal.json"
    record.write_text(json.dumps({"passed": False, "adapter": {"sha256": ia["sha256"]}}))
    with pytest.raises(SystemExit):
        E.removal_passed(root, a)                                                       # tested, failed
    record.write_text(json.dumps({"passed": True, "adapter": {"sha256": "other"}}))
    with pytest.raises(SystemExit):
        E.removal_passed(root, a)                                                       # a record of another adapter
    record.write_text(json.dumps({"passed": True, "adapter": {"sha256": ia["sha256"]}, "job_id": "1.x"}))
    assert E.removal_passed(root, a)["adapter_sha256"] == ia["sha256"]
    (a / "l3_manifest.json").write_text("changed")                                      # the adapter changed after its test
    with pytest.raises(SystemExit):
        E.removal_passed(root, a)
    with pytest.raises(SystemExit):
        E.removal_passed(root, b)


def rule_rows(n=30, slow="slow", t_unplanned=0, a_unplanned=2, u_facts=4, t_facts=4, u_sim=0.80, mark_pause=True, t_pieces=1):
    """A synthetic eval run: per voice and arm one clip per reply; 4 facts each; boundaries 0-3 unmarked (plain),
    boundary 4 a minor mark. Arm T tags boundary 1 bnd_3 (a planned cut that always pauses) and the rest bnd_0."""
    requests, clips, bounds, asr, speaker = {}, [], [], [], []
    for voice in ("member_k_pvcmix_hi", slow):
        for k in range(n):
            for arm in "AUT":
                rid = f"c{k}.{arm}.{voice}.r0"
                tags = {"0": 0, "1": 3, "2": 0, "3": 0, "4": 3} if arm == "T" else None
                requests[rid] = {"id": rid, "case": f"c{k}", "arm": arm, "voice": voice, "rep": 0, "l3": {"tags": tags} if tags else {}}
                pauses = {0: False, 1: arm == "T", 2: False, 3: False}
                wanted = {"A": a_unplanned, "U": a_unplanned, "T": t_unplanned}[arm] if voice == slow else 0
                for i in [i for i in (0, 2, 3) if i < 4][:wanted]:
                    pauses[i] = True
                for i in range(4):
                    bounds.append({"id": rid, "case": f"c{k}", "arm": arm, "voice": voice, "rep": 0, "index": i, "cls": "plain", "pause": pauses[i], "sure": True})
                bounds.append({"id": rid, "case": f"c{k}", "arm": arm, "voice": voice, "rep": 0, "index": 4, "cls": "minor", "pause": mark_pause or arm != "T", "sure": True})
                clips.append({"id": rid, "case": f"c{k}", "arm": arm, "voice": voice, "rep": 0, "aligned": True, "pieces": t_pieces if arm == "T" else 1, "chunked": False,
                                  "first_audio_seconds": 2.0})
                asr.append({"id": rid, "case": f"c{k}", "arm": arm, "voice": voice, "facts": 4, "facts_heard": {"A": 4, "U": u_facts, "T": t_facts}[arm]})
                speaker.append({"id": rid, "case": f"c{k}", "arm": arm, "voice": voice, "similarity": 0.9, "similarity_enrollment": u_sim if arm == "U" else 0.80})
    return requests, clips, bounds, asr, speaker


def verdicts(result, voice):
    return {l["criterion"]: l["verdict"] for l in result[voice]["lines"]}


def test_l3_rule_passes_and_each_criterion_can_fail():
    good = E.l3_rule(*rule_rows())
    fast, slow = verdicts(good, "member_k_pvcmix_hi"), verdicts(good, "slow")
    assert good["member_k_pvcmix_hi"]["passed"] and good["slow"]["passed"] and not good["member_k_pvcmix_hi"]["slow"] and good["slow"]["slow"]
    assert set(fast) == {"untagged parity: facts heard", "untagged parity: F3", "tagged: marks with a pause", "first audio = one call"}
    assert set(slow) == set(fast) | {"slow voice: unplanned pauses halved", "slow voice: facts heard"}
    ratio = good["slow"]["unplanned_ratio"]
    assert ratio["top"] == 0.0 and ratio["bottom"] == 2.0 and ratio["hi"] == 0.0        # the planned cut at boundary 1 is not counted in T
    assert good["slow"]["tagged_marks"]["share"] == 1.0 and good["slow"]["parity_speaker"]["field"] == "similarity_enrollment"

    assert verdicts(E.l3_rule(*rule_rows(t_unplanned=2)), "slow")["slow voice: unplanned pauses halved"] == "fail"          # ratio 1.0
    assert verdicts(E.l3_rule(*rule_rows(t_unplanned=1)), "slow")["slow voice: unplanned pauses halved"] == "pass"          # ratio 0.5, upper 0.5
    assert verdicts(E.l3_rule(*rule_rows(a_unplanned=0)), "slow")["slow voice: unplanned pauses halved"] == "not measurable"
    assert not E.l3_rule(*rule_rows(a_unplanned=0))["slow"]["passed"]                    # not measurable is not a pass
    assert verdicts(E.l3_rule(*rule_rows(u_facts=3)), "slow")["untagged parity: facts heard"] == "fail"
    assert verdicts(E.l3_rule(*rule_rows(t_facts=3)), "slow")["slow voice: facts heard"] == "fail"
    assert verdicts(E.l3_rule(*rule_rows(t_facts=3)), "member_k_pvcmix_hi") == fast         # the tagged facts gate is the slow voices'
    assert verdicts(E.l3_rule(*rule_rows(u_sim=0.70)), "slow")["untagged parity: F3"] == "fail"       # 0.10 under the base
    assert verdicts(E.l3_rule(*rule_rows(u_sim=0.79)), "slow")["untagged parity: F3"] == "pass"
    requests, clips, bounds, asr, speaker = rule_rows()
    speaker[1]["similarity_enrollment"] = 0.45                                           # one U clip under 0.5 (speaker[1] is c0.U of the fast voice)
    assert verdicts(E.l3_rule(requests, clips, bounds, asr, speaker), "member_k_pvcmix_hi")["untagged parity: F3"] == "fail"
    assert verdicts(E.l3_rule(*rule_rows(mark_pause=False)), "slow")["tagged: marks with a pause"] == "fail"
    two = verdicts(E.l3_rule(*rule_rows(t_pieces=2)), "slow")
    assert two["first audio = one call"] == "fail" and two["tagged: marks with a pause"] == "fail"
    none = E.l3_rule(requests, clips, bounds, asr, [])                                   # no speaker rows: F3 cannot be read, so no pass
    assert verdicts(none, "slow")["untagged parity: F3"] == "not measurable" and not none["slow"]["passed"]


def test_ratio_bootstrap():
    r = E.ratio_bootstrap([1.0] * 30, [2.0] * 30, "t")
    assert r["ratio"] == 0.5 and r["lo"] == 0.5 and r["hi"] == 0.5 and r["n"] == 30
    wide = E.ratio_bootstrap([0.0, 2.0] * 10, [2.0] * 20, "t2")
    assert wide["ratio"] == 0.5 and wide["lo"] < 0.5 < wide["hi"] and wide == E.ratio_bootstrap([0.0, 2.0] * 10, [2.0] * 20, "t2")
    assert "ratio" not in E.ratio_bootstrap([1.0], [0.0], "t3") and "ratio" not in E.ratio_bootstrap([], [], "t4")


def test_training_guards(tmp_path):
    from safetensors.torch import save_file
    torch.manual_seed(4)
    table = nn.Embedding(VOCAB, HIDDEN)
    weights = tmp_path / "model.safetensors"
    save_file({"llm.embed_tokens.weight": table.weight.detach().clone(), "audio_embeddings.weight": torch.zeros(3, HIDDEN)}, str(weights))
    assert L.check_base_table(table, weights, VOCAB) == L.tensor_sha256(table.weight)
    with pytest.raises(ValueError):
        L.check_base_table(table, weights, VOCAB + 5)                                    # a resized table
    with torch.no_grad():
        table.weight[3, 2] += 1e-3
    with pytest.raises(ValueError):
        L.check_base_table(table, weights, VOCAB)                                        # not the checkpoint's rows
    with pytest.raises(ValueError):
        L.check_base_table(nn.Embedding(VOCAB, HIDDEN).half(), weights, VOCAB)
    assert L.SERVED_VOCAB == 151676
    run = tmp_path / "run"
    assert L.existing_checkpoints(run) == []
    (run / "checkpoint-500").mkdir(parents=True)
    assert L.existing_checkpoints(run) == ["checkpoint-500"]


def test_on_the_omnivoice_class_with_random_weights():
    """The real ``OmniVoice`` class and the upstream training processor (omnivoice 0.2.1 from the environment), a tiny
    random Qwen3 inside and the served tokenizer's files (L3_TOKENIZER): LoRA wraps the LLM, a tagged label trains only
    LoRA and the five rows, both training layouts and inference build the same text ids, and taking the adapter off
    restores every weight. Not shown here: anything about the real checkpoint or its audio."""
    import os
    pytest.importorskip("peft")
    pytest.importorskip("omnivoice")
    folder = os.environ.get("L3_TOKENIZER")
    if not folder:
        pytest.skip("set L3_TOKENIZER to a folder with the served tokenizer.json")
    from types import SimpleNamespace as NS

    from omnivoice.data.processor import OmniVoiceSampleProcessor
    from omnivoice.models.omnivoice import OmniVoice, OmniVoiceConfig
    from transformers import AutoConfig, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder)
    llm = AutoConfig.for_model("qwen3", vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                               num_key_value_heads=2, head_dim=8, max_position_embeddings=4096)
    config = OmniVoiceConfig(audio_vocab_size=1025, audio_mask_id=1024, num_audio_codebook=8, audio_codebook_weights=[8, 8, 6, 6, 4, 4, 2, 2], llm_config=llm)
    torch.manual_seed(4)
    model = OmniVoice(config).eval()
    before = L.state_sha256(model)
    model.requires_grad_(False)
    handle = L.attach(model, tok, lora=dict(L.LORA, r=4, alpha=4), trainable=True)
    lora, _rows = L.trainable_parameters(handle)
    assert len(lora) == 2 * 7 * 2                                                     # A and B on the seven linear maps of both blocks
    processor = OmniVoiceSampleProcessor(handle.tokenizer, 8, 1024, prompt_ratio_range=(0.0, 0.3), mask_ratio_range=(0.5, 1.0), drop_cond_ratio=0.0,
                                         language_ratio=1.0, use_pinyin_ratio=0.0, instruct_ratio=0.0, only_instruct_ratio=0.5)
    text = "गृह <|bnd_0|> प्रवेश, <|bnd_3|> list <|bnd_2|> WhatsApp <|bnd_4|> आएगी।"
    audio = torch.randint(0, 1024, (8, 60))
    sample = processor({"audio_tokens": audio, "label": {"id": "x", "text": text, "language_id": "hi"}})
    ids = sample["input_ids"]
    assert [int(i) - len(tok) for i in ids[0] if i >= len(tok)] == [0, 3, 2, 4]
    out = model(input_ids=ids.unsqueeze(0), audio_mask=sample["audio_mask"].unsqueeze(0), labels=sample["labels"].unsqueeze(0))
    out.loss.backward()
    grad = handle.rows.grad.abs().sum(dim=1)
    assert handle.base_embedding.weight.grad is None and grad[1] == 0 and (grad[[0, 2, 3, 4]] > 0).all()
    stub = NS(text_tokenizer=handle.tokenizer, config=config, device="cpu")
    built = OmniVoice._prepare_inference_inputs(stub, text=text, num_target_tokens=20, ref_text=None, ref_audio_tokens=None, lang="hi", denoise=True)
    n_text = int((~sample["audio_mask"]).sum())
    assert torch.equal(ids[0, :n_text], built["input_ids"][0, 0, :n_text])            # the tags reach generate() as they reach training
    # the explicit-prompt layout of l3_data (README L3-2 d) is what generate() builds for a prompt of that many frames
    made = D.sample_of("s", utterance("a", n=12, seconds=12.0), rows_for("a", n=12), untagged_share=0.0, denoise_share=1.0)[0]
    label = D.label_of(made, frames=300)
    start = label["clean_start_token_idx"]
    audio = torch.randint(0, 1024, (8, 300))
    paired = processor({"audio_tokens": audio, "label": label})
    served = OmniVoice._prepare_inference_inputs(stub, text=label["text"], num_target_tokens=300 - start, ref_text=None, ref_audio_tokens=audio[:, :start],
                                                 lang=label["language_id"], denoise=True)
    assert paired["input_ids"].shape == served["input_ids"][0].shape
    assert torch.equal(paired["input_ids"][:, :-(300 - start)], served["input_ids"][0][:, :-(300 - start)])      # style, text, prompt frames
    assert torch.equal(paired["audio_mask"], served["audio_mask"][0]) and "<|denoise|>" in handle.tokenizer.decode(paired["input_ids"][0, :4])
    L.detach(handle)
    assert L.state_sha256(model) == before and type(model.llm).__name__ == "Qwen3Model"
