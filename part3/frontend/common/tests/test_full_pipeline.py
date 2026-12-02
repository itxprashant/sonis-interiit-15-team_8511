"""Unit tests for the assembled pipeline components:
1. KV-cached IndicXlit._beam exact numerical parity vs reference _decode_last.
2. Fast eq1/eq2 keys exact parity vs spelling_ranker/freq_large/train/keys.py.
3. FreqSpellHead shared frozen encoder base with V7Tagger adapter + exact score parity vs abl4.Net4
   (tested on both best.pt and adapter/+head.pt formats).
4. Transliterator + FreqSpellHead + xlit_fallback gate (prob < 0.8 or count == 0).
5. FastCharTfidf / FuzzyRetriever exact cosine parity vs dense TF-IDF + MIN_SIM noise guard.
6. FastXlitMatcher zero-compile native-script NFA (Devanagari / Tamil, no Latin / digits / punctuation).
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from shared import encoder_base
from shared.paths import ROOT

WORDS = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
    "aap", "ka", "order", "500", "hai", "kal", "tikka", "masala", "टिक्का", "टीका", "तिका",
    "भाई", "बढ़िया", "வணக்கம்", "நல்லா", "இருக்கு",
]


@pytest.fixture(autouse=True)
def _clean_enc_cache():
    encoder_base.clear()
    yield
    encoder_base.clear()


# ------------------------------------------------------------------ 1. IndicXlit KV-cached parity
def test_indicxlit_kv_cache_matches_decode_last():
    from frontend.common.indicxlit import BOS, EOS, PAD, UNK, IndicXlit, _Stack

    torch.manual_seed(7)
    xl = object.__new__(IndicXlit)
    xl.device = "cpu"
    xl.src = ["<s>", "<pad>", "</s>", "<unk>", "a", "b", "c", "d", "__hi__", "__ta__"]
    xl.tgt = ["<s>", "<pad>", "</s>", "<unk>", "क", "ख", "ग", "घ", "ा", "ि", "__hi__", "__ta__"]
    xl.src_i = {s: i for i, s in enumerate(xl.src)}
    xl.enc = _Stack(len(xl.src), 16, 2, 32, 2, cross=False).eval()
    xl.dec = _Stack(len(xl.tgt), 16, 2, 32, 2, cross=True).eval()

    words = ["abc", "bd", "abcd"]
    k, max_len = 4, 8
    fast_out = xl._beam(words, "hi", k=k, max_len=max_len)

    # Reference beam search using _decode_last (no KV cache)
    with torch.no_grad():
        n = len(words)
        rows = [xl._src_ids(w, "hi") for w in words]
        S = max(map(len, rows))
        src = torch.tensor([[PAD] * (S - len(r)) + r for r in rows])
        mem, mem_pad = xl._encode(src)
        mem = mem.repeat_interleave(k, 0)
        mem_pad = mem_pad.repeat_interleave(k, 0)
        tokens = torch.full((n * k, 1), EOS, dtype=torch.long)
        scores = torch.zeros(n, k)
        scores[:, 1:] = float("-inf")
        done = [[] for _ in range(n)]
        live = torch.ones(n, dtype=torch.bool)
        V = len(xl.tgt)
        for step in range(max_len + 1):
            lp = xl._decode_last(tokens, mem, mem_pad)
            lp[:, PAD] = float("-inf")
            lp[:, BOS] = float("-inf")
            if step == 0:
                lp[:, EOS] = float("-inf")
            if step == max_len:
                keep = lp[:, EOS].clone()
                lp[:] = float("-inf")
                lp[:, EOS] = keep
            cand = (scores.view(-1, 1) + lp).view(n, k * V)
            top, idx = cand.topk(2 * k, 1)
            beam_of, tok_of = idx // V, idx % V
            new_scores = torch.full((n, k), float("-inf"))
            new_rows = torch.zeros(n, k, dtype=torch.long)
            new_tok = torch.full((n, k), PAD, dtype=torch.long)
            for b in range(n):
                if not live[b]:
                    continue
                slot = 0
                for rank, (s, bm, t) in enumerate(zip(top[b].tolist(), beam_of[b].tolist(), tok_of[b].tolist())):
                    if s == float("-inf"):
                        break
                    if t == EOS:
                        if rank < k and len(done[b]) < k:
                            done[b].append((s / (step + 1), tokens[b * k + bm, 1:].tolist()))
                        continue
                    if slot < k:
                        new_scores[b, slot] = s
                        new_rows[b, slot] = b * k + bm
                        new_tok[b, slot] = t
                        slot += 1
                if len(done[b]) >= k:
                    live[b] = False
            if not live.any():
                break
            tokens = torch.cat([tokens[new_rows.view(-1)], new_tok.view(-1, 1)], 1)
            scores = new_scores
            scores[~live] = float("-inf")
        ref_out = []
        for b in range(n):
            hyps = sorted(done[b], key=lambda x: -x[0])
            res, seen = [], set()
            for s, seq in hyps:
                text = "".join(xl.tgt[t] for t in seq if t > UNK and not xl.tgt[t].startswith("__"))
                if text and text not in seen:
                    seen.add(text)
                    res.append((text, s / math.log(2)))
            ref_out.append(res)

    assert len(fast_out) == len(ref_out) == len(words)
    for f_row, r_row in zip(fast_out, ref_out):
        assert [c for c, _ in f_row] == [c for c, _ in r_row]
        assert all(abs(a - b) < 1e-5 for (_, a), (_, b) in zip(f_row, r_row))


# ------------------------------------------------------------------ 2. eq1/eq2 parity
def test_eq1_eq2_match_training_keys():
    from frontend.common.spell_freq import eq1, eq2

    train_dir = str(ROOT / "spelling_ranker" / "freq_large" / "train")
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)
    import keys as train_keys

    samples = [
        ("hi", "चाँद"), ("hi", "चांद"), ("hi", "जाइये"), ("hi", "जाइयेँ"), ("hi", "गयी"),
        ("hi", "गयीं"), ("hi", "संबन्ध"), ("hi", "सम्बन्ध"), ("hi", "गङ्गा"), ("hi", "चञ्चल"),
        ("hi", "कण्ठ"), ("hi", "अन्त"), ("hi", "कम्पनी"), ("hi", "किये"), ("hi", "कियो"),
        ("hi", "श्रीमान्"), ("hi", "टिक्का\u200d"), ("ta", "வணக்கம்"), ("ta", "பண்ணுங்களேன்\u200c"),
    ]
    for lang, w in samples:
        assert eq1(lang, w) == train_keys.eq1(lang, w), (lang, w)
        assert eq2(lang, w) == train_keys.eq2(lang, w), (lang, w)


# ------------------------------------------------------------------ 3. FreqSpellHead shared base + exact parity
def _make_tiny_enc(tmp_path: Path) -> Path:
    d = tmp_path / "enc"
    d.mkdir()
    (d / "vocab.txt").write_text("\n".join(WORDS) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(d / "vocab.txt")).save_pretrained(d)
    torch.manual_seed(11)
    BertModel(BertConfig(
        vocab_size=len(WORDS), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64
    )).save_pretrained(d)
    return d


def _make_tiny_freq_table(tmp_path: Path) -> Path:
    p = tmp_path / "freq.json.gz"
    data = {
        "hi": {"bg": {"टिक्का": 120, "टीका": 40}, "chat": {"टिक्का": 25}},
        "ta": {"bg": {"வணக்கம்": 500}, "chat": {"நல்லா": 80}},
    }
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    return p


def test_freq_spell_head_shares_base_with_tagger_and_matches_abl4(tmp_path):
    from frontend.common.spell_freq import FreqSpellHead
    from tagger import export_adapter, v7

    enc_dir = _make_tiny_enc(tmp_path)
    tbl_path = _make_tiny_freq_table(tmp_path)

    # Export a LoRA tagger adapter on the same tiny base
    torch.manual_seed(12)
    net_tg = v7.Net(BertModel.from_pretrained(enc_dir), "B", len(v7.label_set("B")))
    v7.add_lora(net_tg.enc, 4, 8.0)
    run_tg = tmp_path / "tg_run"
    run_tg.mkdir()
    torch.save(net_tg.state_dict(), run_tg / "ckpt_10.pt")
    json.dump(
        {"variant": "B", "encoder": str(enc_dir), "args": {"lora": 4, "lora_alpha": 8.0, "lora_train_norms": True}},
        open(run_tg / "meta.json", "w"),
    )
    BertTokenizerFast.from_pretrained(enc_dir).save_pretrained(run_tg)
    export_adapter.main([str(run_tg / "ckpt_10.pt"), str(tmp_path / "tg_ad")])
    tg = v7.V7Tagger(tmp_path / "tg_ad" / "ckpt_adapter.pt", device="cpu")

    # Build a synthetic FreqSpellHead checkpoint in BOTH best.pt and adapter/+head.pt forms
    torch.manual_seed(13)
    H, r, alpha = 32, 4, 8
    best_sd = {
        "a": torch.tensor(1.5),
        "w.weight": torch.randn(1, H) * 0.2,
        "w.bias": torch.tensor([0.1]),
        "mlp.0.weight": torch.randn(32, 8) * 0.1,
        "mlp.0.bias": torch.randn(32) * 0.05,
        "mlp.2.weight": torch.randn(1, 32) * 0.1,
        "mlp.2.bias": torch.tensor([0.02]),
    }
    adapter_sd = {}
    for li in range(2):
        for name in ("query", "value"):
            A = torch.randn(r, H) * 0.1
            B = torch.randn(H, r) * 0.1
            best_sd[f"enc.base_model.model.encoder.layer.{li}.attention.self.{name}.lora_A.default.weight"] = A
            best_sd[f"enc.base_model.model.encoder.layer.{li}.attention.self.{name}.lora_B.default.weight"] = B
            adapter_sd[f"base_model.model.encoder.layer.{li}.attention.self.{name}.lora_A.weight"] = A
            adapter_sd[f"base_model.model.encoder.layer.{li}.attention.self.{name}.lora_B.weight"] = B

    best_dir = tmp_path / "freq_best"
    best_dir.mkdir()
    torch.save(best_sd, best_dir / "best.pt")

    ad_dir = tmp_path / "freq_ad"
    (ad_dir / "adapter").mkdir(parents=True)
    from safetensors.torch import save_file
    save_file(adapter_sd, str(ad_dir / "adapter" / "adapter_model.safetensors"))
    (ad_dir / "adapter" / "adapter_config.json").write_text(
        json.dumps({"r": r, "lora_alpha": alpha, "target_modules": ["query", "value"]}), encoding="utf-8"
    )
    torch.save({k: v for k, v in best_sd.items() if not k.startswith("enc.")}, ad_dir / "head.pt")

    # Load from both formats on top of tg's shared base
    rk_best = FreqSpellHead.load(best_dir, table=tbl_path, device="cpu", tagger=tg)
    rk_ad = FreqSpellHead.load(ad_dir, table=tbl_path, device="cpu", tagger=tg)

    assert len(encoder_base.loaded()) == 1
    assert encoder_base.shares(tg.net.enc, rk_best.enc)
    assert encoder_base.shares(tg.net.enc, rk_ad.enc)

    # Confirm the shared base itself was NOT mutated
    base = encoder_base.base(enc_dir, "cpu")
    fresh = BertModel.from_pretrained(enc_dir)
    for (k, p), (_, q) in zip(base.state_dict().items(), fresh.state_dict().items()):
        assert torch.equal(p, q), k

    ctx = ["भाई", "टिक्का", "masala", "order", "hai"]
    cands = [("टिक्का", -0.15), ("टीका", -0.45), ("तिका", -1.20)]
    out_best = rk_best.rank("hi", ctx, [(1, "tikka", cands)])
    out_ad = rk_ad.rank("hi", ctx, [(1, "tikka", cands)])
    assert out_best == out_ad

    # Verify exact numerical parity against manual reference (unwrapped base + explicit LoRA delta + abl4 math)
    ref_enc = BertModel.from_pretrained(enc_dir).eval()
    with torch.no_grad():
        for li in range(2):
            att = ref_enc.encoder.layer[li].attention.self
            for name in ("query", "value"):
                A = best_sd[f"enc.base_model.model.encoder.layer.{li}.attention.self.{name}.lora_A.default.weight"]
                B = best_sd[f"enc.base_model.model.encoder.layer.{li}.attention.self.{name}.lora_B.default.weight"]
                getattr(att, name).weight.add_((alpha / r) * (B @ A))

    train_dir = str(ROOT / "spelling_ranker" / "freq_large" / "train")
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)
    import abl3
    import abl4

    tok = BertTokenizerFast.from_pretrained(enc_dir)
    coder = abl4.Coder4(tok, "point", True)
    ref_base = abl3.Net(ref_enc, H, "point", True)
    ref_net = abl4.Net4(ref_base, 1).eval()
    with torch.no_grad():
        ref_net.a.copy_(best_sd["a"])
        ref_net.w.weight.copy_(best_sd["w.weight"])
        ref_net.w.bias.copy_(best_sd["w.bias"])
        ref_net.mlp[0].weight.copy_(best_sd["mlp.0.weight"])
        ref_net.mlp[0].bias.copy_(best_sd["mlp.0.bias"])
        ref_net.mlp[2].weight.copy_(best_sd["mlp.2.weight"])
        ref_net.mlp[2].bias.copy_(best_sd["mlp.2.bias"])

    row = dict(lang="hi", left=ctx[:1], right=ctx[2:], orig="tikka",
               cands=[c for c, _ in cands], feat=[s for _, s in cands])
    abl4.prep(row, abl4.tables(str(tbl_path)), 6, True, False)
    row["a2"] = []
    with torch.no_grad():
        *xs, _ = coder.batch([row], "cpu")
        ref_logits = ref_net(*xs, False).float()[0, :len(row["cands"])]
        ref_probs = torch.softmax(ref_logits, -1).tolist()

    ref_opts = sorted(zip(row["cands"], [round(p, 4) for p in ref_probs]), key=lambda x: -x[1])
    assert out_best[0]["options"] == ref_opts
    assert out_best[0]["pick"] == ref_opts[0][0]


# ------------------------------------------------------------------ 4. Transliterator + FreqSpellHead + xlit_fallback
def test_transliterator_freq_fallback_gate():
    from frontend.common.xlit_rerank import Transliterator

    class _StubHead:
        def count(self, lang, word):
            return 0 if word == "अनजान" else 50

        def rank(self, lang, ctx, jobs):
            res = []
            for _i, typed, cands in jobs:
                if typed == "pakka":
                    res.append({"pick": "पक्का", "index": 0, "prob": 0.96, "count": 50, "fallback": False, "options": []})
                else:
                    res.append({"pick": "अनजान", "index": 0, "prob": 0.55, "count": 0, "fallback": True, "options": []})
            return res

    tl = object.__new__(Transliterator)
    tl.k, tl.lam, tl.use_lut = 16, 0.2, False
    tl.tamil_spelling_punctuation = False
    tl.scorer = None
    tl.head = _StubHead()
    tl.freq_stats = {"ranked": 0, "fallback_flagged": 0, "fallback_called": 0, "fallback_changed": 0}
    tl._cands = {
        ("pakka", "hi"): [("पक्का", -0.1), ("पाका", -1.2)],
        ("tikka", "hi"): [("अनजान", -0.5), ("टीका", -0.6)],
    }
    tl.candidates = lambda words, lang: None
    calls = []

    def fake_fb(words, pos, typed, lang, draft):
        calls.append((pos, typed, lang, draft))
        return "टिक्का"

    tl.xlit_fallback = fake_fb
    out = tl.reply(["pakka", "tikka", "bro"], ["hi", "hi", None])
    assert out == ["पक्का", "टिक्का", None]
    assert calls == [(1, "tikka", "hi", "अनजान")]
    assert tl.freq_stats == {"ranked": 2, "fallback_flagged": 1, "fallback_called": 1, "fallback_changed": 1}


# ------------------------------------------------------------------ 5. FastCharTfidf & FuzzyRetriever
def test_fast_char_tfidf_exact_parity_and_min_sim():
    from frontend.fallback.retrieve import FastCharTfidf, FuzzyRetriever, layout, masked

    texts = ["₹0,000", "0.0/0", "0-0-0", "00:00", "0000+AAA", "minutes", "Friday", "August"]
    fast = FastCharTfidf(texts)

    # Dense reference TF-IDF
    def dense_grams(t):
        out = []
        for w in t.split():
            w = f" {w} "
            out += [w[i:i + k] for k in range(1, 5) for i in range(len(w) - k + 1)]
        return out

    import collections
    grams = [dense_grams(t) for t in texts]
    df = collections.Counter(g for gs in grams for g in set(gs))
    vocab = {g: i for i, g in enumerate(sorted(df))}
    N = len(texts)
    idf = np.array([math.log((1 + N) / (1 + df[g])) + 1 for g in sorted(df)], dtype=np.float32)

    def vec(gs):
        v = np.zeros(len(vocab), dtype=np.float32)
        for g, c in collections.Counter(gs).items():
            if g in vocab:
                v[vocab[g]] = 1 + math.log(c)
        v *= idf
        n = np.linalg.norm(v)
        return v / n if n else v

    X = np.stack([vec(gs) for gs in grams])
    for q in ("₹5,200", "4.5/5", "1-0-1", "5000+HRA", "minutes", "unknownxyz"):
        q_m = masked(q)
        ref = X @ vec(dense_grams(q_m))
        got = fast.sims(q_m)
        assert np.allclose(got, ref, atol=1e-5), (q, got, ref)

    ret = FuzzyRetriever.load()
    # Unrelated word with negligible n-gram overlap should NOT return random weekday/month noise
    unrelated = ret.top("First", "ta-en", "ORDINAL", k=4, lang="ta")
    assert len(unrelated) == 0 or all(sc >= ret.min_sim for _, sc in unrelated)
    # Real matches must hit money rows with ₹ cleanly (and an exact bank entry hits itself #1)
    hit = ret.top("₹750", "hi-en", "MONEY", k=3, lang="hi")
    assert hit and hit[0][0]["family"] == "money" and "₹" in hit[0][0]["written"]
    exact_row = next(r for r in ret.by_pair["hi-en"] if "₹" in r["written"])
    exact_hit = ret.top(exact_row["written"], "hi-en", exact_row.get("tag"), k=3, lang=exact_row.get("lang"))
    assert exact_hit and exact_hit[0][0]["written"] == exact_row["written"]
    from frontend.fallback.retrieve import block as ret_block
    blk = ret_block(hit, parts=True)
    assert "Checked readings" in blk and " = " in blk


# ------------------------------------------------------------------ 6. FastXlitMatcher
def test_fast_xlit_matcher_native_only():
    from frontend.fallback.part_grammar import FastXlitMatcher, VocabIndex

    class _FakeTok:
        all_special_ids = [0, 1]

        def __init__(self, pieces):
            self._p = pieces

        def batch_decode(self, ids, skip_special_tokens=False):
            return [self._p[i[0]] for i in ids]

    pieces = [
        "<pad>", "<eos>",
        "टिक्", "का", " ", "मसाला", "hello", "123", "।", "१२",
        "பண்ணு", "ங்களேன்", "வீட்ல", " ", "அண்ணா",
    ]
    vidx = VocabIndex(_FakeTok(pieces), len(pieces), stop_ids=[1], device="cpu")

    # Hindi: accepts 1-2 Devanagari words, rejects Latin / digits / danda / 3rd word
    m_hi = FastXlitMatcher(vidx, "hi", max_words=2)
    assert not m_hi.can_stop()
    assert not m_hi.accept_string("hello")
    assert not m_hi.accept_string("123")
    assert not m_hi.accept_string("१२")
    assert not m_hi.accept_string(" ")
    assert m_hi.accept_string("टिक्का")
    assert m_hi.can_stop()
    assert not m_hi.accept_string("।")
    assert m_hi.accept_string(" मसाला")
    assert m_hi.can_stop()
    assert not m_hi.accept_string(" ")          # max_words=2 reached: no 3rd word allowed
    _, (stops, tensors) = m_hi.allowed_tokens()
    assert 1 in stops and len(tensors) == 1
    # Allowed tensor contains only Devanagari continuations (no Latin, no digits, no space)
    allowed_set = set(tensors[0].tolist())
    assert 3 in allowed_set                     # "का" continuation allowed
    assert 4 not in allowed_set                 # " " blocked at max_words=2
    assert 6 not in allowed_set                 # "hello" blocked
    assert 7 not in allowed_set                 # "123" blocked

    # Tamil: accepts Tamil, rejects Devanagari and Latin
    m_ta = FastXlitMatcher(vidx, "ta", max_words=2)
    assert not m_ta.accept_string("टिक्का")
    assert m_ta.accept_string("பண்ணுங்களேன்")
    assert m_ta.can_stop()


# ------------------------------------------------------------------ 7. Production resilience (no crashes / no missing)
def test_production_edge_cases_no_crashes_no_missing():
    from frontend.fallback.escalator import Escalator, spans
    from frontend.fallback.part_grammar import FastPartMatcher, VocabIndex
    from frontend.fallback.prompt import query
    from frontend.renderer.pipeline import SpanFrontend

    # 1. BHO / O labels never crash Escalator.spans / decide / prompt.query
    sp = spans(["BHO", "B-RANGE.bho", "O", "EN"])
    assert sp[0] == (0, 1, "PLAIN", "bho") and sp[1] == (1, 2, "RANGE", "bho") and sp[2] == (2, 3, "PLAIN", "o")

    class _ExplodingProposer:
        def propose(self, batch):
            raise RuntimeError("boom")

        def transliterate(self, *a, **kw):
            raise RuntimeError("boom")

    esc = Escalator(_ExplodingProposer(), kind="boom")
    reqs = esc.decide(["hamra", "1-0-1", "dawai"], ["BHO", "B-RANGE.bho", "BHO"], "bho-en", parse_fail=[(1, 2, "RANGE")])
    assert len(reqs) == 1 and reqs[0]["lang"] == "hi"
    assert "Hindi" in query("hamra <<1-0-1>> dawai", "bho-en", "RANGE", "bho")
    # Exploding proposer never crashes read() or transliterate()
    res = esc.read(reqs)
    assert len(res) == 1 and res[0]["reading"] == "" and esc.stats["errors"] >= 1
    assert esc.transliterate(["hamra", "dawai"], 1, "dawai", "hi", draft="दवाई") == ""
    assert esc.stats["xlit_errors"] == 1

    # 2. FastPartMatcher works for hi-en, ta-en, bho-en, and en-en without KeyError
    class _FakeTok:
        all_special_ids = [0, 1]
        def __init__(self, pieces): self._p = pieces
        def batch_decode(self, ids, skip_special_tokens=False): return [self._p[i[0]] for i in ids]

    vidx = VocabIndex(_FakeTok(["<pad>", "<eos>", "one", " ", "एक", "ஒன்று"]), 6, stop_ids=[1], device="cpu")
    for pair in ("hi-en", "ta-en", "bho-en", "en-en"):
        m = FastPartMatcher(vidx, pair, template=(["one"], ("FREE", 2)))
        assert m.accept_string("one")
        is_closed, payload = m.allowed_tokens()
        assert not is_closed

    # 3. SpanFrontend.batch never crashes on empty / whitespace / emoji-only batches
    class _DummyTagger:
        def decode(self, word_lists, pairs, ids=None):
            assert word_lists, "should not be called with empty batch"
            return [{"labels": ["HI"] * len(w), "attrs": None, "attr_p": None, "conf": None} for w in word_lists]

    fe = SpanFrontend(_DummyTagger())
    assert fe.batch(["", "   ", "😊🎉"], ["hi-en", "ta-en", "hi-en"]) == ["", "", ""]
    out = fe.batch(["", "**₹2,500** hai", "   "], ["hi-en", "hi-en", "ta-en"])
    assert out[0] == "" and out[2] == "" and len(out[1].strip()) > 0

    # 4. choices.py handles trailing currency (me10₹), x multiplier (20 1-0-0 x 5 days), bho-en, and en-en
    from frontend.fallback.choices import Template, options
    o_money = options({"words": ["me10₹"], "start": 0, "end": 1, "pair": "hi-en", "tag": "MONEY", "reason": "parse"})
    assert isinstance(o_money, Template) and any("रुपये" in x for x in o_money.parts[1])
    o_dose = options({"words": ["20", "1-0-0", "x", "5", "days"], "start": 0, "end": 5, "pair": "ta-en", "tag": "MEASURE", "reason": "parse"})
    assert isinstance(o_dose, Template) and o_dose.parts[6] == ("free", 2, "optional")
    for p, surf in (("bho-en", "1-0-1"), ("en-en", "5000+HRA")):
        o_p = options({"words": [surf], "start": 0, "end": 1, "pair": p, "tag": "RANGE", "reason": "parse"})
        assert isinstance(o_p, Template) and len(o_p.parts) >= 3

