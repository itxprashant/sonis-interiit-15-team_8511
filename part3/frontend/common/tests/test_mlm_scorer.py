"""MaskedLMScorer (frontend/common/mlm_scorer.py) against copies of the loops it replaced, on a tiny random BERT: the transliteration
rerank's bidirectional PLL (budget batches, masked position gathered before the head) gives the same floats; the short-form ranker's
l2r PLL (chunks of 32, the whole [rows, length, vocab] logits) agrees to float tolerance (the head now runs on the masked rows only)."""
import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")

from frontend.common.mlm_scorer import MaskedLMScorer

WORDS = ["kal", "subah", "dr", "verma", "ke", "clinic", "jaana", "hai", "sec", "144", "lagu", "shehar", "mein", "doctor",
         "second", "section", "##s", "##a", "##n", "street", "saint", "500", "cr", "crore", "."]


@pytest.fixture(scope="module")
def scorer(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    (d / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tok = tr.BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)
    torch.manual_seed(4)
    cfg = tr.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                        max_position_embeddings=512)
    return MaskedLMScorer(tok, tr.BertForMaskedLM(cfg).eval())


# ------------------------------------------------------------------------------------------- the loops this module replaced
def old_xlit_pll(tok, mlm, items, budget=24000):
    """Transliterator._pll before 1 Dec (items already in word pieces)"""
    rows, owner = [], []
    for n, (left, c, right) in enumerate(items):
        base = [tok.cls_token_id] + left
        for q in range(len(c)):
            ids = (base + c[:q] + [tok.mask_token_id] + c[q + 1:] + right + [tok.sep_token_id])[:256]
            rows.append((ids, min(len(base) + q, 255), c[q])); owner.append(n)
    out = [0.0] * len(items)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))

    def run(ix):
        L = max(len(rows[i][0]) for i in ix)
        ids = torch.full((len(ix), L), tok.pad_token_id)
        att = torch.zeros((len(ix), L), dtype=torch.long)
        for r, i in enumerate(ix):
            ids[r, :len(rows[i][0])] = torch.tensor(rows[i][0]); att[r, :len(rows[i][0])] = 1
        with torch.no_grad():
            h = mlm.bert(input_ids=ids, attention_mask=att).last_hidden_state
            h = h[torch.arange(len(ix)), torch.tensor([rows[i][1] for i in ix])]
            lp = torch.log_softmax(mlm.cls(h).float(), -1)
        got = lp[torch.arange(len(ix)), torch.tensor([rows[i][2] for i in ix])].tolist()
        for r, i in enumerate(ix):
            out[owner[i]] += got[r]
    b = []
    for i in order:
        if b and (len(b) + 1) * len(rows[i][0]) > budget:
            run(b); b = []
        b.append(i)
    if b:
        run(b)
    return out


def old_sense_score(tok, model, items):
    """SenseRanker.score before 1 Dec"""
    mask = tok.mask_token_id
    seqs, owner = [], []
    for c, (text, cs, ce) in enumerate(items):
        enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=320)
        ids = enc["input_ids"]
        idx = [k for k, (a, b) in enumerate(enc["offset_mapping"]) if b > a and a < ce and b > cs]
        for t, k in enumerate(idx):
            x = list(ids)
            for kk in idx[t:]:
                x[kk] = mask
            seqs.append((x, k, ids[k])); owner.append(c)
    out = [0.0] * len(items)
    seen = set(owner)
    for s in range(0, len(seqs), 32):
        chunk = seqs[s: s + 32]
        n = max(len(x) for x, _, _ in chunk)
        ids = torch.full((len(chunk), n), tok.pad_token_id)
        att = torch.zeros((len(chunk), n), dtype=torch.long)
        for b, (x, _, _) in enumerate(chunk):
            ids[b, : len(x)] = torch.tensor(x); att[b, : len(x)] = 1
        with torch.inference_mode():
            lp = torch.log_softmax(model(input_ids=ids, attention_mask=att).logits.float(), -1)
        for b, (_, k, tgt) in enumerate(chunk):
            out[owner[s + b]] += float(lp[b, k, tgt])
    return [v if c in seen else float("-inf") for c, v in enumerate(out)]


# ------------------------------------------------------------------------------------------------------------------ tests
def _items(sc):
    p = sc.pieces
    ctx = ["kal", "subah", "dr", "verma", "ke", "clinic", "jaana", "hai"]
    items = []
    for j, cands in [(2, ["doctor", "dr", "sec"]), (5, ["clinic", "street saint", "crore"]), (7, ["hai", "mein"])]:
        left = [x for w in ctx[:j] for x in p(w)]
        right = [x for w in ctx[j + 1:] for x in p(w)]
        items += [(left, [x for w in c.split() for x in p(w)], right) for c in cands]
    return items


@pytest.mark.parametrize("budget", [24000, 40])                    # 40: many small batches, the length sort decides which rows meet
def test_bidirectional_matches_the_old_transliteration_loop(scorer, budget):
    items = _items(scorer)
    assert scorer.score_pieces(items, budget=budget) == old_xlit_pll(scorer.tok, scorer.model, items, budget)


def test_cut_at_max_len_keeps_the_last_position(scorer):
    long_left = scorer.pieces("subah") * 300
    items = [(long_left, scorer.pieces("doctor"), scorer.pieces("hai")), ([], scorer.pieces("dr"), [])]
    assert scorer.score_pieces(items) == old_xlit_pll(scorer.tok, scorer.model, items)


def test_pll_over_words_is_score_pieces(scorer):
    got = scorer.pll(["kal", "subah"], ["verma", "ke"], ["dr", "doctor", "street saint"])
    p = scorer.pieces
    want = old_xlit_pll(scorer.tok, scorer.model, [(p("kal") + p("subah"), [x for w in c.split() for x in p(w)], p("verma") + p("ke"))
                                                    for c in ["dr", "doctor", "street saint"]])
    assert got == want


def test_l2r_spans_match_the_old_sense_loop(scorer):
    base = "kal subah {} verma ke clinic jaana hai . sec 144 lagu hai shehar mein"
    items = []
    for w in ["dr", "doctor", "street saint", "crore", "sections"] * 9:          # > 32 rows: several chunks
        text = base.format(w)
        items.append((text, text.index(w), text.index(w) + len(w)))
    items.append(("kal subah", 20, 25))                                          # a span past the end: no subword, -inf
    got = scorer.score_spans(items, mode="l2r", max_len=320, chunk=32)
    want = old_sense_score(scorer.tok, scorer.model, items)
    assert got[-1] == want[-1] == float("-inf")
    assert got[:-1] == pytest.approx(want[:-1], abs=1e-5)


def test_modes_mask_differently(scorer):
    item = [([], scorer.pieces("street") + scorer.pieces("saint"), scorer.pieces("hai"))]
    assert scorer.score_pieces(item, mode="bidirectional") != scorer.score_pieces(item, mode="l2r")
    with pytest.raises(ValueError):
        scorer.score_pieces(item, mode="r2l")


def test_empty_input(scorer):
    assert scorer.score_pieces([]) == [] and scorer.score_spans([]) == []
