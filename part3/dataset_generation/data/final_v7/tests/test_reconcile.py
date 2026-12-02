import collections

from dataset_generation.data.final_v7 import reconcile as R


def row(spans, langs=None, tokens=None, **kw):
    tokens = tokens or ["score", "2-1", "raha", "seat", "23A", "par"]
    tags = ["PLAIN"] * len(tokens)
    for s in spans:
        for k in range(s["i"], s["j"]): tags[k] = s["leaf"]
    return dict(id="x", pair="hi-en", tokens=tokens, tags=tags, langs=langs or ["en", "en", "hi", "en", "en", "hi"],
                spans=spans, source="cucom_user", file="attrs_v5train_0", status="ok", **kw)


def sp(i, j, leaf, v): return {"i": i, "j": j, "leaf": leaf, "s": f"{leaf}.{v}"}


def run(stored, g, q, retag=True):
    cnt, va = collections.Counter(), collections.defaultdict(collections.Counter)
    return R.reconcile_row(stored, {"gemma": g, "qwen": q}, retag, cnt, va), cnt, va


def test_majority_span_set_and_value_vote():
    st = row([sp(1, 2, "SCORE", "default|versus")])
    g = row([sp(1, 2, "SCORE", "versus"), sp(4, 5, "ID", "as_number")])
    q = row([sp(1, 2, "SCORE", "versus"), sp(4, 5, "ID", "as_number")])
    (out, why), _cnt, va = run(st, g, q)
    assert why == "kept" and out["recon"]["winners"] == ["gemma", "qwen"]
    assert [s["s"] for s in out["spans"]] == ["SCORE.versus", "ID.as_number"]
    assert out["tags"][4] == "ID" and va["SCORE"][True] == 1


def test_no_majority_drops():
    st = row([sp(1, 2, "SCORE", "default")])
    g = row([sp(1, 2, "CARDINAL", "default")])
    q = row([sp(4, 5, "ID", "default")])
    (out, why), _, _ = run(st, g, q)
    assert out is None and why == "no_majority"


def test_value_disagreement_is_partial():
    t = ["score", "2:1", "raha", "seat", "23A", "par"]
    st = row([sp(1, 2, "SCORE", "by")], tokens=t)
    g = row([sp(1, 2, "SCORE", "versus")], tokens=t)
    q = row([sp(1, 2, "SCORE", "default")], tokens=t)
    (out, _), cnt, _ = run(st, g, q)
    assert out["spans"][0]["s"] == "SCORE.default|versus|by" and cnt["value_partial"] == 1


def test_one_model_backing_drops_row_and_failed_model_ignored():
    st = row([sp(1, 2, "SCORE", "default|versus")])
    g = row([sp(1, 2, "SCORE", "versus")])
    (out, why), _, _ = run(st, g, {"status": "error", "spans": None})
    assert out is None and why == "models_not_both"            # audit1k (28 Nov): rows one model backed erred 38-50%


def test_one_model_against_stored_drops_read_row():
    st = row([sp(1, 2, "SCORE", "default")])
    g = row([sp(1, 2, "CARDINAL", "default")])
    (out, why), _, _ = run(st, g, None)
    assert out is None and why == "no_majority"


def test_value_row_keeps_stored_spans():
    st = row([sp(1, 2, "SCORE", "*")])
    g = row([sp(1, 2, "SCORE", "versus")])
    q = row([sp(1, 2, "SCORE", "versus")])
    (out, _why), _, _ = run(st, g, q, retag=False)
    assert out["spans"][0]["s"] == "SCORE.versus" and out["langs"] == st["langs"]


def test_plain_lang_majority_of_models_wins():
    st = row([], langs=["en", "en", "hi", "en", "en", "hi"])
    g = row([], langs=["hi", "en", "hi", "en", "en", "hi"])
    q = row([], langs=["hi", "en", "hi", "en", "en", "hi"])
    (out, _), _, _ = run(st, g, q)
    assert out["langs"][0] == "hi"


def test_id_cap_drops_only_synthetic():
    def r(i, src, n): return {"id": f"r{i}", "source": src, "spans": [{"i": k, "j": k + 1, "leaf": "ID"} for k in range(n)]}
    train = [r(i, "gemma_v5_synth", 2) for i in range(10)] + [r(100 + i, "cucom_user", 3) for i in range(5)]
    cnt = collections.Counter()
    kept, drop = R.cap_ids(train, 7, cnt)
    assert cnt["synth_id_spans_after"] <= 7 and len(drop) == 7
    assert sum(x["source"] == "cucom_user" for x in kept) == 5
    assert R.cap_ids(train, 7, collections.Counter())[1] == drop          # seeded


def test_mined_row_needs_both_models():
    st = row([]); st["spans"] = None; del st["tags"]; del st["langs"]
    g = row([sp(1, 2, "SCORE", "versus")]); q = row([sp(1, 2, "SCORE", "versus")])
    (out, why), _, _ = run(st, g, q)
    assert why == "kept" and out["spans"][0]["s"] == "SCORE.versus" and out["recon"]["winners"] == ["gemma", "qwen"]
    (out, why), _, _ = run(st, g, row([sp(1, 2, "CARDINAL", "default")]))
    assert out is None and why == "models_disagree"
    (out, why), _, _ = run(st, g, None)
    assert out is None and why == "no_model_read"


def test_mined_lang_tie_uses_script_then_gemma():
    t = ["रुपये", "2-1", "raha", "seat", "23A", "par"]
    st = {"id": "m", "pair": "hi-en", "tokens": t, "spans": None, "source": "hiner_v7mine", "split": "train"}
    g = row([], tokens=t, langs=["en", "en", "en", "en", "en", "hi"]); q = row([], tokens=t, langs=["hi", "en", "hi", "en", "en", "hi"])
    (out, _), cnt, _ = run(st, g, q)
    assert out["langs"][0] == "hi" and out["langs"][2] == "en" and cnt["mine_lang_tie"] == 2


def gen_row(plan, **kw):
    r = row([], **kw); r.pop("spans"); r.pop("tags"); r.pop("langs"); r.pop("status")
    return dict(r, source="v7gen", split="train", plan=plan)


def test_gen_row_plan_value_is_the_stored_vote():
    st = gen_row([{"i": 1, "j": 2, "leaf": "SCORE", "value": "versus", "lang": None, "cell": "SCORE.versus"}])
    g = row([sp(1, 2, "SCORE", "versus")]); q = row([sp(1, 2, "SCORE", "default")])
    (out, why), cnt, _ = run(st, g, q)
    assert why == "kept" and out["spans"][0]["s"] == "SCORE.versus" and cnt["value_agree"] == 1


def test_gen_row_plan_leaf_or_lang_mismatch_drops():
    st = gen_row([{"i": 1, "j": 2, "leaf": "SCORE", "value": "versus", "lang": None, "cell": "x"}])
    g = row([sp(1, 2, "RANGE", "default")]); q = row([sp(1, 2, "RANGE", "default")])
    assert run(st, g, q)[0] == (None, "plan_disagree")
    st = gen_row([{"i": 4, "j": 5, "leaf": "ID", "value": "as_number", "lang": "hi", "cell": "x"}])
    g = row([sp(3, 5, "ID", "as_number")]); q = row([sp(3, 5, "ID", "as_number")])
    assert run(st, g, q)[0] == (None, "plan_lang")                       # span lang en (row langs), plan says hi
    st["plan"][0]["lang"] = "en"
    (out, why), _, _ = run(st, g, q)
    assert why == "kept" and out["spans"][0]["s"] == "ID.as_number"        # slot inside a wider agreed span


def test_labels_of_merges_shards(tmp_path):
    import json

    from dataset_generation.data.final_v7.reconcile import labels_of
    w = lambda n, rows: (tmp_path / n).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    w("read.qwen.jsonl", [{"id": "a", "v": 0}])
    w("read.qwen.s0of2.jsonl", [{"id": "a", "v": 1}, {"id": "b", "v": 1}])
    w("read.qwen.s1of2.jsonl", [{"id": "c", "v": 2}])
    got = labels_of(tmp_path, "read", "qwen")
    assert {k: r["v"] for k, r in got.items()} == {"a": 0, "b": 1, "c": 2}
    assert labels_of(tmp_path, "value", "qwen") == {}
