import pytest
"""FAKE run (rules-only tagger, no models) of two workers over the same tree: rows, identity, and the summary's shape."""
import json

import numpy as np

from eval.experiments.frontend_speed import compare, measure
from shared.paths import ROOT


def test_fake_run_two_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE", "1")
    measure.main(["--tree", f"before={ROOT}", "--tree", f"after={ROOT}", "--out", str(tmp_path), "--limit", "6", "--warmup", "2",
                  "--batch", "4"])
    rows = [json.loads(x) for x in (tmp_path / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6 and {r["first"] for r in rows} == {"before", "after"}
    for r in rows:
        assert r["before"]["out"] == r["after"]["out"] and r["before"]["ms"] > 0 and not r["before"]["error"]
    batch = json.loads((tmp_path / "batch.json").read_text(encoding="utf-8"))
    assert batch["batch_outputs_equal"] and batch["before"]["differ_from_single"] == 0
    s = compare.summarise(tmp_path, n_boot=200)
    assert s["outputs"]["differ"] == 0 and s["timing"]["all"]["n"] == 6
    assert {"a_mean", "b_p99", "diff_p90", "ratio_mean", "median_paired_diff"} <= set(s["timing"]["all"])

    # a run whose batch step failed, again with --reuse-single: the rows stay, a reply that raised is left out of the batches
    rows[2]["after"]["error"] = "KeyError: 'ml'"
    kept = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    (tmp_path / "rows.jsonl").write_text(kept, encoding="utf-8")
    measure.main(["--tree", f"before={ROOT}", "--tree", f"after={ROOT}", "--out", str(tmp_path), "--limit", "6", "--warmup", "2",
                  "--batch", "4", "--reuse-single"])
    assert (tmp_path / "rows.jsonl").read_text(encoding="utf-8") == kept
    batch = json.loads((tmp_path / "batch.json").read_text(encoding="utf-8"))
    assert batch["skipped_single_errors"] == [rows[2]["id"]] and batch["after"]["replies"] == 5 and rows[2]["id"] not in batch["after"]["outs"]
    assert json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))["reuse_single"] is True


def test_boot_ci_covers_a_known_shift():
    rng = np.random.default_rng(4)
    b = rng.gamma(2.0, 50.0, size=2000)
    t = compare.boot(b + 10.0, b, n_boot=500)
    assert t["diff_mean"]["lo"] <= 10.0 <= t["diff_mean"]["hi"] and abs(t["median_paired_diff"]["est"] - 10.0) < 1e-9



def test_batched_heads_candidate_and_raw_counter_on_cpu():
    """the candidate picks the same leaves and values as the shipped per-span heads; its probabilities may differ in the last
    bits (a matmul over more rows rounds differently), which the raw counter reports"""
    torch = pytest.importorskip("torch")
    from torch import nn

    from eval.experiments.frontend_speed.tag_check import batched_heads, raw_counter
    from shared import tags_v7 as T
    from tagger.v7 import span_heads
    torch.manual_seed(4)
    net = nn.Module()
    net.leaf = nn.ModuleDict({p: nn.Linear(16, len(T.FAMILY_LEAVES[p])) for p in T.PARENTS if len(T.FAMILY_LEAVES[p]) > 1})
    net.sub = nn.ModuleDict({l: nn.Linear(16, len(T.SUBHEADS[l][1])) for l in T.SUBHEADS})
    g = torch.Generator().manual_seed(4)
    fams = [T.PARENTS[i] for i in torch.randint(len(T.PARENTS), (300,), generator=g).tolist()]
    V = torch.randn(len(fams), 16, generator=g) * 3

    def legal(s, leaf):                                              # drop one value on odd spans: the mask must follow the span
        vals = T.SUBHEADS[leaf][1]
        return set(vals) - ({vals[1]} if s % 2 else set())
    heads, raw = raw_counter(span_heads)
    with torch.no_grad():
        want, got = span_heads(net, V, fams, legal), batched_heads(net, V, fams, legal)
        assert heads(net, V, fams, legal) == want and batched_heads(net, V[:0], [], legal) == ([], [])
    assert got[0] == want[0] and len(set(want[0])) > 5 and len(want[1]) > 20
    assert [k for k, _ in got[1]] == [k for k, _ in want[1]] and max(abs(a[1] - b[1]) for a, b in zip(got[1], want[1])) < 1e-6
    assert raw["spans"] == 300 and raw["values"] == len(want[1]) and raw["leaves_differ"] == raw["value_index_differ"] == 0
    assert raw["p_max_abs"] < 1e-6


def test_repeated_ids_get_a_suffix(tmp_path):
    f = tmp_path / "mine.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [{"id": "a", "pair": "hi-en", "text": "x"}, {"id": "a", "pair": "hi-en", "tokens": ["y"]},
                                                   {"id": "b", "pair": "bn-en", "text": "z"}]), encoding="utf-8")
    got = [r for r in measure.replies([str(f)]) if r["source"] == "mine"]
    assert [(r["id"], r["text"]) for r in got] == [("mine:a", "x"), ("mine:a#2", "y")]
    ids = [r["id"] for r in measure.replies()]
    assert len(ids) == len(set(ids))
