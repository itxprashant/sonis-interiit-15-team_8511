"""E4 judges: pairwise aggregation, the value convention against bench_score, subset determinism, row format (CPU only)."""
import functools
import json
import operator
import random

import numpy as np
import pytest

from eval.experiments.prosody_goal import bench_score as S
from eval.experiments.prosody_goal import e4_judges as E

FAMS = ("D1", "D2", "D3", "D4", "D5", "D6", "C")


def bench(n_clips=40, seed=0):
    rng = random.Random(seed)
    rows = []
    for k in range(n_clips):
        lang, stratum = [("hi", "native"), ("hi", "tts"), ("ta", "native"), ("ta", "tts")][k % 4]
        cid = f"clip{k:03d}"
        base = {"clip_id": cid, "lang": lang, "stratum": stratum, "split": "test", "speaker": "s", "words": [{"word": "a"}], "dose_value": None,
                    "site": None, "record": None}
        clean = f"{cid}__clean"
        rows.append(dict(base, wav_id=clean, twin_of=clean, family="clean", dose_level=0, wav=f"wav/{clean}.wav"))
        for fam in FAMS:
            if rng.random() < 0.1 and fam == "D3":
                continue                                                       # a clip with no D3 site
            for lvl in range(4):
                wid = f"{cid}__{fam}_d{lvl}"
                rows.append(dict(base, wav_id=wid, twin_of=f"{cid}__{fam}_d0", family=fam, dose_level=lvl, wav=f"wav/{wid}.wav"))
        for nul in E.NULLS:
            wid = f"{cid}__{nul}"
            rows.append(dict(base, wav_id=wid, twin_of=clean, family=nul, dose_level=1, wav=f"wav/{wid}.wav"))
        rows.append(dict(base, wav_id=f"{cid}__fitrow", twin_of=f"{cid}__fitrow", family="D1", dose_level=0, split="fit", wav="wav/x.wav"))
    return rows


def test_twin_pref_needs_both_orders_to_agree():
    assert E.twin_pref("B", "A") == 1.0                    # A=twin,B=damaged: "B unnatural"; A=damaged,B=twin: "A unnatural"
    assert E.twin_pref("A", "B") == 0.0                    # the twin judged unnatural in both orders
    assert E.twin_pref("B", "B") == 0.5                    # position bias: orders disagree
    assert E.twin_pref("A", "A") == 0.5
    assert E.twin_pref("?", "A") == 0.5 and E.twin_pref("B", "?") == 0.5


def test_answer_from_logits():
    assert E.answer_from_logits(2.0, 1.0) == "A" and E.answer_from_logits(1.0, 2.0) == "B" and E.answer_from_logits(1.0, 1.0) == "?"


def test_pairwise_rows_give_share_of_twin_preferred_under_bench_score():
    # 10 pairs: 6 twin preferred, 2 ties, 2 damaged preferred -> AUC (6 + 1) / 10 = 0.7
    outcomes = [("B", "A")] * 6 + [("B", "B")] * 2 + [("A", "B")] * 2
    ledger = [{"twin": f"t{i}", "damaged": f"d{i}", "ab": a, "ba": b} for i, (a, b) in enumerate(outcomes)]
    vals = {r["wav_id"]: r["value"] for r in E.pair_metric_rows(ledger, "llm_pairwise_qwen")}
    twin = [vals[f"t{i}"] for i in range(10)]
    dosed = [vals[f"d{i}"] for i in range(10)]
    assert S.paired_auc(twin, dosed, "higher") == pytest.approx(0.7)
    assert set(twin) == {0.5} and set(dosed) == {0.0, 0.5, 1.0}


def test_shared_twin_gets_one_reference_row():
    ledger = [{"twin": "t", "damaged": f"d{i}", "ab": "B", "ba": "A"} for i in range(3)]
    rows = E.pair_metric_rows(ledger, "m")
    assert [r["wav_id"] for r in rows].count("t") == 1 and len(rows) == 4


def test_metric_rows_format_and_directions_declared():
    r = E.fmt_row("w", "utmosv2", np.float32(3.25))
    assert set(r) == {"wav_id", "metric", "value"} and isinstance(r["value"], float)
    assert E.fmt_row("w", "m", float("nan"))["value"] is None and E.fmt_row("w", "m", None)["value"] is None
    line = E.dumps(E.fmt_row("é", "m", 1.0))
    assert "é" in line and json.loads(line) == {"metric": "m", "value": 1.0, "wav_id": "é"}
    d = S.read_directions()
    assert set(E.JUDGE_METRIC.values()) <= set(d)


def test_select_cells_complete_and_capped():
    rows = bench()
    sel, cells = E.select(rows, FAMS + ("N",), 5, 4)
    for (fam, lang, st), cids in cells.items():
        assert len(cids) <= (4 if fam in E.NULLS else 5) or fam == "C"
    ids = {r["wav_id"] for r in sel}
    assert all(r["split"] == "test" for r in sel)
    for (fam, lang, st), cids in cells.items():
        for c in cids:
            if fam in E.DAMAGE:
                assert all(f"{c}__{fam}_d{k}" in ids for k in range(4))        # complete doses, C included for D1/D2 clips
            else:
                assert f"{c}__{fam}" in ids and f"{c}__clean" in ids


def test_select_deterministic_and_order_independent():
    rows = bench()
    a, ca = E.select(rows, FAMS + ("N",), 5, 4)
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    b, cb = E.select(shuffled, FAMS + ("N",), 5, 4)
    assert [r["wav_id"] for r in a] == [r["wav_id"] for r in b] and ca == cb
    c, _ = E.select(rows, FAMS + ("N",), 8, 4)
    assert {r["wav_id"] for r in a} <= {r["wav_id"] for r in c}               # a larger N only adds clips


def test_select_small_n_per_cell():
    rows = bench(80)
    sel, cells = E.select(rows, ("D1", "D3"), 7, 0)
    for v in cells.values():
        assert len(v) == 7
    assert not any(r["family"] in E.NULLS for r in sel)


def test_pairs_and_shards():
    rows = bench()
    sel, _ = E.select(rows, E.PAUSE + ("N",), 5, 3)
    pairs = E.pairs_of(sel)
    ids = {r["wav_id"] for r in sel}
    assert pairs and all(t in ids and d in ids for t, d in pairs)
    assert not any(t == d for t, d in pairs)
    parts = [E.shard(pairs, f"{i}/3") for i in range(3)]
    assert sorted(functools.reduce(operator.iadd, parts, [])) == sorted(pairs) and len({tuple(p) for p in functools.reduce(operator.iadd, parts, [])}) == len(pairs)
    assert E.shard(pairs, "") == pairs


def test_plan_runs_and_wavlm_fit_uses_fit_split():
    rows = bench(60)
    text, total = E.plan(rows)
    assert "total" in text and total > 0
    fit = E.select_for.__globals__["select_fit"](rows)
    assert fit == [] or all(r["split"] == "fit" and r["dose_level"] in (0, 1, 3) for r in fit)


def test_wavlm_head_dose_two_unseen_and_scores():
    rng = np.random.default_rng(0)
    sel, feats = {}, {}
    for k in range(30):
        for fam in ("D1", "C"):
            for lvl in range(4):
                for split in ("fit", "test"):
                    wid = f"{split}{k}_{fam}_{lvl}"
                    sel[wid] = {"wav_id": wid, "family": fam, "dose_level": lvl, "split": split}
                    feats[wid] = rng.normal(size=8) + (2.0 * (lvl > 0) if fam == "D1" else 0.0)
    out = E.fit_and_score(feats, sel)
    mid = [out[f"test{k}_D1_2"] for k in range(30)]
    zero = [out[f"test{k}_D1_0"] for k in range(30)]
    assert np.mean(mid) > np.mean(zero) + 0.3                                    # dose 2 never seen in fit, still scored as defective
    assert all(0 <= v <= 1 for v in out.values())


def test_run_refuses_off_cluster(monkeypatch, tmp_path):
    monkeypatch.delenv("JOB_ID", raising=False)
    monkeypatch.delenv("E4_ALLOW_LOCAL", raising=False)
    (tmp_path / "bench.jsonl").write_text("")
    monkeypatch.setattr("sys.argv", ["e4", "run", "--judge", "utmosv2", "--bench", str(tmp_path), "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit):
        E.main()


def test_morph_ops_wrap_member_d_if_present():
    import os
    from pathlib import Path

    from eval.experiments.prosody_goal import morph_ops as M
    from eval.experiments.prosody_goal.test_bench_ops import clip
    path = Path(os.environ.get("MORPH_PY", Path(M.__file__).resolve().parents[3] / "third_party/member_d_morph/morph.py"))
    if not path.exists():
        pytest.skip("member_d morph.py not pulled")
    wav, words = clip([0.15] * 7)[:2]
    words = [dict(w, word=f"word{i}") for i, w in enumerate(words)]
    r = M.apply("skip", wav.astype(np.float32), 24000, words, "c1")
    assert r is not None and len(r[0]) < len(wav) and M.size("skip", r[1]) > 0
    assert M.apply("skip", wav.astype(np.float32), 24000, words, "c1")[1] == r[1]          # deterministic per clip id


def test_margin_cancels_position_bias_and_shares(tmp_path):
    b = 0.9                                                                   # always prefers slot B: +b in m_ab, -b in m_ba
    led = [{"twin": "t", "damaged": "d1", "ab": "B", "ba": "B", "margin_ab": b + 0.3, "margin_ba": -b + 0.3},
           {"twin": "t", "damaged": "d2", "ab": "B", "ba": "B", "margin_ab": b, "margin_ba": -b}]
    v = {r["wav_id"]: r["value"] for r in E.margin_rows(led, "m")}
    assert v["d1"] == pytest.approx(-0.3) and v["d2"] == pytest.approx(0.0) and v["t"] == 0.0
    assert E.answer_shares(led) == {"ab": {"A": 0.0, "B": 1.0, "?": 0.0}, "ba": {"A": 0.0, "B": 1.0, "?": 0.0}}


def test_drop_missing(tmp_path):
    (tmp_path / "wav").mkdir()
    (tmp_path / "wav" / "a.wav").write_bytes(b"x")
    msgs = []
    got = E.drop_missing([{"wav_id": "a", "wav": "wav/a.wav"}, {"wav_id": "b", "wav": "wav/b.wav"}], tmp_path, msgs.append)
    assert [r["wav_id"] for r in got] == ["a"] and msgs and "missing" in msgs[0]


def test_prepare_clips_selects_and_rewrites_paths():
    clips = [{"clip_id": f"c{i:03d}", "lang": "hi", "stratum": "tts" if i % 2 else "native", "split": "test" if i % 3 else "fit",
                  "wav_path": ("outputs/prosody_research/runs/r/out/wav/x%d.wav" if i % 2 else "outputs/prosody_goal/p_align/bench/wav/x%d.wav") % i}
             for i in range(120)]
    a = E.prepare_clips(clips, n_test=10, n_fit=4)
    b = E.prepare_clips(clips[::-1], n_test=10, n_fit=4)
    assert a == b and len(a) == 2 * (10 + 4)
    assert all(c["wav_path"].startswith(E.CLUSTER_W) for c in a) and not any(c["wav_path"].startswith("outputs") for c in a)
    assert any("/member_c_part3_prosody/runs/r/out/wav/" in c["wav_path"] for c in a)
    assert {c["clip_id"] for c in E.prepare_clips(clips, 10, 4)} <= {c["clip_id"] for c in E.prepare_clips(clips, 20, 8)}
