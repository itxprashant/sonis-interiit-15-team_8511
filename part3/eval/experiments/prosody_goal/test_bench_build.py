"""bench_build on synthetic audio: harmonic tones as words, a -50 dB noise floor as room tone."""
import json

import numpy as np
import pytest
import soundfile as sf

from eval.experiments.prosody_goal import bench_build as BB
from eval.experiments.prosody_goal.test_bench_ops import GAPS, SR, clip

NULLS = set(BB.NULLS)


def onset(x, after_s, win=0.005, thr=0.08):
    """First time >= ``after_s`` where the 5 ms RMS exceeds ``thr`` (a tone word starts)."""
    n = int(win * SR)
    start = int(after_s * SR)
    env = np.sqrt(np.convolve(x.astype(np.float64) ** 2, np.ones(n) / n, mode="same"))
    k = np.flatnonzero(env[start:] > thr)
    return (start + k[0]) / SR


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("bench")
    recs = []
    for i, speaker in enumerate(["spkA", "spkB"]):
        wav, words = clip(GAPS, seed=i)
        p = d / f"in{i}.wav"
        sf.write(p, wav, SR)
        recs.append({"clip_id": f"c{i}", "wav_path": str(p), "speaker": speaker, "lang": "hi", "stratum": "native", "words": words})
    (d / "clips.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    info = BB.build(d / "clips.jsonl", d / "out", log=lambda *_: None)
    rows = [json.loads(l) for l in (d / "out" / "bench.jsonl").read_text().splitlines()]
    return d, info, rows


def test_every_family_four_wavs_and_nulls(built):
    d, info, rows = built
    for cid in ("c0", "c1"):
        mine = [r for r in rows if r["clip_id"] == cid]
        for fam in ("D1", "D2", "D3", "D4", "D5", "D6", "C"):
            lv = sorted(r["dose_level"] for r in mine if r["family"] == fam)
            assert lv == [0, 1, 2, 3], (cid, fam, lv)
        assert {r["family"] for r in mine if r["family"].startswith("N_")} == NULLS
        assert sum(r["family"] == "clean" for r in mine) == 1
    assert info["skipped"] == 0
    for r in rows:
        x, sr = sf.read(d / "out" / r["wav"])
        assert sr == 24000 and x.ndim == 1
        assert r["split"] in ("fit", "test") and r["split"] == BB.split_of(r["speaker"])
        d0 = f"{r['clip_id']}__{r['family']}_d0"
        assert r["twin_of"] in (d0, f"{r['clip_id']}__clean", r["wav_id"])


def test_dose_values_and_twin_structure(built):
    _, _, rows = built
    by = {r["wav_id"]: r for r in rows}
    for fam, vals in BB.DOSES.items():
        for lvl in (1, 2, 3):
            r = by[f"c0__{fam}_d{lvl}"]
            assert r["dose_value"] == vals[lvl - 1]
            assert r["twin_of"] == f"c0__{fam}_d0" and r["site"] is not None or fam in ("D4", "D5")
    assert by["c0__D1_d0"]["dose_value"] == 0.0 and by["c0__D5_d0"]["dose_value"] == 1.0


def test_sites_on_the_right_boundaries(built):
    _, _, rows = built
    by = {r["wav_id"]: r for r in rows}
    assert by["c0__D1_d2"]["site"]["boundary"] == 4          # en -> hi, unmarked
    assert by["c0__D2_d2"]["site"]["boundary"] == 6          # inside group g1
    assert by["c0__D3_d2"]["site"]["boundary"] == 2          # the comma with a 400 ms gap
    assert by["c0__C_d2"]["site"]["boundary"] == 2


def test_insert_times_match_audio(built):
    d, _, rows = built
    by = {r["wav_id"]: r for r in rows}
    k = 5                                                   # a word after the D1 site (boundary 4)
    for lvl, ms in ((0, 0), (1, 150), (3, 600)):
        r = by[f"c0__D1_d{lvl}"]
        x, _ = sf.read(d / "out" / r["wav"])
        w = r["words"][k]
        assert abs(onset(x, w["start"] - 0.06) - w["start"]) < 0.012
    c = by["c0__clean"]
    assert by["c0__D1_d3"]["words"][k]["start"] - c["words"][k]["start"] == pytest.approx(0.6, abs=1e-3)
    assert by["c0__D1_d3"]["words"][3]["start"] == c["words"][3]["start"]          # before the site: unchanged


def test_cut_times_match_audio(built):
    d, _, rows = built
    by = {r["wav_id"]: r for r in rows}
    clean = by["c0__clean"]["words"]
    for lvl, res in ((0, 400), (1, 100), (3, 30)):
        r = by[f"c0__D3_d{lvl}"]
        x, _ = sf.read(d / "out" / r["wav"])
        w = r["words"][3]
        assert abs(onset(x, w["start"] - 0.02) - w["start"]) < 0.012
        assert w["start"] - clean[3]["start"] == pytest.approx(-(0.4 - res / 1000), abs=0.003)
        assert r["words"][2]["start"] == clean[2]["start"]


def test_rush_times_match_audio(built):
    d, _, rows = built
    by = {r["wav_id"]: r for r in rows}
    clean = by["c0__clean"]["words"]
    r = by["c0__D4_d3"]
    x, _ = sf.read(d / "out" / r["wav"])
    for k in (3, 4, 7):                                      # word 3 is the first after the first third; later ones are shifted only
        w = r["words"][k]
        assert abs(onset(x, w["start"] - 0.06) - w["start"]) < 0.02, k
    assert r["words"][1]["start"] < clean[1]["start"]
    assert r["words"][4]["start"] - clean[4]["start"] < -0.15
    assert by["c0__D4_d0"]["words"][4]["start"] == pytest.approx(clean[4]["start"], abs=1e-3)


def test_pitch_ops_leave_times_and_length(built):
    d, _, rows = built
    by = {r["wav_id"]: r for r in rows}
    for fam in ("D5", "D6"):
        r = by[f"c0__{fam}_d3"]
        assert r["words"] == by["c0__clean"]["words"]
        assert sf.info(d / "out" / r["wav"]).frames == sf.info(d / "out" / by["c0__clean"]["wav"]).frames
    assert by["c0__N_stretch3"]["words"][-1]["end"] == pytest.approx(by["c0__clean"]["words"][-1]["end"] / 1.03, abs=2e-3)


def test_resumable_and_deterministic(built):
    d, info, rows = built
    again = BB.build(d / "clips.jsonl", d / "out", log=lambda *_: None)
    assert again["built"] == 0 and again["resumed"] == 2 and again["rows"] == info["rows"]
    rows2 = [json.loads(l) for l in (d / "out" / "bench.jsonl").read_text().splitlines()]
    assert rows2 == rows
    BB.build(d / "clips.jsonl", d / "out2", log=lambda *_: None, families=("D1", "D3"))
    other = {r["wav_id"]: r for r in (json.loads(l) for l in (d / "out2" / "bench.jsonl").read_text().splitlines())}
    a, b = sf.read(d / "out" / "wav" / "c0__D1_d2.wav")[0], sf.read(d / "out2" / "wav" / "c0__D1_d2.wav")[0]
    assert np.array_equal(a, b) and other["c0__D1_d2"]["site"] == next(r for r in rows if r["wav_id"] == "c0__D1_d2")["site"]


def test_no_eligible_site_gives_no_rows(tmp_path):
    wav, words = clip(GAPS)
    for w in words:
        w["lang"], w["group"], w["mark_after"] = "hi", None, "none"
    sf.write(tmp_path / "a.wav", wav, SR)
    rec = {"clip_id": "x", "wav_path": str(tmp_path / "a.wav"), "speaker": "s", "lang": "hi", "stratum": "tts", "words": words}
    (tmp_path / "c.jsonl").write_text(json.dumps(rec))
    BB.build(tmp_path / "c.jsonl", tmp_path / "o", log=lambda *_: None, families=("D1", "D2", "D3", "D6", "C", "D4"))
    fams = {json.loads(l)["family"] for l in (tmp_path / "o" / "bench.jsonl").read_text().splitlines()}
    assert fams == {"clean", "D4"}


def test_split_by_speaker_one_third():
    s = [BB.split_of(f"spk{i}") for i in range(600)]
    assert 0.28 < s.count("fit") / 600 < 0.39 and BB.split_of("spk1") == BB.split_of("spk1")


def test_from_natural():
    u = {"id": "u1", "corpus": "rasa", "lang": "hi", "speaker": "s9", "words": ["a", "b", "c"], "langs": ["hi", "en", "en"], "times_a": [[0.1, 0.3], [0.4, 0.6], [0.7, 0.9]],
             "confidence_a": [0.9, 0.9, 0.01], "silences": [[0.0, 0.1]]}
    bs = [{"utt": "u1", "index": 0, "strength": "minor", "in_group": False}, {"utt": "u1", "index": 1, "strength": "none", "in_group": True}]
    (c,) = BB.from_natural([u, dict(u, id="u2", error="x")], bs, {"u1": "/a.wav"})
    assert c["clip_id"] == "rasa:u1" and c["stratum"] == "native" and c["split"] == BB.split_of("s9")
    assert [w["mark_after"] for w in c["words"]] == ["minor", "none", "none"]
    assert c["words"][1]["group"] == c["words"][2]["group"] is not None and c["words"][0]["group"] is None
    assert [w["sure"] for w in c["words"]] == [True, True, False]


def test_nulls_subset_and_parallel_parts(built, tmp_path):
    d, _info, _rows = built
    nulls = ("N_gain_p1", "N_gain_m1", "N_stretch3")
    for i in range(2):
        r = BB.build(d / "clips.jsonl", tmp_path / "o", log=lambda *_: None, families=("D1", "D4", "N"), nulls=nulls, part=(i, 2))
        assert r["built"] == 1 and "rows" not in r                              # a part writes shards only
    assert not (tmp_path / "o" / "bench.jsonl").exists()
    final = BB.build(d / "clips.jsonl", tmp_path / "o", log=lambda *_: None, families=("D1", "D4", "N"), nulls=nulls)
    assert final["built"] == 0 and final["resumed"] == 2
    fams = {json.loads(l)["family"] for l in (tmp_path / "o" / "bench.jsonl").read_text().splitlines()}
    assert fams == {"clean", "D1", "D4", *nulls}
