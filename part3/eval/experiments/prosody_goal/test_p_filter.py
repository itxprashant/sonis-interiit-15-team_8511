"""Track P quality filter (Amendment P3-1) on synthetic utterance rows.

    VIRTUAL_ENV=$PWD/.venv-omnivoice uv run --active --no-project --with pytest --with pyarrow python -m pytest eval/experiments/prosody_goal/test_p_filter.py -q
"""
import json

import numpy as np
import pytest

from eval.experiments.prosody_goal import p_filter as F


def utt(i="rasa_hi/a:0:0", corpus="rasa", lang="hi", split="train", **kw):
    row = {"id": i, "corpus": corpus, "lang": lang, "split": split, "seconds": 10.0, "detector_ok": True, "snr_db": 30.0, "articulation_rate": 5.0, "pitch_span_st": 6.0, "mms_cer": 0.1,
               "flags": {"noise_tags": [], "events": [], "fillers": 0, "repetitions": 0, "false_starts": 0, "unintelligible": 0, "pause_tags": 0, "braces": 0}}
    row.update(kw)
    return row


def test_each_threshold_is_applied_exactly():
    assert F.failures(utt()) == []
    assert F.failures(utt(snr_db=25.0)) == [] and F.failures(utt(snr_db=24.99)) == ["snr"] and F.failures(utt(snr_db=None)) == ["snr"]
    assert F.failures(utt(detector_ok=False)) == ["detector_ok"]
    assert F.failures(utt(articulation_rate=3.5)) == [] and F.failures(utt(articulation_rate=6.8)) == []
    assert F.failures(utt(articulation_rate=3.49)) == ["articulation_rate"] and F.failures(utt(articulation_rate=6.81)) == ["articulation_rate"]
    assert F.failures(utt(pitch_span_st=4.0)) == [] and F.failures(utt(pitch_span_st=3.99)) == ["pitch_span"] and F.failures(utt(pitch_span_st=None)) == ["pitch_span"]
    assert F.failures(utt(mms_cer=0.30)) == [] and F.failures(utt(mms_cer=0.31)) == ["mms_cer"] and F.failures(utt(mms_cer=None)) == ["mms_cer"]
    flags = lambda **k: dict(utt()["flags"], **k)
    for k, v in (("noise_tags", ["noise"]), ("events", ["laugh"]), ("fillers", 1), ("repetitions", 2), ("false_starts", 1), ("unintelligible", 1)):
        assert F.failures(utt(flags=flags(**{k: v}))) == ["flags"], k
    assert F.failures(utt(flags=flags(pause_tags=3, braces=2))) == []                                      # a pause tag or a brace is not a defect
    assert F.failures({"id": "x", "error": "aligner A: no symbol"}) == ["error"]
    assert F.failures(utt(snr_db=10.0, mms_cer=0.9)) == ["snr", "mms_cer"]


def test_selection_is_train_rasa_and_indictts_best_score_first_within_the_hours(tmp_path):
    rng = np.random.default_rng(4)
    rows = [utt(f"rasa_hi/s:0:{i}", snr_db=float(26 + rng.random() * 20), pitch_span_st=float(5 + rng.random() * 5), mms_cer=float(rng.random() * 0.25))
            for i in range(30)]
    rows += [utt("rasa_hi/dev:0:0", split="dev"), utt("rasa_hi/test:0:0", split="test"), utt("vaani_hi/v:0:0", corpus="vaani"),
             utt("indicvoices_hi/i:0:0", corpus="indicvoices"), utt("indictts_hi/t:0:0", corpus="indictts"), utt("rasa_hi/bad:0:0", snr_db=3.0),
             utt("rasa_ta/ta:0:0", lang="ta"), utt("rasa_ta/ta:0:1", lang="ta", pitch_span_st=1.0)]
    got = F.select([dict(r) for r in rows], hours=10 * 12 / 3600)                                         # 12 utterances of 10 s per language
    hi = [u for u in got["utts"] if u.startswith(("rasa_hi/s", "indictts_hi/t"))]
    assert len(hi) == 12 and all("/" in u for u in got["utts"])                                            # set-qualified, one per line
    assert not set(got["utts"]) & {"rasa_hi/dev:0:0", "rasa_hi/test:0:0", "vaani_hi/v:0:0", "indicvoices_hi/i:0:0", "rasa_hi/bad:0:0", "rasa_ta/ta:0:1"}
    assert "rasa_ta/ta:0:0" in got["utts"] and "indictts_hi/t:0:0" in got["utts"] or got["report"]["selected"]["hi"]["utterances"] == 12
    passing = [dict(r) for r in rows if r["id"].startswith("rasa_hi/s") or r["id"].startswith("indictts_hi/t")]
    z = F.score_all(passing)
    want = [r["id"] for _, r in sorted(zip(z, passing), key=lambda x: (-x[0], x[1]["id"]))][:12]
    assert sorted(hi) == sorted(want)                                                                      # the highest scores
    assert got["report"]["selected"]["hi"]["hours"] == pytest.approx(12 * 10 / 3600, abs=0.01)
    vaani = F.select([dict(r) for r in rows], hours=1.0, vaani=True)["utts"]
    assert "vaani_hi/v:0:0" in vaani and "vaani_hi/v:0:0" not in F.select([dict(r) for r in rows], hours=1.0)["utts"]


def test_score_is_z_snr_plus_z_pitch_minus_z_cer():
    rows = [utt(snr_db=s, pitch_span_st=p, mms_cer=c) for s, p, c in ((30, 5, 0.2), (40, 5, 0.2), (30, 9, 0.2), (30, 5, 0.0))]
    z = F.score_all(rows)
    assert z[1] > 0 and z[2] > 0 and z[3] > 0 and z[0] < 0
    assert z[1] == pytest.approx(F.zscores([30, 40, 30, 30])[1] + F.zscores([5, 5, 9, 5])[1] - F.zscores([0.2, 0.2, 0.2, 0.0])[1])
    assert F.score_all([utt()]) == [0.0]                                                                   # no spread: z = 0, not NaN


def test_the_report_gives_pass_rates_per_corpus_and_per_failed_criterion():
    rows = [utt("rasa_hi/a:0:0"), utt("rasa_hi/a:0:1", snr_db=1.0), utt("rasa_hi/a:0:2", snr_db=1.0, mms_cer=0.9), utt("indictts_hi/b:0:0", corpus="indictts"),
            {"id": "rasa_hi/e", "corpus": "rasa", "lang": "hi", "split": "train", "error": "audio"}]
    rep = F.select(rows)["report"]["corpora"]
    assert rep["rasa/hi"]["utterances"] == 4 and rep["rasa/hi"]["passed"] == 1 and rep["rasa/hi"]["pass_rate"] == 0.25
    assert rep["rasa/hi"]["failed_criterion"] == {"error": 1, "detector_ok": 0, "snr": 2, "flags": 0, "articulation_rate": 0, "pitch_span": 0, "mms_cer": 1}
    assert rep["indictts/hi"]["pass_rate"] == 1.0


def test_check_compares_top_and_bottom_third_with_a_bootstrap(tmp_path):
    good = [utt(f"c{i}", rating=80 + i) for i in range(12)]
    bad = [utt(f"c{100 + i}", rating=10 + i, snr_db=5.0) for i in range(12)]
    mid = [utt(f"c{200 + i}", rating=50 + i) for i in range(12)]
    got = F.pass_rate_gap(good + bad + mid, B=500)
    assert got["third"] == 12 and got["pass_rate_top"] == 1.0 and got["pass_rate_bottom"] == 0.0 and got["ok"] and got["lower"] > 0
    assert F.pass_rate_gap(good + bad + mid, B=500) == got                                                 # seed 4: deterministic
    flat = F.pass_rate_gap([utt(f"c{i}", rating=i) for i in range(30)], B=500)
    assert not flat["ok"] and flat["difference"] == 0.0                                                    # no difference: the filter is not shown to track ratings
    assert not F.pass_rate_gap(good[:4])["ok"]
    path = tmp_path / "rated.jsonl"
    path.write_text("".join(json.dumps(dict(r, clip=r["id"])) + "\n" for r in good + bad + mid))
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-m", "eval.experiments.prosody_goal.p_filter", "check", str(path), "--boot", "200"], capture_output=True, text=True,
                         cwd=str(__import__("pathlib").Path(__file__).resolve().parents[3]), check=False)
    assert "filter check: ok" in out.stdout, out.stderr


def test_select_cli_writes_the_utts_list_and_the_report(tmp_path):
    lab = tmp_path / "labels" / "rasa_hi"
    lab.mkdir(parents=True)
    rows = [utt(f"s:0:{i}", snr_db=30.0 + i) for i in range(5)]                                           # ids as p_align writes them: qualified on read
    (lab / "shard_0000.utterances.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-m", "eval.experiments.prosody_goal.p_filter", "select", "--labels", str(tmp_path / "labels"), "--out", str(tmp_path / "o")],
                         capture_output=True, text=True, cwd=str(__import__("pathlib").Path(__file__).resolve().parents[3]), check=False)
    assert out.returncode == 0, out.stderr
    ids = (tmp_path / "o/finetune_utts.txt").read_text().split()
    assert sorted(ids) == sorted(f"rasa_hi/s:0:{i}" for i in range(5)) and (tmp_path / "o/filter_report.json").exists()
