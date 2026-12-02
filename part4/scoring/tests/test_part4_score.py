"""part4_score on a hand-built labelled set whose answers are known, checked against scipy."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from scoring import part4_score as P


def build_set(folder, n_texts=10, systems=("s1", "s2", "s3", "s4"), lang="Hindi", seed=0, n_pairs_mp=20):
    """n_texts x systems clips with two raters on all three criteria and heard words on minimal pairs."""
    rng = np.random.default_rng(seed)
    (folder / "inputs").mkdir(parents=True)
    (folder / "answers").mkdir()
    man, meta, rat, hw = [], [], [], []
    k = 0
    for t in range(n_texts):
        for s_i, s in enumerate(systems):
            cid = f"c{k:03d}"
            mp = k < n_pairs_mp
            man.append([cid, f"audio/{cid}.wav", lang, "मुझे एक फल दो", "refs/spk.wav",
                        "फल" if mp else "", "पल" if mp else ""])
            meta.append([cid, s, f"T{t}"])
            for crit in P.CRITERIA:
                base = 1 + s_i + rng.integers(0, 2)                  # systems differ, some noise
                r1 = int(min(5, base))
                r2 = int(min(5, max(1, r1 + rng.integers(-1, 2))))
                rat += [[cid, crit, "A", r1], [cid, crit, "B", r2]]
            if mp:
                w1 = "फल" if k % 4 else "पल"
                w2 = w1 if k % 5 else "unclear"                       # every 5th clip: listeners disagree
                hw += [[cid, "A", w1], [cid, "B", w2]]
            k += 1
    pd.DataFrame(man, columns=["clip_id", "audio_path", "language", "text", "reference_audio_path",
                               "target_word", "contrast"]).to_csv(folder / "inputs/manifest.csv", index=False)
    pd.DataFrame(meta, columns=["clip_id", "system_id", "text_id"]).to_csv(folder / "answers/clip_metadata.csv", index=False)
    pd.DataFrame(rat, columns=["clip_id", "criterion", "rater_id", "rating"]).to_csv(folder / "answers/ratings.csv", index=False)
    pd.DataFrame(hw, columns=["clip_id", "rater_id", "heard_word"]).to_csv(folder / "answers/heard_words.csv", index=False)
    return folder


def write_scores(folder, path, how="mean", wrong_words=0, drop=None):
    rat = pd.read_csv(folder / "answers/ratings.csv")
    man = pd.read_csv(folder / "inputs/manifest.csv", dtype=str, keep_default_na=False)
    hw = pd.read_csv(folder / "answers/heard_words.csv", dtype=str)
    mean = rat.groupby(["clip_id", "criterion"]).rating.mean()
    rows, wrong = [], 0
    for c in man.clip_id:
        for crit in P.CRITERIA:
            s = mean[(c, crit)] if how == "mean" else 3.0
            pw = ""
            if crit == "pronunciation" and man.set_index("clip_id").target_word[c]:
                pw = hw[hw.clip_id == c].heard_word.iloc[0]
                if wrong < wrong_words and len(set(hw[hw.clip_id == c].heard_word)) == 1:
                    pw = "पल" if pw != "पल" else "फल"; wrong += 1
            if drop == (c, crit):
                continue
            rows.append([c, crit, s, pw])
    pd.DataFrame(rows, columns=["clip_id", "criterion", "score", "predicted_word"]).to_csv(path, index=False)
    return path


def expected_agreement(folder):
    """Independent recomputation with scipy, following the PS text literally."""
    rat = pd.read_csv(folder / "answers/ratings.csv")
    corrs, refs = [], []
    for crit in P.CRITERIA:
        w = rat[rat.criterion == crit].pivot(index="clip_id", columns="rater_id", values="rating")
        w = w[(w.A - w.B).abs() <= 1]
        corrs.append(spearmanr(w.mean(axis=1), w.mean(axis=1))[0])
        refs.append(spearmanr(w.A, w.B)[0])
    return np.mean(corrs), np.mean(refs)


def test_perfect_scores_and_word_id(tmp_path):
    s = build_set(tmp_path / "set")
    sc = write_scores(s, tmp_path / "sys.csv", wrong_words=3)
    P.main(["--seed", "123", "--set", f"T1={s}", "--scores", f"sys={sc}", "--out", str(tmp_path / "out")])
    res = json.loads((tmp_path / "out/part4_results.json").read_text())["scores"]["sys"]
    corr, ref = expected_agreement(s)
    v = res["values"]
    assert v["agreement_corr"] == pytest.approx(corr) and v["agreement_ref"] == pytest.approx(ref)
    assert v["agreement_points"] == pytest.approx(3 * min(corr / ref, 1))
    # word ID: 20 minimal-pair clips, every 5th has listeners disagreeing -> 16 agreed items, 3 wrong
    assert v["word_id"] == pytest.approx(13 / 16)
    assert v["pairwise"] == pytest.approx(1.0)                       # score = mean rating orders every pair
    lo, hi = res["ci"]["word_id"]
    assert lo <= v["word_id"] <= hi


def test_constant_scores_give_zero(tmp_path):
    s = build_set(tmp_path / "set")
    sc = write_scores(s, tmp_path / "const.csv", how="const")
    P.main(["--seed", "1", "--set", f"T1={s}", "--scores", f"c={sc}", "--out", str(tmp_path / "o")])
    v = json.loads((tmp_path / "o/part4_results.json").read_text())["scores"]["c"]["values"]
    assert v["agreement_corr"] == 0 and v["agreement_points"] == 0
    assert v["pairwise"] == 0                                        # every predicted tie is wrong


def test_missing_output_zeroes_part(tmp_path):
    s = build_set(tmp_path / "set")
    sc = write_scores(s, tmp_path / "miss.csv", drop=("c005", "naturalness"))
    P.main(["--seed", "1", "--set", f"T1={s}", "--scores", f"m={sc}", "--out", str(tmp_path / "o")])
    r = json.loads((tmp_path / "o/part4_results.json").read_text())["scores"]["m"]
    assert r["missing_outputs"] == 1 and r["points_total"] == 0


def test_coverage_minimum(tmp_path):
    s = build_set(tmp_path / "set", n_texts=7)                       # 28 clips < 30: agreement does not count
    sc = write_scores(s, tmp_path / "s.csv")
    P.main(["--seed", "1", "--set", f"T1={s}", "--scores", f"s={sc}", "--out", str(tmp_path / "o")])
    r = json.loads((tmp_path / "o/part4_results.json").read_text())
    assert r["scores"]["s"]["values"]["agreement_points"] is None
    assert any("does not count" in c for c in r["coverage"])
    # agreement unavailable: the 5 points are split between word ID and pairwise
    assert r["scores"]["s"]["weights"] == {"agreement": 0.0, "word_id": 2.5, "pairwise": 2.5}


def test_combine_rules():
    assert P.combine(None, None, None)[0] == 2.5
    total, w, _ = P.combine(2.0, None, 0.5)                         # word ID unavailable -> agreement gets 4
    assert w == {"agreement": 4.0, "word_id": 0.0, "pairwise": 1.0} and total == pytest.approx(4 / 3 * 2 + 0.5)


def test_spearman_constant_and_ties():
    assert P.spearman([1, 1, 1], [1, 2, 3]) == 0
    assert P.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(spearmanr([1, 2, 2, 3], [1, 2, 3, 4])[0])


def test_paired_comparison_runs(tmp_path):
    s = build_set(tmp_path / "set")
    a = write_scores(s, tmp_path / "a.csv")
    b = write_scores(s, tmp_path / "b.csv", wrong_words=5)
    P.main(["--seed", "9", "--set", f"T1={s}", "--scores", f"a={a}", "--scores", f"b={b}", "--out", str(tmp_path / "o")])
    txt = (tmp_path / "o/part4_summary.txt").read_text()
    assert "== a - b (same draws)" in txt and "word_id" in txt


def tiny_set(folder, clips, ratings, heard=()):
    """clips: [(clip_id, system_id, text_id, target_word, contrast)]; ratings: [(clip_id, criterion, rater_id, rating)];
    heard: [(clip_id, rater_id, heard_word)]. Rows are written in the order given."""
    (folder / "inputs").mkdir(parents=True)
    (folder / "answers").mkdir()
    pd.DataFrame([[c, f"audio/{c}.wav", "Hindi", "मुझे एक फल दो", "refs/spk.wav", t, k] for c, _, _, t, k in clips],
                 columns=["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word",
                          "contrast"]).to_csv(folder / "inputs/manifest.csv", index=False)
    pd.DataFrame([[c, s, t] for c, s, t, _, _ in clips],
                 columns=["clip_id", "system_id", "text_id"]).to_csv(folder / "answers/clip_metadata.csv", index=False)
    pd.DataFrame(list(ratings), columns=["clip_id", "criterion", "rater_id", "rating"]).to_csv(
        folder / "answers/ratings.csv", index=False)
    pd.DataFrame(list(heard), columns=["clip_id", "rater_id", "heard_word"]).to_csv(
        folder / "answers/heard_words.csv", index=False)
    return P.load_set("team1", folder)


def nat(clip, *rater_rating):
    return [(clip, "naturalness", r, v) for r, v in rater_rating]


def test_pairs_rated_by_different_raters_are_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "MIN_PAIRS", 1)
    clips = [("a0", "s1", "T0", "", ""), ("b0", "s2", "T0", "", ""), ("a1", "s1", "T1", "", ""), ("b1", "s2", "T1", "", "")]
    ratings = (nat("a0", ("A", 5), ("B", 5)) + nat("b0", ("C", 1), ("D", 1))      # both "prefer" a0, but no rater saw both
               + nat("a1", ("A", 5), ("B", 4)) + nat("b1", ("A", 2), ("B", 1)))   # A and B both prefer a1
    s = tiny_set(tmp_path / "set", clips, ratings)
    report = []
    pairs = P.rank_pairs([s], ["naturalness"], report)
    assert pairs == {"naturalness": [("team1/a1~team1/b1", "team1/a1", "team1/b1", 1)]}
    assert "coverage pairwise team1 hi naturalness: 1 usable pairs; 1 pairs not rated by the same two raters left out" \
        " -> counts" in report


def test_pair_with_one_shared_rater_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "MIN_PAIRS", 1)
    clips = [("a0", "s1", "T0", "", ""), ("b0", "s2", "T0", "", "")]
    # by position (ordered by rater_id) this was (A 5 vs B 1) and (B 5 vs C 1): a "preference" built from two raters
    s = tiny_set(tmp_path / "set", clips, nat("a0", ("A", 5), ("B", 5)) + nat("b0", ("B", 1), ("C", 1)))
    report = []
    assert P.rank_pairs([s], ["naturalness"], report) == {}
    assert any("1 pairs not rated by the same two raters left out -> does not count" in r for r in report)


def test_preference_is_computed_per_rater(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "MIN_PAIRS", 1)
    clips = [("a0", "s1", "T0", "", ""), ("b0", "s2", "T0", "", ""), ("a1", "s1", "T1", "", ""), ("b1", "s2", "T1", "", "")]
    ratings = (nat("a0", ("B", 2), ("A", 5)) + nat("b0", ("A", 4), ("B", 1))      # rows in another order: A 5>4, B 2>1
               + nat("a1", ("A", 3), ("B", 5)) + nat("b1", ("A", 4), ("B", 2)))   # A prefers b1, B prefers a1
    s = tiny_set(tmp_path / "set", clips, ratings)
    pairs = P.rank_pairs([s], ["naturalness"], [])
    # T0: both listeners prefer a0, whatever the row order. T1: each listener's ratings sorted by value would give
    # (3, 5) > (2, 4), but A and B disagree, so the pair is not used.
    assert pairs == {"naturalness": [("team1/a0~team1/b0", "team1/a0", "team1/b0", 1)]}
    # the reverse direction: b preferred by both
    s2 = tiny_set(tmp_path / "set2", clips[:2], nat("a0", ("A", 1), ("B", 2)) + nat("b0", ("B", 3), ("A", 2)))
    assert P.rank_pairs([s2], ["naturalness"], []) == {"naturalness": [("team1/a0~team1/b0", "team1/a0", "team1/b0", -1)]}


def test_one_rater_twice_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "MIN_WORD_ITEMS", 1)
    clips = [("m0", "s1", "T0", "फल", "पल"), ("m1", "s1", "T1", "फल", "पल"), ("m2", "s1", "T2", "फल", "पल"),
             ("m3", "s1", "T3", "फल", "पल")]
    heard = [("m0", "A", "फल"), ("m0", "B", "फल"),           # two raters agree: an item
             ("m1", "A", "पल"), ("m1", "A", "पल"),           # the same rater twice: left out
             ("m2", " A", "फल"), ("m2", "A ", "फल"),         # the same rater after stripping: left out
             ("m3", "A", "फल")]                              # one heard word: left out
    s = tiny_set(tmp_path / "set", clips, nat("m0", ("A", 3), ("A", 4)) + nat("m1", ("A", 3), ("B", 4)), heard)
    report = []
    assert P.word_items([s], report) == [("team1/m0", "फल", "पल", "फल")]
    assert ("coverage word ID team1 hi: 1 agreed items; 1 items without exactly two heard words left out; "
            "2 items whose two heard words come from one rater left out -> counts") in report
    pairs, bad, same = P.listener_pairs(s["ratings"], "naturalness")   # agreement: one rater twice is left out too
    assert list(pairs) == ["m1"] and pairs["m1"] == (3.0, 4.0, ("A", "B")) and bad == [] and same == ["m0"]
    report = []
    P.agreement_cells([s], ["naturalness"], report)
    assert "team1 naturalness: 1 clips whose two ratings come from one rater left out" in report
