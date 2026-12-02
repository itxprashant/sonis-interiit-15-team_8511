"""Track P model on synthetic rows: pauses follow marks, plus a hidden rule at language switches that only the word states
reveal. A stub encoder stands in for MuRIL (no weights here).

    VIRTUAL_ENV=$PWD/.venv-omnivoice uv run --active --no-project --with pytest --with pyarrow python -m pytest eval/experiments/prosody_goal/test_p_model.py -q
"""
import json
import math
import re

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")

from eval.experiments.prosody_goal import p_model as M

VOCAB = 12
HOT = set(range(6))                    # the hidden rule: at a switch, the pause comes iff the right word is one of these


class StubEncoder:
    """Word state = one-hot of its identity (``w<k>`` with its marks stripped), plus a constant."""
    dim = VOCAB + 1

    def encode(self, texts):
        out = []
        for words in texts:
            a = np.zeros((len(words), self.dim), dtype=np.float16)
            for i, w in enumerate(words):
                a[i, int(re.sub(r"\D", "", w))] = 1
                a[i, -1] = 1
            out.append(a)
        return out


def toy_rows(lang, split, speaker, n_utts, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_utts):
        n = int(rng.integers(8, 14))
        ids = rng.integers(0, VOCAB, size=n)
        marks = ["none"] * (n - 1)
        for i in range(2, n - 2, 4):
            marks[i] = "comma" if rng.random() < 0.7 else "stop"
        since = ssince = 0
        for i in range(n - 1):
            switch = marks[i] == "none" and bool(rng.random() < 0.3)
            if marks[i] == "comma":
                gap = 0.30
            elif marks[i] == "stop":
                gap = 0.55
            elif switch:
                gap = 0.25 if ids[i + 1] in HOT else 0.0
            else:
                gap = 0.0
            since += 1
            ssince += 2
            rows.append({
                "utt": f"{lang}_{split}_{speaker}_{u}", "index": i, "n_boundaries": n - 1, "split": split, "lang": lang, "pair": f"{lang}-en", "speaker": speaker,
                "corpus": speaker.split(":")[0], "speaker_unverifiable": speaker.startswith("mucs:"), "left": f"w{ids[i]}", "right": f"w{ids[i + 1]}",
                "left_lang": lang, "right_lang": "en" if switch else lang, "switch": switch, "mark": marks[i],
                "strength": {"none": "none", "comma": "minor", "stop": "major"}[marks[i]],
                "mark_chars": {"none": "", "comma": ",", "stop": "."}[marks[i]], "in_group": False, "words_since": since, "syllables_since": ssince,
                "words_until": 3, "words_left": n - i - 1, "position": round((i + 1) / n, 3), "words_total": n, "left_syllables": 2, "right_syllables": 2,
                "label": M_bin(gap), "gap": gap, "detector_ok": True, "pause_a": bool(gap >= 0.15),
                "pause_b": bool(gap >= 0.15) != (rng.random() < 0.04)})                  # the second aligner disagrees on the pause at 4% of the boundaries
            if marks[i] != "none":
                since = ssince = 0
    return rows


def M_bin(gap):
    return 0 if gap < 0.03 else 1 if gap <= 0.05 else 2 if gap <= 0.18 else 3 if gap <= 0.4 else 4


def plan(lang):
    """(split, speaker, utterances): a studio pair, hashed corpora, and (hi) a MUCS test speaker."""
    return ([("train", f"rasa:{lang}:F", 90)] + [("train", f"vaani:{lang}tr{s}", 90) for s in range(2)] + [("dev", f"vaani:{lang}dev", 40),
             ("test", f"rasa:{lang}:M", 160)] + [("test", f"vaani:{lang}te{s}", 40) for s in range(10)] + ([("test", "mucs:t7", 40)] if lang == "hi" else []))


def write_labels(root):
    k = 0
    for lang in ("hi", "ta"):
        d = root / f"toy_{lang}"
        d.mkdir(parents=True)
        rows = []
        for split, speaker, n in plan(lang):
            k += 1
            rows += toy_rows(lang, split, speaker, n, k)
        (d / "shard_0000.boundaries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    root = tmp_path_factory.mktemp("toy")
    write_labels(root / "labels")
    M.featurize(root / "labels", root / "feats", StubEncoder())
    return root


def test_featurize_shapes_resume_and_content(toy):
    meta = json.loads((toy / "feats/toy_hi/shard_0000.meta.json").read_text())
    x, s, p = (np.load(toy / f"feats/toy_hi/shard_0000.{k}.npy") for k in ("states", "scalars", "pair"))
    assert x.dtype == np.float16 and x.shape == (meta["boundaries"], 2 * StubEncoder.dim)
    assert s.shape == (meta["boundaries"], M.N_SCALARS) and p.shape == (meta["boundaries"],) and set(p) == {0}
    rows = [json.loads(l) for l in (toy / "labels/toy_hi/shard_0000.boundaries.jsonl").read_text().splitlines()]
    assert all(u.startswith("toy_hi/") for u in meta["utts"])                               # set-qualified ids
    first = [r for r in rows if M.qualified("toy_hi", r["utt"]) == meta["utts"][0]]
    k = int(first[0]["left"][1:])
    assert x[0, k] == 1 and x[0, StubEncoder.dim + int(first[0]["right"][1:])] == 1          # [left state ; right state]
    assert s[0][M.MARKS.index(first[0]["mark"])] == 1 and s[0][-3] == math.log1p(first[0]["words_since"])
    assert M.featurize(toy / "labels", toy / "feats", StubEncoder()) == 0                   # every shard done: nothing to redo


def test_rule_log_loss_by_hand():
    t = {"mark": np.array(["comma", "none", "stop", "none"]), "gap": np.array([0.30, 0.0, 0.05, 0.2])}
    y = (t["gap"] >= 0.15).astype(float)                                                     # 1 0 0 1
    got = M.rule_predict(t)
    assert list(got["pp"]) == [0.99, 0.01, 0.99, 0.01]
    assert list(got["sec"]) == [0.30, 0.0, 0.50, 0.0] and got["probs"].argmax(1).tolist() == [3, 0, 4, 0]
    want = -(math.log(0.99) + math.log(0.99) + math.log(0.01) + math.log(0.01)) / 4
    assert M.logloss(y, got["pp"]) == pytest.approx(want)


def test_prior_and_logistic(toy):
    tr = M.flat(M.load_utts(toy / "labels", toy / "feats", None, ("train",), states=False))
    tr = M.take(tr, tr["lang"] == "hi")
    prior = M.fit_prior(tr)
    m = tr["plab"] & (tr["type"] == "marked")
    assert prior["hi|marked"]["p"] == pytest.approx((tr["pause"][m].sum() + 0.5) / (m.sum() + 1), abs=1e-9)
    assert prior["hi|marked"]["median_s"] == pytest.approx(0.30, abs=1e-5)
    p = M.prior_predict(prior, tr)
    assert np.allclose(p["probs"].sum(1), 1)
    lg = M.logistic_predict(M.fit_logistic(tr), tr)
    y, m = tr["pause"][tr["plab"]], tr["plab"]
    assert lg["pp"][tr["mark"] != "none"].mean() > 0.9 > 0.5 > lg["pp"][tr["mark"] == "none"].mean()  # noqa: PLR0133 - kept as written
    assert M.logloss(y, lg["pp"][m]) < M.logloss(y, np.full(len(y), y.mean()))


def test_metrics_and_bin_merge():
    counts = [400, 30, 100, 20, 200]
    groups = M.bin_groups(counts)
    assert groups == [[0, 1], [2], [3, 4]] and all(sum(counts[k] for k in g) >= 50 for g in groups)
    y = np.array([0] * 60 + [4] * 60)
    f1, groups = M.macro_f1(y, y)
    assert f1 == 1.0 and groups == [[0, 1, 2, 3], [4]] or groups == [[0], [1, 2, 3, 4]] or len(groups) == 2
    assert M.macro_f1(np.zeros(10, dtype=int), np.zeros(10, dtype=int))[0] is None
    assert M.auprc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx((1 + 2 / 3) / 2)
    assert M.auprc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)                # all tied: the base rate


def table(n_speakers=8, per=40, seed=0):
    rng = np.random.default_rng(seed)
    speaker = np.repeat([f"s{i}" for i in range(n_speakers)], per)
    y = (rng.random(len(speaker)) < 0.4).astype(float)
    return {"speaker": speaker, "utt": np.array([f"{s}_{i // 5}" for i, s in enumerate(speaker)])}, y, np.clip(y * 0.5 + rng.random(len(y)) * 0.6, 0.01, 0.99), rng.random(len(y))


def test_bootstrap_deterministic_and_weights():
    t, y, a, b = table()
    mask = np.ones(len(y), dtype=bool)
    for metric in ("logloss", "auprc"):
        r1 = M.paired_boot(t, mask, y, a, b, metric, B=300)
        r2 = M.paired_boot(t, mask, y, a, b, metric, B=300)
        assert r1 == r2 and r1["unit"] == "speaker" and r1["n_units"] == 8 and r1["lo"] < r1["hi"]
    pt = M.paired_boot(t, mask, y, a, b, "auprc", B=50)["point"]
    assert pt == pytest.approx(M.auprc(y, a) - M.auprc(y, b))
    assert M.auprc(y, a, w=np.ones(len(y))) == pytest.approx(M.auprc(y, a))
    assert M.auprc(y, a, w=np.full(len(y), 3.0)) == pytest.approx(M.auprc(y, a))              # a uniform weight changes nothing
    counts = next(M.boot_counts(8, 10))
    assert counts.shape == (10, 8) and (counts.sum(1) == 8).all()
    assert M.paired_boot(t, mask, y, a, b, "logloss", B=300)["lo"] != M.paired_boot(t, mask, y, a, b, "logloss", B=300, seed=5)["lo"]


def test_p5_verdict_pass_fail_not_measurable():
    good = {"n": 500, "n_speakers": 12, "prior_lb": 0.02, "logistic_lb": 0.01}
    bad = dict(good, logistic_lb=-0.001)
    base = {"a": {"n": 250, "lb": -0.01}, "b": {"unmarked": bad, "switch": good}}
    v = M.p5_verdict(base)
    assert v["passed"] and v["status"] == "pass" and v["a"] == "pass" and v["b_by_type"] == {"unmarked": "fail", "switch": "pass"}     # (b): either subset
    assert not M.p5_verdict(dict(base, a={"n": 250, "lb": -0.03}))["passed"] and M.p5_verdict(dict(base, a={"n": 250, "lb": -0.03}))["status"] == "fail"
    assert M.p5_verdict(dict(base, a={"n": 250, "lb": -0.02}))["passed"]                                      # -0.02 is a pass
    assert M.p5_verdict(dict(base, b={"unmarked": bad, "switch": bad}))["status"] == "fail"                    # both gains are needed
    assert M.p5_verdict(dict(base, b={"unmarked": dict(good, prior_lb=0.0), "switch": bad}))["b"] == "fail"    # a gain must be > 0
    nm = M.p5_verdict(dict(base, a={"n": 199, "lb": 0.5}))                                                     # < 200 marked: not measurable, NOT a pass
    assert nm["a"] == "not measurable" and nm["status"] == "not measurable" and not nm["passed"]
    assert M.p5_verdict(dict(base, a={"n": 200, "lb": 0.0}))["a"] == "pass"
    few = M.p5_verdict(dict(base, b={"unmarked": dict(good, n=299), "switch": dict(good, n_speakers=7)}))       # 300 boundaries and 8 speakers to be gated
    assert few["b_by_type"] == {"unmarked": "not measurable", "switch": "not measurable"} and few["status"] == "not measurable" and not few["passed"]
    assert M.p5_verdict(dict(base, b={"unmarked": dict(good, n=300, n_speakers=8), "switch": bad}))["passed"]
    assert M.p5_verdict(dict(base, a={"n": 100, "lb": 0.5}, b={"unmarked": bad, "switch": bad}))["status"] == "fail"   # a measured fail beats not measurable
    assert not M.p5_verdict(dict(base, a={"n": 250, "lb": None}))["passed"]                                    # no bound: not met
    assert "NOT MEASURABLE" in M.verdict_line("hi", nm, base)


def test_accuracy_bootstrap_by_utterance_and_the_unit_is_what_was_asked():
    t, y, a, b = table()
    mask = np.ones(len(y), dtype=bool)
    r = M.paired_boot(t, mask, y, a, b, "accuracy", unit="utterance", B=200)
    assert r["unit"] == "utterance" and r["n_units"] == len(set(t["utt"])) and r["n"] == len(y)
    assert r["point"] == pytest.approx(((a >= 0.5) == (y > 0.5)).mean() - ((b >= 0.5) == (y > 0.5)).mean())
    assert M.paired_boot(t, mask, y, a, b, "accuracy", unit="speaker", B=200)["n_units"] == 8


def test_the_pause_label_needs_both_aligners_but_the_bin_label_does_not_depend_on_it(toy):
    utts = M.load_utts(toy / "labels", toy / "feats", None, ("train",), states=False)
    t = M.flat(utts)
    rows = [json.loads(l) for l in (toy / "labels/toy_hi/shard_0000.boundaries.jsonl").read_text().splitlines()]
    train = [r for r in rows if r["split"] == "train"]
    disagree = sum(r["pause_a"] != r["pause_b"] for r in train)
    hi = t["lang"] == "hi"
    assert disagree > 0 and int(t["plab"][hi].sum()) == len(train) - disagree and int(t["lab"][hi].sum()) == len(train)    # bins stay labelled
    assert (t["pause"] & ~t["plab"]).sum() == 0


def test_training_falls_back_to_the_train_loss_without_labelled_dev_rows(toy, tmp_path):
    tr = M.load_utts(toy / "labels", toy / "feats", None, ("train",))[:40]
    dev = M.load_utts(toy / "labels", toy / "feats", None, ("dev",))[:5]
    for u in dev:
        u["y"][:], u["pb"][:] = -1, -1
    _net, cfg = M.train(tr, dev, tmp_path / "c", "pretrain", d=32, heads=2, epochs=2, batch=16)
    assert cfg["checkpoint_by"] == "train_loss" and (tmp_path / "c/model.pt").exists()
    _net, cfg = M.train(tr, [], tmp_path / "c2", "pretrain", d=32, heads=2, epochs=1, batch=16)
    assert cfg["checkpoint_by"] == "train_loss"


def test_finetune_matches_set_qualified_ids_only(toy):
    ids = [u["id"] for u in M.load_utts(toy / "labels", toy / "feats", None, ("train",), states=False) if u["corpus"] == "rasa"]
    assert ids and all(i.startswith(("toy_hi/", "toy_ta/")) for i in ids)
    got = M.load_utts(toy / "labels", toy / "feats", None, ("train",), utts=ids[:7], states=False)
    assert sorted(u["id"] for u in got) == sorted(ids[:7])
    assert M.load_utts(toy / "labels", toy / "feats", None, ("train",), utts=[i.split("/", 1)[1] for i in ids[:7]], states=False) == []


def test_model_learns_the_hidden_switch_rule_and_evaluate_runs(toy, tmp_path, capsys):
    tr = M.load_utts(toy / "labels", toy / "feats", None, ("train",))
    dev = M.load_utts(toy / "labels", toy / "feats", None, ("dev",))
    kw = {"device": "cpu", "d": 64, "heads": 2, "epochs": 12, "patience": 5, "batch": 16}
    net, cfg = M.train(tr, dev, tmp_path / "pre_p", "pretrain", "transformer", lr=2e-3, **kw)
    mlp, _mcfg = M.train(tr, dev, tmp_path / "pre_mlp", "pretrain", "mlp", lr=2e-3, **kw)
    assert cfg["params"] > 0 and (tmp_path / "pre_p/model.pt").exists() and json.loads((tmp_path / "pre_p/config.json").read_text())["seed"] == cfg["seed"]
    ids = [u["id"] for u in tr if u["corpus"] == "rasa"]
    _ft, fcfg = M.train([u for u in tr if u["id"] in set(ids)], dev, tmp_path / "ft_p", "finetune", init=tmp_path / "pre_p", lr=1e-3, **{**kw, "d": 64})
    assert fcfg["init"] and fcfg["d"] == 64 and fcfg["stage"] == "finetune"
    te = M.load_utts(toy / "labels", toy / "feats", None, ("test",))
    t = M.flat(te)
    sw = t["plab"] & (t["type"] == "switch")
    y = t["pause"][sw]
    for name, m in (("transformer", net), ("mlp", mlp)):
        pp = M.net_predict(m, te)["pp"][sw]
        assert M.logloss(y, pp) < 0.5 * M.logloss(y, M.rule_predict(t)["pp"][sw]), name     # the rule says "no pause" at every switch
    report = M.evaluate(toy / "labels", toy / "feats", tmp_path / "ft_p", tmp_path / "pre_p", tmp_path / "pre_mlp", tmp_path / "out", boot=200)
    out = capsys.readouterr().out
    assert "P5 hi:" in out and "P5 ta:" in out and "Test boundaries per corpus" in out
    assert "speaker disjointness unverifiable" in out and "mucs" in out                                      # printed beside the MUCS numbers
    assert (tmp_path / "out/p5.json").exists() and set(report["verdict"]) == {"hi", "ta"}
    saved = json.loads((tmp_path / "out/p5.json").read_text())
    for lang in ("hi", "ta"):
        bs, v = saved["bootstrap"][lang], saved["verdict"][lang]
        assert v["a"] == "pass" and v["b"] == "pass" and v["passed"] and v["status"] == "pass", v
        a = bs["accuracy_P_minus_rule_studio_marked"]                        # (a): the studio speaker, utterances
        assert a["unit"] == "utterance" and 150 <= a["n_units"] <= 160 and a["n"] >= 200 and a["lo"] >= -0.02
        for key in ("logloss_gain_over_prior_switch", "logloss_gain_over_logistic_switch"):   # (b): speakers, studio excluded
            assert bs[key]["unit"] == "speaker" and bs[key]["n_units"] == (11 if lang == "hi" else 10) and bs[key]["lo"] > 0
        assert v["inputs"]["b"]["switch"]["n_speakers"] == bs["logloss_gain_over_prior_switch"]["n_units"] and v["inputs"]["a"]["n_units"] == a["n_units"]
        assert saved["counts"][f"{lang}/rasa"]["marked"] >= 200 and saved["speaker_unverifiable"][lang] == (pytest.approx(0.0) if lang == "ta" else saved["speaker_unverifiable"][lang])
    assert saved["speaker_unverifiable"]["hi"] > 0
