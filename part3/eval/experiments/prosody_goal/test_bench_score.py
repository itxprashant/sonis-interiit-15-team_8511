"""bench_score on hand-made values and toy detectors (no audio)."""
import json

import numpy as np
import pytest

from eval.experiments.prosody_goal import bench_score as S

DIR = S.read_directions()


def test_paired_auc_hand_made():
    assert S.paired_auc([1, 1, 1, 1], [0, 0, 0, 0], "higher") == 1.0
    assert S.paired_auc([1, 1, 1, 1], [0, 0, 0, 0], "lower") == 0.0
    assert S.paired_auc([1, 0, 2, 5], [0, 0, 3, 1], "higher") == pytest.approx((1 + 0.5 + 0 + 1) / 4)
    assert S.paired_auc([1, 2], [1, 2], "lower") == 0.5
    assert S.paired_auc([1, np.nan, 3], [0, 0, np.nan], "higher") == 1.0          # NaN pairs dropped
    assert np.isnan(S.paired_auc([np.nan], [1], "higher"))
    assert S.paired_drop([2.0], [1.0], "higher")[0] == 1.0 and S.paired_drop([1.0], [2.0], "lower")[0] == 1.0


def toy(n=120, lang="hi", stratum="native", split="test", value=None, families=("D1", "C"), prefix="c"):
    """Bench rows (no audio) and the dose-dependent metric ``value(family, dose_value)``."""
    rows, vals = [], {}
    for i in range(n):
        cid = f"{prefix}{i}"
        meta = {"clip_id": cid, "lang": lang, "stratum": stratum, "split": split}
        rows.append(dict(meta, wav_id=f"{cid}__clean", twin_of=f"{cid}__clean", family="clean", dose_level=0))
        vals[f"{cid}__clean"] = 0.0
        for nf in S.NULL_FAMILIES:
            rows.append(dict(meta, wav_id=f"{cid}__{nf}", twin_of=f"{cid}__clean", family=nf, dose_level=1))
            vals[f"{cid}__{nf}"] = 0.0
        for fam in families:
            for lvl, v in enumerate([0.0, 150.0, 300.0, 600.0]):
                wid = f"{cid}__{fam}_d{lvl}"
                rows.append(dict(meta, wav_id=wid, twin_of=f"{cid}__{fam}_d0", family=fam, dose_level=lvl, dose_value=v))
                vals[wid] = value(fam, v, i)
    return rows, vals


def run(rows, vals, metric="unmarked_pause_rate"):
    return S.evaluate(rows, {metric: vals}, DIR)


def cell(res, fam, metric="unmarked_pause_rate"):
    (c,) = [c for c in res["cells"] if c["family"] == fam and c["metric"] == metric]
    return c


def test_specific_detector_is_admitted_and_opens_gate():
    # fires on a switch pause by dose, never on the comma control
    rows, vals = toy(value=lambda fam, v, i: v / 600 if fam == "D1" else 0.0)
    res = run(rows, vals)
    c = cell(res, "D1")
    assert c["status"] == "admitted", c["failing"]
    assert c["auc"] == [1.0, 1.0, 1.0] and c["nondecreasing"] and c["high_minus_low_lower"] > 0
    assert c["specificity"]["auc"] == 0.5 and all(0.4 <= v <= 0.6 for v in c["null_auc"].values())
    assert res["gate"]["open"] and res["gate"]["level"] == "full"


def test_fires_on_comma_control_means_pause_amount_only():
    rows, vals = toy(value=lambda fam, v, i: v / 600)
    res = run(rows, vals)
    c = cell(res, "D1")
    assert c["specificity"]["auc"] == 1.0
    assert c["status"] == "admitted: pause amount" and len(c["failing"]) == 1 and c["failing"][0].startswith("rule4")
    assert res["gate"]["open"] and res["gate"]["level"] == "pause amount"
    assert "pause amount" in S.markdown(res)


def test_non_decreasing_rule():
    rows, vals = toy(value=lambda fam, v, i: {150.0: 0.5, 300.0: 0.25, 600.0: 1.0}.get(v, 0.0) if fam == "D1" else 0.0)
    # a continuous "lower is better" metric (unmarked_pause_rate became a count metric on 27 Nov, see bench_metrics.json)
    c = cell(run(rows, vals, "rushed_start_index"), "D1", "rushed_start_index")
    assert not c["nondecreasing"] and c["status"] == "not admitted" and any("non-decreasing" in f for f in c["failing"])
    # flat in dose: non-decreasing but the high - low lower bound is not > 0
    rows, vals = toy(value=lambda fam, v, i: 1.0 if fam == "D1" and v else 0.0)
    c = cell(run(rows, vals, "rushed_start_index"), "D1", "rushed_start_index")
    assert c["nondecreasing"] and c["status"] == "not admitted" and any("lower bound" in f for f in c["failing"])


def test_count_metric_needs_auc_at_every_dose_not_trend():
    d = {"llm_pairwise_qwen": DIR["llm_pairwise_qwen"]}
    assert d["llm_pairwise_qwen"]["type"] == "count"
    rows, vals = toy(value=lambda fam, v, i: 0.0 if fam == "D1" and v else 1.0 if fam == "D1" else 1.0)     # higher = better twin  # noqa: RUF034 - kept as written
    # every dose preferred over the twin with the same (flat) strength: admitted without a dose trend
    res = S.evaluate(rows, {"llm_pairwise_qwen": vals}, DIR)
    c = cell(res, "D1", "llm_pairwise_qwen")
    assert c["auc"] == [1.0, 1.0, 1.0] and not any("rule2" in f for f in c["failing"])
    vals2 = dict(vals)
    for i in range(120):
        vals2[f"c{i}__D1_d1"] = 1.0                      # low dose is not detected at all
    c2 = cell(S.evaluate(rows, {"llm_pairwise_qwen": vals2}, DIR), "D1", "llm_pairwise_qwen")
    assert c2["auc"][0] == 0.5 and any("rule2" in f for f in c2["failing"])


def test_null_fails_rule3():
    rows, vals = toy(value=lambda fam, v, i: v / 600 if fam == "D1" else 0.0)
    for i in range(120):
        vals[f"c{i}__N_opus32"] = -1.0                   # lower is better: the Opus round trip makes every clip "worse" ... for lower-better, clean 0 > -1 means edit better
    c = cell(run(rows, vals), "D1")
    assert c["status"] == "not admitted" and any("rule3" in f and "N_opus32" in f for f in c["failing"])


def test_too_few_twins():
    rows, vals = toy(n=60, value=lambda fam, v, i: v / 600)
    res = run(rows, vals)
    assert cell(res, "D1")["status"] == "too few" and not res["gate"]["open"] and res["gate"]["too_few_cells"] == 1
    assert "too few" in S.markdown(res)


def test_only_test_split_counts_and_cells_by_lang_stratum():
    r1, v1 = toy(value=lambda fam, v, i: v / 600 if fam == "D1" else 0.0)
    r2, v2 = toy(split="fit", prefix="f", value=lambda fam, v, i: 0.0)
    r3, v3 = toy(lang="ta", stratum="tts", prefix="t", value=lambda fam, v, i: v / 600)
    res = run(r1 + r2 + r3, {**v1, **v2, **v3})
    keys = {(c["family"], c["lang"], c["stratum"]): c for c in res["cells"]}
    assert {k[1:] for k in keys} == {("hi", "native"), ("ta", "tts")}
    assert keys[("D1", "hi", "native")]["n_twins"] == 120 and keys[("D1", "hi", "native")]["status"] == "admitted"
    assert keys[("D1", "ta", "tts")]["status"] == "admitted: pause amount"


def test_nan_values_drop_clips_and_unknown_metric_raises():
    rows, vals = toy(value=lambda fam, v, i: v / 600)
    for i in range(30):
        vals[f"c{i}__D1_d2"] = float("nan")
    assert cell(run(rows, vals), "D1")["n_twins"] == 90
    with pytest.raises(KeyError):
        S.evaluate(rows, {"not_a_metric": vals}, DIR)


def test_score_writes_outputs(tmp_path):
    rows, vals = toy(value=lambda fam, v, i: v / 600 if fam == "D1" else 0.0)
    (tmp_path / "bench.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "m.jsonl").write_text("\n".join(json.dumps({"wav_id": k, "metric": "unmarked_pause_rate", "value": v}) for k, v in vals.items()))
    S.score(tmp_path, [tmp_path / "m.jsonl"], tmp_path / "out")
    adm = json.loads((tmp_path / "out" / "admission.json").read_text())
    assert adm["gate"]["open"] and adm["cells"][0]["status"] == "admitted" and "| metric |" in (tmp_path / "out" / "admission.md").read_text()


def test_card_metric_values_on_clip():
    from eval.experiments.prosody_goal.test_bench_ops import SR, clip
    wav, words = clip([0.10, 0.10, 0.40, 0.30, 0.10, 0.10, 0.10])
    m = S.card_metric_values(wav, SR, words)
    assert set(m) == set(S.CARD_METRICS)
    assert m["switch_pause_excess"] == 0.0                 # the one unmarked switch (4: en -> hi) has a 100 ms gap
    # boundary 3 (en -> en, unmarked) has 300 ms: a pause among the unmarked boundaries
    assert 0 < m["unmarked_pause_rate"] < 1


def test_missing_nulls_fail_by_default_but_can_be_allowed():
    rows, vals = toy(value=lambda fam, v, i: v / 600 if fam == "D1" else 0.0)
    gone = ("N_world", "N_opus32")
    rows = [r for r in rows if r["family"] not in gone]
    c = cell(run(rows, vals), "D1")
    assert c["status"] == "not admitted" and any("null not built" in f for f in c["failing"])
    c = cell(S.evaluate(rows, {"unmarked_pause_rate": vals}, DIR, allow_missing_nulls=True), "D1")
    assert c["status"] == "admitted" and sorted(c["nulls_missing"]) == sorted(gone)


def test_allowed_missing_nulls_still_apply_rule3_to_built_ones():
    rows, vals = toy(value=lambda fam, v, i: v / 600 if fam == "D1" else 0.0)
    rows = [r for r in rows if r["family"] not in ("N_world", "N_opus32")]
    for r in rows:
        if r["family"] == "N_gain_p1":
            vals[r["wav_id"]] = -1.0                                           # a null that moves the metric
    c = cell(S.evaluate(rows, {"unmarked_pause_rate": vals}, DIR, allow_missing_nulls=True), "D1")
    assert c["status"] == "not admitted" and any(f.startswith("rule3: null N_gain_p1") for f in c["failing"])
    rows = [r for r in rows if r["family"] not in S.NULL_FAMILIES]            # none built: rule 3 cannot hold even when allowed
    c = cell(S.evaluate(rows, {"unmarked_pause_rate": vals}, DIR, allow_missing_nulls=True), "D1")
    assert c["status"] == "not admitted"
