"""Natural-speech boundary rows: marks from the text, gaps from the alignment."""
from eval.experiments.prosody_research import natural as N


def test_words_and_marks_of_a_punctuated_sentence():
    words, marks = N.words_and_marks("அவன் வந்தான், பார்த்தான் - சென்றான். \"நன்றி\" என்றான்!")
    assert words == ["அவன்", "வந்தான்", "பார்த்தான்", "சென்றான்", "நன்றி", "என்றான்"]
    assert marks == ["none", "minor", "minor", "major", "minor", "major"]
    assert N.words_and_marks("एक दो। तीन") == (["एक", "दो", "तीन"], ["none", "major", "none"])


def test_boundary_rows_carry_the_gap_the_mark_and_distances_to_the_marks_around():
    u = {"id": "u", "speaker": "female", "words": list("abcdef"), "marks": ["none", "minor", "none", "none", "major", "none"], "syllables": [1, 2, 1, 1, 2, 1],
             "times": [[0.1, 0.3], [0.32, 0.5], [0.9, 1.1], [1.12, 1.3], [1.32, 1.5], [2.2, 2.4]], "confidence": [0.9] * 6,
             "silences": [[0.0, 0.1], [0.52, 0.88], [1.52, 2.18], [2.4, 2.5]]}
    rows = N.boundary_rows([u])
    assert [r["mark"] for r in rows] == ["none", "minor", "none", "none", "major"]
    assert [r["pause"] for r in rows] == [False, True, False, False, True]
    assert rows[1]["gap"] == 0.36 and rows[4]["gap"] == 0.66
    assert [r["words_since"] for r in rows] == [1, 2, 1, 2, 3]            # words since the last mark (never since a pause)
    assert [r["words_until"] for r in rows] == [1, 3, 2, 1, 1]            # words from the next word to the next mark
    assert rows[0]["words_left"] == 5 and rows[4]["words_left"] == 1 and all(r["sure"] for r in rows)
    assert N.boundary_rows([{"id": "x", "error": "fewer frames than symbols"}]) == []


def test_the_predictor_is_fitted_and_applied_with_the_same_features():
    import random

    from frontend.handoff import pause as P

    from eval.experiments.prosody_research import pause_model as M
    rng = random.Random(4)
    rows = []
    for u in range(300):
        n = rng.randint(6, 14)
        since = since_syl = 0
        for i in range(n - 1):
            mark = rng.choice(["none"] * 6 + ["minor", "minor", "major"])
            since += 1; since_syl += 2
            chance = {"none": 0.02 + 0.03 * min(since, 8) / 8, "minor": 0.25 + 0.6 * min(since, 8) / 8, "major": 0.97}[mark]
            pause = rng.random() < chance
            rows.append({"utterance": f"u{u}", "speaker": "female" if u % 2 else "male", "mark": mark, "pause": pause,
                             "gap": (0.2 if mark != "major" else 0.5) * rng.uniform(0.8, 1.2) if pause else 0.03, "words_since": since,
                             "syllables_since": since_syl, "words_until": rng.randint(1, 6), "words_left": n - i - 1, "position": (i + 1) / n,
                             "words_total": n, "left_syllables": 2, "right_syllables": 2, "sure": True})
            if mark != "none":
                since = since_syl = 0
    train, test = [r for r in rows if r["speaker"] == "female"], [r for r in rows if r["speaker"] == "male"]
    table, model = M.evaluate(train, test)
    assert table["logistic"]["log_loss"] < table["rates"]["log_loss"] < table["marks"]["log_loss"] + 1     # it uses the run length
    assert table["logistic"]["auc"] > 0.9 and set(model["features"]) == set(P.FEATURES)
    late = {"mark": "minor", "words_since": 8, "syllables_since": 16, "words_until": 3, "words_left": 3, "position": 0.7, "words_total": 12, "left_syllables": 2, "right_syllables": 2}
    early = dict(late, words_since=1, syllables_since=2)
    assert P.predict(model, late)[0] > P.predict(model, early)[0]                      # a comma after a long run pauses more
    assert 0.1 < P.predict(model, dict(late, mark="major"))[1] < 1.0
