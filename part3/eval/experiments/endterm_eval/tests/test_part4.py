"""part4: the manifest has one row per clip in judge.py's order, and the report joins the scores back to every system."""
import csv
import json

from eval.experiments.endterm_eval import part4
from eval.runner.audio import clip_key


def _run(tmp_path):
    run, voice = tmp_path / "run", tmp_path / "voice"
    (run / "wav").mkdir(parents=True)
    voice.mkdir()
    for lang in ("hi", "ta"):
        (voice / f"{lang}.wav").write_bytes(b"")
    items = [{"id": "t1", "pair": "ta-en", "oracle": "ஒன்று"}, {"id": "h1", "pair": "hi-en", "oracle": "एक"},
             {"id": "h2", "pair": "hi-en", "oracle": "दो"}]
    (run / "items.json").write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    ours = {"t1": "ஒன்று ", "h1": "एक", "h2": "दो बजे"}                   # t1, h1: the oracle's text (one clip each, shared)
    base = {"t1": "one\n", "h1": "एक बजे", "h2": ""}                       # h2: empty completion, never spoken
    for s, T in (("spans@e2e", ours), ("baseline@e2e", base)):
        (run / f"trace_{s}.jsonl").write_text("".join(json.dumps({"id": i, "output": t}, ensure_ascii=False) + "\n" for i, t in T.items()),
                                              encoding="utf-8")
    (run / "tts.json").write_text(json.dumps({"bridge": True, "voice": {"dir": str(voice)}, "settings": {"seed": 4}}), encoding="utf-8")
    for pair, t in [("ta-en", "ஒன்று"), ("hi-en", "एक"), ("hi-en", "दो"), ("hi-en", "दो बजे"), ("ta-en", "one\n"), ("hi-en", "एक बजे")]:
        (run / "wav" / f"{clip_key(pair, t)}.wav").write_bytes(b"")
    return run


def test_manifest_one_row_per_clip_sorted_by_language(tmp_path):
    run = _run(tmp_path)
    part4.manifest(run, ["spans@e2e", "baseline@e2e", "oracle"])
    with open(run / "part4/manifest.csv", encoding="utf-8") as _fh:
        man = list(csv.DictReader(_fh))
    with open(run / "part4/rows.csv", encoding="utf-8") as _fh:
        rows = list(csv.DictReader(_fh))
    assert len(rows) == 8                                                    # 3 ours + 2 baseline + 3 oracle
    assert len(man) == len({r["key"] for r in rows}) == 6                    # shared texts are one clip
    assert [m["language"] for m in man] == sorted(m["language"] for m in man)
    assert {m["clip_id"]: m["text"] for m in man}[clip_key("ta-en", "one\n")] == "one\n"   # Appendix C: the completion unchanged
    assert all(m["reference_audio_path"].endswith(f"/{m['language']}.wav") for m in man)


def test_report_joins_scores_to_every_system(tmp_path):
    run = _run(tmp_path)
    part4.manifest(run, ["spans@e2e", "baseline@e2e", "oracle"])
    with open(run / "part4/manifest.csv", encoding="utf-8") as _fh:
        man = list(csv.DictReader(_fh))
    with open(run / "part4/scores.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "criterion", "score", "predicted_word"])
        for k, m in enumerate(man):
            for c in part4.CRITERIA:
                w.writerow([m["clip_id"], c, k / 10, ""])
    S, _pair = part4.load(run)
    assert set(S) == {"spans@e2e", "baseline@e2e", "oracle"}
    assert S["spans@e2e"]["naturalness"]["t1"] == S["oracle"]["naturalness"]["t1"]   # one clip, one score
    assert set(S["baseline@e2e"]["pronunciation"]) == {"t1", "h1"}
    text = "\n".join(part4.table(run))
    assert "| baseline@e2e | 2 |" in text and "spans@e2e − system" in text


def test_guarded_run_keys_the_text_the_voice_was_given(tmp_path):
    from frontend.common.sanitize import voice_text
    run = _run(tmp_path)
    (run / "trace_spans@e2e.jsonl").write_text(json.dumps({"id": "h2", "output": "दो बजे 🙂"}) + "\n", encoding="utf-8")
    (run / "meta_spans@e2e.json").write_text(json.dumps({"settings": {"voice_guard": True}}), encoding="utf-8")
    (run / "meta_baseline@e2e.json").write_text(json.dumps({"settings": {"voice_guard": True}}), encoding="utf-8")
    rows = {(r["system"], r["id"]): r for r in part4.spoken_rows(run, ["spans@e2e", "baseline@e2e"])}
    assert voice_text("दो बजे 🙂") == "दो बजे" and rows[("spans@e2e", "h2")]["key"] == clip_key("hi-en", "दो बजे")
    assert rows[("baseline@e2e", "t1")]["text"] == "one\n"                   # the baseline is never guarded


def test_arm_traced_system_is_compared_with_ours_in_the_headline(tmp_path):
    head, arm = _run(tmp_path / "h"), _run(tmp_path / "a")
    (arm / "trace_baseline@e2e.jsonl").unlink()
    (arm / "trace_spans@e2e.jsonl").rename(arm / "trace_spans_noplan@e2e.jsonl")
    assert part4.traced(arm) == ["spans_noplan@e2e"]
    for run, systems in ((head, ["spans@e2e", "baseline@e2e", "oracle"]), (arm, ["traced"])):
        part4.manifest(run, systems)
        with open(run / "part4/manifest.csv", encoding="utf-8") as _fh:
            man = list(csv.DictReader(_fh))
        with open(run / "part4/scores.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["clip_id", "criterion", "score", "predicted_word"])
            w.writerows([m["clip_id"], c, 1.0, ""] for m in man for c in part4.CRITERIA)
    text = "\n".join(part4.across(head, arm))
    assert "| spans_noplan@e2e − spans@e2e | +0.000" in text


def test_gold_text_is_every_system_reference_in_its_own_folder(tmp_path):
    run = _run(tmp_path)
    part4.manifest(run, ["spans@e2e", "baseline@e2e", "oracle"], text="gold")
    assert not (run / "part4").exists()
    with open(run / "part4_gold/manifest.csv", encoding="utf-8") as _fh:
        man = {m["clip_id"]: m["text"] for m in csv.DictReader(_fh)}
    assert man[clip_key("ta-en", "one\n")] == "ஒன்று"                       # the baseline's clip, judged against the gold text
    assert man[clip_key("hi-en", "दो बजे")] == "दो"
    with open(run / "part4_gold/rows.csv", encoding="utf-8") as _fh:
        rows = list(csv.DictReader(_fh))
    with open(run / "part4_gold/scores.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "criterion", "score", "predicted_word"])
        w.writerows([k, c, 0.5, ""] for k in man for c in part4.CRITERIA)
    S, _ = part4.load(run, "gold")
    assert len(rows) == 8 and set(S["baseline@e2e"]["naturalness"]) == {"t1", "h1"}
    assert "judged against the gold text" in "\n".join(part4.table(run, "gold"))
