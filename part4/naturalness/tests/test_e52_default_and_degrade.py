"""The CLI defaults to e31_raw (headline); e52 is supplementary and degrades to e31_raw loudly when the auxiliary features are missing (no model loaded)."""
import csv
import sys

import numpy as np
import pytest
import soundfile as sf

import naturalness.score as N


@pytest.fixture
def manifest(tmp_path):
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 2) / 16000
    wav = (0.1 * np.sin(2 * np.pi * 150 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.01 * rng.standard_normal(len(t))).astype("float32")
    sf.write(tmp_path / "a.wav", wav, 16000)
    sf.write(tmp_path / "b.wav", wav, 16000)
    man = tmp_path / "m.csv"
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "audio_path", "language", "text"])
        w.writerow(["a", "a.wav", "Hindi", "x"])
        w.writerow(["b", "b.wav", "Tamil", "x"])
    return man


def run(man, tmp_path, monkeypatch, extra=()):
    monkeypatch.setattr(N, "_discontinuity_penalty", lambda wave, sr=16000: 0.0)
    out = tmp_path / "s.csv"
    monkeypatch.setattr(sys, "argv", ["x", "--input_manifest", str(man), "--output_scores", str(out), *extra])
    assert N.main() == 0
    return {r["clip_id"]: float(r["score"]) for r in csv.DictReader(open(out, encoding="utf-8"))}


def test_default_model_is_e31_raw(monkeypatch):
    import argparse
    seen = {}
    orig = argparse.ArgumentParser.parse_args

    def spy(self, *a, **k):
        ns = orig(self, *a, **k)
        seen["model"] = ns.model
        raise SystemExit(0)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", spy)
    monkeypatch.setattr(sys, "argv", ["x", "--input_manifest", "m", "--output_scores", "o"])
    with pytest.raises(SystemExit):
        N.main()
    assert seen["model"] == "e31_raw"


def test_missing_auxiliary_per_clip_falls_back_to_e31_loudly(manifest, tmp_path, monkeypatch, capsys):
    def e52(models_dir, aux, rows, base):
        def fn(wave, lang, clip_id):
            if clip_id == "a":
                raise N.AuxiliaryUnavailable("missing Audiobox pc/pq for a")
            return 4.25
        return fn

    monkeypatch.setattr(N, "load_e52_scorer", e52)
    monkeypatch.setattr(N, "load_e10b_anc0_scorer", lambda d, name="e10b_anc0": (lambda wave, lang: 2.5))
    sc = run(manifest, tmp_path, monkeypatch, ("--model", "e52"))
    assert sc == {"a": 2.5, "b": 4.25}
    err = capsys.readouterr().err
    assert "[e52->e31_raw] a:" in err and "1 of 2 clips were scored with e31_raw" in err


def test_e52_load_failure_degrades_whole_run_loudly(manifest, tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("audiobox_aesthetics is not installed and .venv_indicf5 was not found")

    monkeypatch.setattr(N, "load_e52_scorer", boom)
    monkeypatch.setattr(N, "load_e10b_anc0_scorer", lambda d, name="e10b_anc0": (lambda wave, lang: 2.0))
    sc = run(manifest, tmp_path, monkeypatch, ("--model", "e52"))
    assert sc == {"a": 2.0, "b": 2.0}
    assert "DEGRADING THE WHOLE RUN to e31_raw" in capsys.readouterr().err


def test_no_auxiliary_env_does_not_crash_loader(tmp_path, monkeypatch, capsys):
    """Real load_e52_scorer with no cache, no audiobox package and no .venv_indicf5: warns instead of raising."""
    import builtins
    real_import = builtins.__import__

    def no_audiobox(name, *a, **k):
        if name.startswith("audiobox_aesthetics"):
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_audiobox)
    monkeypatch.chdir(tmp_path)                       # no .venv_indicf5 here
    (tmp_path / "w.wav").write_bytes(b"")
    stub = type(sys)("stub")
    for mod in ("naturalness.exp_e42_dsp", "naturalness.exp_e52_principled", "naturalness.extract_early",
                "naturalness.train_e10b_anc0"):
        monkeypatch.setitem(sys.modules, mod, type(sys)(mod))
    sys.modules["naturalness.exp_e42_dsp"].extract_dsp_vec = None
    sys.modules["naturalness.exp_e52_principled"].score_e52_features = None
    sys.modules["naturalness.extract_early"].EarlyMms = lambda: None
    sys.modules["naturalness.train_e10b_anc0"].score_arrays = None
    monkeypatch.setattr(N, "UtmosScorer", lambda: None)
    import json
    md = tmp_path / "models"
    md.mkdir()
    np.savez(md / "naturalness_e52.npz", a=np.zeros(1))
    np.savez(md / "naturalness_e31_raw.npz", a=np.zeros(1))
    (md / "naturalness_e52_meta.json").write_text("{}")
    (md / "naturalness_e31_raw_meta.json").write_text(json.dumps({"z": {}}))
    fn = N.load_e52_scorer(md, None, [{"clip_id": "w", "audio_path": str(tmp_path / "w.wav")}], tmp_path)
    assert callable(fn)
    assert "Audiobox auxiliary environment unavailable" in capsys.readouterr().err
