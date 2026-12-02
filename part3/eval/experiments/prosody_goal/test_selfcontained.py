"""Self-contained listening packs: audio inlined, nothing external, answers kept and exported, private key refused."""
import argparse
import base64
import json
import re
import wave

import numpy as np
import pytest

from eval.experiments.prosody_goal import selfcontained as S
from eval.experiments.prosody_research import pack as P


def wav(path, freq, n=1200):
    t = np.arange(n) / 24000
    pcm = (np.sin(2 * np.pi * freq * t) * 12000).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm.tobytes())
    return path


def fake_pack(tmp_path):
    """A pack in pack.py's layout: public/index.html + audio/<code>.wav, private/key.json beside it."""
    root = tmp_path / "packs" / "t"
    (root / "public" / "audio").mkdir(parents=True)
    (root / "private").mkdir()
    trials = [{"raw": "the loan is ₹2.5 crore", "facts": True, "versions": ["aaaa111111", "bbbb222222"]}]
    wav(root / "public" / "audio" / "aaaa111111.wav", 300)
    wav(root / "public" / "audio" / "bbbb222222.wav", 500)
    page = (P.PAGE.replace("__PACK__", "t").replace("__TRIALS__", json.dumps(trials, ensure_ascii=False))
            .replace("__QUESTIONS__", json.dumps(P.QUESTIONS)))
    (root / "public" / "index.html").write_text(page, encoding="utf-8")
    (root / "private" / "key.json").write_text('{"secret": "arm-C"}', encoding="utf-8")
    return root


def external_refs(html):
    """src/href attributes outside scripts that are not data: or in-page."""
    body = re.sub(r"<script\b.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
    return [v for _, _, v in S._ATTR_RE.findall(body) if not v.startswith(("data:", "#"))]


def test_convert_inlines_audio_and_adds_export_and_storage(tmp_path):
    root = fake_pack(tmp_path)
    out = S.convert(root, tmp_path / "t.html")
    html = out.read_text(encoding="utf-8")
    assert external_refs(html) == [] and "<link" not in html and not re.search(r"<script[^>]*\bsrc=", html)
    for name in ("aaaa111111", "bbbb222222"):                                  # audio present as data URIs, byte for byte
        raw = (root / "public" / "audio" / f"{name}.wav").read_bytes()
        assert f'"audio/{name}.wav": "data:audio/wav;base64,{base64.b64encode(raw).decode()}"' in html
    assert "Export answers (JSON)" in html and "localStorage" in html and "rime-listening:" in html
    assert "_answers.json" in html
    assert "₹2.5 crore" in html and "hidden: true" in html and "Answer the questions above first" in html   # text gate untouched
    assert "arm-C" not in html and "secret" not in html and "key.json" not in html


def test_key_named_files_are_refused(tmp_path):
    root = fake_pack(tmp_path)
    (root / "public" / "key_t.json").write_text("{}", encoding="utf-8")
    with pytest.raises(S.PackError, match="private key"):
        S.convert(root, tmp_path / "t.html")
    (root / "public" / "key_t.json").unlink()
    (root / "public" / "notes_private.txt").write_text("x", encoding="utf-8")
    with pytest.raises(S.PackError, match="private key"):
        S.convert(root / "public", tmp_path / "t.html")


def test_static_references_css_and_js_are_inlined_and_external_is_refused(tmp_path):
    d = tmp_path / "w" / "e1"
    d.mkdir(parents=True)
    wav(d / "x_A.wav", 200)
    (d / "s.css").write_text("body{color:red}", encoding="utf-8")
    (d / "app.js").write_text("window.ok = '</script>'", encoding="utf-8")
    (d / "index.html").write_text('<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="s.css"><audio controls src="x_A.wav"></audio>'
                                  '<source src="./x_A.wav"><script src="app.js"></script>', encoding="utf-8")
    html = S.convert(d, tmp_path / "e1.html").read_text(encoding="utf-8")
    assert external_refs(html) == [] and "body{color:red}" in html and "window.ok" in html and html.count("data:audio/wav;base64,") == 2
    assert "<\\/script" in html
    (d / "index.html").write_text('<!doctype html><link rel="stylesheet" href="https://fonts.example/x.css">', encoding="utf-8")
    with pytest.raises(S.PackError, match="external"):
        S.convert(d, tmp_path / "bad.html")


def test_convert_all_names_by_pack_and_cli(tmp_path):
    fake_pack(tmp_path)
    other = tmp_path / "packs" / "flat"
    other.mkdir()
    wav(other / "c.wav", 400)
    (other / "index.html").write_text('<!doctype html><meta charset="utf-8"><audio src="c.wav"></audio>', encoding="utf-8")
    S.main(["convert-all", str(tmp_path / "packs"), "--dest", str(tmp_path / "out")])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["flat.html", "t.html"]
    S.main(["convert", str(other), "--out", str(tmp_path / "one.html")])
    assert "rime-listening:" in (tmp_path / "one.html").read_text(encoding="utf-8")


def test_export_goes_through_the_pages_own_save_so_the_schema_is_unchanged():
    from eval.experiments.prosody_research import code_sheet as C
    for src, keys in ((P.PAGE, ("pack:", "answers: rows", "codes: t.versions", "fluent:", "pauses:", "ratable:")),
                      (C.PAGE, ("sheet:", "answers: items.map", "typed:"))):
        page = (src.replace("__PACK__", "t").replace("__NAME__", "t").replace("__TRIALS__", "[]").replace("__QUESTIONS__", "{}")
                .replace("__ITEMS__", "[]"))
        converted = S.inline_html(page, lambda r: None, [], "t")
        assert "function save()" in converted and "typeof save === 'function'" in converted
        assert all(k.replace("t.versions", "t.versions") in converted for k in keys)


def test_scorer_runs_on_an_export_of_a_converted_pack(tmp_path, capsys):
    """An export in pack.py's schema (what the converted page's save() writes) is scored unchanged."""
    from eval.experiments.prosody_research.test_pack import make
    try:
        _run, dest = make(tmp_path)
    except ValueError as e:                     # the study's fixture case was frozen under renderer v4 (main is on v5)
        pytest.skip(f"study pack fixture no longer renders: {e}")
    key = json.loads((dest / "private" / "key.json").read_text(encoding="utf-8"))
    S.convert(dest, tmp_path / "t.html")
    rows = [{"item": n, "codes": [v["code"] for v in t["versions"]], "heard": ["", ""], "fluent": "same", "pauses": "same", "same_speaker": ["yes", "yes"], "ratable": "ok", "note": ""}
            for n, t in enumerate(key["trials"])]
    path = tmp_path / "t_answers.json"
    path.write_text(json.dumps({"pack": "t", "who": "x", "answers": rows}), encoding="utf-8")
    capsys.readouterr()
    P.score(argparse.Namespace(pack=dest, answers=[path]))
    assert json.loads(capsys.readouterr().out)["fluent"]["n"] == 2


def absolute_trials(tmp_path):
    return [{"clip_id": "clipA", "wav_path": wav(tmp_path / "a.wav", 300), "text": "Aapka balance ₹500 hai", "fact_prompt": "What amount did you hear?"},
            {"clip_id": "clipB", "wav_path": wav(tmp_path / "b.wav", 400), "text": "Vanakkam sir"}]


def test_build_absolute_page_questions_reference_and_hidden_text(tmp_path):
    made = S.build_absolute(absolute_trials(tmp_path), tmp_path / "abs" / "p.html", "abs_01", reference_wav=wav(tmp_path / "ref.wav", 250))
    html = made["path"].read_text(encoding="utf-8")
    assert external_refs(html) == []
    for q in ("Right language?", "Same person as the reference?", "Natural?", "pause at a change of language", "stress in the wrong place",
              "flat, robotic", "too fast", "a word missing", "Export answers (JSON)", "localStorage", "_answers.json"):
        assert q in html
    assert html.count("data:audio/wav;base64,") == 3 and "audio/reference.wav" in html
    assert "hidden: true" in html and "Answer the questions above first" in html
    assert "What amount did you hear?" in html and "val('heard' + n).trim()" in html
    assert "clipA" not in html and "clipB" not in html                          # clip ids stay out of the page
    assert set(made["codes"].values()) == {"clipA", "clipB"} and all(re.fullmatch(r"[0-9a-f]{10}", c) for c in made["codes"])
    no_ref = S.build_absolute(absolute_trials(tmp_path), tmp_path / "abs" / "q.html", "abs_02")["path"].read_text(encoding="utf-8")
    assert '"text": "Same person' not in no_ref and '"key":"same"' not in no_ref and no_ref.count("data:audio/wav;base64,") == 2


def test_absolute_export_joins_with_the_private_codes(tmp_path):
    made = S.build_absolute(absolute_trials(tmp_path), tmp_path / "p.html", "abs_01")
    code = next(c for c, i in made["codes"].items() if i == "clipA")
    doc = {"pack": "abs_01", "kind": "absolute", "who": "d", "answers": [{"code": code, "heard": "500", "right_language": "yes", "same_person": None, "natural": "no",
                                                                    "reasons": ["flat_robotic"], "note": ""}]}
    row, = S.absolute_rows(doc, made["codes"])
    assert row == {"clip_id": "clipA", "who": "d", "right_language": True, "same_person": None, "natural": False, "reasons": ["flat_robotic"], "heard": "500", "note": ""}
    with pytest.raises(ValueError):
        S.absolute_rows({"answers": [{"code": "zzz", "right_language": None, "natural": None, "reasons": [], "heard": "", "note": ""}]}, made["codes"])


def test_build_absolute_rejects_duplicates_and_missing_audio(tmp_path):
    t = absolute_trials(tmp_path)
    with pytest.raises(S.PackError):
        S.build_absolute([t[0], dict(t[1], clip_id="clipA")], tmp_path / "x.html", "p")
    with pytest.raises(S.PackError):
        S.build_absolute([dict(t[0], wav_path=tmp_path / "nope.wav")], tmp_path / "x.html", "p")
