"""eval.runner.generate: the end-term outputs. FAKE=1 loads no model (echo frontend, echo completion, a sine tone for Part 2's voice)."""
import csv
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from eval.runner import frontends, store
from eval.runner import generate as G
from eval.runner import part2_frozen as P2
from eval.scoring import appendix_a as A

REPO = Path(__file__).resolve().parents[2]
STAND_IN = [REPO / "eval/data/handwritten/submission/inputs" / f"{p}.jsonl" for p in G.PAIRS]


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    monkeypatch.setenv("FAKE", "1")


@pytest.fixture
def voice(tmp_path):
    """the pooled speaker's enrollment, one clip per language (Part 2 transcribes it and builds the anchor itself)"""
    d = tmp_path / "voice"
    d.mkdir()
    for lang in ("hi", "ta"):
        sf.write(d / f"{lang}.wav", G.tone(1 if lang == "hi" else 2), 16000)
    return d


@pytest.fixture
def pooled(tmp_path):
    """two teams' replies, 30 a pair each, one file per pair with a team column"""
    paths = []
    for pair in G.PAIRS:
        p = tmp_path / f"{pair}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for team in ("T0", "T1"):
                f.writelines(json.dumps({"id": f"r{i}", "team": team, "text": f"{pair} reply {i}"}, ensure_ascii=False) + "\n" for i in range(30))
        paths.append(str(p))
    return paths


def run(tmp_path, inputs, voice, *extra, out="out"):
    return G.main(["--inputs", *map(str, inputs), "--seed", "7", "--prompt-dir", str(voice), "--out", str(tmp_path / out), *extra])


def test_selection_matches_appendix_a_on_the_stand_in(tmp_path, voice):
    assert run(tmp_path, STAND_IN, voice, "--system", "ours") == 0
    sel = json.loads((tmp_path / "out/selection.json").read_text(encoding="utf-8"))
    for pair, path in zip(G.PAIRS, STAND_IN):
        with open(path, encoding="utf-8") as opened:
            ids = [json.loads(l)["id"] for l in opened if l.strip()]
        assert sel["selected"][pair] == A.select(7, f"part3_replies_{pair}", ids, 25)
        assert len(sel["selected"][pair]) == min(25, len(ids))
    assert sel["seed"] == 7 and set(sel["inputs"]) == {Path(x).name for x in STAND_IN} and sel["speaker"] is None   # no machine path


def test_selection_with_teams_excludes_ours_and_picks_a_speaker(tmp_path, pooled, voice):
    spk = tmp_path / "speakers.txt"
    spk.write_text("T0/s1\nT1/s1\nT1/s2\n\n", encoding="utf-8")
    assert run(tmp_path, pooled, voice, "--team-key", "team", "--exclude-team", "T0", "--speakers", str(spk), "--system", "ours") == 0
    sel = json.loads((tmp_path / "out/selection.json").read_text(encoding="utf-8"))
    ids = [A.pooled_id(t, f"r{i}") for t in ("T0", "T1") for i in range(30)]
    for pair in G.PAIRS:
        assert sel["selected"][pair] == A.select(7, f"part3_replies_{pair}", ids, 25, "T0")
        assert all(i.startswith("T1/") for i in sel["selected"][pair])
    assert sel["speaker"] == A.select(7, "part3_speaker", ["T0/s1", "T1/s1", "T1/s2"], 1, "T0")[0] and sel["speaker"].startswith("T1/")
    assert sel["exclude_team"] == "T0"


def test_pair_from_file_name_or_id_prefix_or_column(tmp_path):
    a = tmp_path / "pool_ta_en.csv"
    a.write_text("id,text,lang\nx1,hello,HI\nx2,world,\n", encoding="utf-8")
    b = tmp_path / "misc.jsonl"
    b.write_text(json.dumps({"id": "hi-en:3", "text": "t"}) + "\n", encoding="utf-8")
    assert [r["pair"] for r in G.read_inputs([a, b])] == ["ta-en", "ta-en", "hi-en"]
    assert next(r["pair"] for r in G.read_inputs([a], pair_key="lang")) == "hi-en"
    with pytest.raises(SystemExit):
        G.read_inputs([_write(tmp_path / "nopair.jsonl", '{"id": "9", "text": "t"}\n')])


def _write(p, s):
    p.write_text(s, encoding="utf-8")
    return p


def test_reply_seed_is_part2s_seed_for_of_the_reply_key(monkeypatch):
    """Part 2's include.text.seed_for(key) = int(sha1(f"{P2_SEED}|{key}")[:8], 16), P2_SEED 42 by default"""
    import hashlib
    monkeypatch.delenv("P2_SEED", raising=False)
    want = int(hashlib.sha1("42|part3|7|hi-en|T1/r3".encode()).hexdigest()[:8], 16)
    assert G.reply_seed(7, "hi-en", "T1/r3") == P2.p2_seed("part3|7|hi-en|T1/r3") == want
    assert G.reply_seed(7, "hi-en", "T1/r3") != G.reply_seed(7, "ta-en", "T1/r3")          # a pair's pooled ID: two pairs may share one


def test_reply_seed_equals_part2s_own_code_when_it_is_beside_us():
    """code.zip layout (part2/ next to part3/): Part 2's seed_for gives the same seed"""
    root = P2.repo()
    if not (root / "include" / "text.py").is_file():
        pytest.skip("Part 2's code is not beside this repository")
    import subprocess
    import sys
    got = subprocess.run([sys.executable, "-c", "from include.text import seed_for; print(seed_for('part3|7|hi-en|T1/r3'))"], cwd=root,
                         capture_output=True, text=True, check=True, env={"PATH": "/usr/bin:/bin"}).stdout.strip()
    assert int(got) == G.reply_seed(7, "hi-en", "T1/r3")


def test_reply_seed_is_stable_and_shared_by_both_systems(tmp_path, voice):
    assert G.reply_seed(7, "hi-en", "T1/r3") == G.reply_seed(7, "hi-en", "T1/r3")
    assert G.reply_seed(7, "hi-en", "T1/r3") != G.reply_seed(7, "hi-en", "T1/r4") and G.reply_seed(7, "hi-en", "T1/r3") != G.reply_seed(8, "hi-en", "T1/r3")
    assert run(tmp_path, STAND_IN, voice) == 0
    with open(tmp_path / "out/manifest.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by = {}
    for r in rows:
        by.setdefault((r["pair"], r["pooled_id"]), set()).add(r["seed"])
    assert all(len(v) == 1 for v in by.values()) and all(int(next(iter(v))) == G.reply_seed(7, k[0], k[1]) for k, v in by.items())


def test_fake_run_both_writes_everything_and_check_passes(tmp_path, pooled, voice):
    assert run(tmp_path, pooled, voice, "--team-key", "team", "--exclude-team", "T0") == 0
    out = tmp_path / "out"
    wavs = sorted(p for s in G.SYSTEMS for p in (out / s).rglob("*.wav"))
    assert len(wavs) == 2 * 2 * 25
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    pid = sel["selected"]["hi-en"][0]
    assert (out / "ours/hi-en" / (pid.replace("/", "__") + ".wav")).exists() and (out / "baseline/ta-en").is_dir()
    with open(out / "manifest.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 100 and list(rows[0]) == list(G.COLUMNS)
    assert rows[0]["system"] == "ours" and rows[0]["pooled_id"] == sel["selected"]["hi-en"][0]    # selection order
    r = rows[0]
    assert r["text"].startswith("hi-en reply") and r["sha256"] == G.sha256_file(out / r["wav"]) and float(r["seconds"]) >= 0.3
    meta = json.loads((out / "generate_meta.json").read_text(encoding="utf-8"))
    assert meta["systems"] == ["ours", "baseline"] and "settings" in meta and "git_commit" in meta and set(meta["prompt_sha256"]) == {"hi.wav", "ta.wav"}
    assert meta["voice"]["bridge"] is False and not any(str(v).startswith("/") for v in meta["models"].values())     # no machine path
    assert (out / "baseline_completions.jsonl").exists()
    assert G.check(out) == [] and G.main(["--out", str(out), "--check"]) == 0


def test_part2_batch_carries_text_key_and_enrollment(tmp_path, pooled, voice):
    assert run(tmp_path, pooled, voice, "--team-key", "team", "--exclude-team", "T0") == 0
    out = tmp_path / "out"
    with open(out / "part2/items.csv", encoding="utf-8") as opened:
        items = list(csv.DictReader(opened))
    with open(out / "manifest.csv", encoding="utf-8") as opened:
        rows = {(r["system"], r["pair"], r["pooled_id"]): r for r in csv.DictReader(opened)}
    assert len(items) == len(rows) == 100 and list(items[0]) == list(P2.COLUMNS)
    assert len({i["out"] for i in items}) == 100 and len({i["key"] for i in items}) == 50       # one key per reply (pair, id), both systems
    for (system, pair, pid), r in rows.items():
        it = [i for i in items if i["out"].startswith(f"clips/{system}__{pair}__{pid.replace('/', '__')}__")]
        assert len(it) == 1 and it[0]["text"] == r["text"] and it[0]["key"] == P2.reply_key(7, pair, pid)
        assert int(r["seed"]) == P2.p2_seed(it[0]["key"]) == G.reply_seed(7, pair, pid)
        lang = pair[:2]
        assert it[0]["lang"] == lang and it[0]["enroll_lang"] == lang and it[0]["enrollment"] == f"enroll/{lang}.wav"
    for i in items:                                                                     # relative paths only: no machine path
        assert not i["enrollment"].startswith("/") and not i["out"].startswith("/")
    for lang in ("hi", "ta"):
        assert G.sha256_file(out / "part2/enroll" / f"{lang}.wav") == G.sha256_file(voice / f"{lang}.wav")
    assert not list((out / "part2/clips").glob("*.wav"))                               # every clip moved to its place
    assert json.loads((out / "part2_run.json").read_text(encoding="utf-8"))["rc"] == 0


def test_one_enrollment_serves_both_pairs(tmp_path, pooled):
    d = tmp_path / "one"
    d.mkdir()
    sf.write(d / "en.wav", G.tone(3), 16000)
    assert run(tmp_path, pooled, d, "--team-key", "team", "--exclude-team", "T0", "--system", "ours") == 0
    with open(tmp_path / "out/part2/items.csv", encoding="utf-8") as opened:
        items = list(csv.DictReader(opened))
    assert {(i["lang"], i["enroll_lang"], i["enrollment"]) for i in items} == {("hi", "en", "enroll/en.wav"), ("ta", "en", "enroll/en.wav")}


def test_a_prompt_dir_with_no_clip_or_the_wrong_two_is_refused(tmp_path, pooled):
    d = tmp_path / "v"
    d.mkdir()
    with pytest.raises(SystemExit, match="no enrollment"):
        run(tmp_path, pooled, d, "--team-key", "team")
    sf.write(d / "hi.wav", G.tone(1), 16000)
    sf.write(d / "en.wav", G.tone(2), 16000)
    with pytest.raises(SystemExit, match="no ta.wav"):
        run(tmp_path, pooled, d, "--team-key", "team")


STUB = """#!/usr/bin/env bash
# a stand-in for part2/scripts/run_inference.sh: checks the arguments, writes one 24 kHz tone per batch row, as the real one does
set -euo pipefail
[ "$1" = --batch ] && [ "$3" = --out-dir ] && [ "$5" = --system ] && [ "$6" = final ] || { echo "bad args: $*" >&2; exit 2; }
echo "$*" >> "$(dirname "$0")/calls.txt"
"$STUB_PY" - "$2" "$4" <<'PY'
import csv, sys
from pathlib import Path
import numpy as np, soundfile as sf
batch, out = Path(sys.argv[1]), Path(sys.argv[2])
for r in csv.DictReader(open(batch, encoding="utf-8")):
    assert (batch.parent / r["enrollment"]).is_file(), r["enrollment"]
    o = out / r["out"]
    if o.exists():
        continue
    o.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(12000) / 24000
    sf.write(o, (0.3 * np.sin(2 * np.pi * (200 + len(r["text"])) * t)).astype(np.float32), 24000)
    print("  wrote", r["out"], flush=True)
PY
"""


def test_real_path_calls_part2s_script_and_resumes(tmp_path, pooled, voice, monkeypatch, capsys):
    """FAKE off, through a stand-in for Part 2's run_inference.sh (the baseline system: its completions are cached, no server)"""
    import sys
    root = tmp_path / "part2"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts/run_inference.sh").write_text(STUB, encoding="utf-8")
    monkeypatch.setenv("P2_REPO", str(root))
    monkeypatch.setenv("STUB_PY", sys.executable)
    monkeypatch.delenv("FAKE")
    rows = G.read_inputs(pooled, team_key="team")
    sel = G.make_selection(rows, 7, "T0")["selected"]
    by = {(r["pair"], r["pooled_id"]): r for r in rows}
    out = tmp_path / "out"
    out.mkdir()
    with open(out / "baseline_completions.jsonl", "w", encoding="utf-8") as f:
        for pair, ids in sel.items():
            for pid in ids:
                body = G.baseline_body(G.BASELINE_MODEL, by[pair, pid]["text"])
                f.write(json.dumps({"pooled_id": pid, "pair": pair, "request_sha1": G._request_sha(body), "completion": "spoken " + pid}) + "\n")
    args = ("--team-key", "team", "--exclude-team", "T0", "--system", "baseline")
    assert run(tmp_path, pooled, voice, *args) == 0
    calls = (root / "scripts/calls.txt").read_text(encoding="utf-8").splitlines()
    assert len(calls) == 1 and calls[0].endswith("--system final")
    assert G.check(out) == [] and len(list(out.glob("baseline/*/*.wav"))) == 50
    assert "[part2]" in capsys.readouterr().out                                        # Part 2's output is shown
    assert run(tmp_path, pooled, voice, *args) == 0                                    # nothing to make: Part 2 is not called
    assert len((root / "scripts/calls.txt").read_text(encoding="utf-8").splitlines()) == 1


def test_real_path_needs_part2s_script(tmp_path, pooled, voice, monkeypatch):
    monkeypatch.setenv("P2_REPO", str(tmp_path / "nowhere"))
    monkeypatch.delenv("FAKE")
    with pytest.raises(SystemExit, match="run_inference.sh"):
        run(tmp_path, pooled, voice, "--team-key", "team", "--system", "baseline")


def test_check_flags_deleted_silenced_and_altered(tmp_path, pooled, voice, capsys):
    assert run(tmp_path, pooled, voice, "--team-key", "team", "--exclude-team", "T0") == 0
    out = tmp_path / "out"
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))["selected"]
    f = lambda s, i: out / s / "hi-en" / (sel["hi-en"][i].replace("/", "__") + ".wav")
    f("ours", 0).unlink()
    sf.write(f("ours", 1), np.zeros(8000, dtype=np.float32), 24000)
    sf.write(f("baseline", 2), G.tone(999), 24000)                                     # a different, audible clip
    sf.write(f("baseline", 3), G.tone(5), 16000)                                       # another sample rate
    f("ours", 4).write_bytes(b"not a wav")
    flags = G.check(out)
    text = "\n".join(flags)
    assert f"ours hi-en {sel['hi-en'][0]}: missing" in text
    assert f"ours hi-en {sel['hi-en'][1]}: silent" in text
    assert f"baseline hi-en {sel['hi-en'][2]}: sha256 differs" in text and "silent" not in next(l for l in flags if sel["hi-en"][2] in l)
    assert f"baseline hi-en {sel['hi-en'][3]}: sample rate 16000 differs" in text
    assert f"ours hi-en {sel['hi-en'][4]}: unreadable" in text
    assert G.main(["--out", str(out), "--check"]) == 1
    assert "FLAG" in capsys.readouterr().out
    (out / "baseline/ta-en").rename(tmp_path / "gone")
    assert any(l.startswith("baseline ta-en") and "missing" in l for l in G.check(out))


def test_rerun_makes_nothing_new_and_a_crash_resumes(tmp_path, pooled, voice, capsys):
    args = ("--team-key", "team", "--exclude-team", "T0")
    assert run(tmp_path, pooled, voice, *args) == 0
    out = tmp_path / "out"
    stat = {p: (p.stat().st_mtime_ns, G.sha256_file(p)) for p in out.rglob("*.wav")}
    capsys.readouterr()
    assert run(tmp_path, pooled, voice, *args) == 0
    assert "0 to make" in capsys.readouterr().out
    assert {p: (p.stat().st_mtime_ns, G.sha256_file(p)) for p in out.rglob("*.wav")} == stat
    victim = sorted(out.rglob("*.wav"))[3]
    victim.unlink()
    assert run(tmp_path, pooled, voice, *args) == 0
    assert "1 to make" in capsys.readouterr().out and victim.exists()
    assert {p: v for p, v in ((p, (p.stat().st_mtime_ns, G.sha256_file(p))) for p in out.rglob("*.wav")) if p != victim} == {p: v for p, v in stat.items() if p != victim}
    assert G.check(out) == []


def test_a_wav_that_differs_from_the_manifest_is_never_overwritten(tmp_path, pooled, voice):
    args = ("--team-key", "team", "--exclude-team", "T0", "--system", "ours")
    assert run(tmp_path, pooled, voice, *args) == 0
    w = min((tmp_path / "out").rglob("*.wav"))
    sf.write(w, G.tone(999), 24000)
    before = w.read_bytes()
    with pytest.raises(SystemExit):
        run(tmp_path, pooled, voice, *args)
    assert w.read_bytes() == before


def test_a_different_selection_cannot_reuse_an_out_dir(tmp_path, pooled, voice):
    assert run(tmp_path, pooled, voice, "--system", "ours", "--team-key", "team") == 0
    with pytest.raises(SystemExit):
        G.main(["--inputs", *pooled, "--seed", "8", "--team-key", "team", "--prompt-dir", str(voice), "--out", str(tmp_path / "out")])


# ------------------------------------------------------------------------------------------------ the baseline request
REPLY = "आपका balance Rs. 4,500 है"
ANSWER = {"choices": [{"message": {"content": "आपका balance चार हजार पाँच सौ रुपये है", "reasoning_content": None}}]}


def _serve(seen):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, self.headers.get("Content-Type"), self.rfile.read(int(self.headers["Content-Length"]))))
            out = json.dumps(ANSWER).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

        def log_message(self, *a): pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_baseline_request_equals_the_benchs(tmp_path, monkeypatch):
    seen = []
    srv = _serve(seen)
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    try:
        for mod in (frontends, store):
            monkeypatch.setattr(mod, "OUT", tmp_path)
        monkeypatch.setattr(frontends, "FAKE", False)
        monkeypatch.setattr(frontends, "LLM_URL", url)
        monkeypatch.setattr(frontends, "BASELINE_MODEL", "sarvam-m")
        monkeypatch.setattr(frontends, "items", lambda level="e2e": [{"id": "a", "pair": "hi-en", "text": REPLY}])
        frontends.Baseline().run("e2e")
        got = G.baseline_completions([{"pooled_id": "T1/a", "pair": "hi-en", "text": REPLY}], tmp_path / "c.jsonl", url, "sarvam-m")
    finally:
        srv.shutdown()
    assert len(seen) == 2 and seen[0] == seen[1]
    assert got == {("hi-en", "T1/a"): ANSWER["choices"][0]["message"]["content"]}
    assert json.dumps(G.baseline_body("sarvam-m", REPLY)).encode() == seen[0][2]


def test_baseline_text_is_the_completion_unchanged_and_cached(tmp_path):
    seen = []
    srv = _serve(seen)
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    note = " आपका balance है\n\nNote: kept.\n"
    ANSWER["choices"][0]["message"]["content"], old = note, ANSWER["choices"][0]["message"]["content"]
    try:
        t = [{"pooled_id": "T1/a", "pair": "hi-en", "text": REPLY}]
        assert G.baseline_completions(t, tmp_path / "c.jsonl", url, "sarvam-m") == {("hi-en", "T1/a"): note}
        assert G.baseline_completions(t, tmp_path / "c.jsonl", "", "sarvam-m") == {("hi-en", "T1/a"): note}     # cached: no server needed
    finally:
        srv.shutdown(); ANSWER["choices"][0]["message"]["content"] = old
    assert len(seen) == 1


# ------------------------------------------------------------------- the organizers' release: one folder per team (2 Dec audit)
def release(tmp_path, teams=("8511", "T0001", "T0002"), n=30):
    """<released>/<team>/part3/inputs/{hi-en,ta-en}.jsonl, the same ids in every team (as the mid-term layout), plus a Part 4 file"""
    root = tmp_path / "released"
    for t in teams:
        d = root / t / "part3" / "inputs"
        d.mkdir(parents=True)
        for pair in G.PAIRS:
            (d / f"{pair}.jsonl").write_text("".join(json.dumps({"id": f"{pair}:{i}", "text": f"{t} {pair} reply {i}"}) + "\n"
                                                    for i in range(n)), encoding="utf-8")
        (root / t / "part4").mkdir()
        (root / t / "part4" / "manifest.csv").write_text("clip_id,audio_path,language\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("as_files", [False, True])
def test_release_folders_pool_by_team_and_leave_ours_out(tmp_path, voice, as_files):
    root = release(tmp_path)
    inputs = sorted(root.glob("*/part3/inputs/*.jsonl")) if as_files else [root]
    assert run(tmp_path, inputs, voice, "--exclude-team", "8511", "--system", "ours") == 0
    sel = json.loads((tmp_path / "out/selection.json").read_text(encoding="utf-8"))
    for pair in G.PAIRS:
        ids = [A.pooled_id(t, f"{pair}:{i}") for t in ("8511", "T0001", "T0002") for i in range(30)]
        assert sel["selected"][pair] == A.select(7, f"part3_replies_{pair}", ids, 25, "8511")      # the hash of team_id/item_id
        assert not any(x.startswith("8511/") for x in sel["selected"][pair]) and sel["excluded"][pair] == 30
    assert sel["teams"] == {t: {"hi-en": 30, "ta-en": 30} for t in ("8511", "T0001", "T0002")}
    assert all(k.endswith(".jsonl") and "part4" not in k for k in sel["inputs"])


def test_exclude_team_without_any_team_is_refused(tmp_path, voice):
    with pytest.raises(SystemExit, match="no candidate has a team"):
        run(tmp_path, STAND_IN, voice, "--exclude-team", "8511", "--system", "ours")


def test_repeated_pooled_ids_are_refused(tmp_path, voice):
    root = release(tmp_path, teams=("T0001",))
    dup = tmp_path / "copy" / "hi-en.jsonl"
    dup.parent.mkdir()
    dup.write_bytes((root / "T0001/part3/inputs/hi-en.jsonl").read_bytes())
    with pytest.raises(SystemExit, match="repeat"):
        run(tmp_path, [root / "T0001/part3/inputs/hi-en.jsonl", dup], voice, "--team", "T0001", "--system", "ours")


def test_outputs_name_no_machine_path(tmp_path, voice):
    root = release(tmp_path)
    assert run(tmp_path, [root], voice, "--exclude-team", "8511", "--system", "ours", "--code-commit", "abc1234") == 0
    for name in ("selection.json", "generate_meta.json", "manifest.csv"):
        text = (tmp_path / "out" / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in text and "/home/" not in text, name
    meta = json.loads((tmp_path / "out/generate_meta.json").read_text(encoding="utf-8"))
    assert meta["argv"][:2] == ["-m", "eval.runner.generate"] and meta["git_commit"] == "abc1234"
    assert meta["argv"][meta["argv"].index("--inputs") + 1] == "." and meta["argv"][meta["argv"].index("--out") + 1] == "out"


def test_pick_speaker_and_the_speaker_check(tmp_path, voice, capsys):
    spk = tmp_path / "speakers.txt"
    spk.write_text("\n".join(f"{t}/s{i}" for t in ("8511", "T0001", "T0002") for i in range(4)) + "\n", encoding="utf-8")
    want = A.select(7, "part3_speaker", [f"{t}/s{i}" for t in ("8511", "T0001", "T0002") for i in range(4)], 1, "8511")[0]
    assert G.main(["--pick-speaker", "--seed", "7", "--speakers", str(spk), "--exclude-team", "8511"]) == 0
    assert capsys.readouterr().out.strip() == want and not want.startswith("8511/")
    root = release(tmp_path)
    with pytest.raises(SystemExit, match="not the part3_speaker pick"):
        run(tmp_path, [root], voice, "--exclude-team", "8511", "--speakers", str(spk), "--speaker-id", "T0001/nobody")
    assert run(tmp_path, [root], voice, "--exclude-team", "8511", "--speakers", str(spk), "--speaker-id", want, "--system", "ours") == 0



# ------------------------------------------------------------------- no error stops the run: every failure falls back (2 Dec)
def _meta(out):
    return json.loads((out / "generate_meta.json").read_text(encoding="utf-8"))


def test_a_reply_the_frontend_cannot_read_falls_back_and_is_recorded(tmp_path, pooled, voice, monkeypatch):
    rows = G.read_inputs(pooled, team_key="team")
    victim = G.make_selection(rows, 7, "T0")["selected"]["hi-en"][2]
    bad = next(r["text"] for r in rows if r["pooled_id"] == victim and r["pair"] == "hi-en")

    def echo(raw, pair=None, trace=None):
        if raw == bad:
            raise KeyError("no rule for /home/x/y/z")
        return raw
    monkeypatch.setattr(G, "_echo_frontend", echo)
    assert run(tmp_path, pooled, voice, "--team-key", "team", "--exclude-team", "T0", "--system", "ours") == 0
    out = tmp_path / "out"
    assert G.check(out) == [] and len(list(out.glob("ours/*/*.wav"))) == 50
    fb = _meta(out)["fallbacks"]
    assert [(f["pooled_id"], f["level"]) for f in fb["text"]] == [(victim, "rules")]
    assert "/home" not in json.dumps(fb) and "<path>" in fb["text"][0]["errors"][0]
    with open(out / "manifest.csv", encoding="utf-8") as handle:
        text = next(r["text"] for r in csv.DictReader(handle) if r["pooled_id"] == victim and r["pair"] == "hi-en")
    assert text.strip() and text != ""


def test_frontend_load_drops_the_failing_part(monkeypatch):
    monkeypatch.setattr(G, "on_shipped_weights", lambda: True)      # the configuration is the shipped weights: no second step
    tried = []

    def build(step):
        tried.append(step)
        if step.get("sense") != "off":
            raise FileNotFoundError("/home/u/weights/sense_lora/manifest.json")
        return lambda raw, pair=None, trace=None: raw.upper()
    fe, rec = G._load_frontend(False, build=build)
    assert rec["step"] == "L12 off" and [f["step"] for f in rec["failed"]] == ["shipped"] and "/home" not in json.dumps(rec)
    assert fe("abc", "hi-en") == "ABC" and fe.last["level"] == "full" and tried == [{}, {"sense": "off", "weights": "shipped"}]


def test_frontend_load_that_never_succeeds_still_reads(capsys, monkeypatch):
    monkeypatch.setattr(G, "on_shipped_weights", lambda: False)     # every step is tried
    fe, rec = G._load_frontend(False, build=lambda step: (_ for _ in ()).throw(RuntimeError("boom")))
    assert rec["step"] == "none" and len(rec["failed"]) == len(G.LOAD_STEPS)
    assert fe("kal 5 baje call karna", "hi-en").strip() and fe.last["level"] == "rules"


def test_a_probe_the_loaded_frontend_cannot_read_counts_as_a_failed_load(monkeypatch):
    monkeypatch.setattr(G, "on_shipped_weights", lambda: True)
    def build(step):
        return (lambda raw, pair=None, trace=None: "") if not step else (lambda raw, pair=None, trace=None: raw)
    fe, rec = G._load_frontend(False, build=build)
    assert rec["step"] == "L12 off" and "probe" in rec["failed"][0]["error"]


def test_a_research_switch_without_its_weights_falls_back_to_the_shipped_weights(monkeypatch, capsys):
    """RIME_SENSE=pair with no SENSE_PAIR: the second step loads the shipped weights (L12 two adapters), not L12 off"""
    monkeypatch.setenv("RIME_SENSE", "pair")
    monkeypatch.delenv("TAGGER_DIR", raising=False)
    tried = []

    def build(step):
        tried.append(step)
        if step.get("weights") != "shipped":
            raise FileNotFoundError("RIME_SENSE=pair needs the folder of six fine-tuned MuRIL scorers")
        return lambda raw, pair=None, trace=None: raw
    fe, rec = G._load_frontend(False, build=build)
    assert rec["step"] == "shipped weights (research switches off)" and rec["research"] == ["RIME_SENSE=pair"]
    assert [f["step"] for f in rec["failed"]] == ["shipped"] and tried == [{}, {"weights": "shipped"}]
    err = capsys.readouterr().out
    assert "WARN RIME_SENSE=pair: a research option, weights not shipped" in err and "the shipped weights instead" in err


def test_the_shipped_weights_step_replaces_research_modes_and_folders(monkeypatch, tmp_path):
    """weights=shipped: pair -> lora on weights/sense_lora_large_2, head -> freq on weights/spell_freq, the shipped tagger"""
    from frontend.renderer import pipeline
    tagger, sense, spell = tmp_path / "t.pt", tmp_path / "sense", tmp_path / "spell"
    tagger.write_bytes(b"x"); sense.mkdir(); (sense / "manifest.json").write_text("{}"); spell.mkdir()
    monkeypatch.setattr(G, "SHIPPED", {"tagger": tagger, "sense": sense, "spell": spell})
    for k, v in {"RIME_SENSE": "pair", "RIME_XLIT": "head", "TAGGER_DIR": str(tmp_path), "XLIT_DIR": "/x", "MLM": "/m"}.items():
        monkeypatch.setenv(k, v)
    got = {}
    monkeypatch.setattr(pipeline, "build_frontend", lambda tagger, xlit_dir, **kw: got.update(tagger=tagger, **kw) or "fe")
    assert G.research_switches() == ["RIME_SENSE=pair", "RIME_XLIT=head", "TAGGER_DIR (a run folder or an ensemble)"]
    assert not G.on_shipped_weights()
    G._build_frontend({"weights": "shipped"})
    assert (got["tagger"], got["sense"], got["xlit"], got["sense_dir"], got["spell_dir"]) == (str(tagger), "lora", "freq", str(sense), str(spell))
    G._build_frontend({})
    assert (got["tagger"], got["sense"], got["xlit"], got["sense_dir"]) == (str(tmp_path), "pair", "head", None)


def _serve_failing(seen, fail_for):
    """an OpenAI-style server that answers 500 for requests whose prompt holds ``fail_for``"""
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(body)
            if fail_for.encode() in body:
                self.send_response(500); self.send_header("Content-Length", "0"); self.end_headers(); return
            out = json.dumps(ANSWER).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

        def log_message(self, *a): pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_a_failing_baseline_request_is_retried_then_left_out_and_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "_retry_wait", lambda k: 0)
    seen, fails = [], []
    srv = _serve_failing(seen, "BROKEN")
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    t = [{"pooled_id": "T1/a", "pair": "hi-en", "text": REPLY}, {"pooled_id": "T1/b", "pair": "hi-en", "text": "BROKEN reply"}]
    try:
        got = G.baseline_completions(t, tmp_path / "c.jsonl", url, "sarvam-m", failures=fails)
    finally:
        srv.shutdown()
    assert set(got) == {("hi-en", "T1/a")} and [f["pooled_id"] for f in fails] == ["T1/b"]
    assert sum(b"BROKEN" in b for b in seen) == 5                                     # post_chat's five tries
    assert "T1/b" not in (tmp_path / "c.jsonl").read_text(encoding="utf-8")            # a rerun asks again


def _stub_part2(tmp_path, monkeypatch, script=None):
    """FAKE off with Part 2's stand-in and an echo frontend: the real path without models"""
    import sys
    from frontend.renderer.safe import SafeFrontend
    root = tmp_path / "part2"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts/run_inference.sh").write_text(script or STUB, encoding="utf-8")
    monkeypatch.setenv("P2_REPO", str(root))
    monkeypatch.setenv("STUB_PY", sys.executable)
    monkeypatch.delenv("FAKE")
    monkeypatch.setattr(G, "_load_frontend", lambda fake: (SafeFrontend(lambda raw, pair=None, trace=None: raw),
                                                            {"step": "shipped", "failed": []}))
    return root


def test_no_baseline_server_still_makes_ours(tmp_path, pooled, voice, monkeypatch):
    """no LLM_URL and no cached completions: ours is made, the missing baseline wavs are the run's flags"""
    _stub_part2(tmp_path, monkeypatch)
    monkeypatch.delenv("LLM_URL", raising=False)
    assert run(tmp_path, pooled, voice, "--team-key", "team", "--exclude-team", "T0") == 1
    out = tmp_path / "out"
    assert len(list(out.glob("ours/*/*.wav"))) == 50 and not list(out.glob("baseline/*/*.wav"))
    assert len(_meta(out)["fallbacks"]["baseline"]) == 50
    assert all("baseline" in f for f in G.check(out))


def test_an_empty_baseline_completion_speaks_the_reply(tmp_path, pooled, voice, monkeypatch):
    real = G.baseline_completions
    monkeypatch.setattr(G, "baseline_completions", lambda *a, **k: {key: "" for key in real(*a, **k)})
    assert run(tmp_path, pooled, voice, "--team-key", "team", "--exclude-team", "T0", "--system", "baseline") == 0
    out = tmp_path / "out"
    assert len(_meta(out)["fallbacks"]["baseline"]) == 50 and G.check(out) == []
    with open(out / "manifest.csv", encoding="utf-8") as handle:
        assert all(r["text"].startswith(r["pair"]) for r in csv.DictReader(handle))     # the reply itself ("hi-en reply 3")


FLAKY = STUB.replace('''    if o.exists():
        continue''', '''    if o.exists():
        continue
    flag = Path(sys.argv[2]) / ("seen_" + r["key"].replace("/", "_").replace("|", "_"))
    if "reply 3" in r["text"] and not flag.exists():          # Part 2 fails this clip the first time
        flag.write_text("x")
        continue''')


def test_a_clip_part2_misses_is_asked_again(tmp_path, pooled, voice, monkeypatch):
    root = _stub_part2(tmp_path, monkeypatch, FLAKY)
    assert run(tmp_path, pooled, voice, "--team-key", "team", "--exclude-team", "T0", "--system", "ours") == 0
    out = tmp_path / "out"
    calls = (root / "scripts/calls.txt").read_text(encoding="utf-8").splitlines()
    rec = json.loads((out / "part2_run.json").read_text(encoding="utf-8"))
    assert len(calls) == 2 and rec["retries"][0]["round"] == 1 and G.check(out) == []
    assert (out / "part2" / "items_retry1.csv").is_file()


NEVER = STUB.replace('''    if o.exists():
        continue''', '''    if o.exists():
        continue
    if "reply 3" in r["text"]:                                  # Part 2 never speaks this text
        continue''')


def test_a_clip_part2_never_makes_gets_a_fallback_text(tmp_path, pooled, voice, monkeypatch):
    root = _stub_part2(tmp_path, monkeypatch, NEVER)
    monkeypatch.setattr(G, "_load_frontend", lambda fake: (__import__("frontend.renderer.safe", fromlist=["x"]).SafeFrontend(
        lambda raw, pair=None, trace=None: raw.replace("reply", "reply")), {"step": "shipped", "failed": []}))
    rc = run(tmp_path, pooled, voice, "--team-key", "team", "--exclude-team", "T0", "--system", "ours")
    out = tmp_path / "out"
    calls = (root / "scripts/calls.txt").read_text(encoding="utf-8").splitlines()
    assert len(calls) == 1 + G.VOICE_RETRIES + 1                                       # first run, retries, the fallback-text round
    fb = _meta(out)["fallbacks"]["voice"]
    assert fb and all(f["spoken"] == "the sanitized reply" for f in fb)
    # the sanitized reply still holds "reply 3", so the stand-in still refuses it: those stay missing, the rest are made
    assert rc == 1 and all("missing" in f for f in G.check(out))
