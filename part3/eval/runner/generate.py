"""The end-term outputs: the 25 + 25 selected pooled replies in one pooled speaker's voice, for our system and the baseline.

    python -m eval.runner.generate --inputs pooled/hi-en.jsonl pooled/ta-en.jsonl --seed S --exclude-team T \\
        --prompt-dir voice/ --out out/ [--system ours|baseline|both] [--speakers speakers.txt]
    python -m eval.runner.generate --out out/ --check        # reads an out dir, generates nothing, exits 1 on any flag

Selection (Appendix A): per pair the first 25 pooled IDs by hash (`appendix_a.select`), the speaker by `part3_speaker`.
ours      the span frontend (`build_frontend`: sanitizer, tagger, planner, renderer, xlit, fallback) -> the spoken text.
baseline  the Appendix C request the bench builds (`eval.runner.frontends`) to the Sarvam-M server -> the completion, unchanged
          and unstripped.
voice     both texts through Part 2's frozen inference, `part2/scripts/run_inference.sh --batch items.csv --system final`
          (`part2_frozen.py`): Part 2 transcribes the speaker's enrollment, picks donors, converts them and builds the anchor
          itself. --prompt-dir holds the pooled speaker's enrollment: `<lang>.wav` for hi / ta / en (a `.txt` beside it is not
          used); a pair uses the clip of its own language, else the one clip there is (cross-lingual). One seed per reply, shared
          by both systems: the batch key `part3|<seed>|<pair>|<pooled id>` -> Part 2's `seed_for(key)` (`reply_seed`).
Out dir: `<system>/<pair>/<pooled id>.wav` ("/" -> "__"), `manifest.csv`, `selection.json`, `generate_meta.json`,
`baseline_completions.jsonl` (the completions, kept so a rerun asks the server for none), `part2/items.csv` (what Part 2 was
asked; paths relative to `part2/`), `part2/enroll/` (the enrollment copies it read), `part2/run.log` and `part2_run.json` (its
return code, time and commit). A finished wav is never overwritten: a rerun makes only the missing ones.
No error on a reply stops the run; each falls back and is recorded in generate_meta.json ``fallbacks``:
  frontend load  a component that fails to load (or to read a probe reply) is dropped, in the order of ``LOAD_STEPS``
                 (L12, the E4B fallback, the MuRIL rerank, transliteration, the trained tagger -> the rules-only tagger). After the
                 first step every step loads the shipped weights (``SHIPPED``): a research switch whose weights are not shipped
                 (``research_switches``: RIME_SENSE=pair, RIME_XLIT=head, a TAGGER_DIR run folder or ensemble) or any TAGGER_DIR
                 that fails falls back to the shipped default (the two-adapter L12, RIME_XLIT=freq, the shipped tagger), not off
  ours' text     ``frontend.renderer.safe.SafeFrontend``: full -> lite -> rules -> rules_plain -> sanitized -> raw, per reply
  baseline       a failed request is retried (5 tries, ``shared.llm.post_chat``); one that still fails, or an empty completion, is spoken as
                 the reply itself (never cached, so a rerun asks again). No server and no cache: the baseline is skipped and
                 ours is still made (the missing baseline wavs are flags)
  voice          Part 2 skips the clips it made: the missing ones are asked again (``VOICE_RETRIES``), then once more with
                 the sanitized reply as the text (ours) or the reply (baseline)
FAKE=1 loads no models
(echo frontend, echo completion, a sine tone for the voice). Env: TAGGER_DIR, ENCODER, MLM, XLIT_DIR, FB_LLM, SENSE_LORA, LLM_URL, LLM_MODEL,
P2_REPO (default: `part2/` next to this repository) and Part 2's own variables (jobs/generate.sh, part2/README.md).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from eval.scoring import appendix_a as A

from . import part2_frozen as P2
from .config import BASELINE_MODEL
from .frontends import appendix_c_output, appendix_c_prompt

PAIRS = ("hi-en", "ta-en")
LANG = {"hi-en": "hi", "ta-en": "ta"}
SYSTEMS = ("ours", "baseline")
MIN_SECONDS, MIN_PEAK = 0.3, 1e-3             # a clip shorter than this or quieter than this is silent
FAKE_SR = 24000
COLUMNS = ("system", "pair", "pooled_id", "wav", "sha256", "seconds", "sample_rate", "seed", "text", "text_ms", "voice_ms")
VOICE_RETRIES = 2                             # extra Part 2 rounds for the clips still missing, before the text fallback
# frontend load: the shipped frontend first, then with the failing parts dropped (build_frontend's arguments)
LOAD_STEPS = (
    ("shipped", {}),                                                    # as configured (the jobs' defaults are the shipped weights)
    ("shipped weights (research switches off)", {}),                    # tried only when the configuration is not the shipped weights
    ("L12 off", {"sense": "off"}),
    ("E4B fallback off", {"fallback": False}),
    ("L12 and E4B fallback off", {"sense": "off", "fallback": False}),
    ("spelling ranker off (MuRIL rerank)", {"xlit": "rerank"}),
    ("L12, E4B fallback, spelling ranker off (MuRIL rerank)", {"sense": "off", "fallback": False, "xlit": "rerank"}),
    ("transliteration top-1 (no MuRIL rerank)", {"xlit": "top1"}),
    ("L12, E4B fallback off; transliteration top-1", {"sense": "off", "fallback": False, "xlit": "top1"}),
    ("L12, E4B fallback off; no transliteration", {"sense": "off", "fallback": False, "xlit": "none"}),
    ("rules-only tagger; L12, E4B fallback off", {"tagger": "rules", "sense": "off", "fallback": False}),
    ("rules-only tagger; nothing else", {"tagger": "rules", "sense": "off", "fallback": False, "xlit": "none"}),
)
ROOT = Path(__file__).resolve().parents[2]
SHIPPED = {"tagger": ROOT / "weights" / "tagger_lora_large" / "tagger_lora_large.pt",      # eval/release/weights.md
           "sense": ROOT / "weights" / "sense_lora_large_2", "spell": ROOT / "weights" / "spell_freq"}
RESEARCH_TO_SHIPPED = {"sense": {"pair": "lora"}, "xlit": {"head": "freq"}}   # a research mode -> the shipped mode
PROBES = {"hi-en": "Dr. Sharma ka appointment kal 4:30 pm ko hai, fees ₹500.", "ta-en": "Naalaiku 10 am ku call pannunga, OTP 4521."}


# ------------------------------------------------------------------------------------------------------------ inputs
def norm_pair(s) -> str | None:
    """'hi-en', 'hi_en', 'HI-EN', 'hi' -> 'hi-en' (likewise ta); None when ``s`` names no pair"""
    m = re.fullmatch(r"\s*(hi|ta)(?:[-_]en)?\s*", str(s or ""), re.IGNORECASE)
    return f"{m.group(1).lower()}-en" if m else None


def _pair_in(s: str) -> str | None:
    m = re.search(r"(?<![a-z])(hi|ta)[-_]en(?![a-z])", s, re.IGNORECASE)
    return f"{m.group(1).lower()}-en" if m else None


def _read_rows(path: Path) -> list[dict]:
    if path.suffix.lower() == ".csv":
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


PART3_DIRS = {"part3", "part_3", "part-3", "Part3", "Part_3", "Part-3"}
_PASS_DIRS = PART3_DIRS | {"inputs", "input", "Inputs"}


def team_folder(path) -> str:
    """The team a released file belongs to: the folder above its optional part3/ and inputs/ folders
    (``<released>/<team_id>/[part3/][inputs/]<file>``, the layout Part 4's ``scoring.pool_manifests`` reads)"""
    d = Path(path).resolve().parent
    while d.name in _PASS_DIRS and d.parent != d:
        d = d.parent
    return d.name


def expand_inputs(paths) -> tuple[list[Path], bool]:
    """(files, release). A folder is the organizers' release: every jsonl / CSV under it whose file name names a pair (hi-en,
    ta-en), only those in a part3 folder when it has one, nothing under answers/. A file is taken as given. ``release``: a folder
    was given, or the files sit in two or more team folders; each reply's team is then its folder (``team_folder``)."""
    files, release = [], False
    for p in map(Path, paths):
        if p.is_dir():
            release = True
            found = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in (".jsonl", ".csv") and _pair_in(f.stem)
                           and "answers" not in f.relative_to(p).parts)
            in_part3 = [f for f in found if PART3_DIRS & set(f.relative_to(p).parts[:-1])]
            files += in_part3 or found
        else:
            files.append(p)
    if not files:
        raise SystemExit(f"no input file in {list(map(str, paths))} (a jsonl / CSV whose name has hi-en or ta-en)")
    return files, release or len({team_folder(f) for f in files}) >= 2


def input_base(paths) -> Path:
    """the common folder of the inputs as given: the outputs name every input relative to it (no machine path)"""
    roots = [Path(p).resolve() for p in paths]
    return Path(os.path.commonpath([r if r.is_dir() else r.parent for r in roots]))


def read_inputs(paths, id_key="id", text_key="text", pair_key=None, team_key=None, team=None) -> list[dict]:
    """[{pair, pooled_id, id, text, file}] from jsonl / CSV files or the release folder (``expand_inputs``). The pair: the
    ``pair_key`` column, else the file name, else the id's prefix. The pooled ID (Appendix A: ``team_id/item_id``): the team from
    the ``team_key`` column, else ``team``, else the team folder of a release; with no team the id alone (dry runs)."""
    out = []
    files, release = expand_inputs(paths)
    for p in files:
        folder_team = team_folder(p) if release else ""
        for i, r in enumerate(_read_rows(p)):
            rid = str(r[id_key]).strip()
            pair = norm_pair(r.get(pair_key)) if pair_key and r.get(pair_key) else _pair_in(p.stem) or _pair_in(rid)
            if pair is None:
                raise SystemExit(f"{p}:{i + 1}: no pair (hi-en / ta-en) in the {pair_key or 'file name'} column or id {rid!r}; pass --pair-key")
            t = str(r.get(team_key) or "").strip() if team_key else ""
            t = t or team or folder_team
            out.append({"pair": pair, "id": rid, "pooled_id": A.pooled_id(t, rid) if t else rid, "text": r[text_key], "file": str(p)})
    return out


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_selection(rows, seed, exclude_team=None, speakers=None) -> dict:
    """{pair: [pooled ids in selection order]} and the speaker pick, Appendix A (`select`, `PART3_REPLIES`, `PART3_M`)"""
    if exclude_team and not any("/" in r["pooled_id"] for r in rows):
        raise SystemExit(f"--exclude-team {exclude_team}: no candidate has a team, so none could be left out: give the released folder "
                         "(<released>/<team_id>/part3/...), --team-key or --team")
    sel, teams, excluded = {}, {}, {}
    for pair in PAIRS:
        ids = [r["pooled_id"] for r in rows if r["pair"] == pair]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise SystemExit(f"{pair}: pooled IDs repeat ({dup[:3]}...): each team's replies need their team (the released folder, "
                             "--team-key or --team)")
        for i in ids:
            t = i.split("/", 1)[0] if "/" in i else ""
            teams.setdefault(t, {}).setdefault(pair, 0)
            teams[t][pair] += 1
        excluded[pair] = sum(1 for i in ids if exclude_team and i.startswith(f"{exclude_team}/"))
        sel[pair] = A.select(seed, A.PART3_REPLIES[pair], ids, A.PART3_M, exclude_team)
    speaker = None
    if speakers is not None:
        got = A.select(seed, "part3_speaker", speakers, 1, exclude_team)
        speaker = got[0] if got else None
    return {"selected": sel, "speaker": speaker, "candidates": {p: sum(r["pair"] == p for r in rows) for p in PAIRS},
            "teams": teams, "excluded": excluded}


# ------------------------------------------------------------------------------------------------------------ seeds
def reply_seed(seed: int, pair: str, pooled_id: str) -> int:
    """The seed of one reply's audio, the same for both systems (one seed per reply, not per system): Part 2's ``seed_for`` of the
    reply's batch key (``part2_frozen.reply_key``: the published seed, the pair and the pooled ID). Part 2 seeds chunk i with seed + i."""
    return P2.p2_seed(P2.reply_key(seed, pair, pooled_id))


# ------------------------------------------------------------------------------------------------------------ voice
def load_prompts(prompt_dir) -> tuple[dict, dict]:
    """({pair: (enrollment path, its language)}, {file name: sha256}) from ``<dir>``: the pooled speaker's enrollment as
    ``<lang>.wav`` for any of hi / ta / en. A pair uses the clip of its own language, else the one clip there is (Part 2 clones
    across languages); two clips and none in the pair's language is an error."""
    d = Path(prompt_dir).resolve()
    clips = {lang: d / f"{lang}.wav" for lang in P2.ENROLL_LANGS if (d / f"{lang}.wav").is_file()}
    if not clips:
        raise SystemExit(f"no enrollment in --prompt-dir {d}: hi.wav, ta.wav or en.wav (the pooled speaker's clip)")
    voices = {}
    for pair, lang in LANG.items():
        if lang in clips:
            voices[pair] = (clips[lang], lang)
        elif len(clips) == 1:
            (only, path), = clips.items()
            voices[pair] = (path, only)
        else:
            raise SystemExit(f"--prompt-dir {d} has {sorted(clips)} but no {lang}.wav for {pair}: give one clip, or one per language")
    return voices, {p.name: sha256_file(p) for p in clips.values()}


def clip_key(t: dict) -> str:
    """The name of a task's clip in Part 2's jobs: system, pair, pooled id and a hash of seed and text (a changed text is a new clip)"""
    h = hashlib.sha1(f"{t['seed']}|{t['spoken']}".encode()).hexdigest()[:10]
    return f"{t['system']}__{t['pair']}__{t['pooled_id'].replace('/', '__')}__{h}"


def batch_rows(todo, voices, seed: int) -> list[dict]:
    """Part 2's batch rows for tasks whose spoken text is known: the enrollment copy (relative to ``part2/``), its language, the
    text exactly as spoken, the pair's language, the reply's key (one per reply, both systems) and the clip's file (``clips/``)"""
    rows = []
    for t in todo:
        path, elang = voices[t["pair"]]
        rows.append(dict(enrollment=f"enroll/{elang}.wav", enroll_lang=elang, text=t["spoken"], lang=LANG[t["pair"]],
                         key=P2.reply_key(seed, t["pair"], t["pooled_id"]), out=f"clips/{clip_key(t)}.wav"))
    return rows


def speak(rows, voices, out, fake: bool, round_no: int = 0) -> dict:
    """Part 2's frozen inference speaks every row into ``out/part2/clips/`` -> {clips: {clip name: path}, failed, rc, seconds}.
    FAKE: a tone per row, no Part 2. ``round_no`` > 0: a retry of the missing clips (``items_retry<n>.csv``; ``part2_run.json``
    gains the round under ``retries``)."""
    import shutil
    d = out / "part2"
    (d / "enroll").mkdir(parents=True, exist_ok=True)
    for path, elang in sorted(set(voices.values())):
        if not (d / "enroll" / f"{elang}.wav").exists() or sha256_file(d / "enroll" / f"{elang}.wav") != sha256_file(path):
            shutil.copyfile(path, d / "enroll" / f"{elang}.wav")
    items = d / ("items.csv" if not round_no else f"items_retry{round_no}.csv")
    _atomic(items, P2.batch_text(rows))
    if fake:
        import soundfile as sf
        (d / "clips").mkdir(parents=True, exist_ok=True)
        for r in rows:
            if not (d / r["out"]).exists():
                sf.write(d / r["out"], tone(P2.p2_seed(r["key"]) + len(r["text"])), FAKE_SR)
        rc, seconds = 0, 0.0
    else:
        try:
            rc, seconds = P2.run(items, d, log=d / "run.log")
        except Exception as e:  # noqa: BLE001 - Part 2 could not be started: its clips are missing, the caller retries
            from frontend.renderer.safe import describe_error
            rc, seconds = -1, 0.0
            print(f"Part 2's inference could not run: {describe_error(e)}", flush=True)
        if rc:
            print(f"Part 2's inference exited with {rc} (log: {d / 'run.log'})", flush=True)
    rec_p = out / "part2_run.json"
    if not round_no:
        run_rec = {"rc": rc, "seconds": round(seconds, 1), "clips": len(rows), "part2": {} if fake else P2.describe()}
    else:
        run_rec = json.loads(rec_p.read_text(encoding="utf-8")) if rec_p.exists() else {}
        run_rec.setdefault("retries", []).append({"round": round_no, "rc": rc, "seconds": round(seconds, 1), "clips": len(rows)})
    _atomic(rec_p, json.dumps(run_rec, ensure_ascii=False, sort_keys=True, indent=1) + "\n")
    clips, failed = {}, {}
    for r in rows:
        name, path = Path(r["out"]).stem, d / r["out"]
        if path.is_file():
            clips[name] = path
        else:
            failed[name] = f"no clip from Part 2 (rc {rc})"
    return {"clips": clips, "failed": failed, "rc": rc, "seconds": seconds}


def tone(seed: int, seconds=0.6, sr=FAKE_SR) -> np.ndarray:
    """FAKE=1 audio: a sine whose pitch follows the seed, so two replies differ"""
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * (200 + seed % 400) * t)).astype(np.float32)


# -------------------------------------------------------------------------------------------------------- baseline text
def _retry_wait(attempt: int) -> float:
    """seconds after a failed baseline request before the next try (post_chat's default)"""
    return 5 * (attempt + 1)


def baseline_body(model: str, reply: str) -> dict:
    """The Appendix C request, as the bench's ``Baseline`` sends it (``tests/test_generate.py`` compares them): the prompt as the
    only user message, greedy, thinking off, at most 1024 new tokens, request seed 0"""
    from shared.llm import chat_body
    return chat_body(model, [{"role": "user", "content": appendix_c_prompt(reply)}], max_tokens=1024, seed=0)


def _request_sha(body: dict) -> str:
    return hashlib.sha1(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def baseline_completions(tasks, cache_path, url, model, fake=False, workers=16, failures: list | None = None,
                         offline_ok: bool = False) -> dict:
    """{(pair, pooled id): the completion's text, ``appendix_c_output``} for ``tasks`` ([{pooled_id, pair, text}]). Cached in
    ``cache_path`` by pair, pooled id and request hash (two pairs may reuse a pooled ID): a rerun asks the server only for what is
    missing. A request is tried 5 times (``shared.llm.post_chat``); one that still fails is not cached, is left out of the result and is
    added to ``failures`` ({pooled_id, pair, error}). No server (``url`` empty) with completions missing is an error, unless
    ``offline_ok``: then the result holds what the cache has."""
    cache = {}
    if Path(cache_path).exists():
        with open(cache_path, encoding="utf-8") as handle:
            for l in handle:
                r = json.loads(l)
                cache[r["pair"], r["pooled_id"]] = r
    todo = [t for t in tasks if cache.get((t["pair"], t["pooled_id"]), {}).get("request_sha1") != _request_sha(baseline_body(model, t["text"]))]
    if todo and not fake and not url and offline_ok:
        todo = []
    if todo and not fake and not url:
        raise SystemExit(f"{len(todo)} baseline completions are missing: set LLM_URL (the Sarvam-M server) or restore {cache_path}")

    def call(t):
        body = baseline_body(model, t["text"])
        if fake:
            content = t["text"]                                    # echo, as the bench's FAKE baseline
        else:
            from shared.llm import post_chat
            from frontend.renderer.safe import describe_error
            try:                                                   # post_chat tries 5 times, 5 to 25 s apart
                content = post_chat(url, body, timeout=600, wait=lambda k: _retry_wait(k))[0].get("content") or ""
            except Exception as e:  # noqa: BLE001 - recorded; the reply is spoken instead
                return {"pooled_id": t["pooled_id"], "pair": t["pair"], "error": describe_error(e)}
        return {"pooled_id": t["pooled_id"], "pair": t["pair"], "request_sha1": _request_sha(body), "completion": content}

    if todo:
        with cf.ThreadPoolExecutor(min(workers, len(todo))) as ex:
            for r in ex.map(call, todo):
                if "error" in r:
                    print(f"  baseline request failed after 5 tries: {r['pair']} {r['pooled_id']}: {r['error']}", flush=True)
                    if failures is not None:
                        failures.append(r)
                    continue
                cache[r["pair"], r["pooled_id"]] = r
        _atomic(cache_path, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in cache.values()))
    sha = {(t["pair"], t["pooled_id"]): _request_sha(baseline_body(model, t["text"])) for t in tasks}
    return {k: appendix_c_output(cache[k]["completion"]) for k in sha if cache.get(k, {}).get("request_sha1") == sha[k]}


# ------------------------------------------------------------------------------------------------------------ files
def _atomic(path, text: str):
    tmp = Path(str(path) + ".part")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def wav_path(out, system, pair, pooled_id) -> Path:
    return Path(out) / system / pair / (pooled_id.replace("/", "__") + ".wav")


def read_manifest(out) -> dict:
    p = Path(out) / "manifest.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8", newline="") as f:
        return {(r["system"], r["pair"], r["pooled_id"]): r for r in csv.DictReader(f)}


def write_manifest(out, rows: dict, order: dict):
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, COLUMNS, lineterminator="\n")
    w.writeheader()
    for k in sorted(rows, key=lambda k: order.get(k, (9, k))):
        w.writerow(rows[k])
    _atomic(Path(out) / "manifest.csv", buf.getvalue())


def judge_wav(path) -> tuple[str | None, int, float]:
    """(problem or None, sample rate, seconds) of a wav: unreadable, or silent (shorter than 0.3 s or a tiny peak)"""
    import soundfile as sf
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001 - any failure maps to the fallback value
        return f"unreadable wav ({type(e).__name__})", 0, 0.0
    sec = len(y) / sr
    if sec < MIN_SECONDS or not np.isfinite(y).all() or float(np.abs(y).max(initial=0.0)) < MIN_PEAK:
        return f"silent wav ({sec:.2f} s, peak {float(np.abs(y).max(initial=0.0)):.4f})", int(sr), sec
    return None, int(sr), sec


# ------------------------------------------------------------------------------------------------------------ check
def check(out) -> list[str]:
    """One line per flag; empty when the out dir is sound. Never generates."""
    out = Path(out)
    sel_p, meta_p = out / "selection.json", out / "generate_meta.json"
    if not sel_p.exists():
        return [f"no selection.json in {out}"]
    sel = json.loads(sel_p.read_text(encoding="utf-8"))["selected"]
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    systems = meta.get("systems") or [s for s in SYSTEMS if (out / s).is_dir()]
    man, flags = read_manifest(out), []
    if not systems:
        flags.append("no system to check (generate_meta.json lists none and there is no <system>/ folder)")
    for s in systems:
        for pair, ids in sel.items():
            for pid in ids:
                row, p = man.get((s, pair, pid)), wav_path(out, s, pair, pid)
                tag = f"{s} {pair} {pid}"
                if row is None or not p.exists():
                    flags.append(f"{tag}: missing ({'no manifest row' if row is None else 'no wav'}{'' if p.exists() else f': {p.relative_to(out)}'})")
                    continue
                problem, sr, _ = judge_wav(p)
                if problem:
                    flags.append(f"{tag}: {problem}")
                if sr and sr != int(row["sample_rate"]):
                    flags.append(f"{tag}: sample rate {sr} differs from the manifest's {row['sample_rate']}")
                if sha256_file(p) != row["sha256"]:
                    flags.append(f"{tag}: sha256 differs from the manifest")
    return flags


# -------------------------------------------------------------------------------------------------------------- run
def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=30, check=False).stdout.strip()
    except Exception:  # noqa: BLE001 - any failure maps to the fallback value
        return ""


def _synced_sha() -> str:
    """the commit a synced copy (no .git: shared/jobs/sync.sh) was made from, from its .synced_sha"""
    p = Path(__file__).resolve().parents[2] / ".synced_sha"
    return p.read_text(encoding="utf-8").strip() if p.is_file() else ""


def _echo_frontend(raw, pair=None, trace=None):
    return raw


def research_switches() -> list[str]:
    """the switches in effect whose weights are not shipped (research options): RIME_SENSE=pair (SENSE_PAIR), RIME_XLIT=head
    (SPELL_HEAD), a TAGGER_DIR that is a run folder (m_ind) or an ensemble .json"""
    from frontend import settings
    out = []
    try:
        cur = settings.current()
        out += ["RIME_SENSE=pair"] if cur.sense == "pair" else []
        out += ["RIME_XLIT=head"] if cur.xlit == "head" else []
    except ValueError as e:                                        # a misspelt switch: the first step fails on it too
        out.append(str(e).split(":")[0])
    t = os.environ.get("TAGGER_DIR", "")
    if t and (t.endswith(".json") or Path(t).is_dir()):
        out.append("TAGGER_DIR (a run folder or an ensemble)")
    return out


def _same(a, b) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except (OSError, TypeError):
        return False


def on_shipped_weights() -> bool:
    """True when the configuration is the shipped weights (then the second step would repeat the first)"""
    from frontend import settings
    if research_switches():
        return False
    cur = settings.current()
    env = os.environ.get
    return (_same(env("TAGGER_DIR", ""), SHIPPED["tagger"])
            and (cur.sense != "lora" or not env("SENSE_LORA") or _same(env("SENSE_LORA"), SHIPPED["sense"]))
            and (cur.xlit != "freq" or not env("SPELL_FREQ") or _same(env("SPELL_FREQ"), SHIPPED["spell"])))


def _build_frontend(step: dict):
    """build_frontend with the job's model folders and the parts ``step`` turns off (one entry of ``LOAD_STEPS``). ``step["weights"]
    == "shipped"``: the shipped weights (``SHIPPED``, each where it is present) instead of TAGGER_DIR / SENSE_LORA / SPELL_FREQ, and
    the shipped mode instead of a research one (``RESEARCH_TO_SHIPPED``)"""
    from frontend import settings
    from frontend.renderer.pipeline import build_frontend
    cur = settings.current()
    mode = step.get("xlit", cur.xlit)                              # RIME_XLIT: rerank needs XLIT_DIR and MLM, top1 XLIT_DIR, none neither
    sense = step.get("sense", cur.sense)
    shipped = step.get("weights") == "shipped"
    sense_dir = spell_dir = None
    if shipped:
        mode, sense = RESEARCH_TO_SHIPPED["xlit"].get(mode, mode), RESEARCH_TO_SHIPPED["sense"].get(sense, sense)
        sense_dir = str(SHIPPED["sense"]) if sense == "lora" and (SHIPPED["sense"] / "manifest.json").is_file() else None
        spell_dir = str(SHIPPED["spell"]) if mode == "freq" and SHIPPED["spell"].is_dir() else None
    if step.get("tagger") == "rules":
        tagger = "rules"
    elif shipped and SHIPPED["tagger"].is_file():
        tagger = str(SHIPPED["tagger"])
    else:
        tagger = os.environ.get("TAGGER_DIR", "")
    xlit_dir = os.environ.get("XLIT_DIR", "") if mode != "none" else None
    mlm = os.environ.get("MLM", "") if mode == "rerank" or sense == "l2r" else None   # RIME_SENSE=l2r reads MuRIL from MLM too: never the hub
    missing = [n for n, v in (("TAGGER_DIR", tagger), ("XLIT_DIR", xlit_dir), ("MLM", mlm)) if v == ""]
    if missing:
        raise RuntimeError(f"{', '.join(missing)} not set (see eval/jobs/generate.sh)")
    shipped_enc = Path(__file__).resolve().parents[2] / "weights" / "muril-large-cased"      # the shared MuRIL-large when ENCODER is unset
    encoder = os.environ.get("ENCODER") or (str(shipped_enc) if (shipped_enc / "config.json").is_file() else None)
    return build_frontend(tagger, xlit_dir, mlm=mlm, encoder=encoder, xlit=mode, sense=sense, sense_dir=sense_dir, spell_dir=spell_dir,
                          fallback=step.get("fallback"), fallback_dir=os.environ.get("FB_LLM") or None)


def _load_frontend(fake: bool, build=None):
    """-> (SafeFrontend, load record). The shipped frontend, or the first of ``LOAD_STEPS`` that loads and reads the probe
    replies; none: the SafeFrontend starts at the rules-only tagger. The record lists each failed step's error and the step used."""
    from frontend.renderer.safe import SafeFrontend, describe_error, free_gpu, usable
    if fake:
        return SafeFrontend(_echo_frontend), {"step": "fake", "failed": []}
    build = build or _build_frontend
    failed, research = [], research_switches()
    for sw in research:
        print(f"WARN {sw}: a research option, weights not shipped (if they do not load: the shipped default)", flush=True)
    try:
        same = on_shipped_weights()
    except Exception:  # noqa: BLE001 - a bad switch: try the shipped weights after the first step
        same = False
    for k, (name, step) in enumerate(LOAD_STEPS):
        if k == 1 and same:
            continue                                               # the configuration is the shipped weights: nothing new to try
        if k >= 1:
            step = dict(step, weights="shipped")
        if k == 1:
            print(f"WARN frontend: the shipped weights instead of the configuration ({', '.join(research) or 'TAGGER_DIR / SENSE_LORA / SPELL_FREQ'}"
                  "; weights not shipped or not loadable)", flush=True)
        fe = None
        try:
            fe = build(step)
            for pair, probe in PROBES.items():                     # a part that loads but cannot read counts as failed
                if not usable(fe(probe, pair), probe):
                    raise RuntimeError(f"no usable reading of the {pair} probe")
        except Exception as e:  # noqa: BLE001 - this step failed: drop more parts
            failed.append({"step": name, "error": describe_error(e)})
            print(f"WARN frontend load '{name}' failed: {describe_error(e)}", flush=True)
            del fe
            eb = sys.modules.get("shared.encoder_base")              # a base this step loaded must not stay for the next step
            if eb is not None and hasattr(eb, "_CACHE"):
                eb._CACHE.clear()
            free_gpu()
            continue
        if failed:
            print(f"WARN frontend: using '{name}'" + ("" if k == 1 else " (not the shipped frontend)"), flush=True)
        return SafeFrontend(fe), {"step": name, "failed": failed, **({"research": research} if research else {})}
    print("WARN frontend: no step loaded; every reply goes to the rules-only tagger or below", flush=True)
    return SafeFrontend(None), {"step": "none", "failed": failed, **({"research": research} if research else {})}


def _free_gpu():
    import gc
    gc.collect()
    if "torch" in sys.modules:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="python -m eval.runner.generate", description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", nargs="+", help="the released folder (<released>/<team_id>/part3/...: each reply's team is its folder) or "
                    "jsonl / CSV files of pooled replies")
    ap.add_argument("--id-key", default="id")
    ap.add_argument("--text-key", default="text")
    ap.add_argument("--pair-key", help="column with the pair (default: from the file name, else the id's prefix)")
    ap.add_argument("--team-key", help="column with the team id (the pooled id is team/id)")
    ap.add_argument("--team", help="one team id for every row without a team column (dry runs)")
    ap.add_argument("--seed", type=int, help="the published seed (Appendix A)")
    ap.add_argument("--exclude-team", help="our own team id: its replies and speakers are not candidates")
    ap.add_argument("--speakers", help="file of pooled speaker ids, one per line: records the part3_speaker pick")
    ap.add_argument("--speaker-id", help="the pooled speaker whose enrollment --prompt-dir holds: must be the part3_speaker pick")
    ap.add_argument("--pick-speaker", action="store_true", help="print the part3_speaker pick (Appendix A: --seed, --speakers, "
                    "--exclude-team) and stop: no inputs, no models; fetch that speaker's enrollment for --prompt-dir")
    ap.add_argument("--code-commit", default=os.environ.get("CODE_COMMIT", ""), help="the frozen commit, recorded in "
                    "generate_meta.json when the code is not a git checkout (an unpacked code.zip; default $CODE_COMMIT)")
    ap.add_argument("--prompt-dir", help="the pooled speaker's enrollment for Part 2: <lang>.wav for hi / ta / en (one clip serves both pairs)")
    ap.add_argument("--system", choices=("ours", "baseline", "both"), default="both")
    ap.add_argument("--out", help="the output folder (required except with --pick-speaker)")
    ap.add_argument("--check", action="store_true", help="check an out dir; generate nothing; exit 1 on any flag")
    ap.add_argument("--completions-only", action="store_true", help="fetch the baseline completions into the out dir and stop (no voice, no GPU model)")
    return ap, ap.parse_args(argv)


def main(argv=None) -> int:
    ap, a = parse(argv)
    if a.pick_speaker:
        if a.seed is None or not a.speakers:
            ap.error("--pick-speaker needs --seed and --speakers")
        with open(a.speakers, encoding="utf-8") as handle:
            speakers = [l.strip() for l in handle if l.strip() and not l.startswith("#")]
        got = A.select(a.seed, "part3_speaker", speakers, 1, a.exclude_team)
        print(got[0] if got else "no eligible speaker")
        return 0 if got else 1
    if not a.out:
        ap.error("--out is required")
    out, fake = Path(a.out), os.environ.get("FAKE") == "1"
    if a.check:
        flags = check(out)
        for f in flags:
            print("FLAG", f)
        print(f"check: {len(flags)} flag(s) in {out}")
        return 1 if flags else 0
    if a.seed is None or not a.inputs:
        ap.error("--seed and --inputs are required (except with --check)")
    if not a.prompt_dir and not a.completions_only:
        ap.error("--prompt-dir is required")
    systems = list(SYSTEMS) if a.system == "both" else [a.system]
    rows = read_inputs(a.inputs, a.id_key, a.text_key, a.pair_key, a.team_key, a.team)
    speakers = None
    if a.speakers:
        with open(a.speakers, encoding="utf-8") as handle:
            speakers = [l.strip() for l in handle if l.strip() and not l.startswith("#")]
    sel = make_selection(rows, a.seed, a.exclude_team, speakers)
    if a.speaker_id and speakers is not None and sel["speaker"] != a.speaker_id:
        raise SystemExit(f"--speaker-id {a.speaker_id} is not the part3_speaker pick {sel['speaker']} (seed {a.seed}): give that speaker's enrollment")
    base = input_base(a.inputs)                                   # inputs by their path under the folder given: no machine path in the outputs
    record = dict(seed=a.seed, exclude_team=a.exclude_team, speaker_id=a.speaker_id,
                  inputs={f.resolve().relative_to(base).as_posix(): sha256_file(f) for f in expand_inputs(a.inputs)[0]}, **sel)
    out.mkdir(parents=True, exist_ok=True)
    sel_p = out / "selection.json"
    text = json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if sel_p.exists() and sel_p.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{sel_p} differs from this run's selection (other seed, inputs or team): use a new --out")
    _atomic(sel_p, text)

    by_pid = {(r["pair"], r["pooled_id"]): r for r in rows}
    tasks = [{"system": s, "pair": p, "pooled_id": pid, "text": by_pid[p, pid]["text"], "seed": reply_seed(a.seed, p, pid)}
             for s in systems for p in PAIRS for pid in sel["selected"][p]]
    order = {(t["system"], t["pair"], t["pooled_id"]): (SYSTEMS.index(t["system"]), t["pair"], i) for i, t in enumerate(tasks)}
    man = read_manifest(out)
    todo = []
    for t in tasks:
        k, p = (t["system"], t["pair"], t["pooled_id"]), wav_path(out, t["system"], t["pair"], t["pooled_id"])
        if p.exists():
            if k not in man:
                raise SystemExit(f"{p} has no manifest row: not overwriting it; restore manifest.csv or move the wav away")
            problem, _, _ = judge_wav(p)
            if problem is None:
                if sha256_file(p) != man[k]["sha256"]:
                    raise SystemExit(f"{p} differs from the manifest's sha256: not overwriting it; run --check")
                continue                                           # finished: kept
            print(f"redo {k}: {problem}")
        todo.append(t)
    print(f"generate: {len(tasks)} selected, {len(tasks) - len(todo)} finished, {len(todo)} to make", flush=True)

    if todo and not fake and not a.completions_only:
        P2.check_repo()                                            # before any work: Part 2's script must be there
    base_todo = [t for t in todo if t["system"] == "baseline"]
    spoken, fb = {}, {"baseline": [], "text": [], "voice": []}    # what fell back (generate_meta.json "fallbacks")
    url, model = os.environ.get("LLM_URL", ""), os.environ.get("LLM_MODEL", BASELINE_MODEL)
    if base_todo or a.completions_only:
        want = [{"pooled_id": t["pooled_id"], "pair": t["pair"], "text": t["text"]} for t in (base_todo or [t for t in tasks if t["system"] == "baseline"])]
        cache_p = out / "baseline_completions.jsonl"
        if url or fake or a.completions_only:
            spoken = baseline_completions(want, cache_p, url, model, fake, failures=fb["baseline"])
        else:                                                      # no server: what the cache holds; ours is made either way
            spoken = baseline_completions(want, cache_p, url, model, fake, offline_ok=True)
            lost = [t for t in want if (t["pair"], t["pooled_id"]) not in spoken]
            if lost:
                print(f"WARN baseline: no server (LLM_URL) and {len(lost)} completions not cached: those baseline wavs are not made", flush=True)
                fb["baseline"] += [{"pooled_id": t["pooled_id"], "pair": t["pair"], "error": "no server and no cached completion: not made"} for t in lost]
                skip = {(t["pair"], t["pooled_id"]) for t in lost}
                todo = [t for t in todo if not (t["system"] == "baseline" and (t["pair"], t["pooled_id"]) in skip)]
    if a.completions_only:
        print(f"baseline completions: {len(spoken)} in {out / 'baseline_completions.jsonl'}"
              + (f"; {len(fb['baseline'])} failed after 5 tries" if fb["baseline"] else ""))
        return 0

    voices, hashes = load_prompts(a.prompt_dir)
    _write_meta(out, a, argv, systems, hashes, fake, base)
    load_rec = None
    if todo:
        from frontend.renderer.safe import usable
        fe, load_rec = _load_frontend(fake) if any(t["system"] == "ours" for t in todo) else (None, None)
        for t in todo:                                             # the texts first: the frontend's models are freed before the voice
            t0 = time.monotonic()
            if t["system"] == "ours":
                t["spoken"] = fe(t["text"], t["pair"])
                if fe.last["level"] != "full" or fe.last["errors"]:
                    fb["text"].append({"pair": t["pair"], "pooled_id": t["pooled_id"], **fe.last})
                    print(f"  WARN ours {t['pooled_id']}: read at level '{fe.last['level']}' ({'; '.join(fe.last['errors']) or 'no error'})", flush=True)
            else:
                got = spoken.get((t["pair"], t["pooled_id"]))      # baseline: the completion unchanged, unstripped
                if got is None or not got.strip():                 # a long completion is the baseline's own: spoken as it is
                    why = "request failed" if got is None else "empty completion"
                    fb["baseline"].append({"pair": t["pair"], "pooled_id": t["pooled_id"], "spoken": "the reply as given", "error": why})
                    print(f"  WARN baseline {t['pooled_id']}: {why}: the reply itself is spoken", flush=True)
                    got = t["text"]
                t["spoken"] = got
            t["text_ms"] = round(1000 * (time.monotonic() - t0))
        text_meta = fe.meta() if fe is not None else None
        del fe
        _free_gpu()
        res = speak(batch_rows(todo, voices, a.seed), voices, out, fake)
        seconds = res["seconds"]
        missing = [t for t in todo if not Path(res["clips"].get(clip_key(t), "")).is_file()]
        for r in range(1, VOICE_RETRIES + 2):                      # retries of the same rows, then once with a fallback text
            if not missing:
                break
            if r == VOICE_RETRIES + 1:
                from frontend.renderer.safe import SafeFrontend
                plain = SafeFrontend(None)._level("sanitized")
                for t in missing:
                    try:
                        new = plain(t["text"]) if t["system"] == "ours" else t["text"]
                    except Exception:  # noqa: BLE001 - the reply as given
                        new = t["text"]
                    fb["voice"].append({"system": t["system"], "pair": t["pair"], "pooled_id": t["pooled_id"],
                                        "spoken": "the sanitized reply" if t["system"] == "ours" else "the reply as given"})
                    t["spoken"] = new if usable(new, t["text"]) else t["text"]
            print(f"WARN voice: {len(missing)} clips missing; Part 2 round {r + 1}{' with a fallback text' if r == VOICE_RETRIES + 1 else ''}", flush=True)
            more = speak(batch_rows(missing, voices, a.seed), voices, out, fake, round_no=r)
            seconds += more["seconds"]
            res["clips"].update(more["clips"])
            missing = [t for t in missing if not Path(res["clips"].get(clip_key(t), "")).is_file()]
        voice_ms = round(1000 * seconds / max(1, len(todo)))      # Part 2 reports no per-clip time: the runs' mean
        _update_meta(out, fallbacks={**{k: v for k, v in fb.items() if v}, "frontend_load": load_rec}, frontend=text_meta)
        import soundfile as sf
        for i, t in enumerate(todo):
            s, pair, pid, key = t["system"], t["pair"], t["pooled_id"], clip_key(t)
            src = res["clips"].get(key)
            if src is None or not Path(src).is_file():
                print(f"  FAIL {s} {pid}: {res['failed'].get(key, 'no clip from Part 2')}", flush=True)
                continue
            p, info = wav_path(out, s, pair, pid), sf.info(src)
            p.parent.mkdir(parents=True, exist_ok=True)
            man[s, pair, pid] = {"system": s, "pair": pair, "pooled_id": pid, "wav": str(p.relative_to(out)), "sha256": sha256_file(src),
                                     "seconds": round(info.frames / info.samplerate, 3), "sample_rate": info.samplerate, "seed": t["seed"],
                                     "text": t["spoken"], "text_ms": t["text_ms"], "voice_ms": voice_ms}
            write_manifest(out, man, order)                        # row first, then the wav: a wav on disk always has its row
            os.replace(src, p)
            print(f"  {i + 1}/{len(todo)} {s} {pid} {info.frames / info.samplerate:.1f}s", flush=True)
    write_manifest(out, man, order)
    if any(fb.values()) or (load_rec and load_rec["failed"]):
        n = {k: len(v) for k, v in fb.items() if v}
        said = [f"{k} {v}" for k, v in n.items()] + ([f"frontend load: {load_rec['step']}"] if load_rec and load_rec["failed"] else [])
        print(f"WARN fallbacks: {'; '.join(said)} (generate_meta.json 'fallbacks')", flush=True)
    flags = check(out)
    for f in flags:
        print("FLAG", f)
    print(f"done: {len(flags)} flag(s)")
    return 1 if flags else 0


def safe_argv(args, base) -> list[str]:
    """the command line as the outputs record it: no machine path (the module name; inputs relative to their common folder; the
    prompt folder, the speakers file and --out by their own name)"""
    out, flag = ["-m", "eval.runner.generate"], None
    for x in args:
        if x.startswith("--"):
            out.append(x); flag = x
        elif flag == "--inputs":
            try:
                out.append(Path(x).resolve().relative_to(base).as_posix() or ".")
            except ValueError:
                out.append(Path(x).name)
        elif flag in ("--prompt-dir", "--out", "--speakers"):
            out.append(Path(x).name)
        else:
            out.append(x)
    return out


def _update_meta(out, **fields):
    """add ``fields`` to generate_meta.json (a None value is left out)"""
    p = Path(out) / "generate_meta.json"
    meta = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    meta.update({k: v for k, v in fields.items() if v is not None})
    _atomic(p, json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def _write_meta(out, a, argv, systems, hashes, fake, base):
    from frontend import settings
    p = out / "generate_meta.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    # the model folders by their last two path parts only (no machine path in the outputs); the hashes are in freeze.txt
    short = lambda v: "/".join(Path(v).parts[-2:]) if v else ""
    env = {k: short(os.environ.get(k, "")) for k in ("TAGGER_DIR", "ENCODER", "MLM", "XLIT_DIR", "FB_LLM", "SENSE_LORA", "SENSE_PAIR")}
    env |= {"LLM_URL": "set" if os.environ.get("LLM_URL") else "", "LLM_MODEL": os.environ.get("LLM_MODEL", ""),
            "SARVAM_REVISION": os.environ.get("SARVAM_REVISION", "")}
    voice = {"part2": {} if fake else P2.describe(), "bridge": False}
    meta = {"git_commit": a.code_commit or _git("rev-parse", "HEAD") or _synced_sha(), "git_dirty": bool(_git("status", "--porcelain")),
            "settings": settings.current().as_meta(),
                "voice": voice, "models": env, "prompt_sha256": hashes, "systems": [x for x in SYSTEMS if x in {*systems, *old.get("systems", [])}], "seed": a.seed, "fake": fake,
                "appendix_c_prompt_sha256": hashlib.sha256(Path(__file__).with_name("appendix_c.txt").read_bytes()).hexdigest(),
                "argv": safe_argv(sys.argv[1:] if argv is None else argv, base),
                "earlier_argv": [*old.get("earlier_argv", []), *([old["argv"]] if "argv" in old else [])]}
    _atomic(p, json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
