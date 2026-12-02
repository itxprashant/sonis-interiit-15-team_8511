"""A4 router: the router pool's voice prompts, their registration for the study's job, and the features of every voice's prompt.

    # on the cluster (cluster_a4.sh MODE=router_prompts / features), CPU only, after cluster_p_align.sh MODE=router:
    python -m eval.experiments.prosody_goal.a4_voices build --p-align $W/prosody_goal/p_align --out $W/prosody_goal/voices
    python -m eval.experiments.prosody_goal.a4_voices features --voices-root <assets/voices> --code-root <code> --out a4_features.json [--bind <run>/out/bind.json]

``build``: per router speaker the exported utterances (job 204782 / its rerun: ``<p_align>/router/wav/*.wav``, ``<set>/shard_0000.utterances.jsonl``, the
builder's choice in ``<p_align>/manifest_router/router_prompts.json``) are joined in the builder's order with 0.3 s of digital silence (the study's prompts
are enrollment + 0.3 s + clips) into ``<out>/router/rt_<lang>_<k>.wav`` (24 kHz, mono, 16 bit); the transcript is the utterances' transcripts joined by a
space (event / pause tags removed). ``<out>/voices.json`` is in the study's format (file, language, provenance, role, root, sha256, text) with an absolute
``file`` (``pathlib`` ignores the root then: ``job.voice_file`` finds it without a change). ``install`` makes ``design.voices()`` return the study's voices
plus these (``A4_VOICES`` = that file); Member C's voice folder is never touched. A speaker whose exported utterances give under 15 s keeps what exists
when it is >= 10 s (``short``: true in its provenance and in ``build.json``), else it gets no voice.

``features``: for every voice of the rule (development: the Part 2 speaker, the study's development slow voice, the FLEURS control; held out: the study's
three held-out slow voices and the router voices) the three prompt features, from the prompt's wav and transcript (CPU, no model):
  seconds_per_weight  prompt seconds / ``backend.text_weight(backend.add_punctuation(transcript))``, the length rule's rate (OmniVoice sets a reply's length
                      from it). The wav's duration stands in for the prompt's frames after the generator's trimming; ``--bind`` (a run's ``bind.json``) replaces
                      it by the job's own ``seconds_per_weight`` (``source`` says which).
  pause_share         share of the prompt's time in interior silences >= 150 ms (``audio.silences``)
  articulation_rate   syllables per second of the transcript with every silence >= 150 ms and the ends taken out (``delivery.articulation_rate``)
Slow voice = high seconds_per_weight, high pause_share, low articulation_rate (``frontend.handoff.delivery.ROUTER_FEATURES``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from frontend.handoff import backend, delivery
from frontend.handoff.audio import silences

from eval.experiments.prosody_goal import p_text as T
from eval.experiments.prosody_research import design as D

GAP_S = 0.3
RATE = 24000
MIN_PROMPT_S, SHORT_MIN_S = 15.0, 10.0
ROLE = "a4_router"
PAUSE_S = 0.150
FEATURES = tuple(delivery.ROUTER_FEATURES)


def safe_id(utt_id: str) -> str:
    """``p_align.safe_id`` (file-name-safe form of an utterance id), restated so this module needs no aligner imports."""
    return re.sub(r"[^\w.+-]", "_", str(utt_id))


def clean_transcript(text: str) -> str:
    return re.sub(r"\s+", " ", T._TOKEN.sub(" ", text or "")).strip()


# ------------------------------------------------------------------------------------------------------------- registry
_CACHE: dict = {}


def registry_path() -> Path | None:
    p = os.environ.get("A4_VOICES")
    return Path(p) if p else None


def registry() -> dict:
    """{voice id: voices.json entry} of the registered router voices (empty when ``A4_VOICES`` is not set or the file is not there)."""
    path = registry_path()
    if path is None or not path.exists():
        return {}
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = json.loads(path.read_text(encoding="utf-8"))["voices"]
    return _CACHE[key]


def install() -> None:
    """``design.voices()`` = the study's voices + the registry (the study's ids win; a clash is an error). Idempotent."""
    if getattr(D.voices, "a4", False):
        return
    study = D.voices

    def voices() -> dict:
        out = dict(study())
        for vid, v in registry().items():
            if vid in out:
                raise ValueError(f"voice {vid}: in the study's voices.json and in {registry_path()}")
            out[vid] = v
        return out

    voices.a4 = True
    D.voices = voices


def router_voices(lang: str) -> list[str]:
    return sorted(v for v, e in registry().items() if e.get("role") == ROLE and e["language"] == lang)


def voice_sets(lang: str) -> dict[str, list[str]]:
    """{"dev": [...], "held_out": [...]} voice ids of the rule: development = Part 2 speaker, the study's development slow voice, FLEURS control;
    held out = the study's three held-out slow voices + the registered router voices of the language."""
    return {"dev": [D.PART2_VOICE[lang], D.PROMPT_PILOT[lang][0], f"fleurs_{lang}"], "held_out": [*D.HELD_OUT_SLOW[lang], *router_voices(lang)]}


# ----------------------------------------------------------------------------------------------------------- the prompts
def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """(mono float32 waveform, sampling rate): ``soundfile`` when installed (any format the study's voices use), else the stdlib reader (16-bit PCM)."""
    try:
        import soundfile as sf
    except ImportError:
        import wave
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                raise ValueError(f"{path}: install soundfile to read other than 16-bit PCM")
            data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            return (data.reshape(-1, w.getnchannels()).mean(axis=1) if w.getnchannels() > 1 else data), w.getframerate()
    wave_, rate = sf.read(str(path), dtype="float32", always_2d=False)
    return (wave_.mean(axis=1) if wave_.ndim > 1 else wave_), rate


def write_wav(path: Path, wave_: np.ndarray, rate: int) -> None:
    """Mono 16-bit PCM (stdlib writer: the prompt the job reads is what this wrote)."""
    import wave
    pcm = (np.clip(np.asarray(wave_, dtype=np.float32), -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def join_prompt(waves: list[np.ndarray], rate: int, gap_s: float = GAP_S) -> np.ndarray:
    gap = np.zeros(int(round(gap_s * rate)), dtype=np.float32)  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    parts = []
    for i, w in enumerate(waves):
        parts += ([gap] if i else []) + [np.asarray(w, dtype=np.float32)]
    return np.concatenate(parts)


def utterance_rows(p_align: Path) -> dict[str, dict]:
    """{utterance id: row} of every exported utterance that aligned (``router/<set>/shard_*.utterances.jsonl``)."""
    out = {}
    for f in sorted((p_align / "router").glob("*/shard_*.utterances.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    out[row["id"]] = row
    return out


def build(p_align: Path, out: Path) -> dict:
    """Write the prompts and ``voices.json`` for every router speaker; return the report (also ``build.json``)."""
    prompts = json.loads((p_align / "manifest_router" / "router_prompts.json").read_text(encoding="utf-8"))
    rows, voices, report = utterance_rows(p_align), {}, {}
    (out / "router").mkdir(parents=True, exist_ok=True)
    for lang in sorted(prompts):
        for k, speaker in enumerate(sorted(prompts[lang]), 1):
            vid, want = f"rt_{lang}_{k}", prompts[lang][speaker]
            note = {"speaker": speaker, "planned": None if want is None else want["seconds"]}
            report[f"{vid}"] = note
            if want is None:
                note["status"] = "no prompt: the builder found under 10 s of usable read speech"
                continue
            got = [i for i in want["ids"] if i in rows and (p_align / "router" / "wav" / f"{safe_id(i)}.wav").exists()]
            waves = []
            for i in got:
                w, r = read_wav(p_align / "router" / "wav" / f"{safe_id(i)}.wav")
                if r != RATE:
                    raise ValueError(f"{i}: {r} Hz, expected {RATE}")
                waves.append(w)
            seconds = sum(w.size for w in waves) / RATE + GAP_S * max(len(waves) - 1, 0)
            note.update(utterances=len(got), dropped=[i for i in want["ids"] if i not in got], seconds=round(seconds, 2))
            if seconds < SHORT_MIN_S:
                note["status"] = "no prompt: under 10 s of the chosen utterances aligned and were exported"
                continue
            wave = join_prompt(waves, RATE)
            path = (out / "router" / f"{vid}.wav").resolve()
            write_wav(path, wave, RATE)
            short = seconds < MIN_PROMPT_S
            note.update(status="short prompt (10-15 s)" if short else "ok", short=short)
            text = " ".join(clean_transcript(rows[i]["text"]) for i in got)
            voices[vid] = {
                "file": str(path), "language": lang, "role": ROLE, "root": "voices", "sha256": sha256_of(path), "text": text, "speaker": speaker, "seconds": round(seconds, 2),
                "provenance": (f"A4 router pool: IndicVoices-R read speaker {speaker} ({want.get('gender') or '?'}), {len(got)} utterances ({', '.join(got)}) joined in the "
                            f"builder's hash order with {GAP_S} s of silence, {seconds:.1f} s{' (SHORT: under 15 s, all that exists)' if short else ''}. Exported by the "
                            f"alignment job (p_align MODE=router); built by prosody_goal.a4_voices build. Native speech, never in P's train / dev / test.")}
    (out / "voices.json").write_text(json.dumps({"_doc": "A4 router voices (prosody_goal.a4_voices build); same format as prosody_research/voices.json, absolute file paths. "
                                                         "Set A4_VOICES to this file.", "voices": voices}, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "build.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------------------------------------------- features
def prompt_features(wave: np.ndarray, rate: int, transcript: str) -> dict:
    """The three features of one prompt (see the module docstring)."""
    wave = np.asarray(wave, dtype=np.float32)
    total = wave.size / rate
    inside = [(s, e) for s, e in silences(wave, rate) if s > 0.0 and e < total - 1e-6 and e - s >= PAUSE_S - 1e-6]
    weight = backend.text_weight(backend.add_punctuation(transcript))
    syllables = sum(backend.syllables(w) for w in transcript.split())
    return {"seconds": round(total, 3), "weight": round(weight, 2), "syllables": syllables, "seconds_per_weight": round(total / weight, 5),
                "pause_share": round(sum(e - s for s, e in inside) / total, 4), "pauses": len(inside),
                "articulation_rate": round(delivery.articulation_rate(wave, rate, syllables, PAUSE_S), 4)}


def voice_path(entry: dict, voices_root: Path, code_root: Path) -> Path:
    """``job.voice_file``: the study's voices under the assets folder or the code tree; an absolute ``file`` (router voices) is itself."""
    return (Path(voices_root) if entry["root"] == "voices" else Path(code_root)) / entry["file"]


def features(langs, voices_root: Path, code_root: Path, bind: dict | None = None) -> dict:
    """{lang: {voice: {set, kind, features..., source}}} for every voice of the rule."""
    allv, out = D.voices(), {}
    for lang in langs:
        out[lang] = {}
        for which, ids in voice_sets(lang).items():
            for vid in ids:
                e = allv[vid]
                wave, rate = read_wav(voice_path(e, voices_root, code_root))
                f = prompt_features(wave, rate, e["text"])
                f.update(set=which, kind="router" if e.get("role") == ROLE else "study", source="wav duration", seconds_per_weight_wav=f["seconds_per_weight"])
                if bind and vid in bind.get("voices", {}):
                    f["seconds_per_weight"], f["source"] = round(float(bind["voices"][vid]["seconds_per_weight"]), 5), "bind.json (prompt frames after trimming)"
                out[lang][vid] = f
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--p-align", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("features")
    f.add_argument("--voices-root", type=Path, required=True, help="the study's assets/voices folder (read only)")
    f.add_argument("--code-root", type=Path, required=True, help="the code tree (FLEURS controls live in eval/runner/ref_voices)")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--langs", default="hi,ta")
    f.add_argument("--bind", type=Path, help="a run's out/bind.json: the job's own seconds_per_weight")
    a = p.parse_args()
    install()
    if a.cmd == "build":
        rep = build(a.p_align, a.out)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        print(f"{sum(v.get('status') in ('ok', 'short prompt (10-15 s)') for v in rep.values())} voices of {len(rep)} speakers -> {a.out / 'voices.json'}")
    else:
        bind = json.loads(a.bind.read_text(encoding="utf-8")) if a.bind else None
        res = features(a.langs.split(","), a.voices_root, a.code_root, bind)
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        for lang, vs in res.items():
            for v, x in vs.items():
                print(lang, f"{v:24s}", x["set"], *(f"{k}={x[k]}" for k in FEATURES))


if __name__ == "__main__":
    main()
