"""Run one frozen request table inside a GPU allocation: bind the backend, synthesize, align, transcribe.

    python -m eval.experiments.prosody_research.job --design smoke_v1 --out {out}

Stages (each resumes from what its output file already holds):
  bind      versions, package and model digests, the generator's effective defaults, every prompt voice (digest, frames,
            frames per unit of text weight; for an edited prompt what was cut and the pauses left), and three parity
            checks that stop the run when they fail: the restated
            length rule and chunker (frontend.handoff.backend) against the installed package on every text; the
            instrumented generation path against ``OmniVoice.generate`` sample for sample; one repeat for determinism.
            A table with grid requests (``infill``): the study's own filling loop against the package's with nothing
            filled, token for token, and what the codec writes for digital silence
  tts       one clip per request: the waveform the generator returns (wav/) and the waveform before its own silence
            trimming (raw/), with the frames, pieces and text it actually used; in a table with grid requests also
            the finished grid of every clip made in one grid (tok/)
  compose   clips with known boundaries, assembled from separately generated pieces
  align     forced alignment of the spoken words (MMS-1b-all, two variants) and energy silences
  asr       Indic-Transcribe-core transcripts, unmodified
  f0        pitch track of the replies whose last words carry a question or exclamation, and their twins

Nothing here scores naturalness. Run only inside an allocation; every write stays in the run's own folder.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import socket
import sys
import time
import unicodedata
from importlib import metadata
from pathlib import Path

import numpy as np
from frontend.handoff import backend as B
from frontend.handoff import delivery

from eval.experiments.prosody_research import acoustics as A
from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import infill as G

ALIGN_LANG = {"ta": "tam", "hi": "hin"}
F0_FINALS = ("question", "exclamation")
MODEL_SUFFIXES = {".json", ".jinja", ".model", ".txt", ".safetensors", ".bin", ".pt", ".py"}


# ------------------------------------------------------------------------------------------------------- small I/O
def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


class Ledger:
    """Append-only JSONL keyed by ``id``; a rerun skips what is already there."""

    def __init__(self, path):
        self.path, self.rows = Path(path), {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[row["id"]] = row

    def add(self, row):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        self.rows[row["id"]] = row


def fingerprint(directory) -> dict:
    directory = Path(directory)
    return {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and p.suffix in MODEL_SUFFIXES and "__pycache__" not in p.parts and ".cache" not in p.parts}


def code_digest(package_dir) -> str:
    """One digest for the python sources of an installed package."""
    package_dir, h = Path(package_dir), hashlib.sha256()
    for p in sorted(package_dir.rglob("*.py")):
        h.update(str(p.relative_to(package_dir)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def log(**kw):
    print(json.dumps(kw, ensure_ascii=False, sort_keys=True), flush=True)


# ------------------------------------------------------------------------------------------------------ case tables
def case_table(requests) -> dict:
    """Per case: the spoken words, their syllables, the boundaries and protected groups (the same in every arm)."""
    out = {}
    for name, cid in sorted({(r["cases"], r["case"]) for r in requests}):
        case = next(c for c in C.load(name) if c["id"] == cid)
        h = C.handoff(case)
        ws = h.words()
        pos = {tok: n for n, tok in enumerate(ws)}
        out[cid] = {
            "id": cid, "pair": case["pair"], "kind": case["kind"], "control_of": case["control_of"], "final": case["final"], "raw": case["text"],
            "tagged": h.tagged, "texts": {p: h.text(p) for p in D.TEXT_ARMS.values()},
            "words": [h.tokens[i].core for i in ws], "syllables": [B.syllables(h.tokens[i].core) for i in ws],
            "lang": [h.tokens[i].lang for i in ws], "group": [h.tokens[i].group for i in ws], "kind_of": [h.tokens[i].kind for i in ws],
            "typ": [h.tokens[i].typ for i in ws],
            "boundaries": [dict(dataclasses.asdict(b), left=pos[b.left], right=pos[b.right]) for b in h.boundaries()],
            "groups": [dict(g, tokens=[pos[t] for t in g["tokens"]]) for g in h.groups()], "facts": case["facts"]}
    return out


# -------------------------------------------------------------------------------------------------------- generator
def load_generator(manifest):
    import torch
    from omnivoice import OmniVoice
    model = OmniVoice.from_pretrained(manifest["models"]["tts"], device_map="cuda", dtype=torch.float16, load_asr=False).eval()
    return model


def voice_file(voice, manifest, code_root) -> Path:
    root = Path(manifest["data"]["voices"]) if voice["root"] == "voices" else Path(code_root)
    return root / voice["file"]


def make_prompts(model, requests, manifest, code_root, out=None):
    """The voice-clone prompt of every voice a table uses, built as Part 2 builds it (path + transcript, the package's
    own prompt preprocessing), after checking the audio's digest; and every edited prompt the table asks for
    (``voice+tight``), whose audio is kept under ``out/prompts``."""
    prompts, info = {}, {}
    rate = float(model.audio_tokenizer.config.frame_rate)
    for vid in sorted({r["voice"] for r in requests}):
        voice = D.voices()[vid]
        path = voice_file(voice, manifest, code_root)
        digest = sha(path)
        if digest != voice["sha256"]:
            raise ValueError(f"voice {vid}: audio digest differs from voices.json")
        prompt = model.create_voice_clone_prompt(ref_audio=str(path), ref_text=voice["text"])
        frames = int(prompt.ref_audio_tokens.size(-1))
        weight = B.text_weight(prompt.ref_text)
        prompts[vid] = prompt
        info[vid] = {"sha256": digest, "path": str(path), "role": voice["role"], "language": voice["language"], "ref_text": prompt.ref_text,
                         "ref_frames": frames, "ref_seconds": frames / rate, "ref_rms": float(prompt.ref_rms), "ref_weight": weight,
                         "seconds_per_weight": frames / rate / weight}
    for vid, edit in edited_prompts(requests):
        prompts[D.prompt_key(vid, edit)], info[D.prompt_key(vid, edit)] = edited_prompt(model, vid, edit, prompts[vid], info[vid], out)
    return prompts, info


def edited_prompts(requests) -> list[tuple[str, str]]:
    """(voice, edit) of every edited prompt a table generates under or matches the seconds of."""
    return sorted({(r["voice"], r.get("prompt_edit") or r.get("match_prompt")) for r in requests
                   if r.get("prompt_edit") or r.get("match_prompt")})


def prompt_of(prompts, request):
    """The prompt a request is generated under: the voice's as served, or its edited form (``prompt_edit``)."""
    return prompts[D.prompt_key(request["voice"], request.get("prompt_edit"))]


def edited_prompt(model, vid, edit, served, served_info, out=None):
    """A voice's prompt with its own pauses cut short (``acoustics.tighten``) and the same transcript, built through the
    package's own prompt preprocessing. The audio goes in as a waveform, so first the unedited waveform is checked to
    give exactly the prompt its path gives. -> (prompt, its record)."""
    import torch
    from omnivoice.utils.audio import load_audio, remove_silence
    if edit not in D.EDIT_CAP_S:
        raise ValueError(f"unknown prompt edit {edit!r}")
    sr, frame_rate = int(model.sampling_rate), float(model.audio_tokenizer.config.frame_rate)
    wave = load_audio(served_info["path"], sr)                                      # as the package loads a path: (1, T) at its own rate
    same = model.create_voice_clone_prompt(ref_audio=(torch.from_numpy(wave.copy()), sr), ref_text=D.voices()[vid]["text"])
    if not torch.equal(same.ref_audio_tokens, served.ref_audio_tokens) or same.ref_text != served.ref_text:
        raise ValueError(f"voice {vid}: the prompt given as a waveform differs from the prompt given as a path")
    tight, cuts = A.tighten(wave[0], sr, cap_s=D.EDIT_CAP_S[edit])
    prompt = model.create_voice_clone_prompt(ref_audio=(torch.from_numpy(tight[np.newaxis, :].copy()), sr), ref_text=D.voices()[vid]["text"])
    frames, weight = int(prompt.ref_audio_tokens.size(-1)), B.text_weight(prompt.ref_text)

    def heard(x):                                                                   # the pauses left after the package's own trimming
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        rms = float(np.sqrt(np.mean(x ** 2)))
        x = x * 0.1 / rms if 0 < rms < 0.1 else x
        return A.pause_stats(remove_silence(x, sr, mid_sil=200, lead_sil=100, trail_sil=200)[0], sr)

    record = {"of": vid, "edit": edit, "cap_s": D.EDIT_CAP_S[edit], "cuts": len(cuts), "removed_seconds": round((wave.shape[-1] - tight.size) / sr, 3),
                  "cut_silences": [[round(a, 3), round(b, 3)] for a, b in cuts], "source_seconds": round(wave.shape[-1] / sr, 3),
                  "audio_sha256": hashlib.sha256(np.ascontiguousarray(tight, dtype="<f4").tobytes()).hexdigest(),
                  "role": served_info["role"], "language": served_info["language"], "ref_text": prompt.ref_text, "ref_frames": frames,
                  "ref_seconds": frames / frame_rate, "ref_rms": float(prompt.ref_rms), "ref_weight": weight,
                  "seconds_per_weight": frames / frame_rate / weight, "served_seconds_per_weight": served_info["seconds_per_weight"],
                  "pauses_as_served": heard(wave), "pauses_edited": heard(tight)}
    if out is not None:
        (out / "prompts").mkdir(exist_ok=True)
        write_wav(out / "prompts" / f"{D.prompt_key(vid, edit)}.flac", tight, sr, flac=True)
    return prompt, record


def traced_generate(model, text, language, prompt, cfg, speed=None, duration=None, keep=None):
    """``OmniVoice.generate`` for one text, keeping what it does on the way: the same calls in the same order, so one
    seed gives the same samples (checked in ``bind``). -> (returned waveform, waveform before post-processing, facts).
    ``keep``: a list that receives the finished grid (C, T) of a reply generated in one piece."""
    import torch
    from omnivoice.models.omnivoice import _combine_text
    from omnivoice.utils.audio import cross_fade_chunks
    from omnivoice.utils.text import chunk_text_punctuation
    with torch.inference_mode():
        model.eval()
        task = model._preprocess_all(text=text, language=language, voice_clone_prompt=prompt,
                                     preprocess_prompt=cfg.preprocess_prompt, speed=speed, duration=duration, normalize_text=False)
        rate = model.audio_tokenizer.config.frame_rate
        short, long_ = task.get_indices(cfg, rate)
        device = model.audio_tokenizer.device

        def decode(tokens):
            return model.audio_tokenizer.decode(tokens.to(device).unsqueeze(0)).audio_values[0].cpu().numpy()

        if short:
            tokens = model._generate_iterative(task.slice_task(short), cfg)[0]
            pieces = [{"text": task.texts[0], "frames": int(tokens.size(-1))}]
            raw = decode(tokens)
            if keep is not None:
                keep.append(tokens.cpu())
        else:
            chunks = model._generate_chunked(task.slice_task(long_), cfg)[0]
            per_char = task.target_lens[0] / len(task.texts[0])
            texts = chunk_text_punctuation(text=task.texts[0], chunk_len=int(cfg.audio_chunk_duration * rate / per_char),
                                           min_chunk_len=3)
            if len(texts) != len(chunks):
                raise ValueError("the pieces restated for the record differ from the generator's")
            pieces = [{"text": t, "frames": int(c.size(-1))} for t, c in zip(texts, chunks)]
            raw = cross_fade_chunks([decode(c) for c in chunks], model.sampling_rate)
        final = model._post_process_audio(raw.copy(), ref_rms=task.ref_rms[0], gen_config=cfg).squeeze(0)
        facts = {"frames": int(task.target_lens[0]), "chunked": not short, "pieces": pieces, "language": task.langs[0],
                     "model_text": _combine_text(ref_text=task.ref_texts[0], text=task.texts[0]),
                     "effective_speed": task.speed[0] if task.speed else None}
    return np.asarray(final, dtype=np.float32), np.asarray(raw, dtype=np.float32).reshape(-1), facts


def generator_language(request):
    """The ``language=`` handed to the generator: ``gen_language`` when a request has it (None = none given, "en", ...), else the
    request's language (the voice's, which alignment and the recogniser also use)."""
    return request["gen_language"] if "gen_language" in request else request["language"]


def generation_config(overrides):
    from omnivoice import OmniVoiceGenerationConfig
    return OmniVoiceGenerationConfig(**overrides)


# -------------------------------------------------------------------------------------------------------------- bind
def stage_bind(out, requests, manifest, code_root, model, prompts, voice_info):
    import omnivoice
    import torch
    from omnivoice import OmniVoiceGenerationConfig
    from omnivoice.models.omnivoice import _combine_text
    from omnivoice.utils.text import add_punctuation, chunk_text_punctuation
    rate = float(model.audio_tokenizer.config.frame_rate)
    synth = [r for r in requests if r["kind"] != "composite"]
    bad = []
    for r in synth:
        p = prompt_of(prompts, r)
        frames = int(p.ref_audio_tokens.size(-1))
        texts = [x["text"] for x in (r.get("segments") or r.get("match_segments") or [])] + ([] if r.get("segments") else [r["text"]])
        for text in texts:
            speed = r["speed"] if r["speed"] else 1.0
            real = model._estimate_target_tokens(text, p.ref_text, frames, speed=speed)
            mine = B.estimate_frames(text, p.ref_text, frames, speed)
            if real != mine:
                bad.append({"kind": "frames", "id": r["id"], "package": real, "restated": mine})
            if _combine_text(ref_text=p.ref_text, text=text) != B.combine_text(text, p.ref_text):
                bad.append({"kind": "combine_text", "id": r["id"]})
            for n in (20, 60, 150, 400):
                if chunk_text_punctuation(text=text, chunk_len=n, min_chunk_len=3) != B.chunk_text(text, n, 3):
                    bad.append({"kind": "chunk", "id": r["id"], "chunk_len": n})
            real_plan = B.plan(text, p.ref_text, frames, rate, speed=speed)
            if real_plan["frames"] != real:
                bad.append({"kind": "plan", "id": r["id"]})
    for vid, voice in D.voices().items():
        if add_punctuation(voice["text"]) != B.add_punctuation(voice["text"]):
            bad.append({"kind": "add_punctuation", "id": vid})
    parity, default = [], OmniVoiceGenerationConfig()
    probe = [r for r in synth if not r.get("segments") and not r.get("same_as") and not r.get("extra_seconds") and not r.get("match_segments")
             and not r.get("min_seconds") and not r.get("max_seconds") and not r.get("max_rate") and not r.get("match_prompt")
             and not r.get("served_floor") and not r.get("l1")
             and r["kind"] != "calibration"]
    picked = (probe[:2] + [r for r in probe if r["gen"]][:1] + [r for r in probe if r["case"].endswith("long1") and not r["gen"]][:1]
              + [r for r in probe if r.get("prompt_edit")][:1])
    for r in {x["id"]: x for x in picked}.values():
        cfg = generation_config(r["gen"])
        torch.manual_seed(r["seed"])
        reference = np.asarray(model.generate(text=r["text"], language=r["language"], voice_clone_prompt=prompt_of(prompts, r),
                                              generation_config=cfg, speed=r["speed"])[0], dtype=np.float32)
        torch.manual_seed(r["seed"])
        mine, _, facts = traced_generate(model, r["text"], r["language"], prompt_of(prompts, r), cfg, speed=r["speed"])
        torch.manual_seed(r["seed"])
        again = np.asarray(model.generate(text=r["text"], language=r["language"], voice_clone_prompt=prompt_of(prompts, r),
                                          generation_config=cfg, speed=r["speed"])[0], dtype=np.float32)
        row = {"id": r["id"], "chunked": facts["chunked"], "samples": int(reference.size),
                   "traced_equals_generate": bool(reference.shape == mine.shape and np.array_equal(reference, mine)),
                   "repeat_equals": bool(reference.shape == again.shape and np.array_equal(reference, again))}
        if not row["traced_equals_generate"]:
            row["max_abs_difference"] = float(np.max(np.abs(reference[:min(reference.size, mine.size)] - mine[:min(reference.size, mine.size)])))
            bad.append({"kind": "traced_generation", "id": r["id"]})
        parity.append(row)
    grid, seen = None, set()
    for r in synth:                                                 # the study's own filling loop, one reply per language
        if not r.get("grid") or r["language"] in seen or needs_voice_rate(r):
            continue
        seen.add(r["language"])
        if grid is None:
            grid = {"silence": G.describe_silence(model, G.silence_tokens(model)), "parity": []}
        prompt = prompt_of(prompts, r)
        frames = (sum(phrase_frames(model, prompt, seg, rate, None, prompts[r["voice"]])[0] for seg in r["segments"]) if r.get("segments")
                  else int(model._estimate_target_tokens(r["text"], prompt.ref_text, int(prompt.ref_audio_tokens.size(-1)))))
        row = dict(G.parity(model, r["text"], r["language"], prompt, generation_config(r["gen"]), frames, r["seed"]), id=r["id"])
        grid["parity"].append(row)
        if not (row["fill_equals_package"] and row["repeat_equals"]):
            bad.append({"kind": "grid_fill", "id": r["id"]})
        anchors = sorted({G.anchor_of(x["grid"]["split"]) for x in synth if (x.get("grid") or {}).get("split")})
        G.SERVED_PROMPT = prompts[r["voice"]]
        for anchor in anchors:                                      # the three-row path with equal pushes against the two-row path
            again = dict(G.split_parity(model, r["text"], r["language"], prompt, generation_config(r["gen"]), frames, r["seed"], anchor=anchor),
                         id=r["id"])
            grid.setdefault("split_parity", []).append(again)
            if not again["repeat_equals"]:
                bad.append({"kind": "grid_split", "id": r["id"], "anchor": anchor})
    packages = {name: code_digest(path) for name, path in manifest["data"].get("omnivoice_packages", {}).items() if Path(path).is_dir()}
    packages["imported"] = code_digest(Path(omnivoice.__file__).parent)
    report = {
        "design": requests[0]["design"], "requests_sha256": D.digest(requests), "git_sha": manifest["git_sha"], "hostname": socket.gethostname(),
        "job_id": os.environ.get("JOB_ID"), "python": sys.executable,
        "versions": {n: metadata.version(n) for n in ("torch", "transformers", "numpy", "torchaudio", "soundfile", "omnivoice", "librosa")},
        "gpu": torch.cuda.get_device_name(0), "omnivoice_code": packages,
        "omnivoice_code_same": len(set(packages.values())) == 1,
        "models": {k: fingerprint(v) for k, v in manifest["models"].items()},
        "generator": {"dtype": "float16", "frame_rate": rate, "sampling_rate": int(model.sampling_rate),
                       "hop_length": int(model.audio_tokenizer.config.hop_length), "defaults": dataclasses.asdict(default),
                       "normalize_text": False, "batch_size": 1, "load_asr": False,
                       "seeding": "torch.manual_seed(seed) before each clip; the generator draws only from torch"},
        "restated": {"weights": B.WEIGHT, "low_frames": B.LOW_FRAMES, "boost": B.BOOST, "chunk_threshold_s": B.CHUNK_THRESHOLD_S,
                      "chunk_s": B.CHUNK_S, "join_silence_s": B.JOIN_SILENCE_S},
        "voices": voice_info, "grid": grid, "parity": {"texts_checked": sum(len(r.get("segments") or r.get("match_segments") or []) + (0 if r.get("segments") else 1)
                                                         for r in synth),
                                        "generation": parity, "failures": bad}}
    write_json(out / "bind.json", report)
    log(stage="bind", failures=len(bad), generation=parity, grid=grid, omnivoice_code_same=report["omnivoice_code_same"])
    if bad:
        raise SystemExit("bind: the restated backend or the instrumented path differs from the installed package")


# --------------------------------------------------------------------------------------------------------------- tts
def write_wav(path, wave, rate, flac=False):
    import soundfile as sf
    tmp = path.with_name(path.name + ".tmp")
    sf.write(tmp, np.clip(wave, -1.0, 1.0), rate, subtype="PCM_16", format="FLAC" if flac else "WAV")
    tmp.replace(path)


def read_wav(path):
    import soundfile as sf
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    return wave.mean(axis=1), rate


def edge_silence(wave, rate):
    start, end = A.speech_span(wave, rate)
    return round(start, 4), round(wave.size / rate - end, 4)


def phrase_seconds(model, prompt, segment, rate, voice_rate=None, served=None):
    """(seconds a phrase gets, whether a bound set them): the generator's own estimate (scaled), or the phrase's
    ``min_seconds`` when the estimate is shorter, or its ceiling (``max_seconds``, or the voice's own rate) when the
    estimate is longer. ``served_floor`` on the phrase: under an edited prompt it gets no fewer seconds than the
    prompt as served (``served``) would give it."""
    if segment.get("l1"):                                          # L1 (prosody_goal): the length model's seconds, under this prompt and this voice's own rate
        from eval.experiments.prosody_goal import l1_length
        return l1_length.job_seconds(model, prompt, segment, rate, voice_rate), True
    frames = int(prompt.ref_audio_tokens.size(-1))
    scale = segment.get("scale") or 1.0
    own = model._estimate_target_tokens(segment["text"], prompt.ref_text, frames, speed=1.0 / scale) / rate
    seconds, forced = delivery.bounded(own, segment, voice_rate)
    if segment.get("served_floor"):
        if served is None:
            raise ValueError("a served floor needs the prompt as served")
        other = model._estimate_target_tokens(segment["text"], served.ref_text, int(served.ref_audio_tokens.size(-1)), speed=1.0 / scale) / rate
        if other > seconds:
            seconds, forced = other, True
    return seconds, forced


def phrase_frames(model, prompt, segment, rate, voice_rate=None, served=None):
    """(frames a phrase gets as a call of its own, whether a bound set them): what ``synth_segments`` makes the
    generator use, so a grid can give the phrase the same frames."""
    seconds, forced = phrase_seconds(model, prompt, segment, rate, voice_rate, served)
    if forced:
        return max(1, int(seconds * rate)), True                   # the package's own rounding of a length in seconds
    scale = segment.get("scale") or 1.0
    return int(model._estimate_target_tokens(segment["text"], prompt.ref_text, int(prompt.ref_audio_tokens.size(-1)), speed=1.0 / scale)), False


def planned_seconds(model, prompt, segments, rate, voice_rate=None, served=None):
    """Seconds a phrase plan takes: each phrase's seconds plus the planned pauses."""
    return sum(phrase_seconds(model, prompt, seg, rate, voice_rate, served)[0] + (seg.get("pause_after_s") or 0.0) for seg in segments)


def needs_voice_rate(request) -> bool:
    """Does this request have a ceiling at the voice's own rate (in its plan, its matched plan, or on the whole reply)?"""
    rows = (request.get("segments") or []) + (request.get("match_segments") or []) + [request]
    return any(r.get("max_rate") == delivery.VOICE or r.get("l1") for r in rows)


def requested_duration(model, request, prompt, rate, voice_rate=None, other=None, served=None):
    """The explicit length (seconds) a whole-reply request asks for, or None for the generator's own estimate.
    ``extra_seconds``: the estimate plus an allowance. ``match_segments``: the length of a phrase plan, so a single
    call can be given the same time with no structure (the strength-matched control). ``min_seconds`` /
    ``max_seconds`` / ``max_rate``: a floor and a ceiling. ``match_prompt``: the generator's own estimate under the
    edited prompt ``other``, so the prompt as served can be given the same time with no prompt change."""
    if request.get("match_prompt"):
        return model._estimate_target_tokens(request["text"], other.ref_text, int(other.ref_audio_tokens.size(-1))) / rate
    if request.get("match_segments"):
        return planned_seconds(model, prompt, request["match_segments"], rate, voice_rate, served)
    if request.get("extra_seconds"):
        frames = int(prompt.ref_audio_tokens.size(-1))
        return model._estimate_target_tokens(request["text"], prompt.ref_text, frames) / rate + request["extra_seconds"]
    if request.get("min_seconds") or request.get("max_seconds") or request.get("max_rate") or request.get("served_floor") or request.get("l1"):
        whole = {"text": request["text"], "l1": request.get("l1"), "min_seconds": request.get("min_seconds"), "max_seconds": request.get("max_seconds"),
                     "max_rate": request.get("max_rate"), "syllables": request.get("syllables"), "served_floor": request.get("served_floor"),
                     "scale": 1.0 / request["speed"] if request.get("speed") else 1.0}
        seconds, forced = phrase_seconds(model, prompt, whole, rate, voice_rate, served)
        return seconds if forced else None
    return None


def voice_rates(out, requests) -> dict:
    """{voice: its own speaking rate} from the calibration clips of a table (``delivery.voice_rate``), written next to
    the results. A voice with no calibration clip has no entry."""
    by = {}
    for r in requests:
        if r["kind"] == "calibration":
            wave, sr = read_wav(out / "wav" / f"{r['id']}.wav")
            by.setdefault(r["voice"], []).append((wave, sr, r["syllables"]))
    rates = {voice: round(delivery.voice_rate(clips), 4) for voice, clips in sorted(by.items())}
    if rates:
        write_json(out / "voice_rates.json", {"rates": rates, "clips": {v: len(c) for v, c in by.items()},
                                                  "each": {v: [round(delivery.articulation_rate(*c), 3) for c in cs] for v, cs in by.items()}})
    return rates


def own_pause(out, requests, request, model):
    """The frames of a pause the model itself wrote under this request's prompt (``infill.own_pause`` over the voice's
    calibration clips, which are generated before any reply), as a (C, n) tensor; what was taken is written next to
    the results (``own_pause.json``)."""
    import torch
    clips = []
    for r in requests:
        if r["kind"] == "calibration" and r["voice"] == request["voice"] and r.get("prompt_edit") == request.get("prompt_edit"):
            wave, rate = read_wav(out / "raw" / f"{r['id']}.flac")
            clips.append((r["id"], np.load(out / "tok" / f"{r['id']}.npy"), wave, rate))
    if not clips:
        raise ValueError(f"{request['id']}: a hold of the model's own pause needs calibration clips of its voice")
    found = G.own_pause(clips, int(model.audio_tokenizer.config.hop_length))
    key = D.prompt_key(request["voice"], request.get("prompt_edit"))
    path = out / "own_pause.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    record[key] = {"id": found["id"], "frames": found["frames"], "inside": found["inside"], "trimmed": found["trimmed"], "clips": len(clips),
                       "columns": found["columns"].T.tolist()}
    write_json(path, record)
    log(stage="tts", own_pause={key: {"id": found["id"], "frames": found["frames"], "inside": found["inside"], "trimmed": found["trimmed"]}})
    return torch.from_numpy(found["columns"].astype(np.int64))


def synth_segments(model, req, prompt, cfg, voice_rate=None, served=None):
    """A reply generated phrase by phrase: each phrase gets its own frames, the silence after it is exactly the plan's.
    Each phrase is cut to its speech (its own edge silence carries no decision) and joined with digital silence."""
    rate, frame_rate = int(model.sampling_rate), float(model.audio_tokenizer.config.frame_rate)
    parts, facts = [], []
    for seg in req["segments"]:
        scale = seg.get("scale") or 1.0
        seconds, floored = phrase_seconds(model, prompt, seg, frame_rate, voice_rate, served)
        t0 = time.monotonic()
        _, raw, info = traced_generate(model, seg["text"], req["language"], prompt, cfg, speed=None if scale == 1.0 or floored else 1.0 / scale,
                                       duration=seconds if floored else None)
        parts.append(raw)
        facts.append(dict(info, pause_after_s=seg.get("pause_after_s") or 0.0, floored=floored, generation_seconds=round(time.monotonic() - t0, 4)))
    wave = A.join_segments(parts, rate, [f["pause_after_s"] for f in facts][:-1])
    if prompt.ref_rms is not None and prompt.ref_rms < 0.1:
        wave = wave * prompt.ref_rms / 0.1                        # the generator's own level rule for a quiet prompt
    return wave.astype(np.float32), np.concatenate(parts), {
        "frames": sum(f["frames"] for f in facts), "chunked": False, "segmented": True, "language": facts[0]["language"],
        "pieces": [{"text": f["pieces"][0]["text"], "frames": f["frames"], "pause_after_s": f["pause_after_s"], "floored": f["floored"],
                     "generation_seconds": f["generation_seconds"]} for f in facts],          # the first one is the time to first audio
        "model_text": " || ".join(f["model_text"] for f in facts), "effective_speed": None}


def tts_row(request, facts, final, raw, rate, generation_seconds, wav_sha256, raw_sha256) -> dict:
    """The record of one synthesized clip: what was asked, what the generator actually used, what came out."""
    lead, trail = edge_silence(raw, rate)
    row = {"id": request["id"], "seed": request["seed"], "voice": request["voice"], "prompt": D.prompt_key(request["voice"], request.get("prompt_edit")),
               "text": request["text"], "gen": request["gen"], "speed": request["speed"], "seconds": final.size / rate, "raw_seconds": raw.size / rate, "raw_lead_silence": lead,
               "raw_trail_silence": trail, "generation_seconds": round(generation_seconds, 4), "wav_sha256": wav_sha256, "raw_sha256": raw_sha256}
    clash = set(row) & set(facts)
    if clash:
        raise ValueError(f"generator facts would overwrite request fields: {sorted(clash)}")
    return dict(row, **facts)


def stage_tts(out, requests, model, prompts, manifest=None):
    import torch
    (out / "wav").mkdir(exist_ok=True)
    (out / "raw").mkdir(exist_ok=True)
    ledger, rate = Ledger(out / "tts.jsonl"), int(model.sampling_rate)
    todo = [r for r in requests if r["kind"] != "composite" and not r.get("same_as") and r["id"] not in ledger.rows]
    todo.sort(key=lambda r: r["kind"] != "calibration")           # a voice's own rate is measured before any arm that uses it
    log(stage="tts", todo=len(todo), done=len(ledger.rows))
    rates = None
    grids = any(r.get("grid") for r in requests)                  # a table of the sixth stage keeps every finished grid
    zero = G.silence_tokens(model) if grids else None
    barred = [(0, int(torch.mode(zero[0]).values))] if grids else None      # the codec's first-layer code for digital silence
    pauses = {}                                                    # prompt -> the frames of a pause the model wrote under it
    frame_rate = float(model.audio_tokenizer.config.frame_rate)
    if grids:
        (out / "tok").mkdir(exist_ok=True)
    for n, r in enumerate(todo):
        cfg = generation_config(r["gen"])
        own, kept = None, []
        if needs_voice_rate(r):
            if rates is None:                                      # every calibration clip is on disk by now
                rates = voice_rates(out, requests)
                log(stage="tts", voice_rates=rates)
            own = rates[r["voice"]]
        prompt = prompt_of(prompts, r)
        budget, silence = None, zero
        mending = bool(r.get("grid")) and r["grid"]["mode"] == "repair"
        if mending:                                                # the finished grid of another clip of this study
            mended = Path(manifest["remote_workspace"]) / "runs" / r["grid"]["run"] / "out" / "tok" / f"{r['grid']['clip']}.npy"
            source = torch.from_numpy(np.load(mended).astype(np.int64))
        elif r.get("grid") and r["grid"]["mode"] != "whole":          # hold, left, plain and sentences: the plan's frames
            budget = [phrase_frames(model, prompt, seg, frame_rate, own, prompts[r["voice"]]) for seg in r["segments"]]
            if r["grid"].get("source") == "own":
                key = D.prompt_key(r["voice"], r.get("prompt_edit"))
                if key not in pauses:                              # every calibration clip is on disk by now
                    pauses[key] = own_pause(out, requests, r, model)
                silence = pauses[key]
        G.SERVED_PROMPT = prompts[r["voice"]]                     # for a split whose push towards the voice alone uses the prompt as served
        torch.manual_seed(r["seed"])
        t0 = time.monotonic()
        if mending:
            final, raw, facts, tokens = G.repair(model, r, prompt, cfg, source)
            kept.append(tokens)
        elif r.get("grid") and r["grid"]["mode"] == "whole":      # one call at the generator's own length, through the study's loop
            final, raw, facts, tokens = G.whole(model, r, prompt, cfg)
            kept.append(tokens)
        elif r.get("grid") and r["grid"]["mode"] == "sentences":  # one call per sentence, held silences inside each
            final, raw, facts = G.by_sentence(model, r, prompt, cfg, budget, silence, A.join_segments)
        elif r.get("grid"):
            final, raw, facts, tokens = G.synth(model, r, prompt, cfg, budget, silence, barred if r["grid"].get("bar") else None)
            kept.append(tokens)
        elif r.get("segments"):
            final, raw, facts = synth_segments(model, r, prompt, cfg, own, prompts[r["voice"]])
        else:
            other = prompts[D.prompt_key(r["voice"], r["match_prompt"])] if r.get("match_prompt") else None
            duration = requested_duration(model, r, prompt, frame_rate, own, other, prompts[r["voice"]])
            final, raw, facts = traced_generate(model, r["text"], generator_language(r), prompt, cfg,
                                                speed=r["speed"], duration=duration,
                                                keep=kept if grids else None)
            facts["requested_seconds"] = duration
        if own is not None:
            facts["voice_rate"] = own
        torch.cuda.synchronize()
        seconds = time.monotonic() - t0
        if not final.size or not np.isfinite(final).all() or not np.any(final):
            raise ValueError(f"{r['id']}: empty, non-finite or silent waveform")
        wav, flac = out / "wav" / f"{r['id']}.wav", out / "raw" / f"{r['id']}.flac"
        write_wav(wav, final, rate)
        write_wav(flac, raw, rate, flac=True)
        if len(kept) == 1:                                         # one grid for the whole clip: kept for the token report and for repair
            np.save(out / "tok" / f"{r['id']}.npy", kept[0].numpy().astype(np.int16))
            facts = dict(facts, tokens_kept=True)
        ledger.add(tts_row(r, facts, final, raw, rate, seconds, sha(wav), sha(flac)))
        if n % 25 == 0:
            log(stage="tts", complete=len(ledger.rows), remaining=len(todo) - n - 1)
    write_json(out / "tts.metrics.json", {"clips": len(ledger.rows), "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
                                              "audio_seconds": sum(x["seconds"] for x in ledger.rows.values()),
                                              "generation_seconds": sum(x["generation_seconds"] for x in ledger.rows.values())})


# ----------------------------------------------------------------------------------------------------------- compose
def stage_compose(out, requests):
    """Clips whose boundary is known: two pieces cut to their speech, joined with ``gap_s`` of digital silence."""
    ledger, pieces = Ledger(out / "compose.jsonl"), Ledger(out / "tts.jsonl").rows
    for r in requests:
        if r["kind"] != "composite" or r["id"] in ledger.rows:
            continue
        left, rate = read_wav(out / "wav" / f"{r['left']}.wav")
        right, rate2 = read_wav(out / "wav" / f"{r['right']}.wav")
        if rate != rate2 or r["left"] not in pieces or r["right"] not in pieces:
            raise ValueError("composite pieces missing or at different rates")
        _l0, l1 = A.speech_span(left, rate)
        r0, _r1 = A.speech_span(right, rate)
        a = left[:int(round(l1 * rate))]  # noqa: RUF046 - kept as written, the value may be a numpy scalar
        b = right[int(round(r0 * rate)):]  # noqa: RUF046 - kept as written, the value may be a numpy scalar
        wave = np.concatenate([a, np.zeros(int(round(r["gap_s"] * rate)), dtype=np.float32), b])  # noqa: RUF046 - kept as written, the value may be a numpy scalar
        path = out / "wav" / f"{r['id']}.wav"
        write_wav(path, wave, rate)
        ledger.add({"id": r["id"], "left": r["left"], "right": r["right"], "gap_s": r["gap_s"], "boundary": r["boundary"],
                        "boundary_kind": r["boundary_kind"], "left_end": round(a.size / rate, 4),
                        "right_start": round(a.size / rate + r["gap_s"], 4), "seconds": wave.size / rate, "wav_sha256": sha(path)})
    log(stage="compose", clips=len(ledger.rows))


# -------------------------------------------------------------------------------------------------------------- align
def align_symbols(words, vocab_native, vocab_en=None):
    """Target symbols of a word list for CTC alignment: (symbols, word index per symbol (-1: word separator), source
    per symbol ("native" | "en"), characters dropped because no vocabulary has them, words left with no symbol)."""
    symbols, word_of, source, dropped, empty = [], [], [], 0, []
    for w, word in enumerate(words):
        kept = []
        for ch in unicodedata.normalize("NFC", word).lower():
            if vocab_en is not None and "a" <= ch <= "z" and ch in vocab_en:
                kept.append((ch, "en"))
            elif ch in vocab_native and len(ch) == 1 and ch != "|":
                kept.append((ch, "native"))
            else:
                dropped += 1
        if not kept:
            empty.append(w)
            continue
        if symbols:
            symbols.append("|"); word_of.append(-1); source.append("bar")
        for ch, src in kept:
            symbols.append(ch); word_of.append(w); source.append(src)
    return symbols, word_of, source, dropped, empty


def align_clip(words, logp_native, vocab_native, logp_en=None, vocab_en=None):
    """-> dict(times=[[start, end] | None per word], confidence=[mean symbol posterior | None], score, dropped)."""
    symbols, word_of, source, dropped, empty = align_symbols(words, vocab_native, vocab_en if logp_en is not None else None)
    T = logp_native.shape[0]
    emission = np.empty((T, len(symbols)), dtype=np.float32)
    for s, (ch, src) in enumerate(zip(symbols, source)):
        if src == "en":
            emission[:, s] = logp_en[:, vocab_en[ch]]
        elif src == "bar" and logp_en is not None:
            emission[:, s] = np.maximum(logp_native[:, vocab_native["|"]], logp_en[:, vocab_en["|"]])
        else:
            emission[:, s] = logp_native[:, vocab_native[ch]]
    blank = logp_native[:, vocab_native["<pad>"]]
    if logp_en is not None:
        blank = np.maximum(blank, logp_en[:, vocab_en["<pad>"]])
    spans, score = A.forced_align(emission, blank, symbols)
    best = np.array([emission[a:b + 1, s].max() for s, (a, b) in enumerate(spans)])
    times, conf = [None] * len(words), [None] * len(words)
    kept = sorted({w for w in word_of if w >= 0})
    for w, span in zip(kept, A.word_times(spans, word_of, 0.02)):
        times[w] = [round(span[0], 3), round(span[1], 3)]
        conf[w] = round(float(np.exp(best[[i for i, x in enumerate(word_of) if x == w]].mean())), 4)
    return {"times": times, "confidence": conf, "score": round(score, 4), "dropped": dropped, "unaligned": empty}


def stage_align(out, requests, manifest, table):
    import torch
    import torchaudio
    from transformers import AutoFeatureExtractor, Wav2Vec2ForCTC
    path = manifest["models"]["aligner"]
    vocab = json.loads((Path(path) / "vocab.json").read_text(encoding="utf-8"))
    ledger = Ledger(out / "align.jsonl")
    clips = [r for r in requests if not r.get("same_as") and r["kind"] not in ("piece", "calibration") and r["id"] not in ledger.rows]
    log(stage="align", todo=len(clips), done=len(ledger.rows))
    if not clips:
        return
    extractor = AutoFeatureExtractor.from_pretrained(path)

    def emissions(model, ids):
        result = {}
        for cid in ids:
            wave, rate = read_wav(out / "wav" / f"{cid}.wav")
            x = torch.from_numpy(wave)
            if rate != 16000:
                x = torchaudio.functional.resample(x, rate, 16000)
            inputs = extractor(x.numpy(), sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                logits = model(inputs.input_values.to("cuda")).logits[0]
            result[cid] = torch.log_softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float32)
        return result

    by_lang = {}
    for r in clips:
        by_lang.setdefault(ALIGN_LANG[r["language"]], []).append(r)
    first = sorted(by_lang)[0]  # noqa: FURB192 - empty input raises IndexError today
    model = Wav2Vec2ForCTC.from_pretrained(path, target_lang=first, ignore_mismatched_sizes=True).to("cuda").eval()
    native = {}
    for lang in sorted(by_lang):
        if lang != first:
            model.load_adapter(lang)
        if model.lm_head.out_features != len(vocab[lang]):
            raise ValueError(f"adapter {lang}: head size {model.lm_head.out_features} differs from its vocabulary")
        native.update(emissions(model, [r["id"] for r in by_lang[lang]]))
    model.load_adapter("eng")
    if model.lm_head.out_features != len(vocab["eng"]):
        raise ValueError("adapter eng: head size differs from its vocabulary")
    english = emissions(model, [r["id"] for r in clips])
    del model
    torch.cuda.empty_cache()
    for r in clips:
        lang, words = ALIGN_LANG[r["language"]], r.get("align_words") or table[r["case"]]["words"]
        wave, rate = read_wav(out / "wav" / f"{r['id']}.wav")
        row = {"id": r["id"], "seconds": wave.size / rate, "frames": int(native[r["id"]].shape[0]),
                   "silences": [list(s) for s in A.silences(wave, rate)], "speech_level_db": round(A.speech_level(A.frame_db(wave, rate)), 2),
                   "single": align_clip(words, native[r["id"]], vocab[lang]),
                   "dual": align_clip(words, native[r["id"]], vocab[lang], english[r["id"]], vocab["eng"])}
        ledger.add(row)
    log(stage="align", clips=len(ledger.rows))


# ---------------------------------------------------------------------------------------------------------------- asr
def stage_asr(out, requests, manifest):
    import torch
    import torchaudio
    ledger = Ledger(out / "asr.jsonl")
    clips = [r for r in requests if r["kind"] == "reply" and not r.get("same_as") and r["id"] not in ledger.rows]
    log(stage="asr", todo=len(clips), done=len(ledger.rows))
    if not clips:
        return
    sys.dont_write_bytecode = True                              # the ASR wrapper is imported from a shared read-only tree
    sys.path.insert(0, manifest["models"]["asr"])
    from indic_transcribe import IndicTranscribe
    from long_form import transcribe_long
    model = IndicTranscribe.from_pretrained(manifest["models"]["asr"], device="cuda", dtype=torch.bfloat16)
    for r in clips:
        wave, rate = read_wav(out / "wav" / f"{r['id']}.wav")
        x = torch.from_numpy(wave)
        if rate != 16000:
            x = torchaudio.functional.resample(x, rate, 16000)
        x = x.numpy()
        t0 = time.monotonic()
        torch.manual_seed(4)
        with torch.inference_mode():
            text = (transcribe_long(model, x, lang=r["language"], mode="native") if len(x) > 40 * 16000
                    else model.transcribe(x, lang=r["language"], mode="native"))
        ledger.add({"id": r["id"], "text": str(text), "mode": "native", "language": r["language"], "seconds": round(time.monotonic() - t0, 3)})
    del model
    torch.cuda.empty_cache()
    log(stage="asr", clips=len(ledger.rows))


# ----------------------------------------------------------------------------------------------------------------- f0
def stage_f0(out, requests, table):
    import librosa
    ledger = Ledger(out / "f0.jsonl")
    stems = {cid[:4] for cid, c in table.items() if c["final"] in F0_FINALS}       # ta04q -> its twin ta04s, ta10 -> ta10c
    wanted = {cid for cid in table if cid[:4] in stems}
    clips = [r for r in requests if r["kind"] == "reply" and not r.get("same_as") and r["case"] in wanted and r["id"] not in ledger.rows]
    log(stage="f0", todo=len(clips))
    for r in clips:
        wave, rate = read_wav(out / "wav" / f"{r['id']}.wav")
        y = librosa.resample(wave, orig_sr=rate, target_sr=16000)
        f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=16000, frame_length=1024, hop_length=160)
        ledger.add({"id": r["id"], "hop_s": 0.01, "f0": [None if not v or not np.isfinite(x) else round(float(x), 1) for x, v in zip(f0, voiced)]})
    log(stage="f0", clips=len(ledger.rows))


# --------------------------------------------------------------------------------------------------------------- main
STAGES = ("bind", "tts", "compose", "align", "asr", "f0")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--design", required=True, choices=D.names())
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stages", default=",".join(STAGES))
    a = p.parse_args()
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    if not a.out.resolve().is_relative_to(Path(manifest["remote_workspace"]).resolve()):
        raise SystemExit("outputs must stay inside the study's own workspace")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA allocation required")
    a.out.mkdir(parents=True, exist_ok=True)
    code_root = Path(__file__).resolve().parents[3]
    requests = D.table(a.design)
    table = case_table(requests)
    frozen = {"design": a.design, "requests_sha256": D.digest(requests), "cases_sha256": D.digest(table)}
    marker = a.out / "design.json"
    if marker.exists() and json.loads(marker.read_text()) != frozen:
        raise SystemExit("this output folder holds another request table; use a new run")
    write_json(marker, frozen)
    (a.out / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in requests), encoding="utf-8")
    write_json(a.out / "cases.json", table)
    stages = [s for s in a.stages.split(",") if s]
    started = time.monotonic()
    if "bind" in stages or "tts" in stages:
        model = load_generator(manifest)
        prompts, voice_info = make_prompts(model, requests, manifest, code_root, a.out)
        if "bind" in stages:
            stage_bind(a.out, requests, manifest, code_root, model, prompts, voice_info)
        if "tts" in stages:
            stage_tts(a.out, requests, model, prompts, manifest)
        del model, prompts
        torch.cuda.empty_cache()
    if "compose" in stages:
        stage_compose(a.out, requests)
    if "align" in stages:
        stage_align(a.out, requests, manifest, table)
    if "asr" in stages:
        stage_asr(a.out, requests, manifest)
    if "f0" in stages:
        stage_f0(a.out, requests, table)
    done = {name: len(Ledger(a.out / f"{name}.jsonl").rows) for name in ("tts", "compose", "align", "asr", "f0")}
    synth = sum(1 for r in requests if r["kind"] != "composite" and not r.get("same_as"))
    report = dict(frozen, stages=stages, requests=len(requests), synthesized_expected=synth, done=done,
                  complete=done["tts"] == synth, elapsed_seconds=round(time.monotonic() - started, 1),
                  human_review="pending", quality="not automatically scored")
    write_json(a.out / "report.json", report)
    log(**report)


if __name__ == "__main__":
    main()
