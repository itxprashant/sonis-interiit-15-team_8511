"""Matched, resumable audio diagnostics using the project's existing voice stack.

Run only in an allocated GPU job. Input: two blinded options per changed span
from the review pack. Output: shared waveform clips and unmodified native ASR
transcripts, not human scores or training labels.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import gc
import json
import os
import re
import sys
import time
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import complete_rows, request_hash, sha
from shared.rng import rng_for

LANGUAGE = {"hi-en": "hi", "ta-en": "ta"}


def select_cases(rows, per_pair=0):
    """Cap complete pairs of alternatives, never individual audio options."""
    if per_pair < 0 or not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("unique nonempty audio requests and a nonnegative case cap required")
    groups = collections.defaultdict(list)
    for row in rows:
        if (not re.fullmatch(r"[0-9a-f]{12}_[AB]", row["id"])
                or row["pair"] not in LANGUAGE or row["lang"] != LANGUAGE[row["pair"]]
                or not isinstance(row["text"], str) or not row["text"].strip()):
            raise ValueError("two-option native Hindi/Tamil review requests required")
        groups[row["id"].rsplit("_", 1)[0]].append(row)
    by_pair = collections.defaultdict(list)
    for identity, options in groups.items():
        if len(options) != 2 or {r["id"][-1] for r in options} != {"A", "B"} or len({r["pair"] for r in options}) != 1:
            raise ValueError("every audio case needs both matched alternatives in one pair")
        by_pair[options[0]["pair"]].append(identity)
    selected = []
    for pair, identities in sorted(by_pair.items()):
        identities.sort()
        rng_for("money_audio_cases", pair).shuffle(identities)
        for identity in identities[:per_pair or len(identities)]:
            selected.extend(groups[identity])
    return sorted(selected, key=lambda r: r["id"])


def clip_requests(rows):
    clips, mapping = {}, []
    for row in rows:
        content = {key: row[key] for key in ("pair", "lang", "text")}
        key = request_hash(content)[:24]
        clip = dict(content, id=key)
        if key in clips and clips[key] != clip:
            raise ValueError("audio clip hash collision")
        clips[key] = clip
        mapping.append(dict(row, clip=key, wav=f"wav/{key}.wav"))
    return clips, mapping


def fingerprint(directory, *, code_only=False):
    suffixes = {".py"} if code_only else {".json", ".yaml", ".yml", ".model", ".txt", ".py", ".bin", ".pt", ".safetensors"}
    files = {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob("*"))
             if p.is_file() and p.suffix in suffixes and "__pycache__" not in p.parts and ".cache" not in p.parts}
    if not files or (not code_only and not any(Path(name).suffix in {".bin", ".pt", ".safetensors"} for name in files)):
        raise ValueError("complete local model/code files required for the audio fingerprint")
    return files


def append(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-pair", type=int, default=0, help="zero: every case; one: compatibility only")
    a = p.parse_args()
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    if not a.out.resolve().is_relative_to(Path(manifest["remote_workspace"]).resolve()):
        raise ValueError("audio artifacts must stay inside the campaign workspace")
    # The downloaded ASR wrapper is imported from a shared read-only model tree.
    sys.dont_write_bytecode = True
    import numpy as np
    import omnivoice
    import soundfile as sf
    import torch
    import torchaudio
    from omnivoice import OmniVoice, OmniVoiceGenerationConfig
    if not torch.cuda.is_available():
        raise SystemExit("CUDA allocation required; refusing CPU synthesis")
    rows = read(a.requests)
    selected = select_cases(rows, a.per_pair)
    clips, mapping = clip_requests(selected)
    tts_path, asr_path = [Path(manifest["models"][key]) for key in ("tts", "asr")]
    generation = OmniVoiceGenerationConfig()
    refs = {f"ref_{lang}.{ext}": sha(a.reference_dir/f"ref_{lang}.{ext}")
            for lang in sorted({r["lang"] for r in selected}) for ext in ("wav", "txt")}
    cfg = {"git_sha": manifest["git_sha"], "seed": 4, "requests_sha256": sha(a.requests),
               "selected_sha256": request_hash(selected), "per_pair": a.per_pair,
               "tts_model": str(tts_path), "asr_model": str(asr_path), "reference_dir": str(a.reference_dir), "references": refs,
               "model_files": {"tts": fingerprint(tts_path), "asr": fingerprint(asr_path)},
               "omnivoice_code": fingerprint(Path(omnivoice.__file__).parent, code_only=True),
               "versions": {name: metadata.version(name) for name in ("torch", "transformers", "numpy", "torchaudio", "soundfile", "omnivoice")},
               "tts": {"dtype": "float16", "batch_size": 1, "normalize_text": False, "generation": dataclasses.asdict(generation)},
               "asr": {"dtype": "bfloat16", "mode": "native", "language_hint": "fixed_by_pair", "long_form_after_seconds": 40},
               "scope": "changed_validation_spans_only", "human_review": "pending", "quality": "not automatically scored"}
    a.out.mkdir(parents=True, exist_ok=True)
    config_path = a.out/"config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != cfg:
        raise ValueError("audio input/model/voice/code settings changed; use a new run")
    write_json(config_path, cfg)
    write(a.out/"audio_map.jsonl", mapping)
    wav_dir = a.out/"wav"
    wav_dir.mkdir(exist_ok=True)
    tts_file, asr_file = a.out/"tts.jsonl", a.out/"asr.jsonl"
    done = complete_rows(tts_file)
    if set(done)-set(clips):
        raise ValueError("completed audio contains another request set")
    for key, record in done.items():
        if record["request_sha256"] != request_hash(clips[key]) or record["wav_sha256"] != sha(wav_dir/f"{key}.wav"):
            raise ValueError("completed waveform or its request changed")
    todo = [key for key in sorted(clips) if key not in done]
    if todo:
        start = time.monotonic()
        torch.manual_seed(4)
        model = OmniVoice.from_pretrained(str(tts_path), device_map="cuda:0", dtype=torch.float16).eval()
        sample_rate = int(model.sampling_rate)
        voices = {}
        for lang in sorted({r["lang"] for r in selected}):
            audio, rate = sf.read(a.reference_dir/f"ref_{lang}.wav", dtype="float32", always_2d=True)
            waveform = torch.from_numpy(np.ascontiguousarray(audio.mean(axis=1)))[None, :]
            text = (a.reference_dir/f"ref_{lang}.txt").read_text(encoding="utf-8").strip()
            voices[lang] = (waveform, rate, text)
        for key in todo:
            row = clips[key]; waveform, rate, ref_text = voices[row["lang"]]
            torch.manual_seed(4)
            ts = time.monotonic()
            try:
                with torch.inference_mode():
                    generated = model.generate(text=[row["text"]], language=row["lang"],
                        ref_audio=[(waveform, rate)], ref_text=[ref_text], generation_config=generation, normalize_text=False)
                if len(generated) != 1:
                    raise ValueError("TTS output count differs from its request")
                audio = np.asarray(generated[0], dtype=np.float32).reshape(-1)
                if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
                    raise ValueError("empty, nonfinite or silent waveform")
                temporary = wav_dir/f"{key}.tmp.wav"
                sf.write(temporary, audio, sample_rate, subtype="PCM_16")
                destination = wav_dir/f"{key}.wav"
                temporary.replace(destination)
                record = {"id": key, "request_sha256": request_hash(row), "wav_sha256": sha(destination),
                              "sample_rate": sample_rate, "seconds": audio.size/sample_rate,
                              "generation_seconds": time.monotonic()-ts}
                append(tts_file, record)
                done[key] = record
                print(json.dumps({"stage": "tts", "complete": len(done), "total": len(clips)}), flush=True)
            except Exception as error:
                append(a.out/"errors.jsonl", {"stage": "tts", "id": key, "error": f"{type(error).__name__}: {error}"})
                raise
        write_json(a.out/"tts.metrics.json", {"seconds": time.monotonic()-start,
                   "generated_this_execution": len(todo), "peak_memory_bytes": torch.cuda.max_memory_allocated()})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    transcripts = complete_rows(asr_file)
    if set(transcripts)-set(clips):
        raise ValueError("ASR contains another request set")

    def transcript_request(key):
        return {"id": key, "wav_sha256": done[key]["wav_sha256"], "lang": clips[key]["lang"], "mode": "native"}

    for key, record in transcripts.items():
        if record["request_sha256"] != request_hash(transcript_request(key)):
            raise ValueError("ASR response belongs to a different waveform/language")
    todo = [key for key in sorted(clips) if key not in transcripts]
    if todo:
        sys.path.insert(0, str(asr_path))
        from indic_transcribe import IndicTranscribe
        from long_form import transcribe_long
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(4)
        start = time.monotonic()
        model = IndicTranscribe.from_pretrained(str(asr_path), device="cuda", dtype=torch.bfloat16)
        for key in todo:
            ts = time.monotonic()
            try:
                audio, rate = sf.read(wav_dir/f"{key}.wav", dtype="float32", always_2d=True)
                samples = torch.from_numpy(np.ascontiguousarray(audio.mean(axis=1)))
                if rate != 16000:
                    samples = torchaudio.functional.resample(samples, rate, 16000)
                samples = samples.numpy()
                torch.manual_seed(4)
                with torch.inference_mode():
                    if len(samples) > 40*16000:
                        transcript = transcribe_long(model, samples, lang=clips[key]["lang"], mode="native")
                    else:
                        transcript = model.transcribe(samples, lang=clips[key]["lang"], mode="native")
                if not isinstance(transcript, str) or not transcript.strip():
                    raise ValueError("empty ASR transcript")
                record = {"id": key, "request_sha256": request_hash(transcript_request(key)), "text": transcript,
                              "transcription_seconds": time.monotonic()-ts}
                append(asr_file, record)
                transcripts[key] = record
                print(json.dumps({"stage": "asr", "complete": len(transcripts), "total": len(clips)}), flush=True)
            except Exception as error:
                append(a.out/"errors.jsonl", {"stage": "asr", "id": key, "error": f"{type(error).__name__}: {error}"})
                raise
        write_json(a.out/"asr.metrics.json", {"seconds": time.monotonic()-start,
                   "transcribed_this_execution": len(todo), "peak_memory_bytes": torch.cuda.max_memory_allocated()})
    report = {"complete": len(done)==len(transcripts)==len(clips), "original_requests": len(rows),
                  "selected_requests": len(selected), "selected_spans": len(selected)//2, "unique_clips": len(clips),
                  "synthesized": len(done), "transcribed": len(transcripts),
                  "total_audio_seconds": sum(r["seconds"] for r in done.values()),
                  "synthesis_loop_seconds": sum(r["generation_seconds"] for r in done.values()),
                  "transcription_loop_seconds": sum(r["transcription_seconds"] for r in transcripts.values()),
                  "config_sha256": sha(config_path), "raw_transcripts": "unmodified", "human_review": "pending",
                  "scope": cfg["scope"], "quality": "not automatically scored"}
    write_json(a.out/"report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
