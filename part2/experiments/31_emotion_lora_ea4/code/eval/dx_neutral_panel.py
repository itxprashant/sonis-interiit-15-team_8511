"""Neutral-reading speaker fidelity across languages (1 Dec 2026): python dx_neutral_panel.py <work> <rank> <world>
The competition scores the DEFAULT (non-emotional) reading, so the question for the final pipeline is whether each model keeps the enrolled voice when it
simply reads. The 72 (sentence, enrollment) pairs of the user's emotion_set (3 target languages, enrollments in English, Hindi and Tamil: cross-language
cloning) are rendered with the neutral tag by plain OmniVoice and by every system in env DX_SYSTEMS ('initial' = final Joint, 'name=<run dir>' =
continuation), then scored: WavLM-SV and ECAPA similarity to the RAW enrollment, Whisper error in the target language.
With env DX_EMO=1 every pair is rendered with ITS OWN intended emotion tag (neutral, happy, angry or sad; plain OmniVoice stays neutral) and the emotion judge
is added.  Output <work>/eval/neutral_scores_<rank>_<world>.json (emotion_panel_scores_... when DX_EMO=1)"""
import gc
import hashlib
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path("<ROOT>/t1_bench/runs")
ES = R / "data_exp_20261130_claude_eset"
J = R / "b1_joint_20261130_afshz68l"


def main(work, rank, world):
    import soundfile as sf
    import torch
    from b1_final_listening import Worker
    from gap_cer_hi import cer as gap_cer
    from p2bench import MODELS, WHISPER, load16
    from speechbrain.inference.speaker import EncoderClassifier
    from transformers import pipeline

    from dx_bho_bench_eval import load_system

    rows = [r for n, r in enumerate(json.loads((ES / "manifest.json").read_text(encoding="utf-8"))) if n % world == rank]
    base = ES / "eset"
    folder = work / "eval"
    EMO = os.environ.get("DX_EMO") == "1"
    gen = folder / ("audio_emopanel" if EMO else "audio_neutral")
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    asr = pipeline("automatic-speech-recognition", model=str(MODELS / "whisper-large-v3"), torch_dtype=torch.float16, device="cuda:0")
    for r in rows:
        out = asr([dict(raw=load16(base / r["enroll_denoised"], 30), sampling_rate=16000)], generate_kwargs={"language": WHISPER[r["enroll_lang"]], "task": "transcribe"})
        r["ref_text"] = out[0]["text"].strip()
    del asr
    gc.collect()
    torch.cuda.empty_cache()
    systems = [s.split("=", 1) if "=" in s else (s, s) for s in os.environ["DX_SYSTEMS"].split("+")]
    clips = []
    key_of = lambda r: f"{r['group']}__{r['speaker']}"
    from adapter import model as released
    net = released().eval()                                    # plain OmniVoice
    for r in rows:
        dest = gen / "plain" / f"{key_of(r)}.flac"
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(int(hashlib.sha256(key_of(r).encode()).hexdigest()[:8], 16))
            with torch.inference_mode():
                y = np.asarray(net.generate(text=r["text"], language=r["lang"], ref_audio=str(base / r["enroll_denoised"]), ref_text=r["ref_text"])[0], dtype=np.float32).reshape(-1)
            sf.write(dest, y, 24000, subtype="PCM_16")
        clips.append((r, "plain_omnivoice", dest))
    del net
    gc.collect()
    torch.cuda.empty_cache()
    REFDIR = os.environ.get("DX_REF_DIR")                     # c3 on the input side: the emotion model is prompted with c3's neutral render of the sentence
    for name, spec in systems:
        guide = None
        if "@g" in spec:                                      # 'interp:0.5@g1.0' = that system with emotion guidance 1.0 added
            spec, guide = spec.split("@g")
            guide = float(guide)
        model = load_system(name, spec)
        if guide:
            import dx_emoguide
            dx_emoguide.attach(model, guide)
        for r in rows:
            dest = gen / name / f"{key_of(r)}.flac"
            if not dest.is_file() or dest.stat().st_size < 1000:
                dest.parent.mkdir(parents=True, exist_ok=True)
                stats = model._enrollment_stats(f"{REFDIR}/{key_of(r)}.flac" if REFDIR else str(base / r["enroll_denoised"])).clone()
                stats[0] = (stats[0] - 7) / 8
                stats[1:] = (stats[1:] - model.enrollment_norm[0]) / model.enrollment_norm[1]
                x = dict(text=model._text_features(r["text"]).unsqueeze(0).cuda(), regs=stats.unsqueeze(0).cuda(), labels=torch.tensor([("neutral", "happy", "angry", "sad").index(r["emotion"]) if EMO else 0], device="cuda"))
                row = dict(text=r["text"], lang=r["lang"], emotion=r["emotion"] if EMO else "neutral", ref=f"{REFDIR}/{key_of(r)}.flac" if REFDIR else str(base / r["enroll_denoised"]), ref_text=r["text"] if REFDIR else r["ref_text"],
                           seed=int(hashlib.sha256(key_of(r).encode()).hexdigest()[:8], 16))
                y = np.asarray(model.generate(row, x, mode=os.environ.get("DX_MODE", "tag")), dtype=np.float32).reshape(-1)
                if len(y) < 4800 or not np.isfinite(y).all():
                    print(f'rank {rank}: skipped degenerate render {name} {key_of(r)}', flush=True)
                    continue
                sf.write(dest, y, 24000, subtype='PCM_16')
            clips.append((r, name, dest))
        print(f"rank {rank}: rendered {name}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    groups = defaultdict(list)
    for r, system, path in clips:
        item = dict(key=key_of(r), id=key_of(r), spk=r["speaker"], lang=r["lang"], text=r["text"], ref=str(base / r["enroll_raw"]), ref_text=r["ref_text"], seed=0,
                    emotion=r["emotion"] if EMO else "neutral", enrollment="neutral", actor=None)
        groups[r["lang"]].append((item, system, path))
    scorer = Worker.__new__(Worker)
    scorer.scorer = scorer.decoder = None
    scored = scorer.score(folder, groups, dict(adapter_sha256=None, conditioner_sha256=None, predictor_sha256=None))
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    if EMO:
        from b1_delivery_eval import score as judge_audio
        meta = json.loads((folder / "judge.json").read_text(encoding="utf-8"))
        meta["held_out"] = sorted(set(meta["held_out"]) | {r["speaker"] for r in rows})
        (folder / "judge.json").write_text(json.dumps(meta), encoding="utf-8")
        requests = [dict(**{k: s[k] for k in ("key", "spk", "sha256")}, arm=s["mode"], file=s["path"], diagnosis=False) for s in scored]
        judge_audio(folder, requests, cache_name=f"emopanel_judge_{os.environ.get('DX_TAG', '')}{rank}_{world}.json")
        judged = json.loads((folder / f"emopanel_judge_{os.environ.get('DX_TAG', '')}{rank}_{world}.json").read_text(encoding="utf-8"))
        for s in scored:
            s["heads"] = judged[s["sha256"]]["heads"]
    src = str(MODELS / "spkrec-ecapa-voxceleb")
    ec = EncoderClassifier.from_hparams(source=src, savedir=tempfile.mkdtemp(), overrides={"pretrained_path": src}, run_opts={"device": "cuda"})
    memo = {}

    def emb(path):
        if path not in memo:
            with torch.no_grad():
                memo[path] = torch.nn.functional.normalize(ec.encode_batch(torch.from_numpy(load16(path)).float()[None].cuda()).reshape(-1), dim=0).cpu()
        return memo[path]

    for s in scored:
        s.update(gap_cer=gap_cer(s["text"], s["hypothesis"]), ecapa=float(emb(s["path"]) @ emb(s["ref"])))
    (folder / (f"emotion_panel_scores_{os.environ.get('DX_TAG', '')}{rank}_{world}.json" if EMO else f"neutral_scores_{os.environ.get('DX_TAG', '')}{rank}_{world}.json")).write_text(json.dumps(scored, ensure_ascii=False), encoding="utf-8")
    print(f"rank {rank}: scored {len(scored)} clips", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
