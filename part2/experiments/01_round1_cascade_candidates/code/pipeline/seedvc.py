"""Seed-VC v1 conversion (svc env): one model load, one convert(), two entry points.

Model: speech model DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned (22.05 kHz, whisper-small content,
CAM++ style, no F0 conditioning), the same path as seed-vc/inference.py with f0_condition=False.
Settings: fp16, 30 diffusion steps, CFG 0.7, reference truncated to 25 s, chunks with 16-frame crossfades,
output resampled to 24 kHz and limited to peak 0.95.

  python pipeline/seedvc.py jobs jobs.json     [{"src": wav to convert, "ref": target-voice wav, "out": wav}, ...]
  python pipeline/seedvc.py v3                 v3 eval systems (the output-side cascade and its controls):
        vc_natzs  natzs    -> eval speaker   (the cascade)
        vc_C3     C3_s42   -> eval speaker
        vc_zs     zeroshot -> eval speaker   (control: converter artifacts only)
  python pipeline/seedvc.py smoke <out_dir>    converts two v3 zero-shot items
  optional on any mode: --checkpoint runs/b_ws/ema-70000.pth (fine-tuned model; its config picks the content
  encoder) and --style <speaker>.pt (inverted style vector + prefix frames, train/seedvc/invert_style.py)

Weights come from $MODELS (seed-vc/, campplus/, whisper-small/, bigvgan-v2-22khz-80band-256x/), never the Hub.
Seed-VC's own code is imported from $SEED_VC_DIR, and its configs are read relative to it, so the process
changes into that folder; paths given on the command line are resolved first. Existing outputs are skipped.
"""
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

def _pop_flag(argv, name):
    if name in argv:
        i = argv.index(name)
        val = argv[i + 1]
        del argv[i:i + 2]
        return val
    return None


_argv = sys.argv[1:]
# Optional, for fine-tuned models (train/seedvc): --checkpoint <ema-*.pth|ckpt-*.pt> --style <inverted style .pt>
# (the content encoder comes from the checkpoint's own config). Without them: the released model, as before.
CKPT = _pop_flag(_argv, "--checkpoint")
STYLE = _pop_flag(_argv, "--style")
CKPT, STYLE = [str(Path(p).resolve()) if p else None for p in (CKPT, STYLE)]
ARGV = _argv[:1] + [str(Path(a).resolve()) for a in _argv[1:]]  # before the chdir below
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
import yaml  # noqa: E402

from common import MODELS, SEED_VC_DIR, V3_OUT, load_v3_items, safe  # noqa: E402

if CKPT:   # import before seed-vc is on sys.path: its own train.py would shadow our `train` package
    from train.seedvc import content as _content  # noqa: E402

os.chdir(SEED_VC_DIR)
sys.path.insert(0, str(SEED_VC_DIR))
import inference as svc  # noqa: E402


def _local(repo_id, model_filename="pytorch_model.bin", config_filename=None):
    if repo_id == "funasr/campplus":
        return str(MODELS / "campplus" / model_filename)
    assert repo_id == "Plachta/Seed-VC" and config_filename, (repo_id, model_filename)
    cfg = yaml.safe_load((SEED_VC_DIR / "configs" / "presets" / config_filename).read_text())
    cfg["model_params"]["speech_tokenizer"]["name"] = str(MODELS / "whisper-small")
    cfg["model_params"]["vocoder"]["name"] = str(MODELS / "bigvgan-v2-22khz-80band-256x")
    out = Path(os.environ.get("TMPDIR", "/tmp")) / f"seedvc_{config_filename}"
    out.write_text(yaml.safe_dump(cfg))
    return str(MODELS / "seed-vc" / model_filename), str(out)


svc.load_custom_model_from_hf = _local

SR_OUT = 24000
STEPS, CFG = 30, 0.7
V3_SOURCES = {"vc_natzs": "natzs", "vc_C3": "C3_s42", "vc_zs": "zeroshot"}

args = Namespace(fp16=True, f0_condition=False, checkpoint=None, config=None)
model, semantic_fn, _, vocoder_fn, campplus, to_mel, mel_args = svc.load_models(args)
device = svc.device
if CKPT:
    from modules.commons import build_model, recursive_munch
    _st = torch.load(CKPT, map_location="cpu")
    _cfg = _st["cfg"]
    semantic_fn, _dim = _content.build(_cfg["train"]["content"], device, _cfg["train"].get("it_layer", -1))
    _mp = _cfg["model_params"]
    _mp["length_regulator"]["in_channels"] = _dim
    model = build_model(recursive_munch(_mp), stage="DiT")
    _net = _st["net"] if "net" in _st else _st["ema"]
    for _k in model:
        model[_k].load_state_dict(_net[_k])
        model[_k].eval().to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
    print(f"fine-tuned Seed-VC: {CKPT} (content {_cfg['train']['content']})", flush=True)
STYLE_OVERRIDE = torch.load(STYLE, map_location="cpu") if STYLE else None
sr = mel_args["sampling_rate"]
hop = 256
max_ctx = sr // hop * 30
ov_frames = 16
ov_wave = ov_frames * hop

ref_cache = {}


@torch.no_grad()
def ref_features(path):
    if path not in ref_cache:
        ref = torch.tensor(librosa.load(path, sr=sr)[0][:sr * 25]).unsqueeze(0).float().to(device)
        ref16 = torchaudio.functional.resample(ref, sr, 16000)
        mel2 = to_mel(ref)
        S_ori = semantic_fn(ref16)
        feat2 = torchaudio.compliance.kaldi.fbank(ref16, num_mel_bins=80, dither=0, sample_frequency=16000)
        style2 = campplus((feat2 - feat2.mean(dim=0, keepdim=True)).unsqueeze(0))
        prompt, *_ = model.length_regulator(S_ori, ylens=torch.LongTensor([mel2.size(2)]).to(device),
                                            n_quantizers=3, f0=None)
        if STYLE_OVERRIDE is not None:   # per-speaker inversion (train/seedvc/invert_style.py)
            style2 = STYLE_OVERRIDE["style"].to(device).to(style2.dtype)
            pre = STYLE_OVERRIDE.get("prefix_mel")
            if pre is not None:          # learned prompt frames, zero content, prepended to the reference
                pre = pre.to(device).to(mel2.dtype)
                mel2 = torch.cat([pre, mel2], dim=2)
                prompt = torch.cat([torch.zeros(1, pre.size(2), prompt.size(2), device=device,
                                                dtype=prompt.dtype), prompt], dim=1)
        ref_cache[path] = (mel2, style2, prompt)
    return ref_cache[path]


@torch.no_grad()
def convert(src_path, ref_path):
    mel2, style2, prompt = ref_features(ref_path)
    src = torch.tensor(librosa.load(src_path, sr=sr)[0]).unsqueeze(0).float().to(device)
    src16 = torchaudio.functional.resample(src, sr, 16000)
    assert src16.size(-1) <= 16000 * 30, src_path
    S_alt = semantic_fn(src16)
    mel = to_mel(src)
    cond, *_ = model.length_regulator(S_alt, ylens=torch.LongTensor([mel.size(2)]).to(device),
                                      n_quantizers=3, f0=None)
    window = max_ctx - mel2.size(2)
    done, chunks, prev = 0, [], None
    while done < cond.size(1):
        chunk = cond[:, done:done + window]
        last = done + window >= cond.size(1)
        cat = torch.cat([prompt, chunk], dim=1)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(device), mel2, style2, None,
                                      STEPS, inference_cfg_rate=CFG)[:, :, mel2.size(-1):]
        wave = vocoder_fn(out.float()).squeeze()[None, :]
        if prev is None and last:
            chunks.append(wave[0].cpu().numpy())
            break
        if prev is None:
            chunks.append(wave[0, :-ov_wave].cpu().numpy())
        elif last:
            chunks.append(svc.crossfade(prev.cpu().numpy(), wave[0].cpu().numpy(), ov_wave))
            break
        else:
            chunks.append(svc.crossfade(prev.cpu().numpy(), wave[0, :-ov_wave].cpu().numpy(), ov_wave))
        prev = wave[0, -ov_wave:]
        done += out.size(2) - ov_frames
    wav = np.concatenate(chunks).astype(np.float32)
    wav = librosa.resample(wav, orig_sr=sr, target_sr=SR_OUT)
    pk = float(np.max(np.abs(wav)))
    return wav / pk * 0.95 if pk > 0.95 else wav


def run_jobs(jobs):
    n = 0
    for job in jobs:
        out = Path(job["out"])
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, convert(job["src"], job["ref"]), SR_OUT)
        n += 1
        print("converted", out.name, flush=True)
    print(f"done: {n} converted, {len(jobs) - n} cached")


def v3_jobs():
    jobs, missing = [], {}
    for system, source in V3_SOURCES.items():
        for it in load_v3_items():
            src = V3_OUT / "gen" / source / f"{safe(it['key'])}.wav"
            if not src.exists():
                missing[source] = missing.get(source, 0) + 1
                continue
            jobs.append({"src": str(src), "ref": it["enroll"], "out": str(V3_OUT / "gen" / system / src.name)})
    for source, n in missing.items():
        print(f"skipped {n} items: no {source} source audio under {V3_OUT / 'gen' / source}")
    return jobs


if __name__ == "__main__":
    mode = ARGV[0] if ARGV else ""
    if mode == "jobs":
        run_jobs(json.loads(Path(ARGV[1]).read_text()))
    elif mode == "v3":
        run_jobs(v3_jobs())
    elif mode == "smoke":
        out_dir = Path(ARGV[1])
        out_dir.mkdir(parents=True, exist_ok=True)
        for it in load_v3_items()[:2]:
            src = V3_OUT / "gen" / "zeroshot" / f"{safe(it['key'])}.wav"
            sf.write(out_dir / f"{safe(it['key'])}.wav", convert(str(src), it["enroll"]), SR_OUT)
        print("smoke ok")
    else:
        raise SystemExit(__doc__)
