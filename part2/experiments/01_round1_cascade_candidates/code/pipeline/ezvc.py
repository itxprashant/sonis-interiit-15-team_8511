"""EZ-VC batch conversion (ezvc env): same job list format as pipeline/seedvc.py.

  python pipeline/ezvc.py jobs jobs.json     [{"src": wav to convert, "ref": target-voice wav, "out": wav}, ...]

EZ-VC (SPRINGLab/EZ-VC @ 0fc142ee, code MIT, weights CC-BY-NC-4.0): XEUS (espnet/xeus old checkpoint) layer-14
features -> 500-way k-means units of the source = the "text"; the reference audio and ITS units are the F5-TTS prompt;
F5-TTS-style flow matching (DiT, 22 layers) generates the mel, BigVGAN 16 kHz renders it. Trained on Indian languages,
timbre-only (it regenerates content from units, so the source speaker's voice cannot pass through).
Settings: the repo notebook's (speed 1.0, cfg / sway / rms defaults of utils_infer) with nfe_step 32 (utils_infer
default; the notebook uses 12 for speed). Output resampled to 24 kHz, peak-limited to 0.95. Existing outputs skipped.
All weights from models/ (ez-vc, xeus, bigvgan-16khz); the repo's Hub lookups are redirected there.
"""
import json
import os
import sys
from pathlib import Path

ARGV = sys.argv[1:2] + [str(Path(a).resolve()) for a in sys.argv[2:]]
P2C = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P2C))
from common import MODELS, W  # noqa: E402

EZ = W / "third_party" / "ez-vc" / "src"
LOCAL = {"hf://espnet/xeus/model/xeus_checkpoint_old.pth": MODELS / "xeus" / "model" / "xeus_checkpoint_old.pth",
         "hf://SPRINGLab/EZ-VC/kmeans_xeus_500_multilingual.pkl": MODELS / "ez-vc" / "kmeans_xeus_500_multilingual.pkl",
         "hf://SPRINGLab/EZ-VC/model_2700000.safetensors": MODELS / "ez-vc" / "model_2700000.safetensors",
         "hf://SPRINGLab/EZ-VC/vocab.txt": MODELS / "ez-vc" / "vocab.txt"}

import cached_path as _cp  # noqa: E402

_orig_cp = _cp.cached_path


def _local_cp(url, *a, **k):
    if str(url) in LOCAL:
        return LOCAL[str(url)]
    if str(url).startswith("hf://"):
        raise FileNotFoundError(f"EZ-VC asked for {url}, which has no local copy (offline)")
    return _orig_cp(url, *a, **k)


_cp.cached_path = _local_cp
import importlib.machinery  # noqa: E402
import types  # noqa: E402
_wandb = types.ModuleType("wandb")                            # imported by f5_tts' trainer only; never used here
_wandb.__spec__ = importlib.machinery.ModuleSpec("wandb", None)   # accelerate probes find_spec("wandb")
sys.modules.setdefault("wandb", _wandb)
sys.path.insert(0, str(EZ))
os.chdir(EZ / "f5_tts" / "infer")          # utils_xeus reads xeus/config.yaml and xeus/char_map.json relative to here

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from hydra.utils import get_class  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from f5_tts.infer.utils_infer import (cfg_strength, cross_fade_duration, fix_duration, infer_process,  # noqa: E402
                                      load_model, load_vocoder, nfe_step, sway_sampling_coef, target_rms)
from f5_tts.infer.utils_xeus import ApplyKmeans, extract_units, load_xeus_model  # noqa: E402
import torchaudio  # noqa: E402


def _sf_load(path, *a, **k):
    """torchaudio.load via soundfile: the installed torchaudio routes load() through torchcodec, which needs FFmpeg
    libraries this cluster does not have. Same return value: (channels x samples float tensor, sample rate)."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(wav.T.copy()), sr


torchaudio.load = _sf_load

SR_OUT = 24000
DEVICE = os.environ.get("EZVC_DEVICE", "cuda")


def load_xeus(device):
    """XEUS from a copy of its config with settings the installed ESPnet no longer accepts removed
    (activation_ckpt: training-time recomputation only). The repo's own config file is left untouched."""
    import yaml
    from espnet2.tasks.ssl import SSLTask
    cfg = yaml.safe_load(open("xeus/config.yaml"))
    for key in ("activation_ckpt",):
        cfg.get("encoder_conf", {}).pop(key, None)
    patched = P2C / "cache" / "ezvc" / "xeus_config.yaml"
    patched.parent.mkdir(parents=True, exist_ok=True)
    patched.write_text(yaml.safe_dump(cfg))
    m, _ = SSLTask.build_model_from_file(str(patched), str(LOCAL["hf://espnet/xeus/model/xeus_checkpoint_old.pth"]),
                                         device)
    return m


if os.environ.get("EZVC_ONLY_XEUS"):        # quick check: build XEUS only, then exit
    load_xeus("cpu")
    print("xeus ok")
    sys.exit(0)
xeus = load_xeus(DEVICE).eval()
kmeans = ApplyKmeans(DEVICE)
def load_bigvgan(path, device):
    """BigVGAN 16 kHz from config.json + bigvgan_generator.pt — the same steps as BigVGAN._from_pretrained, without
    its huggingface_hub wrapper (whose signature no longer matches the installed huggingface_hub)."""
    from third_party.BigVGAN import bigvgan
    m = bigvgan.BigVGAN(bigvgan.load_hparams_from_json(str(Path(path) / "config.json")), use_cuda_kernel=False)
    ckpt = torch.load(Path(path) / "bigvgan_generator.pt", map_location="cpu")
    try:
        m.load_state_dict(ckpt["generator"])
    except RuntimeError:
        m.remove_weight_norm()
        m.load_state_dict(ckpt["generator"])
    else:
        m.remove_weight_norm()
    return m.eval().to(device)


vocoder = load_bigvgan(MODELS / "bigvgan-16khz", DEVICE)
cfg = OmegaConf.load(EZ / "f5_tts" / "configs" / "F5TTS_Base_EZ-VC.yaml")
model = load_model(get_class(f"f5_tts.model.{cfg.model.backbone}"), cfg.model.arch,
                   str(LOCAL["hf://SPRINGLab/EZ-VC/model_2700000.safetensors"]), mel_spec_type="bigvgan",
                   vocab_file=str(LOCAL["hf://SPRINGLab/EZ-VC/vocab.txt"]), device=DEVICE)
_units = {}


def units(path):
    if path not in _units:
        _units[path] = extract_units(path, xeus, kmeans, DEVICE)
    return _units[path]


def convert(src, ref):
    wav, sr, _ = infer_process(ref, units(ref), units(src), model, vocoder, mel_spec_type="bigvgan",
                               target_rms=target_rms, cross_fade_duration=cross_fade_duration, nfe_step=nfe_step,
                               cfg_strength=cfg_strength, sway_sampling_coef=sway_sampling_coef, speed=1.0,
                               fix_duration=fix_duration, device=DEVICE)
    wav = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=sr, target_sr=SR_OUT)
    pk = float(np.max(np.abs(wav)) + 1e-9)
    return wav / pk * 0.95 if pk > 0.95 else wav


if __name__ == "__main__":
    if not ARGV or ARGV[0] not in ("jobs", "smoke"):
        raise SystemExit(__doc__)
    jobs = json.loads(Path(ARGV[1]).read_text())
    if ARGV[0] == "smoke":                  # one conversion to a scratch file (EZVC_DEVICE=cpu works on a login node)
        out = P2C / "cache" / "ezvc" / "smoke.wav"
        with torch.inference_mode():
            w = convert(jobs[0]["src"], jobs[0]["ref"])
        sf.write(out, w, SR_OUT)
        print(f"smoke ok: {len(w) / SR_OUT:.2f} s -> {out}")
        sys.exit(0)
    n = 0
    with torch.inference_mode():
        for j in jobs:
            out = Path(j["out"])
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out, convert(j["src"], j["ref"]), SR_OUT)
            n += 1
            print("converted", out.name, flush=True)
    print(f"done: {n} converted, {len(jobs) - n} cached")
