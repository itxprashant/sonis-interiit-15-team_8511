"""Seed-VC conversion of the training-prompt donor clips into each training speaker's voice (Seed-VC environment, GPU).

  python -m src.training.seedvc.convert <work>/training/<system>/prompts/vc_jobs_<k>.json --checkpoint <ema-*.pth>
      jobs = [{"src": donor clip, "ref": speaker reference (<= 25 s), "out": wav}, ...]; existing outputs are skipped

The same conversion as the inference pipeline's Seed-VC step: speech model DiT_seed_v2_uvit_whisper_small_wavenet_
bigvgan_pruned with the trained checkpoint's weights and content encoder (include.seedvc_content), fp16, 30
diffusion steps, CFG 0.7, reference truncated to 25 s, 30 s context windows with 16-frame crossfades, output at
24 kHz limited to peak 0.95. Weights from P2_MODELS_DIR; Seed-VC's own code from P2_SEEDVC_CODE (the process
changes into that folder, so paths are resolved first).
"""
import argparse
import json
import os
import sys
from argparse import Namespace
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('jobs')
    ap.add_argument('--checkpoint', required=True, help='trained Seed-VC ema-<step>.pth (or ckpt-<step>.pt)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    jobs = json.loads(Path(a.jobs).resolve().read_text())
    ckpt = str(Path(a.checkpoint).resolve())

    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    import yaml

    from include import config as C
    from include.seeding import seed_everything
    from src.training import settings as S
    from include import seedvc_content as content_mod
    seed_everything(a.seed)

    code = Path(S.SEEDVC_CODE)
    os.chdir(code)
    sys.path.insert(0, str(code))
    import inference as svc

    def _local(repo_id, model_filename='pytorch_model.bin', config_filename=None):
        if repo_id == 'funasr/campplus':
            return str(S.MODEL['campplus'] / model_filename)
        cfg = yaml.safe_load((code / 'configs' / 'presets' / config_filename).read_text())
        cfg['model_params']['speech_tokenizer']['name'] = str(S.MODEL['whisper-small'])
        cfg['model_params']['vocoder']['name'] = str(S.MODEL['bigvgan-v2-22khz-80band-256x'])
        out = Path(os.environ.get('TMPDIR', '/tmp')) / f'seedvc_{config_filename}'
        out.write_text(yaml.safe_dump(cfg))
        return str(S.MODEL['seed-vc'] / model_filename), str(out)

    svc.load_custom_model_from_hf = _local
    model, semantic_fn, _, vocoder_fn, campplus, to_mel, mel_args = svc.load_models(
        Namespace(fp16=True, f0_condition=False, checkpoint=None, config=None))
    device = svc.device
    from modules.commons import build_model, recursive_munch
    st = torch.load(ckpt, map_location='cpu')
    cfg = st['cfg']
    semantic_fn, dim = content_mod.build(cfg['train']['content'], device, cfg['train'].get('it_layer', -1))
    mp = cfg['model_params']
    mp['length_regulator']['in_channels'] = dim
    model = build_model(recursive_munch(mp), stage='DiT')
    net = st['net'] if 'net' in st else st['ema']
    for k in model:
        model[k].load_state_dict(net[k])
        model[k].eval().to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

    sr = mel_args['sampling_rate']
    hop, ov_frames = C.SEEDVC_HOP, C.SEEDVC_OVERLAP_FRAMES
    max_ctx, ov_wave = sr // hop * C.SEEDVC_CTX_S, C.SEEDVC_OVERLAP_FRAMES * C.SEEDVC_HOP
    cache = {}

    @torch.no_grad()
    def ref_features(path):
        if path not in cache:
            ref = torch.tensor(librosa.load(path, sr=sr)[0][:sr * C.SEEDVC_REF_MAX_S]).unsqueeze(0).float().to(device)
            ref16 = torchaudio.functional.resample(ref, sr, 16000)
            mel2 = to_mel(ref)
            feat2 = torchaudio.compliance.kaldi.fbank(ref16, num_mel_bins=80, dither=0, sample_frequency=16000)
            style2 = campplus((feat2 - feat2.mean(dim=0, keepdim=True)).unsqueeze(0))
            prompt, *_ = model.length_regulator(semantic_fn(ref16), ylens=torch.LongTensor([mel2.size(2)]).to(device),
                                                n_quantizers=3, f0=None)
            cache[path] = (mel2, style2, prompt)
        return cache[path]

    @torch.no_grad()
    def convert(src_path, ref_path):
        mel2, style2, prompt = ref_features(ref_path)
        src = torch.tensor(librosa.load(src_path, sr=sr)[0]).unsqueeze(0).float().to(device)
        src16 = torchaudio.functional.resample(src, sr, 16000)
        assert src16.size(-1) <= 16000 * C.SEEDVC_SRC_MAX_S, src_path
        mel = to_mel(src)
        cond, *_ = model.length_regulator(semantic_fn(src16), ylens=torch.LongTensor([mel.size(2)]).to(device),
                                          n_quantizers=3, f0=None)
        window = max_ctx - mel2.size(2)
        done, chunks, prev = 0, [], None
        while done < cond.size(1):
            chunk = cond[:, done:done + window]
            last = done + window >= cond.size(1)
            cat = torch.cat([prompt, chunk], dim=1)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                out = model.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(device), mel2, style2, None,
                                          C.SEEDVC_STEPS, inference_cfg_rate=C.SEEDVC_CFG)[:, :, mel2.size(-1):]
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
        wav = librosa.resample(np.concatenate(chunks).astype(np.float32), orig_sr=sr, target_sr=C.SEEDVC_SR_OUT)
        pk = float(np.max(np.abs(wav)))
        return wav / pk * C.SEEDVC_PEAK if pk > C.SEEDVC_PEAK else wav

    n = 0
    for job in jobs:
        out = Path(job['out'])
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, convert(job['src'], job['ref']), C.SEEDVC_SR_OUT)
        n += 1
    print(f'done: {n} converted, {len(jobs) - n} cached')


if __name__ == '__main__':
    main()
