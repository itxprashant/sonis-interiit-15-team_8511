"""Step 3: convert the donor's clips into the enrollee's voice with the trained Seed-VC.

Seed-VC v1 (public code at SEEDVC_CODE_COMMIT) with the released DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned
model's vocoder (BigVGAN 22 kHz), CAM++ style encoder and mel settings, and OUR fine-tuned DiT + length regulator
(an ema-*.pth whose stored config names the content encoder: whisper-small encoder). fp16, 30 diffusion steps, CFG
0.7, no F0 conditioning, reference = the processed enrollment truncated to 25 s, source chunks with 16-frame
crossfades, output resampled to 24 kHz and limited to peak 0.95. Each conversion is seeded with the global seed
(seed_everything before every job), so a conversion depends only on its source, reference and seed.

Seed-VC needs transformers 4.46 (requirements-seedvc.txt), so the main pipeline runs this worker as a subprocess with
that environment's Python (P2_SEEDVC_PYTHON); the Seed-VC code (P2_SEEDVC_CODE) and two import stubs
(src/inference/seedvc_stubs: munch, dac) are put on its path.

    <seedvc python> -m src.inference.convert jobs.json --checkpoint ema-8000.pth [--seed N]
        jobs.json = [{"src": donor clip wav, "ref": processed enrollment wav, "out": wav}, ...]; existing outputs skipped
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from include import config as C  # noqa: E402


def run_conversions(jobs, checkpoint, python=None, seed=C.SEED):
    """Run [{"src", "ref", "out"}] in the Seed-VC environment (one subprocess, models loaded once)."""
    todo = [j for j in jobs if not Path(j['out']).exists()]
    if not todo:
        return
    py = python or C.SEEDVC_PYTHON
    C.WORK_DIR.mkdir(parents=True, exist_ok=True)
    jf = C.WORK_DIR / f'vc_jobs_{os.getpid()}.json'
    jf.write_text(json.dumps(todo, indent=1))
    pp = os.pathsep.join([str(C.FINAL), str(C.SEEDVC_STUBS)] + ([os.environ['PYTHONPATH']]
                                                                  if os.environ.get('PYTHONPATH') else []))
    try:
        r = subprocess.run([py, '-m', 'src.inference.convert', str(jf), '--checkpoint', str(checkpoint),
                            '--seed', str(seed)], cwd=str(C.FINAL), env=dict(os.environ, PYTHONPATH=pp))
    except FileNotFoundError:
        raise SystemExit(f'step 3 (Seed-VC): the Python "{py}" was not found. Create the environment of '
                         'requirements-seedvc.txt and set P2_SEEDVC_PYTHON to its python.') from None
    jf.unlink(missing_ok=True)
    if r.returncode != 0:
        raise SystemExit(f'step 3 (Seed-VC) failed with exit code {r.returncode} (python: {py})')


class Converter:
    """Loads Seed-VC once (released vocoder / style / mel + our fine-tuned DiT); convert(src, ref) -> 24 kHz wav."""

    def __init__(self, checkpoint):
        import torch
        import yaml
        from include import seedvc_content
        code = Path(C.SEEDVC_CODE)
        if not (code / 'inference.py').exists():
            raise SystemExit(f'Seed-VC code not found at {code} (set P2_SEEDVC_CODE; {C.SEEDVC_CODE_REPO} @ '
                             f'{C.SEEDVC_CODE_COMMIT})')
        os.chdir(code)                       # Seed-VC reads its configs relative to its own folder
        sys.path.insert(0, str(code))
        import inference as svc

        def local(repo_id, model_filename='pytorch_model.bin', config_filename=None):
            if repo_id == 'funasr/campplus':
                return str(C.MODEL['campplus'] / model_filename)
            assert repo_id == 'Plachta/Seed-VC' and config_filename, (repo_id, model_filename)
            cfg = yaml.safe_load((code / 'configs' / 'presets' / config_filename).read_text())
            cfg['model_params']['speech_tokenizer']['name'] = str(C.MODEL['whisper-small'])
            cfg['model_params']['vocoder']['name'] = str(C.MODEL['bigvgan-v2-22khz-80band-256x'])
            out = C.WORK_DIR / f'seedvc_{config_filename}'
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(yaml.safe_dump(cfg))
            return str(C.MODEL['seed-vc'] / model_filename), str(out)

        from argparse import Namespace
        svc.load_custom_model_from_hf = local
        model, _, _, self.vocoder_fn, self.campplus, self.to_mel, mel_args = svc.load_models(
            Namespace(fp16=True, f0_condition=False, checkpoint=None, config=None))
        self.svc, self.device = svc, svc.device
        from modules.commons import build_model, recursive_munch
        st = torch.load(str(checkpoint), map_location='cpu')
        cfg = st['cfg']
        self.semantic_fn, dim = seedvc_content.build(cfg['train']['content'], self.device,
                                                     cfg['train'].get('it_layer', -1))
        mp = cfg['model_params']
        mp['length_regulator']['in_channels'] = dim
        model = build_model(recursive_munch(mp), stage='DiT')
        net = st['net'] if 'net' in st else st['ema']
        for k in model:
            model[k].load_state_dict(net[k])
            model[k].eval().to(self.device)
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
        self.model = model
        self.sr = mel_args['sampling_rate']
        self.max_ctx = self.sr // C.SEEDVC_HOP * C.SEEDVC_CTX_S
        self.ov_wave = C.SEEDVC_OVERLAP_FRAMES * C.SEEDVC_HOP
        self.ref_cache = {}

    def ref_features(self, path):
        import librosa
        import torch
        import torchaudio
        if path not in self.ref_cache:
            with torch.no_grad():
                ref = torch.tensor(librosa.load(path, sr=self.sr)[0][:self.sr * C.SEEDVC_REF_MAX_S]).unsqueeze(0)
                ref = ref.float().to(self.device)
                ref16 = torchaudio.functional.resample(ref, self.sr, 16000)
                mel2 = self.to_mel(ref)
                S_ori = self.semantic_fn(ref16)
                feat2 = torchaudio.compliance.kaldi.fbank(ref16, num_mel_bins=80, dither=0, sample_frequency=16000)
                style2 = self.campplus((feat2 - feat2.mean(dim=0, keepdim=True)).unsqueeze(0))
                prompt, *_ = self.model.length_regulator(S_ori, ylens=torch.LongTensor([mel2.size(2)]).to(self.device),
                                                         n_quantizers=3, f0=None)
            self.ref_cache[path] = (mel2, style2, prompt)
        return self.ref_cache[path]

    def convert(self, src_path, ref_path):
        import librosa
        import numpy as np
        import torch
        import torchaudio
        mel2, style2, prompt = self.ref_features(ref_path)
        dev = self.device
        with torch.no_grad():
            src = torch.tensor(librosa.load(src_path, sr=self.sr)[0]).unsqueeze(0).float().to(dev)
            src16 = torchaudio.functional.resample(src, self.sr, 16000)
            assert src16.size(-1) <= 16000 * C.SEEDVC_SRC_MAX_S, src_path
            S_alt = self.semantic_fn(src16)
            mel = self.to_mel(src)
            cond, *_ = self.model.length_regulator(S_alt, ylens=torch.LongTensor([mel.size(2)]).to(dev),
                                                   n_quantizers=3, f0=None)
            window = self.max_ctx - mel2.size(2)
            done, chunks, prev, ov = 0, [], None, self.ov_wave
            while done < cond.size(1):
                chunk = cond[:, done:done + window]
                last = done + window >= cond.size(1)
                cat = torch.cat([prompt, chunk], dim=1)
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    out = self.model.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(dev), mel2, style2, None,
                                                   C.SEEDVC_STEPS, inference_cfg_rate=C.SEEDVC_CFG)[:, :, mel2.size(-1):]
                wave = self.vocoder_fn(out.float()).squeeze()[None, :]
                if prev is None and last:
                    chunks.append(wave[0].cpu().numpy())
                    break
                if prev is None:
                    chunks.append(wave[0, :-ov].cpu().numpy())
                elif last:
                    chunks.append(self.svc.crossfade(prev.cpu().numpy(), wave[0].cpu().numpy(), ov))
                    break
                else:
                    chunks.append(self.svc.crossfade(prev.cpu().numpy(), wave[0, :-ov].cpu().numpy(), ov))
                prev = wave[0, -ov:]
                done += out.size(2) - C.SEEDVC_OVERLAP_FRAMES
        wav = np.concatenate(chunks).astype(np.float32)
        wav = librosa.resample(wav, orig_sr=self.sr, target_sr=C.SEEDVC_SR_OUT)
        pk = float(np.max(np.abs(wav)))
        return wav / pk * C.SEEDVC_PEAK if pk > C.SEEDVC_PEAK else wav


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('jobs')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--seed', type=int, default=C.SEED)
    a = ap.parse_args()
    import soundfile as sf
    from include.seeding import seed_everything
    seed_everything(a.seed)
    jobs = json.loads(Path(a.jobs).resolve().read_text())     # read before Converter changes the directory
    jobs = [{k: str(Path(v).resolve()) for k, v in j.items()} for j in jobs]
    conv = Converter(Path(a.checkpoint).resolve())
    n = 0
    for j in jobs:
        out = Path(j['out'])
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        seed_everything(a.seed)
        from include.audio import write_wav_atomic
        write_wav_atomic(out, conv.convert(j['src'], j['ref']), C.SEEDVC_SR_OUT, 'PCM_16')   # atomic (parallel slices)
        n += 1
        print('converted', out.name, flush=True)
    print(f'done: {n} converted, {len(jobs) - n} already present')


if __name__ == '__main__':
    main()
