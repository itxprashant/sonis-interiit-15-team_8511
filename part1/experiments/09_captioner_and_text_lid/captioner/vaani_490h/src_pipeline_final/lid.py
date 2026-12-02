"""Whole-clip Hindi/Bhojpuri gate followed by the active-duration gate."""
import csv
import hashlib
import json
from collections import Counter
from math import gcd
from pathlib import Path

import numpy as np

from .pre_asr import METADATA_FIELDS, read_audio, write_csv
from .checkpoint import atomic_json, fingerprint, resume_rows

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / 'model_final/lid/classifier.joblib'
DEFAULT_ENCODER = ROOT / 'model_final/lid/clsril23-hf'


def encoder_fingerprint(path):
    digest = hashlib.sha256()
    for name in ('config.json', 'pytorch_model.bin'):
        with (Path(path) / name).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
    return digest.hexdigest()


def read_w2v_audio(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    samples, sr = sf.read(path, dtype='float32', always_2d=True)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError(f'Empty or non-finite audio: {path}')
    samples = samples.mean(axis=1)
    if sr != 16000:
        divisor = gcd(sr, 16000)
        samples = resample_poly(samples, 16000 // divisor, sr // divisor).astype(np.float32)
    return np.ascontiguousarray(samples)


class ClipLanguageIdentifier:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, encoder=DEFAULT_ENCODER, threads=2):
        import joblib
        import torch
        from transformers import Wav2Vec2Model

        if threads < 1:
            raise ValueError('threads must be positive')
        self.checkpoint = Path(checkpoint).resolve()
        self.encoder_path = Path(encoder).resolve()
        self.artifact = joblib.load(self.checkpoint)
        if self.artifact.get('task') != 'whole_clip_hindi_bhojpuri':
            raise ValueError('Expected the trained whole-clip Hindi/Bhojpuri classifier')
        if encoder_fingerprint(self.encoder_path) != self.artifact['encoder_sha256']:
            raise ValueError('Encoder differs from the one used for training')
        self.classifier = self.artifact['classifier']
        if set(self.classifier.classes_) != {'hindi', 'bhojpuri'}:
            raise ValueError('Expected Hindi/Bhojpuri classifier labels')
        torch.set_num_threads(threads)
        self.torch = torch
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.encoder = Wav2Vec2Model.from_pretrained(str(self.encoder_path), local_files_only=True).eval().to(self.device)

    def predict(self, path):
        samples = read_w2v_audio(path)
        x = self.torch.from_numpy(samples).unsqueeze(0).to(self.device)
        if self.artifact['normalize']:
            x = (x - x.mean()) / self.torch.sqrt(x.var(unbiased=False) + 1e-7)
        with self.torch.inference_mode():
            frames = self.encoder(x).last_hidden_state[0].float().cpu().numpy()
        if frames.shape[1] != 768 or not np.isfinite(frames).all():
            raise ValueError('Expected finite 768-dimensional CLSRIL features')
        vector = np.concatenate([frames.mean(0), frames.std(0)]).astype(np.float32)[None]
        scaler, logistic = self.classifier.steps[0][1], self.classifier.steps[1][1]
        if logistic.coef_.shape != (1, vector.shape[1]):
            raise ValueError('Expected binary pooled-feature classifier')
        scaled = (vector.astype(np.float64) - scaler.mean_) / scaler.scale_
        logit = float((scaled @ logistic.coef_[0] + logistic.intercept_[0])[0])
        positive = float(1.0 / (1.0 + np.exp(-np.clip(logit, -700, 700))))
        probabilities = np.array([1.0 - positive, positive])
        return {'duration_s': len(samples) / 16000,
                'language': str(self.classifier.classes_[int(np.argmax(probabilities))]),
                'model_probabilities': dict(zip(self.classifier.classes_.tolist(), probabilities.tolist()))}


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames or [], list(reader)


def speech_seconds(samples, sr, active_db):
    # Same 25 ms / 10 ms relative-energy activity heuristic as the prior gate.
    n, hop = int(0.025 * sr), int(0.010 * sr)
    if len(samples) < n:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(samples, n)[::hop]
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    if db.max() < -90:
        return 0.0
    return float((db >= db.max() - active_db).sum()) * hop / sr


def run(amplitude_report, out_dir, checkpoint=DEFAULT_CHECKPOINT,
        encoder=DEFAULT_ENCODER, threads=2, min_speech_s=2.0, active_db=35.0):
    if min_speech_s < 0 or active_db < 0:
        raise ValueError('Duration and activity thresholds must be nonnegative')
    out_dir = Path(out_dir).resolve()
    lid_dir = out_dir / 'lid'
    _, records = read_rows(amplitude_report)
    records = [row for row in records if row.get('status') == 'kept']
    if not records:
        raise ValueError('No amplitude-kept clips for LID')
    settings = {'input_sha256': fingerprint(amplitude_report),
                'checkpoint_sha256': fingerprint(checkpoint),
                'encoder_sha256': encoder_fingerprint(encoder)}
    fields = ['file', 'audio_path', 'status', 'error', 'duration_s', 'language',
              'probability_hindi', 'probability_bhojpuri', 'filter_keep', 'filter_reason'] + METADATA_FIELDS
    manifest_fields = ['file', 'audio_path', 'language', 'probability_hindi',
                       'probability_bhojpuri'] + METADATA_FIELDS
    identifier = None
    def process(record):
        nonlocal identifier
        row = {key: record.get(key, '') for key in fields}
        row.update(status='error', error='', filter_keep=False)
        try:
            if identifier is None:
                identifier = ClipLanguageIdentifier(checkpoint, encoder, threads)
            prediction = identifier.predict(record['audio_path'])
            keep = prediction['language'] == 'bhojpuri'
            row.update(status='kept' if keep else 'filtered',
                       duration_s=prediction['duration_s'], language=prediction['language'],
                       filter_keep=keep,
                       filter_reason='predicted_bhojpuri' if keep else 'predicted_hindi',
                       probability_hindi=prediction['model_probabilities']['hindi'],
                       probability_bhojpuri=prediction['model_probabilities']['bhojpuri'])
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
        return row
    rows = list(resume_rows(records, lid_dir / 'lid.jsonl', settings, process))
    write_csv(lid_dir / 'lid_report.csv', fields, rows)
    statuses = Counter(r['status'] for r in rows)
    summary = {'input': str(Path(amplitude_report).resolve()), 'clips': len(records),
               'statuses': dict(statuses),
               'predicted_language_counts': dict(Counter(r['language'] for r in rows if r['status'] != 'error')),
               'filter': 'bhojpuri_majority_filter', 'supports_silence': False,
               'supports_switches': False, 'probabilities_are_language_time_percentages': False,
               'checkpoint': str(Path(checkpoint).resolve()), 'encoder': str(Path(encoder).resolve()),
               **settings}
    atomic_json(lid_dir / 'summary.json', summary)
    # Release the parent GPU allocation before launching independent ASR workers.
    if identifier is not None:
        torch = identifier.torch
        del identifier
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if statuses['error']:
        raise RuntimeError('LID had errors; rerun to retry failed rows')
    kept = [{key: r[key] for key in manifest_fields} for r in rows if r['status'] == 'kept']
    lid_manifest = lid_dir / 'asr_manifest.csv'
    write_csv(lid_manifest, manifest_fields, kept)
    if not kept:
        raise ValueError('No Bhojpuri-majority clips survived LID')
    duration_dir = out_dir / 'duration'
    def duration_process(record):
        row = {**record, 'active_s': '', 'status': 'error', 'reason': ''}
        try:
            samples, sr = read_audio(record['audio_path'])
            active = speech_seconds(samples, sr, active_db)
            row['active_s'] = active
            if active <= min_speech_s:
                row.update(status='removed', reason=f'active_s<={min_speech_s}')
            else:
                row['status'] = 'kept'
        except Exception as error:
            row['reason'] = f'{type(error).__name__}: {error}'
        return row
    duration_settings = {'input_sha256': fingerprint(lid_manifest),
                         'min_speech_s': min_speech_s, 'active_db': active_db}
    duration_rows = list(resume_rows(kept, duration_dir / 'duration.jsonl',
                                   duration_settings, duration_process))
    write_csv(duration_dir / 'duration_report.csv', manifest_fields + ['active_s', 'status', 'reason'], duration_rows)
    statuses = Counter(r['status'] for r in duration_rows)
    atomic_json(duration_dir / 'summary.json', {'source': str(lid_manifest), 'clips': len(kept),
                **duration_settings, 'statuses': dict(statuses)})
    if statuses['error']:
        raise RuntimeError('Duration gate had errors; rerun to retry failed rows')
    manifest = duration_dir / 'asr_manifest.csv'
    write_csv(manifest, manifest_fields, [{k: r[k] for k in manifest_fields}
                                         for r in duration_rows if r['status'] == 'kept'])
    return manifest
