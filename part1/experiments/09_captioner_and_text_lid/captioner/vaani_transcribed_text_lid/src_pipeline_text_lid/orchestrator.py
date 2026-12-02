"""Amplitude/duration -> beam ASR -> transcript-LID retention -> ByT5 -> evaluation."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from .checkpoint import atomic_json

from . import evaluate, lid, post_asr, pre_asr, run_asr


def run(args):
    started = time.perf_counter()
    timings = {}
    out = args.run_dir.resolve()
    audio_dir = args.audio_dir.resolve()
    if out == audio_dir or out.is_relative_to(audio_dir):
        raise ValueError('--run-dir must be outside --audio-dir')
    out.mkdir(parents=True, exist_ok=True)
    metadata = args.metadata_csv.resolve()
    config = {key: str(value.resolve()) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != 'run_dir'}
    config['metadata_sha256'] = hashlib.sha256(metadata.read_bytes()).hexdigest()
    config_path = out / 'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Run settings changed; use a new --run-dir')
    atomic_json(config_path, config)
    selected, amplitude = pre_asr.run(args.audio_dir, metadata, out / 'pre_asr', args.num_clips)
    manifest = pre_asr.run_duration(amplitude, out / 'duration',
                                   args.min_speech_s, args.active_db)
    timings['pre_asr_seconds'] = time.perf_counter() - started
    stage_started = time.perf_counter()
    asr = run_asr.run(manifest, out / 'asr', args.asr_model, args.asr_workers,
                      args.num_beams, args.threads_per_worker)
    timings['asr_seconds_including_model_load'] = time.perf_counter() - stage_started
    stage_started = time.perf_counter()
    selection = post_asr.run(asr, selected, out / 'post_asr', args.top_fraction,
                             args.byt5_model, args.byt5_artifacts, args.chunk_size,
                             args.byt5_batch, args.byt5_maxlen, args.device, args.postprocess_mode,
                             args.text_lid_model, args.text_lid_batch, args.text_lid_threads)
    timings['post_asr_seconds'] = time.perf_counter() - stage_started
    stage_started = time.perf_counter()
    evaluation = evaluate.run(out / 'post_asr/selected.csv', out / 'evaluate',
                              args.bert_model, args.bert_batch, compute_bert=not args.skip_bert)
    timings['evaluation_seconds'] = time.perf_counter() - stage_started
    timings['total_seconds'] = time.perf_counter() - started
    summary = {'selection': selection, 'evaluation': evaluation, 'timings': timings}
    atomic_json(out / 'summary.json', summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audio-dir', type=Path, required=True)
    p.add_argument('--metadata-csv', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--num-clips', type=int,
                   help='First N eligible metadata rows, including untranscribed clips')
    p.add_argument('--asr-model', type=Path, default=run_asr.DEFAULT_MODEL)
    p.add_argument('--text-lid-model', type=Path, default=lid.DEFAULT_MODEL)
    p.add_argument('--text-lid-batch', type=int, default=16)
    p.add_argument('--text-lid-threads', type=int, default=2)
    p.add_argument('--byt5-model', type=Path, default=post_asr.DEFAULT_MODEL)
    p.add_argument('--byt5-artifacts', type=Path, default=post_asr.DEFAULT_WORK)
    p.add_argument('--bert-model', type=Path, default=evaluate.DEFAULT_MODEL)
    p.add_argument('--num-beams', type=int, default=10)
    p.add_argument('--asr-workers', type=int, default=2)
    p.add_argument('--threads-per-worker', type=int, default=2)
    p.add_argument('--min-speech-s', type=float, default=2.0)
    p.add_argument('--active-db', type=float, default=35.0)
    p.add_argument('--top-fraction', type=float, default=0.8,
                   help='Retain this fraction of successful ASR clips by lowest IndicBERT P(Hindi); no second confidence gate')
    p.add_argument('--chunk-size', type=int, default=64)
    p.add_argument('--byt5-batch', type=int, default=4)
    p.add_argument('--byt5-maxlen', type=int, default=768)
    p.add_argument('--bert-batch', type=int, default=32)
    p.add_argument('--skip-bert', action='store_true', help='Compute WER/CER with references, skipping only BERT cosine')
    p.add_argument('--device', default='auto')
    p.add_argument('--postprocess-mode', choices=['odd', 'all'], default='odd',
                   help='Apply rules and ByT5 to odd 1-based ASR output positions, or all rows')
    a = p.parse_args(argv)
    if not 0 < a.top_fraction <= 1:
        p.error('--top-fraction must be in (0, 1]')
    print(json.dumps(run(a), indent=2))


if __name__ == '__main__':
    main()
