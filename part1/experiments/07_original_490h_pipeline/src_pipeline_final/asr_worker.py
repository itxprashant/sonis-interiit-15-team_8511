"""One local ASR worker, launched by run_asr.py."""
import argparse
import time
from pathlib import Path

from .asr_core import IndicCoreASR, run
from .run_asr import read_csv
from .checkpoint import atomic_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--language', default='bho')
    p.add_argument('--num-beams', type=int, default=10)
    p.add_argument('--num-candidates', type=int, default=10)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--checkpoint-every', type=int, default=25)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args(argv)
    _, rows = read_csv(a.manifest)
    if not rows:
        raise ValueError('Worker manifest is empty')
    started = time.perf_counter()
    recognizer = IndicCoreASR(a.model, local_files_only=a.local_files_only,
                              threads=a.threads, num_beams=a.num_beams,
                              num_candidates=a.num_candidates)
    settings = {'model': str(a.model), 'resolved_model_dir': str(recognizer.model_dir),
                'device': recognizer.device, 'max_seconds': 30.0,
                'max_new_tokens': 512, 'num_beams': a.num_beams,
                'num_candidates': a.num_candidates, 'top_h': None, 'seed': 42}
    loaded = time.perf_counter()
    results = run(rows, a.out, recognizer, a.language, 'bho', a.resume,
                  settings, a.num_candidates, a.checkpoint_every)
    atomic_json(a.out.parent / 'timing.json', {'clips': len(rows),
                'model_load_seconds': loaded - started,
                'inference_wall_seconds': time.perf_counter() - loaded,
                'resumed': a.resume})
    return int(any(row['asr_status'] != 'ok' for row in results))


if __name__ == '__main__':
    raise SystemExit(main())
