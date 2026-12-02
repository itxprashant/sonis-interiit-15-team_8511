"""Round-4 cleaning: the inference loudness stage (phrase stage -> event stage -> make-up stage, the ORIGINAL file as the
make-up loudness reference) over a folder of denoised files (CPU).

  python -m src.training.cleaning.loudness_dir DENOISED_DIR ORIGINAL_DIR OUT_DIR   -> OUT_DIR/final/<name>.wav (float32)

Files are matched by name; every file is processed (no language filter). The three stages are the inference
package's own functions (src.inference.loudness: phrase.phrase_stage(x, sr), event.event_stage(x, sr),
makeup.makeup_stage(x, x_orig, sr), each returning (y, info)), so training clips get exactly the enrollment processing.
"""
import argparse
from pathlib import Path

import soundfile as sf

from include.audio import read_mono


def stages():
    """The inference loudness stages (src.inference.loudness.{phrase,event,makeup})."""
    from src.inference.loudness.event import event_stage
    from src.inference.loudness.makeup import makeup_stage
    from src.inference.loudness.phrase import phrase_stage
    return phrase_stage, event_stage, makeup_stage


def process_dir(den, orig, out):
    phrase, event, makeup = stages()
    (Path(out) / 'final').mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(den).glob('*.wav')):
        xd, sr = read_mono(p)
        xo, sro = read_mono(Path(orig) / p.name)
        assert sr == sro, f'{p.name}: sample rates differ ({sr} vs {sro})'
        y = makeup(event(phrase(xd, sr)[0], sr)[0], xo, sr)[0]
        sf.write(str(Path(out) / 'final' / p.name), y, sr, subtype='FLOAT')
        n += 1
    print(f'loudness: {n} files -> {out}/final', flush=True)


if __name__ == '__main__':
    from include.seeding import seed_everything
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('denoised_dir')
    ap.add_argument('original_dir')
    ap.add_argument('out_dir')
    a = ap.parse_args()
    seed_everything(0)
    process_dir(a.denoised_dir, a.original_dir, a.out_dir)
