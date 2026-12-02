"""The loudness stage end to end: denoised enrollment -> phrase -> event -> make-up (loudness reference = the
ORIGINAL enrollment). Output: 32-bit float WAV at the input's rate and length.

    python -m src.inference.loudness.run --denoised D.wav --original O.wav --out OUT.wav
"""
import argparse
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from include.audio import read_mono, write_wav_atomic  # noqa: E402
from src.inference.loudness.event import event_stage  # noqa: E402
from src.inference.loudness.makeup import makeup_stage  # noqa: E402
from src.inference.loudness.phrase import phrase_stage  # noqa: E402


def process(x_denoised, x_original, sr):
    """-> (final signal, {"phrase": info, "event": info, "makeup": info})."""
    y1, i1 = phrase_stage(x_denoised, sr)
    y2, i2 = event_stage(y1, sr)
    y3, i3 = makeup_stage(y2, x_original, sr)
    return y3, {'phrase': i1, 'event': i2, 'makeup': i3}


def process_file(denoised, original, out):
    xd, sr = read_mono(denoised)
    xo, sro = read_mono(original)
    if sr != sro:
        raise ValueError(f'{denoised}: sample rates differ ({sr} vs {sro})')
    y, info = process(xd, xo, sr)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    write_wav_atomic(out, y, sr, 'FLOAT')           # atomic: parallel slices may process the same enrollment
    return info


def main():
    from include.seeding import add_seed_argument, seed_everything
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--denoised', required=True)
    ap.add_argument('--original', required=True)
    ap.add_argument('--out', required=True)
    add_seed_argument(ap)
    a = ap.parse_args()
    seed_everything(a.seed)
    i = process_file(a.denoised, a.original, a.out)['makeup']
    print(f"make-up gain {i['gain_db']:.2f} dB, LUFS {i['lufs_original']:.1f} -> {i['lufs_final']:.1f}")


if __name__ == '__main__':
    main()
