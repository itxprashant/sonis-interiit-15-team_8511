"""Part 1's share of outputs.zip: the two Appendix A samples (200 pipeline + 200 baseline pairs) with their audio.

    python -m src.post_asr.pack_outputs --language Bhojpuri --seed <released seed> [--out_dir DIR] [--overwrite]

writes, by default under outputs/part1/ at the top of the repository (next to Part 4's outputs/part4/):

    sampled_pipeline_pairs.csv, sampled_baseline_pairs.csv   src.post_asr.sample_pairs, unchanged
    audio/clip_<id>.wav                                      every sampled clip, checked against its audio_sha256

The CSVs' audio_path is audio/clip_<id>.wav, so it resolves inside the output folder. A clip in both samples is copied
once. The WAVs are copied from the language's audio folder (manifests/<language>/audio, or $P1_AUDIO_DIR/<language>);
build it first with src.post_asr.fetch_audio. A missing or mismatching WAV stops the command.


The combined outputs.zip of all parts is built from outputs/ with part4/tools/package_endterm.py build.
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

from include import config as C
from include.fileio import sha256_file
from src.post_asr import sample_pairs as SP

DEFAULT_OUT = C.FINAL.parent / 'outputs' / 'part1'
CSVS = tuple(f'sampled_{name}_pairs.csv' for name in SP.SELECTIONS)


def pack(language, seed, out_dir=DEFAULT_OUT, overwrite=False):
    out_dir = Path(out_dir)
    old = [out_dir / n for n in (*CSVS, 'audio') if (out_dir / n).exists()]
    if old and not overwrite:
        raise SystemExit(f'{out_dir} already holds {", ".join(p.name for p in old)}; use --overwrite to replace them')
    for p in old:
        shutil.rmtree(p) if p.is_dir() else p.unlink()

    SP.sample(language, seed, out_dir)                    # the two CSVs, exactly as sample_pairs writes them
    rows = pd.concat([pd.read_csv(out_dir / n, dtype=str, keep_default_na=False) for n in CSVS])
    clips = rows.drop_duplicates('audio_path')[['audio_path', 'audio_sha256']]

    src_dir, dst_dir = C.audio_dir(language), out_dir / 'audio'
    dst_dir.mkdir(parents=True, exist_ok=True)
    missing, bad = [], []
    for rel, sha in zip(clips['audio_path'], clips['audio_sha256']):
        src = src_dir / Path(rel).name
        if not src.exists():
            missing.append(src.name)
            continue
        dst = out_dir / rel
        shutil.copyfile(src, dst)
        if sha256_file(dst) != sha:
            bad.append(src.name)
    if missing or bad:
        raise SystemExit(f'{len(missing)} WAVs missing from {src_dir} (e.g. {missing[:3]}), {len(bad)} with the wrong '
                         f'SHA-256 (e.g. {bad[:3]})\n  run: python -m src.post_asr.fetch_audio --language {language}')
    print(f'{language}: {len(rows)} sampled pairs, {len(clips)} WAVs copied and checked -> {out_dir}')
    return len(rows), len(clips)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    p.add_argument('--seed', required=True, type=int, help='the seed published with the evaluation inputs')
    p.add_argument('--out_dir', default=str(DEFAULT_OUT))
    p.add_argument('--overwrite', action='store_true', help='replace the CSVs and audio/ already in --out_dir')
    a = p.parse_args()
    pack(a.language, a.seed, a.out_dir, a.overwrite)


if __name__ == '__main__':
    main()
