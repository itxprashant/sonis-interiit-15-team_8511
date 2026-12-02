"""Stage 7 -- package: the delivered, anonymized manifests of one language, with their audio.

Every clip gets an identifier made from its audio alone: pair_id = clip_<first 20 hex digits of the audio SHA-256>
(stable, unique after the repeated-audio step, and free of speaker or place names). Its audio is the original Vaani
WAV, placed at audio/<pair_id>.wav next to the manifests -- as a hard link to the extracted file where the file system
allows it (no extra space, same bytes), otherwise as a copy.

Writes manifests/<lang>/ (all sorted by pair_id; audio_path relative to the folder):
  pipeline_manifest.csv           pair_id, transcript, audio_path, audio_sha256   (the PS columns; transcript romanized)
  pipeline_manifest_full.csv      pair_id, audio_path, audio_sha256, transcript, transcript_before_romanization,
                                  gender, district
  baseline_pipeline_manifest.csv  pair_id, transcript, audio_path, audio_sha256   (the PS 7-step recipe)
  audio/clip_*.wav                one file per distinct audio of the two manifests (in P1_AUDIO_DIR/<lang>/ if set;
                                  the audio is not distributed: src.post_asr.fetch_audio rebuilds it from Vaani)
and, in the work folder (not delivered), manifest/pair_id_map.csv: pair_id -> the Vaani file name it came from.

Checks before anything is reported done: identifiers unique; every audio file present with the recorded size; the
SHA-256 of a seeded sample of files recomputed; no file in audio/ that no manifest uses.

    python -m src.post_asr.package --language Maithili
"""
import argparse
import os
import random
import shutil

import pandas as pd

from include import config as C
from include.fileio import require, sha256_file, write_json

ID_HEX = 20                     # 80 bits of the SHA-256: collision-free at this scale, checked below
CHECK_SAMPLE = 500              # files whose SHA-256 is recomputed after linking


def clip_id(sha):
    return f'clip_{sha[:ID_HEX]}'


def read(path):
    require(path, hint='run src.post_asr.manifest and src.post_asr.romanize --final first')
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def place(src, dst):
    """Hard link src at dst (copy if the file system refuses); keep an existing correct dst. Returns how."""
    if dst.exists():
        if os.path.samefile(src, dst) or dst.stat().st_size == os.path.getsize(src):
            return 'kept'
        dst.unlink()
    try:
        os.link(src, dst)
        return 'linked'
    except OSError:
        shutil.copy2(src, dst)
        return 'copied'


def package(language):
    stage = C.lang_dir(language) / 'manifest'
    full = read(stage / 'pipeline_manifest_romanized.csv')
    base = read(stage / 'baseline_pipeline_manifest_staged.csv')
    out = C.MANIFESTS / language.lower()
    out.mkdir(parents=True, exist_ok=True)
    audio_dir = C.audio_dir(language)
    audio_dir.mkdir(parents=True, exist_ok=True)

    # one source file per distinct audio
    src = dict(zip(full['audio_sha256'], full['audio_path']))
    src.update({s: p for s, p in zip(base['audio_sha256'], base['audio_path']) if s not in src})
    ids = {s: clip_id(s) for s in src}
    if len(set(ids.values())) != len(ids):
        raise SystemExit(f'{language}: two different audio files share a {ID_HEX}-hex identifier')
    if full['audio_sha256'].duplicated().any() or base['audio_sha256'].duplicated().any():
        raise SystemExit(f'{language}: repeated audio inside a manifest')

    how = {'linked': 0, 'copied': 0, 'kept': 0}
    for sha, path in src.items():
        how[place(path, audio_dir / f'{ids[sha]}.wav')] += 1

    def deliver(df):
        d = df.copy()
        d['vaani_pair_id'] = d['pair_id']
        d['pair_id'] = d['audio_sha256'].map(ids)
        d['audio_path'] = 'audio/' + d['pair_id'] + '.wav'
        return d.sort_values('pair_id')

    f, b = deliver(full), deliver(base)
    cols = ['pair_id', 'transcript', 'audio_path', 'audio_sha256']
    f[cols].to_csv(out / 'pipeline_manifest.csv', index=False)
    f[['pair_id', 'audio_path', 'audio_sha256', 'transcript', 'transcript_before_romanization', 'gender',
       'district']].to_csv(out / 'pipeline_manifest_full.csv', index=False)
    b[cols].to_csv(out / 'baseline_pipeline_manifest.csv', index=False)
    pd.concat([f.assign(manifest='pipeline')[['pair_id', 'vaani_pair_id', 'manifest']],
               b.assign(manifest='baseline')[['pair_id', 'vaani_pair_id', 'manifest']]]).to_csv(
        stage / 'pair_id_map.csv', index=False)

    # checks
    used = set(f['pair_id']) | set(b['pair_id'])
    on_disk = {p.stem for p in audio_dir.glob('*.wav')}
    if used - on_disk:
        raise SystemExit(f'{language}: {len(used - on_disk)} audio files missing')
    if on_disk - used:
        raise SystemExit(f'{language}: {len(on_disk - used)} files in audio/ that no manifest uses')
    for sha, path in src.items():
        if os.path.getsize(audio_dir / f'{ids[sha]}.wav') != os.path.getsize(path):
            raise SystemExit(f'{language}: size mismatch for {ids[sha]}')
    sample = random.Random(0).sample(sorted(src), min(CHECK_SAMPLE, len(src)))
    bad = [s for s in sample if sha256_file(audio_dir / f'{ids[s]}.wav') != s]
    if bad:
        raise SystemExit(f'{language}: {len(bad)} of {len(sample)} sampled files fail their SHA-256')

    summary = {'language': language, 'pipeline_pairs': len(f), 'baseline_pairs': len(b), 'audio_files': len(src),
               'audio_placed': how, 'sha256_checked_sample': len(sample),
               'sha256': {n: sha256_file(out / n) for n in ('pipeline_manifest.csv', 'pipeline_manifest_full.csv',
                                                            'baseline_pipeline_manifest.csv')}}
    write_json(C.RESULTS / language.lower() / 'package_summary.json', summary)
    print(summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    package(p.parse_args().language)


if __name__ == '__main__':
    main()
