"""Transcript check of the OmniVoice targets with indic-transcribe-flex (GPU): drop Vaani hi/ta targets whose crowd
transcript the ASR disagrees with (CER > 0.15, PS normalisation).

  python -m src.training.data.retranscribe [--part k --parts N] [--max_minutes M]    (GPU; resumable)
  python -m src.training.data.retranscribe --apply                                     (CPU, after every part)

Only Vaani is checked: IndicVoices / IndicVoices-R carry their own verification (filtered in select_clips).
Writes shared/manifests/retranscribe/part_<k>.parquet (clip_id, hyp, cer_it); --apply keeps omni_unfiltered.parquet
and rewrites omni.parquet without the failures.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S
from src.training.common import cer, decode, row_group_column

MAN = S.SHARED / 'manifests'
OUT = MAN / 'retranscribe'


def failures(res, max_cer):
    """clip ids whose ASR CER exceeds max_cer (NaN = not checked = kept)."""
    return set(res.clip_id[res.cer_it > max_cer])


def apply(max_cer):
    omni = pd.read_parquet(MAN / 'omni.parquet')
    res = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob('part_*.parquet'))])
    bad = failures(res, max_cer)
    if not (MAN / 'omni_unfiltered.parquet').exists():
        omni.to_parquet(MAN / 'omni_unfiltered.parquet', index=False)
    else:
        omni = pd.read_parquet(MAN / 'omni_unfiltered.parquet')
    kept = omni[~omni.clip_id.isin(bad)]
    kept.to_parquet(MAN / 'omni.parquet', index=False)
    print(f'checked {len(res)} clips, median CER {res.cer_it.median():.3f}; dropped {len(bad)} (> {max_cer}); '
          f'omni {len(omni)} -> {len(kept)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--max-cer', '--max_cer', type=float, default=S.RETRANSCRIBE_MAX_CER)
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--max-minutes', '--max_minutes', type=float, default=0)
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    seed_everything(args.seed)
    if args.apply:
        return apply(args.max_cer)

    import librosa
    sys.path.insert(0, str(S.MODEL['indic-transcribe-flex']))
    from indic_transcribe import IndicTranscribe

    omni = pd.read_parquet(MAN / 'omni.parquet')
    df = omni[omni.dataset.isin(S.RETRANSCRIBE_DATASETS)].iloc[args.part::args.parts]
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f'part_{args.part}.parquet'
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=['clip_id', 'hyp', 'cer_it'])
    df = df[~df.clip_id.isin(set(done.clip_id))]
    print(f'{len(done)} done, {len(df)} to check', flush=True)
    asr = IndicTranscribe.from_pretrained(str(S.MODEL['indic-transcribe-flex']), device='cuda')
    sr_m = asr.fe.sample_rate
    rows, t0 = [], time.time()
    stop = False
    for (parquet, rg, col), g in df.groupby(['parquet', 'rg', 'audio_col']):
        audio = row_group_column(parquet, rg, col)
        for r in g.itertuples():
            try:
                wav, sr = decode(audio[int(r.idx)].as_py()['bytes'])
                if sr != sr_m:
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=sr_m)
                hyp = asr.transcribe(wav.astype(np.float32), lang=r.lang, mode='native')
                hyp = hyp if isinstance(hyp, str) else str(hyp)
                rows.append({'clip_id': r.clip_id, 'hyp': hyp, 'cer_it': cer(r.text, hyp)})
            except Exception as e:
                print(f'failed {r.clip_id}: {e}', flush=True)
            if len(rows) % 500 == 0 and rows:
                pd.concat([done, pd.DataFrame(rows)]).to_parquet(out_path, index=False)
            if args.max_minutes and time.time() - t0 > args.max_minutes * 60:
                stop = True
                break
        if stop:
            print('time budget reached; re-run continues', flush=True)
            break
    res = pd.concat([done, pd.DataFrame(rows)])
    res.to_parquet(out_path, index=False)
    print(f'part {args.part}: {len(rows)} new clips; median CER {res.cer_it.median():.3f}')


if __name__ == '__main__':
    main()
