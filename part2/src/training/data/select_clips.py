"""Select the hi / ta / en training clips from the census (CPU, minutes).

  python -m src.training.data.select_clips [--max_hours_omni 800] [--max_hours_vc 1200] [--seed 0]

Writes <work>/training/shared/manifests/
  omni.parquet   OmniVoice targets: transcribed, 2-15 s, quality-filtered, <= 150 clips per speaker (400 for en)
  vc.parquet     Seed-VC clips: any transcript state, 1.5-15 s, <= 100 clips per speaker (adds untranscribed Vaani,
                 a 5 % LibriTTS-R share)
  dev.parquet    held-out speakers (50 per language, <= 6 clips each), never trained on
  select.txt     clips / hours / speakers per split x dataset x language

Never trained on: the held-out evaluation texts and speakers (P2_HELDOUT_DIR), the IndicTTS-English artists whose
native language is one of the evaluation voices (gujarati, bengali, hindi, tamil), and the dev speakers. Language
balance: per-language hours capped by temperature sampling (share ~ hours ** 0.5) on top of --max_hours_*.
Afterwards src.training.data.retranscribe drops Vaani targets whose transcript the ASR disagrees with (CER > 0.15).
"""
import argparse

import numpy as np
import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S
from src.training.common import load_heldout, norm_text, temperature_targets

LANGS = ['hi', 'ta', 'en']


def load_census():
    parts = [pd.read_parquet(p) for p in sorted((S.SHARED / 'census').glob('*.parquet'))]
    if not parts:
        raise SystemExit('no census: run src.training.data.census first')
    return pd.concat(parts, ignore_index=True)


def quality_ok(df):
    """IndicVoices: verification decision not bad; IndicVoices-R: SNR >= 25, C50 >= 25, dataset CER <= 0.1."""
    ok = pd.Series(True, index=df.index)
    iv = df.dataset == 'indicvoices'
    ok &= ~(iv & df.quality.fillna('').str.lower().isin(S.BAD_QUALITY))
    ivr = df.dataset == 'indicvoices_r'
    ok &= ~(ivr & ((df.snr.fillna(0) < S.IVR_MIN_SNR) | (df.c50.fillna(0) < S.IVR_MIN_C50)
                   | (pd.to_numeric(df.quality, errors='coerce').fillna(1) > S.IVR_MAX_CER)))
    return ok


def cap_per_speaker(df, cap, rng):
    return df.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).groupby('speaker').head(cap)


def balance(df, max_hours, rng):
    """Temperature-capped hours per language, random clips removed from the largest languages."""
    target = temperature_targets(df.groupby('lang').duration.sum() / 3600, max_hours, S.TEMPERATURE)
    keep = []
    for lang, g in df.groupby('lang'):
        g = g.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        keep.append(g[(g.duration.cumsum() / 3600) <= target[lang]])
    return pd.concat(keep)


def eligible(df, banned_texts):
    """Rows of a training language with a duration, minus held-out IndicTTS-English artists, held-out texts and
    clips failing the quality filter."""
    df = df[df.lang.isin(LANGS) & df.duration.notna()]
    spk = df.speaker.str.lower()
    df = df[~((df.dataset == 'indictts_english') & spk.str.contains('|'.join(S.EVAL_SPEAKER_TAGS)))]
    df = df[~df.text.fillna('').map(norm_text).isin(banned_texts)]
    return df[quality_ok(df)]


def dev_speakers(df, rng):
    """50 speakers per language with >= 4 transcribed clips, from the multi-speaker sets."""
    multi = df[df.dataset.isin(['indicvoices', 'indicvoices_r', 'kathbath', 'svarah', 'vaani']) & df.transcribed]
    out = []
    for lang, g in multi.groupby('lang'):
        counts = g.speaker.value_counts()
        cands = sorted(counts[counts >= 4].index)
        rng.shuffle(cands)
        out += cands[:S.DEV_SPEAKERS]
    return out


def select(df, max_hours_omni, max_hours_vc, seed, banned_texts=frozenset(), banned_speakers=frozenset()):
    """census -> (omni, vc, dev) DataFrames (the whole selection, one seeded generator)."""
    rng = np.random.default_rng(seed)
    df = eligible(df, banned_texts)
    if banned_speakers:
        df = df[~df.speaker.astype(str).isin(banned_speakers)]
    dev_spk = dev_speakers(df, rng)
    dev = df[df.speaker.isin(dev_spk) & df.transcribed].groupby('speaker').head(S.DEV_PER_SPEAKER)
    df = df[~df.speaker.isin(dev_spk)]

    omni = df[df.transcribed & df.duration.between(*S.OMNI_DUR) & (df.dataset != 'libritts_r')]
    omni = pd.concat([cap_per_speaker(omni[omni.lang != 'en'], S.CAP_OMNI, rng),
                      cap_per_speaker(omni[omni.lang == 'en'], S.CAP_OMNI_EN, rng)])
    omni = balance(omni, max_hours_omni, rng)

    vc = df[df.duration.between(*S.VC_DUR)]
    libri = vc[vc.dataset == 'libritts_r']
    vc = cap_per_speaker(vc[vc.dataset != 'libritts_r'], S.CAP_VC, rng)
    vc = balance(vc, max_hours_vc, rng)
    n_libri = int(S.LIBRI_SHARE / (1 - S.LIBRI_SHARE) * vc.duration.sum() / max(libri.duration.mean(), 1)) \
        if len(libri) else 0
    if n_libri:
        vc = pd.concat([vc, libri.sample(n=min(n_libri, len(libri)), random_state=seed)])
    return omni, vc, dev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--max-hours-omni', '--max_hours_omni', type=float, default=S.MAX_HOURS_OMNI)
    ap.add_argument('--max-hours-vc', '--max_hours_vc', type=float, default=S.MAX_HOURS_VC)
    ap.add_argument('--seed', type=int, default=S.SELECT_SEED)
    args = ap.parse_args()
    seed_everything(args.seed)
    out = S.SHARED / 'manifests'
    out.mkdir(parents=True, exist_ok=True)
    texts, _ = load_heldout()
    omni, vc, dev = select(load_census(), args.max_hours_omni, args.max_hours_vc, args.seed, texts)
    lines = []
    for name, d in [('omni', omni), ('vc', vc), ('dev', dev)]:
        d.reset_index(drop=True).to_parquet(out / f'{name}.parquet', index=False)
        g = d.groupby(['dataset', 'lang']).agg(clips=('clip_id', 'size'), hours=('duration', lambda x: x.sum() / 3600),
                                               speakers=('speaker', 'nunique'))
        lines.append(f'== {name}: {len(d)} clips, {d.duration.sum() / 3600:.1f} h, {d.speaker.nunique()} speakers\n'
                     + g.round(1).to_string())
    (out / 'select.txt').write_text('\n\n'.join(lines) + '\n')
    print('\n\n'.join(lines))


if __name__ == '__main__':
    main()
